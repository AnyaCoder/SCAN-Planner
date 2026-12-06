#!/usr/bin/env python3
"""Join vision, the packed decoder and option readout into one TensorRT graph."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def prune(model):
    wanted = {x.name for x in model.graph.output}
    live = []
    for node in reversed(model.graph.node):
        if any(name in wanted for name in node.output):
            live.append(node)
            wanted.update(node.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(live))
    weights = [x for x in model.graph.initializer if x.name in wanted]
    del model.graph.initializer[:]
    model.graph.initializer.extend(weights)
    inputs = [x for x in model.graph.input if x.name in wanted]
    del model.graph.input[:]
    model.graph.input.extend(inputs)


def join(vision, text, rows, grid):
    # Prefix the visual names so shared exporter constants never alias text constants.
    visual_names = {x.name for x in vision.graph.input} | {x.name for x in vision.graph.initializer}
    visual_names |= {name for node in vision.graph.node for name in node.output}
    rename = lambda name: (
        "vision/" + name if name in visual_names and name != "pixel_values" else name
    )
    for value in [*vision.graph.input, *vision.graph.output, *vision.graph.initializer]:
        value.name = rename(value.name)
    for node in vision.graph.node:
        node.name = "vision/" + node.name
        for i, name in enumerate(node.input):
            node.input[i] = rename(name)
        for i, name in enumerate(node.output):
            node.output[i] = rename(name)
    nodes = list(vision.graph.node)
    weights = list(vision.graph.initializer)

    def constant(name, value):
        weights.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def op(kind, inputs, name, **attrs):
        nodes.append(helper.make_node(kind, inputs, [name], name=name + "_node", **attrs))
        return name

    embeds = op(
        "ScatterND", ["inputs_embeds", "image_indices", "vision/image_features"], "full_embeds"
    )
    shape = op("Shape", ["inputs_embeds"], "full_embeds_shape")
    zero = op(
        "ConstantOfShape",
        [shape],
        "full_zero_deepstack",
        value=numpy_helper.from_array(np.array([0], np.float32)),
    )
    rewrites = {"inputs_embeds": embeds}
    for i in range(3):
        rewrites[f"deepstack_{i}"] = op(
            "ScatterND", [zero, "image_indices", f"vision/deepstack_{i}"], f"full_stack_{i}"
        )
    for value in text.graph.input:
        if value.name.startswith("past_key_values."):
            weights.append(
                numpy_helper.from_array(np.empty((1, 8, 0, 128), np.float32), value.name)
            )
    for node in text.graph.node:
        for i, name in enumerate(node.input):
            node.input[i] = rewrites.get(name, name)
    nodes.extend(text.graph.node)
    weights.extend(text.graph.initializer)
    last = op("GatherND", ["hidden", "readout_indices"], "answer_hidden")
    transposed = constant("option_weights", rows.astype(np.float32).T.copy())
    logits = op("MatMul", [last, transposed], "answer_logits")
    masked = op("Add", [logits, "option_mask"], "masked_answer_logits")
    op("Softmax", [masked], "probabilities", axis=-1)
    n_image = int(np.prod(grid)) // 4
    inputs = [
        *vision.graph.input,
        *[
            x
            for x in text.graph.input
            if x.name not in rewrites and not x.name.startswith("past_key_values.")
        ],
        helper.make_tensor_value_info(
            "inputs_embeds", TensorProto.FLOAT, [1, "sequence_length", 2560]
        ),
        helper.make_tensor_value_info("image_indices", TensorProto.INT32, [n_image, 2]),
        helper.make_tensor_value_info("readout_indices", TensorProto.INT32, ["questions", 2]),
        helper.make_tensor_value_info("option_mask", TensorProto.FLOAT, ["questions", 16]),
    ]
    outputs = [
        helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, ["questions", 16]),
        helper.make_tensor_value_info("answer_logits", TensorProto.FLOAT, ["questions", 16]),
    ]
    graph = helper.make_graph(nodes, "VisualJevFullGraph", inputs, outputs, weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    prune(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--option-rows", type=Path, required=True)
    parser.add_argument("--grid", nargs=3, type=int, default=[1, 20, 36])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len({x.resolve().parent for x in [args.vision, args.text, args.output]}) != 1:
        parser.error("Keep graphs beside their external weight files")
    model = join(
        onnx.load(args.vision, load_external_data=False),
        onnx.load(args.text, load_external_data=False),
        np.fromfile(args.option_rows, np.float16).reshape(16, 2560),
        args.grid,
    )
    onnx.save(model, args.output)
    args.output.with_suffix(".json").write_text(
        json.dumps({"grid": args.grid, "full_graph": True}) + "\n"
    )
    print(
        args.output, "nodes", len(model.graph.node), "inputs", [x.name for x in model.graph.input]
    )


if __name__ == "__main__":
    main()
