"""Isolate the model's real M-RoPE tensors and compare native/lowered kernels."""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "perception/visual_jev"))
import prepare_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inferred = onnx.shape_inference.infer_shapes(onnx.load(args.model, load_external_data=False))
    model = onnx.load(args.model, load_external_data=True)
    node = next(n for n in model.graph.node if n.op_type == "RotaryEmbedding")
    names = list(node.input) + [node.output[0]]
    producers = {name: n for n in model.graph.node for name in n.output}
    initializers = {x.name: x for x in model.graph.initializer}
    graph_inputs = {x.name: x for x in model.graph.input}
    graph_outputs = {x.name: x for x in model.graph.output}
    value_info = {x.name: x for x in model.graph.value_info}
    value_info.update({x.name: x for x in inferred.graph.value_info})
    needed_nodes, needed_values = set(), set()

    def visit(name):
        if name in needed_values:
            return
        needed_values.add(name)
        if name in producers:
            producer = producers[name]
            needed_nodes.add(producer.name)
            for inp in producer.input:
                if inp:
                    visit(inp)

    for name in names:
        visit(name)
    nodes = [n for n in model.graph.node if n.name in needed_nodes]
    init = [x for x in model.graph.initializer if x.name in needed_values]
    graph_in = [x for x in model.graph.input if x.name in needed_values]
    # The subgraph roots are original model inputs and constants; remaining values are computed.
    producer_names = {name for n in nodes for name in n.output}
    for name in needed_values:
        if name in producer_names or name in initializers or name in graph_inputs:
            continue
        raise RuntimeError("Missing producer for " + name)
    graph_out = []
    for name in names:
        vi = graph_outputs.get(name) or value_info.get(name)
        if vi is None:
            vi = helper.make_tensor_value_info(name, TensorProto.FLOAT, None)
        graph_out.append(vi)
    imports = [helper.make_opsetid(x.domain, x.version) for x in model.opset_import]
    isolated = helper.make_model(
        helper.make_graph(nodes, "rope_source", graph_in, graph_out, init),
        opset_imports=imports,
        ir_version=model.ir_version,
    )
    temp = args.output.with_name("rope_source.onnx")
    onnx.save(isolated, temp)
    source_session = ort.InferenceSession(str(temp), providers=["CPUExecutionProvider"])
    feeds = {}
    rng = np.random.default_rng(191)
    for inp in source_session.get_inputs():
        dtype = {
            "tensor(float)": np.float32,
            "tensor(float16)": np.float16,
            "tensor(int64)": np.int64,
            "tensor(int32)": np.int32,
        }[inp.type]
        shape = [1 if not isinstance(d, int) or d < 0 else d for d in inp.shape]
        if inp.name == "inputs_embeds":
            shape[1] = 7
        if inp.name == "position_ids":
            shape[2] = 7
        if inp.name == "attention_mask":
            shape[1] = 7
        if inp.name == "inputs_embeds":
            feeds[inp.name] = (rng.normal(size=shape) * 0.02).astype(dtype)
        elif inp.name == "position_ids":
            seq = shape[-1]
            positions = np.arange(seq, dtype=dtype)
            feeds[inp.name] = np.stack([positions, positions // 2, positions], axis=0).reshape(
                shape
            )
        elif "attention_mask" in inp.name:
            feeds[inp.name] = np.ones(shape, dtype=dtype)
        else:
            feeds[inp.name] = np.zeros(shape, dtype=dtype)
    values = source_session.run(names, feeds)
    q, positions, cos, sin, expected = values
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    rope_inputs = [
        helper.make_tensor_value_info("q", TensorProto.FLOAT, None),
        helper.make_tensor_value_info("ids", TensorProto.INT64, None),
        helper.make_tensor_value_info("cos", TensorProto.FLOAT, None),
        helper.make_tensor_value_info("sin", TensorProto.FLOAT, None),
    ]
    rope_node = helper.make_node(
        "RotaryEmbedding", ["q", "ids", "cos", "sin"], ["y"], domain="com.microsoft", **attrs
    )
    rope_graph = helper.make_graph(
        [rope_node],
        "rope_compare",
        rope_inputs,
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
    )
    rope_model = helper.make_model(
        rope_graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=8,
    )
    original = ort.InferenceSession(
        rope_model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    lowered_model = prepare_graph.lower(
        onnx.ModelProto.FromString(rope_model.SerializeToString()), pack_questions=False
    )
    lowered = ort.InferenceSession(
        lowered_model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    feed = dict(zip(["q", "ids", "cos", "sin"], [q, positions, cos, sin]))
    actual_original = original.run(None, feed)[0]
    actual_lowered = lowered.run(None, feed)[0]
    result = {
        "node": node.name,
        "input_shapes": [list(x.shape) for x in [q, positions, cos, sin]],
        "source_vs_kernel_max_abs": float(np.max(np.abs(expected - actual_original))),
        "source_vs_lowered_max_abs": float(np.max(np.abs(expected - actual_lowered))),
        "kernel_vs_lowered_max_abs": float(np.max(np.abs(actual_original - actual_lowered))),
    }
    args.output.write_text(__import__("json").dumps(result, indent=2) + "\n")
    print(__import__("json").dumps(result, indent=2))


if __name__ == "__main__":
    main()
