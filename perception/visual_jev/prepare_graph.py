#!/usr/bin/env python3
"""Lower Visual Jev text/vision graphs for CPU batching or TensorRT 8.5+."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from q4_weights import NativeWeights, PackedWeights


def lower(
    model,
    target="trt",
    pack_questions=True,
    native_weights=None,
    vision_grid=None,
    packed_weights=None,
):
    nodes = []
    initializers = list(model.graph.initializer)
    counter = 0

    def constant(value, dtype=np.int64):
        nonlocal counter
        name = "visual_jev_constant_" + str(counter)
        counter += 1
        initializers.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(kind, inputs, output=None, **attrs):
        nonlocal counter
        if output is None:
            output = "visual_jev_" + kind + "_" + str(counter)
            counter += 1
        nodes.append(helper.make_node(kind, inputs, [output], name=output + "_node", **attrs))
        return output

    def unsqueeze(x, axes):
        return op("Unsqueeze", [x, constant(axes)])

    def dim(x, index, scalar=False):
        return op("Gather", [op("Shape", [x]), constant(index if scalar else [index])], axis=0)

    packed_names = set()
    original_tensors = {tensor.name: tensor for tensor in initializers}
    static_values = {
        tensor.name: numpy_helper.to_array(tensor)
        for tensor in initializers
        if tensor.data_location != TensorProto.EXTERNAL
    }
    static_shapes = {
        tensor.name: tuple(tensor.dims)
        for tensor in initializers
        if tensor.data_location != TensorProto.EXTERNAL
    }
    if vision_grid is not None:
        static_values["image_grid_thw"] = np.asarray([vision_grid], dtype=np.int64)
        static_shapes["image_grid_thw"] = tuple(static_values["image_grid_thw"].shape)
    for value in model.graph.input:
        dims = [dim.dim_value or None for dim in value.type.tensor_type.shape.dim]
        if vision_grid is not None and value.name == "pixel_values" and dims:
            dims[0] = int(np.prod(vision_grid))
        if all(dim is not None for dim in dims):
            static_shapes[value.name] = tuple(dims)
    for node in model.graph.node:
        attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        try:
            if node.op_type == "Shape" and node.input[0] in static_shapes:
                shape = np.asarray(static_shapes[node.input[0]], dtype=np.int64)
                static_values[node.output[0]] = shape[
                    attributes.get("start", 0) : attributes.get("end", len(shape))
                ]
                static_shapes[node.output[0]] = tuple(static_values[node.output[0]].shape)
            elif node.op_type == "Concat" and all(x in static_values for x in node.input):
                static_values[node.output[0]] = np.concatenate(
                    [static_values[x] for x in node.input], axis=attributes.get("axis", 0)
                )
                static_shapes[node.output[0]] = tuple(static_values[node.output[0]].shape)
        except (IndexError, ValueError):
            pass
    types = {x.name: x.type.tensor_type.elem_type for x in model.graph.input}
    types.update({x.name: x.data_type for x in initializers})
    for node in model.graph.node:
        attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        dtype = types.get(node.input[0], TensorProto.FLOAT) if node.input else TensorProto.FLOAT
        if node.op_type == "Constant":
            dtype = (
                attributes["value"].data_type
                if "value" in attributes
                else (
                    TensorProto.INT64
                    if any(k.startswith("value_int") for k in attributes)
                    else TensorProto.FLOAT
                )
            )
        elif node.op_type in ("Shape", "Size"):
            dtype = TensorProto.INT64
        elif node.op_type == "Cast":
            dtype = attributes["to"]
        elif node.op_type == "CastLike":
            dtype = types[node.input[1]]
        elif node.op_type in ("Equal", "Not", "And", "Or", "Less", "Greater"):
            dtype = TensorProto.BOOL
        elif node.op_type in ("MatMulNBits", "GatherBlockQuantized"):
            dtype = TensorProto.FLOAT
        for output in node.output:
            types[output] = dtype
    for n in model.graph.node:
        if target == "cpu" and n.op_type != "GroupQueryAttention":
            nodes.append(n)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        if n.op_type == "Constant":
            if "value" in attrs:
                value = TensorProto()
                value.CopyFrom(attrs["value"])
                value.name = n.output[0]
                initializers.append(value)
            elif "value_ints" in attrs:
                initializers.append(
                    numpy_helper.from_array(np.asarray(attrs["value_ints"], dtype=np.int64), n.output[0])
                )
            elif "value_int" in attrs:
                initializers.append(
                    numpy_helper.from_array(np.asarray(attrs["value_int"], dtype=np.int64), n.output[0])
                )
            elif "value_floats" in attrs:
                initializers.append(
                    numpy_helper.from_array(np.asarray(attrs["value_floats"], dtype=np.float32), n.output[0])
                )
            elif "value_float" in attrs:
                initializers.append(
                    numpy_helper.from_array(np.asarray(attrs["value_float"], dtype=np.float32), n.output[0])
                )
            else:
                raise ValueError("Unsupported Constant attribute: " + n.name)
        elif n.op_type == "MatMulNBits":
            if attrs.get("bits") != 4 or len(n.input) > 3:
                raise ValueError("Only symmetric INT4 without zero points is supported")
            if packed_weights is not None:
                weight, scale = packed_weights.write(
                    original_tensors[n.input[1]], original_tensors[n.input[2]], attrs
                )
                initializers.extend([weight, scale])
                x = op("Cast", [n.input[0]], to=TensorProto.FLOAT16)
                product = "visual_jev_q4_" + str(counter)
                counter += 1
                nodes.append(
                    helper.make_node(
                        "VisualJevQ4Gemm",
                        [x, weight.name, scale.name],
                        [product],
                        name=n.name,
                        K=attrs["K"],
                        N=attrs["N"],
                        block_size=32,
                    )
                )
                op("Cast", [product], n.output[0], to=TensorProto.FLOAT)
            elif native_weights is not None:
                weight = native_weights.write(
                    original_tensors[n.input[1]], original_tensors[n.input[2]], attrs
                )
                initializers.append(weight)
                x = op("Cast", [n.input[0]], to=TensorProto.FLOAT16)
                transposed = op("Transpose", [weight.name], perm=[1, 0])
                product = op("MatMul", [x, transposed])
                op("Cast", [product], n.output[0], to=TensorProto.FLOAT)
            else:
                packed_names.add(n.input[1])
                nodes.append(
                    helper.make_node(
                        "VisualJevMatMulNBits",
                        list(n.input),
                        list(n.output),
                        name=n.name,
                        K=attrs["K"],
                        N=attrs["N"],
                        bits=4,
                        block_size=attrs["block_size"],
                    )
                )
        elif n.op_type == "GatherBlockQuantized":
            if (
                native_weights is None
                or attrs.get("gather_axis") != 0
                or attrs.get("quantize_axis") != 1
            ):
                raise ValueError("Vision embeddings require native weights and row Gather")
            packed, scales = original_tensors[n.input[0]], original_tensors[n.input[2]]
            matrix_attrs = {
                "K": packed.dims[1] * 2,
                "N": packed.dims[0],
                "block_size": attrs["block_size"],
            }
            weight = native_weights.write(packed, scales, matrix_attrs)
            # Four interpolation taps share this table; reuse its first constant.
            previous = next((t for t in initializers if t.name == weight.name), None)
            if previous is None:
                initializers.append(weight)
            gathered = op("Gather", [weight.name, n.input[1]], axis=0)
            op("Cast", [gathered], n.output[0], to=TensorProto.FLOAT)
        elif n.op_type == "CastLike":
            op("Cast", [n.input[0]], n.output[0], to=types[n.input[1]])
        elif n.op_type == "LayerNormalization":
            nodes.append(
                helper.make_node(
                    "VisualJevRmsNorm",
                    list(n.input[:3]),
                    [n.output[0]],
                    name=n.name,
                    epsilon=float(attrs.get("epsilon", 1e-5)),
                    residual=0,
                    center=1,
                )
            )
        elif n.op_type == "Gelu":
            if attrs.get("approximate", b"none") == b"tanh":
                cubic = op("Mul", [op("Mul", [n.input[0], n.input[0]]), n.input[0]])
                inner = op("Add", [n.input[0], op("Mul", [cubic, constant(0.044715, np.float32)])])
                activation = op(
                    "Tanh", [op("Mul", [inner, constant(0.7978845608028654, np.float32)])]
                )
            else:
                activation = op(
                    "Erf", [op("Mul", [n.input[0], constant(0.7071067811865476, np.float32)])]
                )
            op(
                "Mul",
                [
                    op("Mul", [n.input[0], constant(0.5, np.float32)]),
                    op("Add", [activation, constant(1.0, np.float32)]),
                ],
                n.output[0],
            )
        elif n.op_type == "Loop" and vision_grid is not None:
            body = next(a.g for a in n.attribute if a.name == "body")
            attention = next(node for node in body.node if node.op_type == "MultiHeadAttention")
            body_nodes = {out: node for node in body.node for out in node.output}
            qkv = [body_nodes[name].input[0] for name in attention.input[:3]]
            attention_attrs = {a.name: helper.get_attribute_value(a) for a in attention.attribute}
            heads, head_dim = attention_attrs["num_heads"], 64
            tensors = [
                op(
                    "Transpose",
                    [op("Reshape", [value, constant([0, 0, heads, head_dim])])],
                    perm=[0, 2, 1, 3],
                )
                for value in qkv
            ]
            scores = op("MatMul", [tensors[0], op("Transpose", [tensors[1]], perm=[0, 1, 3, 2])])
            scores = op("Mul", [scores, constant(attention_attrs["scale"], np.float32)])
            context = op("MatMul", [op("Softmax", [scores], axis=-1), tensors[2]])
            reordered = op("Transpose", [context], perm=[0, 2, 1, 3])
            op("Reshape", [reordered, constant([0, 0, heads * head_dim])], n.output[0])
        elif n.op_type == "SimplifiedLayerNormalization":
            if attrs.get("axis", -1) != -1:
                raise ValueError("Unexpected RMS normalization axis")
            nodes.append(
                helper.make_node(
                    "VisualJevRmsNorm",
                    list(n.input[:2]),
                    [n.output[0]],
                    name=n.name,
                    epsilon=float(attrs.get("epsilon", 1e-6)),
                    residual=0,
                )
            )
        elif n.op_type == "SkipSimplifiedLayerNormalization":
            if len(n.input) > 3 and n.input[3]:
                raise ValueError("Unexpected residual bias")
            residual = (
                n.output[3] if len(n.output) > 3 and n.output[3] else n.output[0] + "_residual"
            )
            nodes.append(
                helper.make_node(
                    "VisualJevRmsNorm",
                    list(n.input[:3]),
                    [n.output[0], residual],
                    name=n.name,
                    epsilon=float(attrs.get("epsilon", 1e-6)),
                    residual=1,
                )
            )
        elif n.op_type == "RotaryEmbedding":
            if attrs.get("interleaved", 0) != 0:
                raise ValueError("Unexpected interleaved rotary layout")
            half = attrs["rotary_embedding_dim"] // 2
            cos = unsqueeze(op("Gather", [n.input[2], n.input[1]], axis=0), [1])
            sin = unsqueeze(op("Gather", [n.input[3], n.input[1]], axis=0), [1])
            x1 = op("Slice", [n.input[0], constant([0]), constant([half]), constant([-1])])
            x2 = op("Slice", [n.input[0], constant([half]), constant([2 * half]), constant([-1])])
            left = op("Sub", [op("Mul", [x1, cos]), op("Mul", [x2, sin])])
            right = op("Add", [op("Mul", [x1, sin]), op("Mul", [x2, cos])])
            op("Concat", [left, right], n.output[0], axis=-1)
        elif n.op_type == "GroupQueryAttention":
            body_start = len(nodes)
            if (
                attrs.get("do_rotary", 0)
                or attrs.get("softcap", 0)
                or attrs.get("local_window_size", -1) != -1
            ):
                raise ValueError("Unsupported attention variant")
            heads, kv = attrs["num_heads"], attrs["kv_num_heads"]
            head_dim = 128
            q = op(
                "Transpose",
                [op("Reshape", [n.input[0], constant([0, 0, heads, head_dim])])],
                perm=[0, 2, 1, 3],
            )
            q = op("Reshape", [q, constant([0, kv, heads // kv, -1, head_dim])])
            k = op(
                "Transpose",
                [op("Reshape", [n.input[1], constant([0, 0, kv, head_dim])])],
                perm=[0, 2, 1, 3],
            )
            v = op(
                "Transpose",
                [op("Reshape", [n.input[2], constant([0, 0, kv, head_dim])])],
                perm=[0, 2, 1, 3],
            )
            k = op("Concat", [n.input[3], k], n.output[1], axis=2)
            v = op("Concat", [n.input[4], v], n.output[2], axis=2)
            # Keep KV heads shared and broadcast across the query-head groups.
            # Tile would allocate four copies of every layer's key/value cache.
            scores = op("MatMul", [q, op("Transpose", [unsqueeze(k, [2])], perm=[0, 1, 2, 4, 3])])
            scores = op("Mul", [scores, constant(attrs.get("scale", head_dim**-0.5), np.float32)])
            total, length = dim(k, 2, True), dim(q, 3, True)
            past = op("Sub", [total, length])
            keypos = op("Range", [constant(0), total, constant(1)])
            querypos = op("Add", [op("Range", [constant(0), length, constant(1)]), past])
            causal = op("LessOrEqual", [unsqueeze(keypos, [0]), unsqueeze(querypos, [1])])
            maxkeys = op("Add", [op("Cast", [n.input[5]], to=TensorProto.INT64), constant(1)])
            valid = op("Less", [unsqueeze(keypos, [0]), unsqueeze(maxkeys, [1])])
            mask = op("And", [unsqueeze(causal, [0, 1, 2]), unsqueeze(valid, [1, 2, 3])])
            if pack_questions:
                past_shape = op("Concat", [dim(k, 0), unsqueeze(past, [0])], axis=0)
                prefix_ids = op(
                    "ConstantOfShape",
                    [past_shape],
                    value=numpy_helper.from_array(np.array([-1], np.int32)),
                )
                key_ids = op("Concat", [prefix_ids, "branch_ids"], axis=1)
                same_question = op("Equal", [unsqueeze("branch_ids", [2]), unsqueeze(key_ids, [1])])
                prefix_key = op(
                    "Or", [op("Less", [keypos, past]), op("Less", [key_ids, constant(0, np.int32)])]
                )
                allowed = op("Or", [same_question, prefix_key])
                mask = op("And", [mask, unsqueeze(allowed, [1, 2])])
            probs = op(
                "Softmax", [op("Where", [mask, scores, constant(-10000.0, np.float32)])], axis=-1
            )
            grouped = op("MatMul", [probs, unsqueeze(v, [2])])
            out = op(
                "Transpose",
                [op("Reshape", [grouped, constant([0, heads, -1, head_dim])])],
                perm=[0, 2, 1, 3],
            )
            op("Reshape", [out, constant([0, 0, heads * head_dim])], n.output[0])
            if target == "cpu" and pack_questions:
                # Retain the fused CPU GQA for prefill and one-question passes.
                # Only the packed multi-question pass needs the expanded mask.
                expanded = nodes[body_start:]
                del nodes[body_start:]
                original = onnx.NodeProto()
                original.CopyFrom(n)
                output_info = [
                    helper.make_tensor_value_info(name, TensorProto.FLOAT, None)
                    for name in n.output
                ]
                condition = op(
                    "Equal", [op("ReduceMax", ["branch_ids"], keepdims=0), constant(0, np.int32)]
                )
                nodes.append(
                    helper.make_node(
                        "If",
                        [condition],
                        list(n.output),
                        then_branch=helper.make_graph(
                            [original], n.name + "_fused", [], output_info
                        ),
                        else_branch=helper.make_graph(
                            expanded, n.name + "_packed", [], output_info
                        ),
                    )
                )
        elif n.op_type == "Shape" and (
            n.name.endswith("/q_mrope/Shape") or n.name.endswith("/k_mrope/Shape")
        ):
            bs = op("Slice", [op("Shape", ["inputs_embeds"]), constant([0]), constant([2])])
            width = 4096 if "/q_mrope/" in n.name else 1024
            op("Concat", [bs, constant([width])], n.output[0], axis=0)
        elif n.op_type == "Range":
            # ORT exports some Range limits as [1]; TRT 8.5 requires scalar ranks to agree.
            scalars = [op("Reshape", [x, constant([])]) for x in n.input]
            op("Range", scalars, n.output[0])
        elif n.op_type == "Shape" and n.output[0] in static_values:
            initializers.append(
                numpy_helper.from_array(
                    np.asarray(static_values[n.output[0]], dtype=np.int64), n.output[0]
                )
            )
        elif n.op_type == "Sign" and types.get(n.input[0]) in (
            TensorProto.INT32,
            TensorProto.INT64,
        ):
            # TRT 8.5's unary Sign implementation accepts float, not integer tensors.
            value = op("Cast", [n.input[0]], to=TensorProto.FLOAT)
            signed = op("Sign", [value])
            op("Cast", [signed], n.output[0], to=types[n.input[0]])
        elif n.op_type == "Tile" and n.input[1] in static_values and np.all(
            static_values[n.input[1]] == 1
        ):
            # Fixed-grid position tensors use Tile([1, 1]); TRT 8.5 can misinfer
            # the broadcast rank for this no-op when its input shape is symbolic.
            op("Identity", [n.input[0]], n.output[0])
        else:
            nodes.append(n)

    for t in initializers:
        if t.name in packed_names:
            if t.data_type != TensorProto.UINT8 or t.dims[-1] % 4:
                raise ValueError("Unexpected packed INT4 tensor: " + t.name)
            # The bytes and external offsets stay identical; INT32 transports four packed bytes.
            t.data_type = TensorProto.INT32
            t.dims[-1] //= 4
    # Keep only operators reachable from model outputs, dropping the old mask helpers.
    wanted = {v.name for v in model.graph.output}

    def dependencies(node):
        names = set(node.input)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                for child in attr.g.node:
                    names.update(dependencies(child))
        return names

    live = []
    for n in reversed(nodes):
        if any(x in wanted for x in n.output):
            live.append(n)
            wanted.update(dependencies(n))
    del model.graph.node[:]
    model.graph.node.extend(reversed(live))
    del model.graph.initializer[:]
    model.graph.initializer.extend(t for t in initializers if t.name in wanted)
    if pack_questions:
        model.graph.input.append(
            helper.make_tensor_value_info(
                "branch_ids", TensorProto.INT32, ["batch_size", "sequence_length"]
            )
        )
    if vision_grid is not None:
        grid = np.asarray([vision_grid], np.int64)
        model.graph.initializer.append(numpy_helper.from_array(grid, "image_grid_thw"))
        inputs = [x for x in model.graph.input if x.name != "image_grid_thw"]
        for value in inputs:
            if value.name == "pixel_values":
                value.type.tensor_type.shape.dim[0].dim_value = int(grid.prod())
        del model.graph.input[:]
        model.graph.input.extend(inputs)
    del model.graph.value_info[:]
    del model.opset_import[:]
    model.opset_import.extend([helper.make_opsetid("", 17)])
    if target == "cpu":
        model.opset_import.extend([helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 8
    return common_subexpressions(model)


def common_subexpressions(model):
    aliases, weights, kept = {}, {}, []

    def resolve(name):
        while name in aliases:
            name = aliases[name]
        return name

    for t in model.graph.initializer:
        copy = TensorProto()
        copy.CopyFrom(t)
        copy.name = ""
        key = hashlib.sha256(copy.SerializeToString()).digest()
        if key in weights:
            aliases[t.name] = weights[key]
        else:
            weights[key] = t.name
            kept.append(t)
    unique, output_nodes = {}, []

    def rewrite_inputs(node):
        for i, name in enumerate(node.input):
            node.input[i] = resolve(name)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                for child in attr.g.node:
                    rewrite_inputs(child)

    for n in model.graph.node:
        rewrite_inputs(n)
        key = (
            n.domain,
            n.op_type,
            tuple(n.input),
            tuple(a.SerializeToString() for a in n.attribute),
        )
        if key in unique:
            for name, previous in zip(n.output, unique[key]):
                aliases[name] = previous
        else:
            unique[key] = tuple(n.output)
            output_nodes.append(n)
    for out in model.graph.output:
        source = resolve(out.name)
        if source != out.name:
            output_nodes.append(helper.make_node("Identity", [source], [out.name]))
    del model.graph.node[:]
    model.graph.node.extend(output_nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", choices=["cpu", "trt"], default="trt")
    parser.add_argument(
        "--native-linear",
        action="store_true",
        help="Expand INT4 constants once and use native FP16 MatMul",
    )
    parser.add_argument(
        "--packed-linear", action="store_true", help="Reorder INT4 constants for fused W4A16 GEMM"
    )
    parser.add_argument(
        "--vision-grid", nargs=3, type=int, help="Compile one image at fixed T,H,W patch grid"
    )
    args = parser.parse_args()
    if args.vision_grid is not None and (
        args.vision_grid[0] != 1 or any(v <= 0 or v % 2 for v in args.vision_grid[1:])
    ):
        parser.error("Single-image vision lowering requires T=1 and positive even H,W patch counts")
    native_weights = (
        NativeWeights(args.input.parent, args.output.with_suffix(".weights.fp16"))
        if args.native_linear
        else None
    )
    if args.native_linear and args.packed_linear:
        parser.error("Choose one linear representation")
    if args.packed_linear:
        packed_weights = PackedWeights(args.input.parent, args.output.with_suffix(".weights.q4"))
    else:
        packed_weights = None
    try:
        model = lower(
            onnx.load(args.input, load_external_data=False),
            target=args.target,
            native_weights=native_weights,
            vision_grid=args.vision_grid,
            pack_questions=args.vision_grid is None,
            packed_weights=packed_weights,
        )
    finally:
        if native_weights is not None:
            native_weights.close()
        if packed_weights is not None:
            packed_weights.close()
    onnx.save(model, args.output)
    if args.vision_grid is not None:
        import json

        args.output.with_suffix(".json").write_text(json.dumps({"grid": args.vision_grid}) + "\n")
    print(args.target, "graph:", args.output, "nodes:", len(model.graph.node))


if __name__ == "__main__":
    main()
