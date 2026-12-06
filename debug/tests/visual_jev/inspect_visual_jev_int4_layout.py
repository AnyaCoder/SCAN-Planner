"""Compare a model's real MatMulNBits weights with the assumed INT4 layout."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    args = p.parse_args()
    model = onnx.load(args.model, load_external_data=True)
    tensors = {t.name: t for t in model.graph.initializer}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    results = []
    tested = 0
    for node in model.graph.node:
        if node.op_type != "MatMulNBits" or tested >= 8:
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        K, N, block = attrs["K"], attrs["N"], attrs["block_size"]
        outputs = min(N, 64)
        q = numpy_helper.to_array(tensors[node.input[1]])
        scale = numpy_helper.to_array(tensors[node.input[2]])
        rng = np.random.default_rng(tested)
        activation = rng.normal(size=(3, K)).astype(np.float32)
        selected = [
            helper.make_node("MatMulNBits", ["A", "W", "S"], ["Y"], domain="com.microsoft", **attrs)
        ]
        graph = helper.make_graph(
            selected,
            "real_int4",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, ["M", K])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", outputs])],
            [numpy_helper.from_array(q, "W"), numpy_helper.from_array(scale, "S")],
        )
        mini = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
            ir_version=8,
        )
        session = ort.InferenceSession(
            mini.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        expected = session.run(None, {"A": activation})[0][:, :outputs]
        blocks = (K + block - 1) // block
        q_selected = q[:outputs]
        scale_selected = scale[:outputs]
        packed = q_selected.reshape(outputs, blocks, block // 2)
        low = packed & 15
        high = packed >> 4
        quant = np.empty((outputs, blocks, block), np.int8)
        quant[..., 0::2] = low.astype(np.int8) - 8
        quant[..., 1::2] = high.astype(np.int8) - 8
        weights = (
            quant.reshape(outputs, blocks * block).astype(np.float32)
            * scale_selected.repeat(block, axis=1)
        )[:, :K]
        actual = (activation @ weights.T)[:, :outputs]
        error = np.abs(expected - actual)
        results.append(
            {
                "node": node.name,
                "K": K,
                "N": N,
                "scale_range": [float(scale.min()), float(scale.max())],
                "max_abs": float(error.max()),
                "mean_abs": float(error.mean()),
                "expected_abs_mean": float(np.abs(expected).mean()),
            }
        )
        tested += 1
    print(onnx.helper.printable_graph(model.graph)[:10] if False else "")
    import json

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
