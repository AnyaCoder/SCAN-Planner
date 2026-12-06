"""Compare broadcast GQA lowering against ONNX Runtime's original operator."""

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "perception/visual_jev"))
import prepare_graph


def test_attention():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    cases = []
    for batch in [1, 3]:
        for past, length in [(0, 3), (5, 2)]:
            dims = {
                "q": [batch, length, 4096],
                "k": [batch, length, 1024],
                "v": [batch, length, 1024],
                "pk": [batch, 8, past, 128],
                "pv": [batch, 8, past, 128],
                "lens": [batch],
                "total": [1],
            }
            inputs = [
                helper.make_tensor_value_info(
                    n, TensorProto.INT32 if n in ["lens", "total"] else TensorProto.FLOAT, d
                )
                for n, d in dims.items()
            ]
            outputs = [
                helper.make_tensor_value_info("out", TensorProto.FLOAT, [batch, length, 4096]),
                helper.make_tensor_value_info("present_k", TensorProto.FLOAT, [batch, 8, "T", 128]),
                helper.make_tensor_value_info("present_v", TensorProto.FLOAT, [batch, 8, "T", 128]),
            ]
            node = helper.make_node(
                "GroupQueryAttention",
                list(dims),
                [o.name for o in outputs],
                domain="com.microsoft",
                num_heads=32,
                kv_num_heads=8,
            )
            model = helper.make_model(
                helper.make_graph([node], "gqa", inputs, outputs),
                opset_imports=[
                    helper.make_opsetid("", 17),
                    helper.make_opsetid("com.microsoft", 1),
                ],
                ir_version=8,
            )
            lowered = ort.InferenceSession(
                prepare_graph.lower(
                    onnx.ModelProto.FromString(model.SerializeToString()), pack_questions=False
                ).SerializeToString(),
                options,
                providers=["CPUExecutionProvider"],
            )
            # The original CPU GQA cannot batch multi-token suffixes with a cache.
            # Compare the new batch with independent original single-sequence runs.
            for value in list(model.graph.input) + list(model.graph.output):
                value.type.tensor_type.shape.dim[0].dim_value = 1
                if value.name in ["q", "k", "v", "out"]:
                    value.type.tensor_type.shape.dim[1].dim_param = "S"
            original = ort.InferenceSession(
                model.SerializeToString(), options, providers=["CPUExecutionProvider"]
            )
            rng = np.random.default_rng(batch * 100 + past)
            feeds = {
                n: rng.normal(size=d).astype(np.float32)
                for n, d in dims.items()
                if n not in ["lens", "total"]
            }
            valid = np.array([past + length - (b % length) for b in range(batch)], np.int32)
            feeds.update(lens=valid - 1, total=np.array([past + length], np.int32))
            actual = lowered.run(None, feeds)
            error = 0.0
            for b in range(batch):
                # Only valid query rows are read by the decision service.
                count = int(valid[b] - past)
                single = {
                    n: a[b : b + 1, :count] if n in ["q", "k", "v"] else a[b : b + 1]
                    for n, a in feeds.items()
                }
                single["total"] = np.array([past + count], np.int32)
                expected = original.run(None, single)
                np.testing.assert_allclose(
                    actual[0][b, :count], expected[0][0], atol=2e-6, rtol=2e-5
                )
                error = max(error, float(np.max(np.abs(actual[0][b, :count] - expected[0][0]))))
                for i in [1, 2]:
                    np.testing.assert_allclose(
                        actual[i][b, :, : valid[b]], expected[i][0, :, : valid[b]], atol=2e-6
                    )
            cases.append({"batch": batch, "past": past, "max_absolute_error": error})
    return cases


def test_packed_isolation():
    batch, past, lengths = 1, 5, [2, 4, 1]
    length = sum(lengths)
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)
        for name, dims in {
            "q": [batch, "S", 4096],
            "k": [batch, "S", 1024],
            "v": [batch, "S", 1024],
            "pk": [batch, 8, past, 128],
            "pv": [batch, 8, past, 128],
        }.items()
    ]
    inputs.extend(
        [
            helper.make_tensor_value_info("lens", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("total", TensorProto.INT32, [1]),
        ]
    )
    outputs = [
        helper.make_tensor_value_info("out", TensorProto.FLOAT, [batch, "S", 4096]),
        helper.make_tensor_value_info("present_k", TensorProto.FLOAT, [batch, 8, "T", 128]),
        helper.make_tensor_value_info("present_v", TensorProto.FLOAT, [batch, 8, "T", 128]),
    ]
    node = helper.make_node(
        "GroupQueryAttention",
        [i.name for i in inputs],
        [o.name for o in outputs],
        domain="com.microsoft",
        num_heads=32,
        kv_num_heads=8,
    )
    model = helper.make_model(
        helper.make_graph([node], "packed_gqa", inputs, outputs),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=8,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    original = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    lowered = ort.InferenceSession(
        prepare_graph.lower(model).SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(42)
    feeds = {
        name: rng.normal(size=dims).astype(np.float32)
        for name, dims in {
            "q": [1, length, 4096],
            "k": [1, length, 1024],
            "v": [1, length, 1024],
            "pk": [1, 8, past, 128],
            "pv": [1, 8, past, 128],
        }.items()
    }
    feeds.update(
        lens=np.array([past + length - 1], np.int32), total=np.array([past + length], np.int32)
    )
    packed_feeds = dict(
        feeds, branch_ids=np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)[None]
    )
    actual = lowered.run(["out"], packed_feeds)[0]
    offset, max_error = 0, 0.0
    for count in lengths:
        single = {
            n: a[:, offset : offset + count] if n in ["q", "k", "v"] else a
            for n, a in feeds.items()
        }
        single.update(
            lens=np.array([past + count - 1], np.int32), total=np.array([past + count], np.int32)
        )
        expected = original.run(["out"], single)[0]
        np.testing.assert_allclose(
            actual[:, offset : offset + count], expected, atol=2e-6, rtol=2e-5
        )
        max_error = max(
            max_error, float(np.max(np.abs(actual[:, offset : offset + count] - expected)))
        )
        offset += count
    changed = dict(packed_feeds)
    changed["k"] = feeds["k"].copy()
    changed["v"] = feeds["v"].copy()
    changed["k"][:, : lengths[0]] *= 100
    changed["v"][:, : lengths[0]] += 100
    modified = lowered.run(["out"], changed)[0]
    np.testing.assert_array_equal(modified[:, lengths[0] :], actual[:, lengths[0] :])
    return {"questions": len(lengths), "max_absolute_error": max_error, "cross_question_effect": 0}


if __name__ == "__main__":
    import json

    print(
        json.dumps(
            {"passed": 5, "results": test_attention(), "packed": test_packed_isolation()}, indent=2
        )
    )
