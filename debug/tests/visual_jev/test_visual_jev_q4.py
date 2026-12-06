"""Check packed Q4 layout, negative scales, dynamic M and Graph replay."""

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from trt_bridge_utils import receive, trt_request

CASES = [
    (256, 256, 32),
    (256, 256, 128),
    (2560, 4096, 32),
    (9728, 2560, 32),
    (1024, 3072, 128),
]
ROW_COUNTS = [1, 7, 31, 64, 101, 234, 335, 720, 7, 7]


def prepare_fixtures(directory):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "perception/visual_jev"))
    from q4_weights import reorder

    directory.mkdir(parents=True, exist_ok=True)
    for k, n, block in CASES:
        rng = np.random.default_rng(k + n + block)
        q = rng.integers(0, 16, (n, k), dtype=np.uint8)
        scales = rng.uniform(-0.02, 0.02, (n, k // block)).astype(np.float32)
        source = q[:, 0::2] | (q[:, 1::2] << 4)
        packed, groups = reorder(source, scales.repeat(block // 32, axis=1), k, n, 32)
        graph = helper.make_graph(
            [helper.make_node("VisualJevQ4Gemm", ["A", "B", "s"], ["Y"], K=k, N=n, block_size=32)],
            "q4",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT16, ["rows", k])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, ["rows", n])],
            [numpy_helper.from_array(packed, "B"), numpy_helper.from_array(groups, "s")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        onnx.save(model, directory / f"q4_{k}_{n}_{block}.onnx")


def reference_weights(k, n, block):
    rng = np.random.default_rng(k + n + block)
    q = rng.integers(0, 16, (n, k), dtype=np.uint8)
    scales = rng.uniform(-0.02, 0.02, (n, k // block)).astype(np.float32)
    weights = (
        (
            (q.astype(np.float32) - 8)
            * scales.astype(np.float16).astype(np.float32).repeat(block, axis=1)
        )
        .astype(np.float16)
        .astype(np.float32)
    )
    return rng, weights


def run_cases(root, plugin, directory):
    import tensorrt as trt

    ctypes.CDLL(str(plugin), mode=ctypes.RTLD_GLOBAL)
    logger = trt.Logger(trt.Logger.ERROR)
    trt.init_libnvinfer_plugins(logger, "")
    results = []
    for k, n, block in CASES:
        rng, weights = reference_weights(k, n, block)
        path = directory / f"q4_{k}_{n}_{block}.onnx"
        engine = path.with_suffix(".engine")
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(path)):
            errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"Could not parse {path}:\n{errors}")
        config = builder.create_builder_config()
        config.set_flag(trt.BuilderFlag.FP16)
        profile = builder.create_optimization_profile()
        profile.set_shape("A", (1, k), (101, k), (768, k))
        config.add_optimization_profile(profile)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"Could not build {engine}")
        engine.write_bytes(bytes(serialized))
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = (
            str(Path(sys.prefix) / "lib/python3.12/site-packages/tensorrt_libs")
            + ":"
            + env.get("LD_LIBRARY_PATH", "")
        )
        process = subprocess.Popen(
            [
                sys.executable,
                str(root / "perception/visual_jev/trt/bridge.py"),
                "--engine",
                str(engine),
                "--plugin",
                str(plugin),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            ready, _ = receive(process)
            assert ready["ready"]
            for rows in ROW_COUNTS:
                activation = rng.normal(size=(rows, k)).astype(np.float16)
                header, outputs, _ = trt_request(process, {"A": activation}, ["Y"])
                actual = np.frombuffer(outputs["Y"]["data"], np.float16).reshape(rows, n)
                expected = activation.astype(np.float32) @ weights.T
                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=0.02,
                    atol=0.035,
                    err_msg=f"K={k}, N={n}, block={block}, M={rows}",
                )
                results.append(
                    {
                        "K": k,
                        "N": n,
                        "block": block,
                        "M": rows,
                        "graph_replay": header["cuda_graph_replay"],
                        "max_error": float(np.abs(actual - expected).max()),
                    }
                )
            assert header["cuda_graph_replay"]
        finally:
            process.stdin.close()
            process.wait(timeout=30)
            if process.returncode:
                raise RuntimeError(process.stderr.read().decode(errors="replace"))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plugin", type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    plugin = args.plugin or root / "build/trt-sm86/libvisual_jev_trt.so"
    plugin = plugin.resolve()
    directory = args.fixtures or root / "results/q4_fixtures"
    if not directory.is_absolute():
        directory = root / directory
    directory.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        prepare_fixtures(directory)
        return
    results = run_cases(root, plugin, directory)
    print(json.dumps({"passed": len(results), "results": results}, indent=2))


if __name__ == "__main__":
    main()
