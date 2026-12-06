"""Compare the fixed-grid TensorRT visual tower with the original INT4 tower."""

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from trt_bridge_utils import receive, trt_request

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inputs-file", type=Path, required=True)
    parser.add_argument(
        "--exact-reference",
        action="store_true",
        help="Also compare FP32 INT4 dequantization, without ORT INT8 activations",
    )
    parser.add_argument("--engine", default="vision_native_fp16.engine")
    args = parser.parse_args()
    root = args.root.resolve()
    models = root / "models/visual_jev_4b_onnx"
    blob = args.inputs_file.read_bytes()
    count = struct.unpack("<I", blob[:4])[0]
    metadata = json.loads(blob[4 : 4 + count])
    offset = 4 + count
    for record in metadata["records"]:
        if record.get("bytes"):
            if record["name"] == "pixel_values":
                pixels = (
                    np.frombuffer(
                        blob, np.dtype(record["type"]), offset=offset, count=record["bytes"] // 4
                    )
                    .reshape(record["dims"])
                    .copy()
                )
            offset += record["bytes"]
    config = ort.SessionOptions()
    config.intra_op_num_threads = 8
    config.inter_op_num_threads = 1
    config.log_severity_level = 3
    original = ort.InferenceSession(
        str(models / "vision.onnx"), config, providers=["CPUExecutionProvider"]
    )
    start = time.perf_counter()
    names = [item.name for item in original.get_outputs()]
    reference = dict(
        zip(
            names,
            original.run(
                names,
                {"pixel_values": pixels, "image_grid_thw": np.array([metadata["grid"]], np.int64)},
            ),
        )
    )
    cpu_ms = (time.perf_counter() - start) * 1000
    exact = None
    if args.exact_reference:
        graph = onnx.load(models / "vision.onnx", load_external_data=False)
        for node in graph.graph.node:
            if node.op_type == "MatMulNBits":
                for attr in node.attribute:
                    if attr.name == "accuracy_level":
                        attr.i = 1
        temporary = models / "vision_exact_reference.onnx"
        try:
            onnx.save(graph, temporary)
            precise = ort.InferenceSession(
                str(temporary), config, providers=["CPUExecutionProvider"]
            )
            exact = dict(
                zip(
                    names,
                    precise.run(
                        names,
                        {
                            "pixel_values": pixels,
                            "image_grid_thw": np.array([metadata["grid"]], np.int64),
                        },
                    ),
                )
            )
            del precise
        finally:
            temporary.unlink(missing_ok=True)
        del graph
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
            str(models / args.engine),
            "--plugin",
            str(root / "build/trt-sm86/libvisual_jev_trt.so"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        ready, _ = receive(process)
        assert ready["ready"]
        runs = []
        for _ in range(7):
            header, outputs, elapsed = trt_request(process, {"pixel_values": pixels}, names)
            runs.append(
                {
                    "protocol_ms": elapsed,
                    "gpu_ms": header["gpu_ms"],
                    "graph_replay": header["cuda_graph_replay"],
                }
            )
        actual = {
            name: np.frombuffer(item["data"], np.dtype(item["dtype"])).reshape(item["dims"]).copy()
            for name, item in outputs.items()
        }
        comparisons = []
        for name, value in actual.items():
            delta = np.abs(value - reference[name])
            scale = float(np.abs(reference[name]).mean())
            comparisons.append(
                {
                    "name": name,
                    "shape": list(value.shape),
                    "max_abs_error": float(delta.max()),
                    "mean_abs_error": float(delta.mean()),
                    "mean_error_over_reference_mean": float(delta.mean()) / scale,
                }
            )
            if exact is not None:
                comparisons[-1]["trt_vs_fp32_mean_abs_error"] = float(
                    np.abs(value - exact[name]).mean()
                )
                comparisons[-1]["ort_int8_vs_fp32_mean_abs_error"] = float(
                    np.abs(reference[name] - exact[name]).mean()
                )
        report = {"grid": metadata["grid"], "cpu_ms": cpu_ms, "runs": runs, "outputs": comparisons}
        stem = "vision" if args.engine == "vision_native_fp16.engine" else Path(args.engine).stem
        (root / f"results/{stem}_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
        np.savez(root / f"results/{stem}_gpu_outputs.npz", **actual)
        print(json.dumps(report, indent=2))
    finally:
        process.stdin.close()
        process.wait(timeout=30)
        if process.returncode:
            raise RuntimeError(process.stderr.read().decode(errors="replace"))
