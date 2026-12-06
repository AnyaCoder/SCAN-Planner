"""Exercise CUDA-graph replay and resident tensor references through bridge.py."""

import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def read_exact(stream, count):
    chunks = bytearray()
    while len(chunks) < count:
        data = stream.read(count - len(chunks))
        if not data:
            raise EOFError("TensorRT bridge closed its output")
        chunks.extend(data)
    return bytes(chunks)


def receive(process):
    header = json.loads(
        read_exact(process.stdout, struct.unpack("<I", read_exact(process.stdout, 4))[0])
    )
    outputs = {}
    for item in header.get("outputs", []):
        if not isinstance(item, dict):
            continue
        item["data"] = read_exact(process.stdout, item["bytes"]) if item["bytes"] else b""
        outputs[item["name"]] = item
    return header, outputs


def request(process, inputs, fetches, keep=(), release=()):
    entries, payloads = [], []
    for name, value in inputs.items():
        if isinstance(value, dict):
            entries.append(
                {
                    "name": name,
                    "dtype": value["dtype"],
                    "dims": value["dims"],
                    "bytes": 0,
                    "reference": value["reference"],
                }
            )
        else:
            entries.append(
                {
                    "name": name,
                    "dtype": value.dtype.name,
                    "dims": list(value.shape),
                    "bytes": value.nbytes,
                }
            )
            payloads.append(value.tobytes())
    packet = json.dumps(
        {"inputs": entries, "fetches": fetches, "keep_device": list(keep), "release": list(release)}
    ).encode()
    start = time.perf_counter()
    process.stdin.write(struct.pack("<I", len(packet)) + packet + b"".join(payloads))
    process.stdin.flush()
    header, outputs = receive(process)
    return header, outputs, (time.perf_counter() - start) * 1000


def main():
    root = Path(sys.argv[1]).resolve()
    fixture_dir = root / "results/fixtures"
    engine = fixture_dir / "int4_plugin_half.engine"
    plugin = root / "build/trt-sm86/libvisual_jev_trt.so"
    bridge = root / "perception/visual_jev/trt/bridge.py"
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = (
        str(Path(sys.prefix) / "lib/python3.12/site-packages/tensorrt_libs")
        + ":"
        + env.get("LD_LIBRARY_PATH", "")
    )
    process = subprocess.Popen(
        [sys.executable, str(bridge), "--engine", str(engine), "--plugin", str(plugin)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        ready, _ = receive(process)
        assert ready["ready"]
        rng = np.random.default_rng(74)
        fixture = np.load(fixture_dir / "int4_plugin_reference.npz")
        weight = (
            (fixture["q"].astype(np.float32) - 8) * fixture["scales"].repeat(32, axis=1)
        ).astype(np.float16)
        samples = [
            rng.normal(size=(7, 64)).astype(np.float16),
            rng.normal(size=(7, 64)).astype(np.float16),
        ]

        _, first_outputs, first_ms = request(process, {"A": samples[0]}, ["Y"], keep=["Y"])
        device_y = first_outputs["Y"]
        assert device_y["reference"] == "0" and device_y["dims"] == [7, 64]
        y0 = (samples[0].astype(np.float32) @ weight.astype(np.float32).T).astype(np.float16)

        _, second_outputs, graph_ms = request(process, {"A": samples[1]}, ["Y"])
        actual = np.frombuffer(second_outputs["Y"]["data"], np.float16).reshape(7, 64)
        expected = (samples[1].astype(np.float32) @ weight.astype(np.float32).T).astype(np.float16)
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=8e-3)

        _, third_outputs, resident_ms = request(
            process, {"A": {"dtype": "float16", "dims": [7, 64], "reference": "0"}}, ["Y"]
        )
        chained = np.frombuffer(third_outputs["Y"]["data"], np.float16).reshape(7, 64)
        chained_expected = y0.astype(np.float32) @ weight.astype(np.float32).T
        np.testing.assert_allclose(chained, chained_expected, rtol=2e-3, atol=8e-3)

        fourth, fourth_outputs, replay_ms = request(
            process, {"A": samples[0]}, ["Y"], release=["0"]
        )
        repeated = np.frombuffer(fourth_outputs["Y"]["data"], np.float16).reshape(7, 64)
        np.testing.assert_allclose(repeated, y0, rtol=2e-3, atol=8e-3)
        assert fourth["cuda_graph_replay"]
        for rows in [13, 7, 13, 7]:
            value = rng.normal(size=(rows, 64)).astype(np.float16)
            header, result, _ = request(process, {"A": value}, ["Y"])
            observed = np.frombuffer(result["Y"]["data"], np.float16).reshape(rows, 64)
            expected = value.astype(np.float32) @ weight.astype(np.float32).T
            np.testing.assert_allclose(observed, expected, rtol=2e-3, atol=8e-3)
        assert header["cuda_graph_replay"]
        print(
            json.dumps(
                {
                    "passed": 8,
                    "ready_inputs": ready["inputs"],
                    "graph_replay_shape": [7, 64],
                    "resident_reference": "0",
                    "max_error": float(
                        np.max(np.abs(repeated.astype(np.float32) - y0.astype(np.float32)))
                    ),
                    "first_request_ms": first_ms,
                    "same_shape_graph_replay_ms": graph_ms,
                    "resident_kv_request_ms": resident_ms,
                    "replay_after_kv_release_ms": replay_ms,
                },
                indent=2,
            )
        )
    finally:
        process.stdin.close()
        process.wait(timeout=30)
        if process.returncode:
            raise RuntimeError(process.stderr.read().decode(errors="replace"))


if __name__ == "__main__":
    main()
