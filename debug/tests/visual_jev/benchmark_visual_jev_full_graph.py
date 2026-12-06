"""One enqueue for pixels, all question branches and probability readout."""

import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from trt_bridge_utils import receive, trt_request


def load_inputs(path):
    blob = path.read_bytes()
    length = struct.unpack("<I", blob[:4])[0]
    meta = json.loads(blob[4 : 4 + length])
    offset = 4 + length
    arrays = {}
    for item in meta["records"]:
        if not item.get("bytes"):
            continue
        dtype = np.dtype(item["type"])
        arrays[item["name"]] = (
            np.frombuffer(blob, dtype, item["bytes"] // dtype.itemsize, offset)
            .reshape(item["dims"])
            .copy()
        )
        offset += item["bytes"]
    return meta, arrays


def full_feeds(meta, arrays):
    lengths = [arrays[f"branch_{i}_embeds"].shape[1] for i in range(2)]
    prefix = meta["length"]
    total = prefix + sum(lengths)
    mask = np.full((2, 16), -10000, np.float32)
    for i in range(2):
        count = len(next(x for x in meta["records"] if x["name"] == f"branch_{i}")["options"])
        mask[i, :count] = 0
    indices = arrays["image_token_indices"]
    return {
        "pixel_values": arrays["pixel_values"],
        "inputs_embeds": np.concatenate(
            [arrays["inputs_embeds"], *[arrays[f"branch_{i}_embeds"] for i in range(2)]], 1
        ),
        "position_ids": np.concatenate(
            [arrays["position_ids"], *[arrays[f"branch_{i}_position_ids"] for i in range(2)]], 2
        ),
        "attention_mask": np.ones((1, total), np.int64),
        "branch_ids": np.concatenate(
            [np.full(prefix, -1, np.int32), np.repeat(np.arange(2, dtype=np.int32), lengths)]
        )[None],
        "image_indices": np.stack([np.zeros_like(indices), indices], axis=-1),
        "readout_indices": np.stack(
            [np.zeros(2, np.int32), prefix + np.cumsum(lengths, dtype=np.int32) - 1], axis=-1
        ),
        "option_mask": mask,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--engine", default="visual_jev_q4.engine")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--inputs-file", type=Path, required=True)
    p.add_argument("--check-isolation", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    meta, arrays = load_inputs(args.inputs_file)
    feeds = full_feeds(meta, arrays)
    engine = root / "models/visual_jev_4b_onnx" / args.engine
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
            str(root / "build/trt-sm86/libvisual_jev_trt.so"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    report = {
        "engine": str(engine),
        "engine_bytes": engine.stat().st_size,
        "input_tokens": feeds["inputs_embeds"].shape[1],
    }

    def run():
        header, outputs, ms = trt_request(process, feeds, ["probabilities"])
        item = outputs["probabilities"]
        probs = np.frombuffer(item["data"], np.dtype(item["dtype"])).reshape(item["dims"]).copy()
        return probs, {
            "gpu_ms": header["gpu_ms"],
            "protocol_ms": ms,
            "graph_replay": header["cuda_graph_replay"],
        }

    try:
        ready, _ = receive(process)
        assert ready["ready"]
        runs = []
        for _ in range(args.repeats):
            probs, result = run()
            runs.append(result)
        expected = json.loads((root / "results/text_native_fp16_benchmark.json").read_text())
        comparisons = []
        for i, branch in enumerate(expected["branches"]):
            logits = np.asarray(branch["cpu_logits"])
            baseline = np.exp(logits - logits.max())
            baseline /= baseline.sum()
            actual = probs[i, : len(logits)]
            assert int(actual.argmax()) == branch["cpu_choice"], (i, actual, baseline)
            comparisons.append(
                {
                    "cpu_choice": branch["cpu_choice"],
                    "full_graph_choice": int(actual.argmax()),
                    "cpu_probability": float(baseline.max()),
                    "full_graph_probability": float(actual.max()),
                    "probability_max_abs_error": float(np.abs(actual - baseline).max()),
                }
            )
        report.update(runs=runs, answers=comparisons, probabilities=probs.tolist())
        if args.check_isolation:
            original = feeds["inputs_embeds"]
            changed = original.copy()
            changed[:, int(feeds["readout_indices"][0, 1]) + 1 :] *= -0.5
            feeds["inputs_embeds"] = changed
            altered, _ = run()
            np.testing.assert_array_equal(altered[0], probs[0])
            report["other_question_max_change"] = float(np.abs(altered[1] - probs[1]).max())
            feeds["inputs_embeds"] = original
            feeds["pixel_values"] = feeds["pixel_values"][::-1].copy()
            visual_changed, _ = run()
            assert not np.array_equal(visual_changed, probs)
            report["changed_pixels_max_change"] = float(np.abs(visual_changed - probs).max())
        (root / f"results/{engine.stem}_benchmark.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report, indent=2))
    finally:
        process.stdin.close()
        process.wait(timeout=60)
        if process.returncode:
            raise RuntimeError(process.stderr.read().decode(errors="replace"))


if __name__ == "__main__":
    main()
