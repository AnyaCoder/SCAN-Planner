"""Compare complete TensorRT decoder prefixes/branches against original ONNX Runtime."""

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
from trt_bridge_utils import receive, trt_request


def main():
    import onnxruntime as ort

    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--prefix", type=int, default=192)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--inputs-file", type=Path)
    p.add_argument("--option-rows", type=Path)
    p.add_argument(
        "--vision-features", type=Path, help="Use GPU visual features for the TRT decoder only"
    )
    p.add_argument("--engine", default="text_int4_fp16.engine")
    p.add_argument("--inspect-cache", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    model_dir = root / "models/visual_jev_4b_onnx"
    onnx_path = model_dir / "text.onnx"
    source = onnx.load(onnx_path, load_external_data=False)
    outputs = [value.name for value in source.graph.output]
    cpu_options = ort.SessionOptions()
    cpu_options.intra_op_num_threads = 8
    cpu_options.inter_op_num_threads = 1
    cpu_options.log_severity_level = 3
    cpu = ort.InferenceSession(str(onnx_path), cpu_options, providers=["CPUExecutionProvider"])

    branch_feeds = []
    rng = np.random.default_rng(20261206)
    hidden, prefix_len = 2560, args.prefix
    if args.inputs_file:
        blob = args.inputs_file.read_bytes()
        header_len = struct.unpack("<I", blob[:4])[0]
        metadata = json.loads(blob[4 : 4 + header_len])
        offset, values = 4 + header_len, {}
        for record in metadata["records"]:
            count = record.get("bytes", 0)
            if count:
                dtype = np.dtype(record["type"])
                values[record["name"]] = (
                    np.frombuffer(blob, dtype=dtype, count=count // dtype.itemsize, offset=offset)
                    .reshape(record["dims"])
                    .copy()
                )
                offset += count
        prefix_len, hidden = metadata["length"], metadata["hidden"]
        prefix_feed = {
            name: values[name]
            for name in [
                "inputs_embeds",
                "position_ids",
                "deepstack_0",
                "deepstack_1",
                "deepstack_2",
            ]
        }
        prefix_feed["attention_mask"] = np.ones((1, prefix_len), np.int64)
        for layer in range(36):
            for kind in ["key", "value"]:
                prefix_feed[f"past_key_values.{layer}.{kind}"] = np.empty(
                    (1, 8, 0, 128), np.float32
                )
        for branch in range(2):
            record = next(
                item for item in metadata["records"] if item["name"] == f"branch_{branch}"
            )
            length = record["ids"]
            branch_feeds.append(
                {
                    "inputs_embeds": values[f"branch_{branch}_embeds"],
                    "position_ids": values[f"branch_{branch}_position_ids"],
                    "length": length,
                    "options": record["options"],
                }
            )
    else:
        prefix_feed = {
            "inputs_embeds": (rng.standard_normal((1, prefix_len, hidden)) * 0.02).astype(
                np.float32
            ),
            "attention_mask": np.ones((1, prefix_len), np.int64),
            "position_ids": np.broadcast_to(
                np.arange(prefix_len, dtype=np.int64), (3, 1, prefix_len)
            ).copy(),
            "deepstack_0": np.zeros((1, prefix_len, hidden), np.float32),
            "deepstack_1": np.zeros((1, prefix_len, hidden), np.float32),
            "deepstack_2": np.zeros((1, prefix_len, hidden), np.float32),
        }
        for layer in range(36):
            for kind in ["key", "value"]:
                prefix_feed[f"past_key_values.{layer}.{kind}"] = np.empty(
                    (1, 8, 0, 128), np.float32
                )
    start = time.perf_counter()
    cpu_values = cpu.run(outputs, prefix_feed)
    cpu_prefix_ms = (time.perf_counter() - start) * 1000
    cpu_prefix = dict(zip(outputs, cpu_values))

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = (
        str(Path(sys.prefix) / "lib/python3.12/site-packages/tensorrt_libs")
        + ":"
        + env.get("LD_LIBRARY_PATH", "")
    )
    bridge = root / "perception/visual_jev/trt/bridge.py"
    plugin = root / "build/trt-sm86/libvisual_jev_trt.so"
    engine_path = model_dir / args.engine
    process = subprocess.Popen(
        [sys.executable, str(bridge), "--engine", str(engine_path), "--plugin", str(plugin)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    report = {"prefix_length": prefix_len, "cpu_prefix_ms": cpu_prefix_ms, "branches": []}
    try:
        ready, _ = receive(process)
        assert ready["ready"]
        prefix_inputs = {name: value for name, value in prefix_feed.items()}
        if args.vision_features:
            visual = np.load(args.vision_features)
            indices = values["image_token_indices"]
            prefix_inputs["inputs_embeds"] = prefix_inputs["inputs_embeds"].copy()
            prefix_inputs["inputs_embeds"][0, indices] = visual["image_features"]
            for i in range(3):
                name = f"deepstack_{i}"
                prefix_inputs[name] = prefix_inputs[name].copy()
                prefix_inputs[name][0, indices] = visual[name]
            report["vision_features"] = str(args.vision_features)
        prefix_inputs["branch_ids"] = np.zeros((1, prefix_len), np.int32)
        prefix_kv_names = [n for n in outputs if n.startswith("present.")]
        start = time.perf_counter()
        _, prefix_outputs, trt_prefix_ms = trt_request(
            process,
            prefix_inputs,
            outputs,
            keep=prefix_kv_names,
            copy_to_host=prefix_kv_names if args.inspect_cache else (),
        )
        trt_prefix_host_ms = (time.perf_counter() - start) * 1000
        prefix_runs = []
        if not args.inspect_cache:
            for _ in range(args.repeats):
                released = [
                    item["reference"] for item in prefix_outputs.values() if "reference" in item
                ]
                response, prefix_outputs, elapsed = trt_request(
                    process, prefix_inputs, outputs, keep=prefix_kv_names, release=released
                )
                prefix_runs.append(
                    {
                        "protocol_ms": elapsed,
                        "gpu_ms": response["gpu_ms"],
                        "graph_replay": response["cuda_graph_replay"],
                    }
                )
        cpu_hidden = cpu_prefix["hidden"]
        trt_hidden = np.frombuffer(
            prefix_outputs["hidden"]["data"], np.dtype(prefix_outputs["hidden"]["dtype"])
        ).reshape(1, prefix_len, hidden)
        prefix_error = np.abs(cpu_hidden.astype(np.float32) - trt_hidden.astype(np.float32))
        report["tensorrt_prefix_host_ms"] = trt_prefix_host_ms
        report["tensorrt_prefix_protocol_ms"] = trt_prefix_ms
        report["prefix_runs"] = prefix_runs
        report["prefix_hidden_max_abs_error"] = float(prefix_error.max())
        report["prefix_hidden_mean_abs_error"] = float(prefix_error.mean())
        report["cpu_prefix_hidden_abs_mean"] = float(np.abs(cpu_hidden).mean())
        report["tensorrt_prefix_hidden_abs_mean"] = float(np.abs(trt_hidden).mean())
        report["cpu_prefix_hidden_abs_max"] = float(np.abs(cpu_hidden).max())
        report["tensorrt_prefix_hidden_abs_max"] = float(np.abs(trt_hidden).max())
        report["cpu_prefix_row_abs_mean"] = np.abs(cpu_hidden).mean(axis=(0, 2)).tolist()
        report["tensorrt_prefix_row_abs_mean"] = np.abs(trt_hidden).mean(axis=(0, 2)).tolist()
        layer_errors = []
        kv_refs = {}
        for layer in range(36):
            for kind in ["key", "value"]:
                name = f"present.{layer}.{kind}"
                kv_refs[f"past_key_values.{layer}.{kind}"] = {
                    "dtype": prefix_outputs[name]["dtype"],
                    "dims": prefix_outputs[name]["dims"],
                    "reference": prefix_outputs[name]["reference"],
                }
                if not args.inspect_cache:
                    continue
                cpu_cache = cpu_prefix[name].astype(np.float32)
                trt_cache = np.frombuffer(
                    prefix_outputs[name]["data"], np.dtype(prefix_outputs[name]["dtype"])
                )
                trt_cache = trt_cache.reshape(prefix_outputs[name]["dims"]).astype(np.float32)
                cache_error = np.abs(cpu_cache - trt_cache)
                layer_errors.append(
                    {
                        "layer": layer,
                        "kind": kind,
                        "max_abs": float(cache_error.max()),
                        "mean_abs": float(cache_error.mean()),
                        "cpu_abs_mean": float(np.abs(cpu_cache).mean()),
                        "trt_abs_mean": float(np.abs(trt_cache).mean()),
                    }
                )
        report["prefix_cache_first_layers"] = layer_errors[:10]
        report["prefix_cache_last_layers"] = layer_errors[-4:]
        report["prefix_cache_all_layers"] = layer_errors
        report["prefix_cache_worst"] = sorted(
            layer_errors, key=lambda x: x["max_abs"], reverse=True
        )[:5]

        # Keep CPU prefix KV arrays from the full session output for independent branch references.
        cpu_kv = {
            f"past_key_values.{layer}.{kind}": cpu_prefix[f"present.{layer}.{kind}"]
            for layer in range(36)
            for kind in ["key", "value"]
        }
        cpu_branch_references = []
        for branch_index, suffix_request in enumerate(branch_feeds or [None, None]):
            length = suffix_request["length"] if suffix_request else [17, 23][branch_index]
            suffix = (
                suffix_request["inputs_embeds"]
                if suffix_request
                else (rng.standard_normal((1, length, hidden)) * 0.02).astype(np.float32)
            )
            suffix_feed = {
                "inputs_embeds": suffix,
                "attention_mask": np.ones((1, prefix_len + length), np.int64),
                "position_ids": (
                    suffix_request["position_ids"]
                    if suffix_request
                    else np.broadcast_to(
                        np.arange(prefix_len, prefix_len + length, dtype=np.int64), (3, 1, length)
                    ).copy()
                ),
                "deepstack_0": np.zeros((1, length, hidden), np.float32),
                "deepstack_1": np.zeros((1, length, hidden), np.float32),
                "deepstack_2": np.zeros((1, length, hidden), np.float32),
                "branch_ids": np.full((1, length), branch_index, np.int32),
                **cpu_kv,
            }
            cpu_feed = {k: v for k, v in suffix_feed.items() if k != "branch_ids"}
            branch_fetches = outputs if args.inspect_cache else ["hidden"]
            start = time.perf_counter()
            cpu_branch_outputs = cpu.run(branch_fetches, cpu_feed)
            cpu_branch_ms = (time.perf_counter() - start) * 1000
            cpu_branch_values = dict(zip(branch_fetches, cpu_branch_outputs))
            cpu_branch = cpu_branch_values["hidden"]
            cpu_branch_references.append(cpu_branch)
            trt_inputs = dict(suffix_feed)
            trt_inputs.update(kv_refs)
            samples, predictions = [], []
            result = None
            for _ in range(args.repeats):
                response, result, elapsed = trt_request(process, trt_inputs, branch_fetches)
                samples.append(elapsed)
                predicted = (
                    np.frombuffer(result["hidden"]["data"], np.dtype(result["hidden"]["dtype"]))
                    .reshape(1, length, hidden)
                    .copy()
                )
                predictions.append(
                    {
                        "graph_replay": response.get("cuda_graph_replay"),
                        "gpu_ms": response.get("gpu_ms"),
                        "abs_mean": float(np.abs(predicted).mean()),
                        "max_abs": float(np.abs(predicted).max()),
                    }
                )
            trt_branch = predicted
            error = np.abs(cpu_branch.astype(np.float32) - trt_branch.astype(np.float32))
            detail = {
                "length": length,
                "cpu_ms": cpu_branch_ms,
                "tensorrt_first_ms": samples[0],
                "tensorrt_warm_median_ms": float(np.median(samples[1:] or samples)),
                "hidden_max_abs_error": float(error.max()),
                "hidden_mean_abs_error": float(error.mean()),
                "cpu_hidden_abs_mean": float(np.abs(cpu_branch).mean()),
                "tensorrt_hidden_abs_mean": float(np.abs(trt_branch).mean()),
                "cpu_hidden_row_abs_mean": np.abs(cpu_branch).mean(axis=(0, 2)).tolist(),
                "tensorrt_hidden_row_abs_mean": np.abs(trt_branch).mean(axis=(0, 2)).tolist(),
                "round_predictions": predictions,
            }
            branch_cache_errors = []
            for layer in range(36 if args.inspect_cache else 0):
                for kind in ["key", "value"]:
                    name = f"present.{layer}.{kind}"
                    a = cpu_branch_values[name].astype(np.float32)
                    item = result[name]
                    b = (
                        np.frombuffer(item["data"], np.dtype(item["dtype"]))
                        .reshape(item["dims"])
                        .astype(np.float32)
                    )
                    d = np.abs(a - b)
                    branch_cache_errors.append(
                        {
                            "layer": layer,
                            "kind": kind,
                            "max_abs": float(d.max()),
                            "mean_abs": float(d.mean()),
                        }
                    )
            detail["branch_cache_first"] = branch_cache_errors[:8]
            detail["branch_cache_worst"] = sorted(
                branch_cache_errors, key=lambda x: x["max_abs"], reverse=True
            )[:5]
            if args.option_rows:
                rows = (
                    np.fromfile(args.option_rows, np.float16).astype(np.float32).reshape(16, hidden)
                )
                options = suffix_request["options"]

                def scores(value, rows=rows, options=options):
                    logits = rows[: len(options)] @ value.astype(np.float32)
                    probs = np.exp(logits - logits.max())
                    probs /= probs.sum()
                    return logits, probs

                cpu_logits, cpu_probs = scores(cpu_branch[0, length - 1])
                trt_logits, trt_probs = scores(trt_branch[0, length - 1])
                detail.update(
                    cpu_choice=int(cpu_probs.argmax()),
                    tensorrt_choice=int(trt_probs.argmax()),
                    cpu_probability=float(cpu_probs.max()),
                    tensorrt_probability=float(trt_probs.max()),
                    probability_max_abs_error=float(np.abs(cpu_probs - trt_probs).max()),
                    cpu_logits=cpu_logits.tolist(),
                    tensorrt_logits=trt_logits.tolist(),
                )
            report["branches"].append(detail)
        if branch_feeds and args.option_rows:
            lengths = [item["length"] for item in branch_feeds]
            total = sum(lengths)
            packed = {
                "inputs_embeds": np.concatenate(
                    [item["inputs_embeds"] for item in branch_feeds], axis=1
                ),
                "position_ids": np.concatenate(
                    [item["position_ids"] for item in branch_feeds], axis=2
                ),
                "attention_mask": np.ones((1, prefix_len + total), np.int64),
                "branch_ids": np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)[None],
                **{f"deepstack_{i}": np.zeros((1, total, hidden), np.float32) for i in range(3)},
                **kv_refs,
            }
            times = []
            for _ in range(args.repeats):
                response, result, elapsed = trt_request(process, packed, ["hidden"])
                times.append(
                    {
                        "protocol_ms": elapsed,
                        "gpu_ms": response["gpu_ms"],
                        "graph_replay": response["cuda_graph_replay"],
                    }
                )
            output = np.frombuffer(
                result["hidden"]["data"], np.dtype(result["hidden"]["dtype"])
            ).reshape(1, total, hidden)
            differences = []
            offset = 0
            for i, length in enumerate(lengths):
                count = len(branch_feeds[i]["options"])

                def probabilities(h, count=count):
                    logits = rows[:count] @ h.astype(np.float32)
                    probs = np.exp(logits - logits.max())
                    return probs / probs.sum()

                expected = probabilities(cpu_branch_references[i][0, -1])
                actual = probabilities(output[0, offset + length - 1])
                offset += length
                differences.append(
                    {
                        "cpu_choice": int(expected.argmax()),
                        "tensorrt_choice": int(actual.argmax()),
                        "probability_max_abs_error": float(np.abs(expected - actual).max()),
                    }
                )
            report["packed"] = {"runs": times, "answers": differences}
        print(json.dumps(report, indent=2))
        tag = "_with_gpu_vision" if args.vision_features else ""
        (root / ("results/" + engine_path.stem + tag + "_benchmark.json")).write_text(
            json.dumps(report, indent=2) + "\n"
        )
    finally:
        process.stdin.close()
        process.wait(timeout=60)
        if process.returncode:
            raise RuntimeError(process.stderr.read().decode(errors="replace"))


if __name__ == "__main__":
    main()
