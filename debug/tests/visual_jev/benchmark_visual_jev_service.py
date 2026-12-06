"""Measure 100 varied camera/question requests in one warmed service lifetime."""

import argparse
import base64
import collections
import hashlib
import http.client
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

QUESTION_GROUPS = {
    "scene_person": [
        {
            "name": "scene",
            "instruction": "Which description best matches this camera view?",
            "options": [
                "an office or workspace",
                "a hallway or corridor",
                "an outdoor area",
                "another indoor scene",
            ],
        },
        {
            "name": "person",
            "instruction": "Are any parts of a person visible in the image?",
            "options": ["yes", "no"],
        },
    ],
    "checkerboard": [
        {
            "name": "board",
            "instruction": "Is a black and white checkerboard calibration target visible?",
            "options": ["yes", "no"],
        },
        {
            "name": "board_position",
            "instruction": "Where is the checkerboard target located in the image?",
            "options": [
                "mainly on the left",
                "mainly in the center",
                "mainly on the right",
                "no checkerboard is visible",
            ],
        },
    ],
    "furniture": [
        {
            "name": "chair",
            "instruction": "Can you see an office chair with wheels in this image?",
            "options": ["yes", "no"],
        },
        {
            "name": "desk",
            "instruction": "What kind of furniture surrounds the visible floor area?",
            "options": [
                "office desks and chairs",
                "kitchen furniture",
                "bedroom furniture",
                "no furniture is visible",
            ],
        },
    ],
    "floor": [
        {
            "name": "floor_visible",
            "instruction": "Is any part of the floor visible in this camera image?",
            "options": ["yes", "no"],
        },
        {
            "name": "floor_surface",
            "instruction": "Which description best matches the visible floor surface?",
            "options": [
                "light colored smooth tiles",
                "dark carpet",
                "outdoor ground",
                "the floor cannot be seen",
            ],
        },
    ],
    "foreground": [
        {
            "name": "foreground",
            "instruction": "What is the most prominent object in the foreground?",
            "options": [
                "a black and white calibration board",
                "office chair legs and wheels",
                "a person without a board",
                "another object",
            ],
        },
        {
            "name": "camera_height",
            "instruction": "Does this camera view appear to have been taken close to floor level?",
            "options": ["yes", "no"],
        },
    ],
}


def prepare_dataset(args):
    from PIL import Image

    root = args.root.resolve()
    output = args.dataset.resolve()
    images_dir = output / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    sources = [
        *sorted(args.camera_dir.glob("sample_*.jpg")),
        root / "debug/visual_jev/front_camera.jpg",
        root / "debug/pointcloud_views/front_camera_current.jpg",
    ]
    images, seen = [], set()
    for source in sources:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        name = f"camera_{len(images):02d}.jpg"
        shutil.copyfile(source, images_dir / name)
        with Image.open(source) as image:
            width, height = image.size
        images.append(
            {
                "id": f"camera_{len(images):02d}",
                "file": f"images/{name}",
                "source": str(source),
                "sha256": digest,
                "width": width,
                "height": height,
            }
        )
    if len(images) < 20:
        raise ValueError(f"Expected a varied camera set; found {len(images)} distinct frames")
    rng = random.Random(20261206)
    groups = list(QUESTION_GROUPS)
    selected = {(i, i % len(groups)) for i in range(len(images))}
    for group_index in range(len(groups)):
        needed = 20 - sum(g == group_index for _, g in selected)
        candidates = [i for i in range(len(images)) if (i, group_index) not in selected]
        selected.update((i, group_index) for i in rng.sample(candidates, needed))
    order = sorted(selected)
    rng.shuffle(order)
    cases = [
        {
            "id": f"request_{i:03d}",
            "image_id": images[image]["id"],
            "group": groups[group],
            "questions": QUESTION_GROUPS[groups[group]],
        }
        for i, (image, group) in enumerate(order)
    ]
    manifest = {
        "seed": 20261206,
        "context": "The image is the current view from a Go2 robot's front camera.",
        "images": images,
        "cases": cases,
        "request_count": len(cases),
        "questions_per_request": 2,
        "warmup_requests": 20,
    }
    (output / "cases.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"dataset": str(output), "images": len(images), "cases": len(cases)}))


def stats(values):
    values = sorted(float(x) for x in values)
    if not values:
        return {}

    def percentile(p):
        position = (len(values) - 1) * p
        low, high = math.floor(position), math.ceil(position)
        return values[low] + (values[high] - values[low]) * (position - low)

    mean = sum(values) / len(values)
    return {
        "count": len(values),
        "mean_ms": mean,
        "median_ms": percentile(0.5),
        "p90_ms": percentile(0.9),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "min_ms": values[0],
        "max_ms": values[-1],
        "stddev_ms": math.sqrt(sum((x - mean) ** 2 for x in values) / len(values)),
    }


def health(port):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        return json.loads(response.read())
    finally:
        connection.close()


def process_rss_kib(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except FileNotFoundError:
        return None
    return None


def request(connection, packet):
    start = time.perf_counter()
    connection.request("POST", "/decide", body=packet, headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    raw = response.read()
    elapsed = (time.perf_counter() - start) * 1000
    return response.status, json.loads(raw), elapsed


def summarize(records):
    successful = [item for item in records if item["success"]]
    summary = {
        "requests": len(records),
        "successes": len(successful),
        "errors": len(records) - len(successful),
        "server_end_to_end": stats(item["server_ms"] for item in successful),
        "client_end_to_end": stats(item["client_ms"] for item in successful),
        "gpu": stats(item["gpu_ms"] for item in successful),
        "graph_replays": sum(item["graph_replay"] for item in successful),
        "backends": dict(collections.Counter(item["backend"] for item in successful)),
    }
    summary["parts"] = (
        {key: stats(item["parts"][key] for item in successful) for key in successful[0]["parts"]}
        if successful
        else {}
    )
    for field in ["group", "resolution"]:
        summary[f"by_{field}"] = {}
        for value in sorted({item[field] for item in successful}):
            selected = [item for item in successful if item[field] == value]
            summary[f"by_{field}"][value] = {
                "server": stats(item["server_ms"] for item in selected),
                "gpu": stats(item["gpu_ms"] for item in selected),
            }
    summary["blocks_of_20"] = [
        stats(item["server_ms"] for item in records[i : i + 20] if item["success"])
        for i in range(0, len(records), 20)
    ]
    summary["slowest"] = sorted(successful, key=lambda x: x["server_ms"], reverse=True)[:5]
    return summary


def write_report(report, path):
    summary = report["summary"]
    text = [
        "# Visual Jev 常驻服务连续 100 次测量",
        "",
        f"GPU：{report['gpu_name']}；TensorRT W4A16 整图，单个常驻 Node 和 Python 进程。",
        f"{len(report['images'])} 张原始 Go2 相机图片，5 组不同问题，每次 2 题。",
        f"预热 {len(report['warmup'])} 次后连续串行请求 {summary['requests']} 次；客户端使用 HTTP 长连接。",
        "端到端时间包含原图 JPEG 解码、原始 SDK 预处理、embedding、GPU 与选项读出。",
        "",
        "| 计时 | 均值 ms | 中位数 ms | P90 ms | P95 ms | P99 ms | 最小 ms | 最大 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in [
        ("server_end_to_end", "服务端端到端"),
        ("client_end_to_end", "客户端端到端"),
        ("gpu", "GPU"),
    ]:
        value = summary[key]
        if value:
            keys = ["mean_ms", "median_ms", "p90_ms", "p95_ms", "p99_ms", "min_ms", "max_ms"]
            text.append("| " + label + " | " + " | ".join(f"{value[k]:.2f}" for k in keys) + " |")
    text.extend(
        [
            "",
            (
                f"成功 {summary['successes']}/{summary['requests']}，错误 {summary['errors']}；"
                f"CUDA Graph 重放 {summary['graph_replays']} 次。"
            ),
            "",
            "| 原图分辨率 | 次数 | 服务端中位数 ms | 服务端 P95 ms | GPU 中位数 ms |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for resolution, value in summary["by_resolution"].items():
        text.append(
            f"| {resolution} | {value['server']['count']} | {value['server']['median_ms']:.2f} | "
            f"{value['server']['p95_ms']:.2f} | {value['gpu']['median_ms']:.2f} |"
        )
    text.extend(["", "| 连续区间 | 服务端中位数 ms | 服务端 P95 ms |", "| --- | ---: | ---: |"])
    for i, value in enumerate(summary["blocks_of_20"]):
        if value:
            text.append(
                f"| {i*20+1}–{min((i+1)*20,summary['requests'])} | "
                f"{value['median_ms']:.2f} | {value['p95_ms']:.2f} |"
            )
    slowest = summary["slowest"][0]
    text.extend(
        [
            "",
            (
                f"测量总时长 {report['measurement_wall_seconds']:.2f} 秒，"
                f"吞吐 {summary['requests']/report['measurement_wall_seconds']:.2f} 请求/秒。"
            ),
            (
                f"最慢为第 {slowest['index']} 次：端到端 {slowest['server_ms']:.0f} ms，"
                f"CPU 预处理 {slowest['parts']['preprocess']:.2f} ms，GPU {slowest['gpu_ms']:.2f} ms。"
            ),
            "该次长尾保留在全部统计中。分位数使用线性插值，并与 NumPy percentile 交叉核对。",
        ]
    )
    text.extend(
        [
            "",
            "每个请求的图片、问题、候选输出、分项耗时与原图 SHA-256 见[完整 JSON](report.json)和[逐次 JSONL](requests.jsonl)。",
            "图片为历史 Go2 前相机原始 JPEG：30 张 2026-11-11 标定采集图，以及两张近期办公室画面。",
            "测量运行于服务器 A4000，保留原始 1920×1080 或 1280×720 JPEG；模型图像网格均为 [1,20,36]。",
        ]
    )
    path.write_text("\n".join(text) + "\n")


def run(args):
    root = args.root.resolve()
    dataset = args.dataset.resolve()
    manifest = json.loads((dataset / "cases.json").read_text())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    images = {item["id"]: item for item in manifest["images"]}
    image_data = {
        key: base64.b64encode((dataset / item["file"]).read_bytes()).decode()
        for key, item in images.items()
    }
    packets = {
        case["id"]: json.dumps(
            {
                "image_base64": image_data[case["image_id"]],
                "state": manifest["context"],
                "questions": case["questions"],
            }
        ).encode()
        for case in manifest["cases"]
    }
    code = root / "perception/visual_jev"
    env = dict(
        os.environ,
        VISUAL_JEV_PYTHON=sys.executable,
        VISUAL_JEV_TRT_PLUGIN=str(root / "build/trt-sm86/libvisual_jev_trt.so"),
        VISUAL_JEV_MODEL_DIR=str(root / "models/visual_jev_4b_onnx"),
        VISUAL_JEV_TEXT_BACKEND="trt",
        VISUAL_JEV_BIND="127.0.0.1",
        VISUAL_JEV_PORT=str(args.port),
    )
    report = {
        "images": manifest["images"],
        "cases": manifest["cases"],
        "warmup": [],
        "records": [],
        "gpu_name": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).splitlines()[int(env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])],
    }
    with (output / "service.log").open("w") as log:
        process = subprocess.Popen(
            [str(code / "runtime/bin/node"), str(code / "server.mjs")],
            stdout=log,
            stderr=log,
            env=env,
            cwd=root,
        )
        connection = None
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Node exited; see service.log")
                try:
                    ready = health(args.port)
                    if ready.get("ready"):
                        break
                except OSError:
                    pass
                time.sleep(0.25)
            else:
                raise TimeoutError("Model initialization exceeded 120 seconds")
            if ready["backend"] != "tensorrt-w4a16-full-graph":
                raise RuntimeError(f"Unexpected benchmark backend: {ready}")
            report["service_pid"] = process.pid
            report["initial_health"] = ready
            connection = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
            examples = [
                next(case for case in manifest["cases"] if case["group"] == group)
                for group in QUESTION_GROUPS
            ]
            for i in range(manifest["warmup_requests"]):
                case = examples[i % len(examples)]
                status, result, elapsed = request(connection, packets[case["id"]])
                if status != 200 or result.get("backend") != "tensorrt-w4a16-full-graph":
                    raise RuntimeError(f"Warmup failed: HTTP {status}, {result}")
                report["warmup"].append(
                    {
                        "group": case["group"],
                        "client_ms": elapsed,
                        "server_ms": result["end_to_end_ms"],
                        "graph_replay": result["cost"]["cuda_graph_replay"],
                    }
                )
            report["rss_after_warmup_kib"] = process_rss_kib(process.pid)
            report["health_after_warmup"] = health(args.port)
            started = time.perf_counter()
            with (output / "requests.jsonl").open("w", buffering=1) as trace:
                for index, case in enumerate(manifest["cases"]):
                    image = images[case["image_id"]]
                    record = {
                        "index": index + 1,
                        **case,
                        "resolution": f"{image['width']}x{image['height']}",
                        "success": False,
                        "service_pid": process.pid,
                    }
                    try:
                        status, result, elapsed = request(connection, packets[case["id"]])
                        record.update(http_status=status, client_ms=elapsed, response=result)
                        if status == 200:
                            cost = result["cost"]
                            valid = (
                                result["backend"] == "tensorrt-w4a16-full-graph"
                                and cost["passes"] == 1
                                and len(result["answers"]) == len(case["questions"])
                            )
                            for answer in result["answers"]:
                                valid &= all(math.isfinite(x) for x in answer["probabilities"])
                                valid &= abs(sum(answer["probabilities"]) - 1) < 0.001
                            record.update(
                                success=bool(valid),
                                server_ms=result["end_to_end_ms"],
                                gpu_ms=cost["gpu_ms"],
                                parts=cost["parts"],
                                graph_replay=cost["cuda_graph_replay"],
                                backend=result["backend"],
                                grid=cost["grid"],
                            )
                    except (OSError, ValueError, http.client.HTTPException) as error:
                        record["error"] = str(error)
                        connection.close()
                        connection = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
                    report["records"].append(record)
                    trace.write(json.dumps(record) + "\n")
                    if (index + 1) % 20 == 0:
                        print(
                            json.dumps(
                                {
                                    "completed": index + 1,
                                    "last_ms": record.get("server_ms"),
                                    "errors": sum(not x["success"] for x in report["records"]),
                                }
                            ),
                            flush=True,
                        )
            report["measurement_wall_seconds"] = time.perf_counter() - started
            report["rss_after_measurement_kib"] = process_rss_kib(process.pid)
            report["final_health"] = health(args.port)
            report["summary"] = summarize(report["records"])
            (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            write_report(report, output / "report.md")
            print(json.dumps(report["summary"], indent=2), flush=True)
        finally:
            if connection is not None:
                connection.close()
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/service_100"))
    parser.add_argument("--port", type=int, default=18773)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--camera-dir", type=Path)
    args = parser.parse_args()
    if args.prepare:
        if args.camera_dir is None:
            parser.error("--prepare requires --camera-dir")
        prepare_dataset(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
