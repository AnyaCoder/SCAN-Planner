"""Exercise the complete Node JPEG -> vision -> text -> HTTP decision service."""

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--port", type=int, default=18771)
    parser.add_argument("--check-grid-routing", action="store_true")
    parser.add_argument("--full-graph", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    code = root / "perception/visual_jev"
    env = dict(
        os.environ,
        VISUAL_JEV_PYTHON=sys.executable,
        VISUAL_JEV_TRT_PLUGIN=str(root / "build/trt-sm86/libvisual_jev_trt.so"),
        VISUAL_JEV_MODEL_DIR=str(root / "models/visual_jev_4b_onnx"),
        VISUAL_JEV_TEXT_BACKEND="trt" if args.full_graph else "trt-staged",
        VISUAL_JEV_BIND="127.0.0.1",
        VISUAL_JEV_PORT=str(args.port),
    )
    request = json.loads((code / "example_request.json").read_text())
    request["image_base64"] = base64.b64encode(
        (root / "debug/visual_jev/front_camera.jpg").read_bytes()
    ).decode()
    url = f"http://127.0.0.1:{args.port}"
    with (root / "results/http_service.log").open("w") as log:
        process = subprocess.Popen(
            [str(code / "runtime/bin/node"), str(code / "server.mjs")],
            stdout=log,
            stderr=log,
            env=env,
            cwd=root,
        )
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Node exited; see results/http_service.log")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1) as response:
                        health = json.load(response)
                    if health.get("ready"):
                        break
                except OSError:
                    pass
                time.sleep(0.25)
            else:
                raise TimeoutError("Model initialization exceeded 120 seconds")
            if args.full_graph:
                assert health["backend"] == "tensorrt-w4a16-full-graph", health
            else:
                assert health["backend"].count("tensorrt-native-fp16") == 2, health
            outputs = []
            for _ in range(args.repeats):
                packet = urllib.request.Request(
                    url + "/decide",
                    data=json.dumps(request).encode(),
                    headers={"Content-Type": "application/json"},
                )
                start = time.perf_counter()
                with urllib.request.urlopen(packet, timeout=120) as response:
                    result = json.load(response)
                result["client_ms"] = (time.perf_counter() - start) * 1000
                assert [answer["choice"] for answer in result["answers"]] == [0, 1], result[
                    "answers"
                ]
                if args.full_graph:
                    assert result["cost"]["passes"] == 1, result["cost"]
                outputs.append(result)
            routing = []
            question_shapes = []
            if args.full_graph:
                original_questions = request["questions"]
                items = list(original_questions.items())
                for count in [1, 4, 32, 2]:
                    request["questions"] = {f"q{i}": items[i % 2][1] for i in range(count)}
                    packet = urllib.request.Request(
                        url + "/decide",
                        data=json.dumps(request).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(packet, timeout=120) as response:
                        result = json.load(response)
                    assert len(result["answers"]) == count
                    assert result["cost"]["passes"] == 1
                    for i, answer in enumerate(result["answers"]):
                        assert answer["choice"] == outputs[-1]["answers"][i % 2]["choice"]
                    question_shapes.append(
                        {
                            "count": count,
                            "ms": result["end_to_end_ms"],
                            "gpu_ms": result["cost"]["gpu_ms"],
                            "passes": result["cost"]["passes"],
                        }
                    )
                request["questions"] = original_questions
            if args.check_grid_routing:
                from PIL import Image

                buffer = io.BytesIO()
                Image.open(root / "debug/visual_jev/front_camera.jpg").resize((256, 256)).save(
                    buffer, format="JPEG"
                )
                original_image = request["image_base64"]
                for image, expected in [
                    (base64.b64encode(buffer.getvalue()).decode(), "onnxruntime-cpu-int4-vision"),
                    (
                        original_image,
                        (
                            "tensorrt-w4a16-full-graph"
                            if args.full_graph
                            else "tensorrt-native-fp16-vision"
                        ),
                    ),
                ]:
                    request["image_base64"] = image
                    packet = urllib.request.Request(
                        url + "/decide",
                        data=json.dumps(request).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(packet, timeout=120) as response:
                        result = json.load(response)
                    assert expected in result["backend"], result["backend"]
                    routing.append({"grid": result["cost"]["grid"], "backend": result["backend"]})
            name = "http_full_graph_benchmark.json" if args.full_graph else "http_benchmark.json"
            (root / "results" / name).write_text(
                json.dumps(
                    {
                        "health": health,
                        "runs": outputs,
                        "question_shapes": question_shapes,
                        "grid_routing": routing,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(
                json.dumps(
                    {
                        "health": health,
                        "runs": [
                            {
                                "ms": x["end_to_end_ms"],
                                "parts": x["cost"]["parts"],
                                "probabilities": [a["probability"] for a in x["answers"]],
                            }
                            for x in outputs
                        ],
                    },
                    indent=2,
                )
            )
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
