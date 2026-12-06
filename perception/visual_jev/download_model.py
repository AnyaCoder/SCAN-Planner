#!/usr/bin/env python3
"""Download the pinned Visual Jev ONNX package and verify every file."""

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import time
import urllib.request
from pathlib import Path

REPO = "eduardoworrel/Visual-Jev-4B-ONNX-S1S2"
REVISION = "4e63cd761843e2d7cff49dc222823a7abcfd7f5f"
BASE = "https://huggingface.co/" + REPO + "/resolve/" + REVISION + "/"


def get(url, headers=None):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=90)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def fetch_range(item, output, start, end):
    chunks = output / (item["path"] + ".chunks")
    chunks.mkdir(parents=True, exist_ok=True)
    path = chunks / str(start)
    size = end - start + 1
    if path.exists() and path.stat().st_size == size:
        return path
    for attempt in range(12):
        try:
            url = BASE + item["path"] + f"?download=true&chunk={start}&attempt={attempt}"
            with get(
                url, {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            ) as response:
                if response.status != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {start}-{end}/"):
                    raise ValueError(
                        "range mismatch status={} range={}".format(
                            response.status, response.headers.get("Content-Range")
                        )
                    )
                with path.open("wb") as stream:
                    for data in iter(lambda: response.read(1024 * 1024), b""):
                        stream.write(data)
            if path.stat().st_size != size:
                raise ValueError("incomplete range")
            return path
        except (OSError, ValueError, http.client.HTTPException) as exc:
            print(
                "RANGE RETRY {} {} {} {}".format(
                    item["path"],
                    start,
                    type(exc).__name__,
                    str(exc) if isinstance(exc, ValueError) else "",
                ),
                flush=True,
            )
            time.sleep(min(2 + attempt, 8))
    raise RuntimeError("Range download failed: {} {}".format(item["path"], start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with get(BASE + "manifest.json") as response:
        manifest = json.load(response)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    image = manifest["image"]
    items = []
    for name in ["vision", "text"]:
        items.append(image[name]["graph"])
        items.extend(image[name]["data"])
    items.extend(
        [
            image["embeddings"]["file"],
            image["tokenizer"]["tokenizer"],
            image["tokenizer"]["config"],
            image["readout"]["rows"],
        ]
    )
    states = []
    futures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
        for item in items:
            dest = args.output / item["path"]
            if (
                dest.exists()
                and dest.stat().st_size == item["size"]
                and digest(dest) == item["sha256"]
            ):
                print("VERIFIED " + item["path"], flush=True)
                continue
            partial = dest.with_name(dest.name + ".part")
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > item["size"]:
                raise RuntimeError("Partial file is larger than expected: " + item["path"])
            ranges = []
            for start in range(offset, item["size"], 8 * 1024 * 1024):
                end = min(start + 8 * 1024 * 1024, item["size"]) - 1
                future = executor.submit(fetch_range, item, args.output, start, end)
                ranges.append(future)
                futures.append(future)
            states.append((item, partial, dest, ranges))
        for completed, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            future.result()
            if completed % 8 == 0:
                print(f"RANGES {completed}/{len(futures)}", flush=True)
    for item, partial, dest, ranges in states:
        with partial.open("ab") as stream:
            for future in ranges:
                with future.result().open("rb") as chunk:
                    for data in iter(lambda: chunk.read(1024 * 1024), b""):
                        stream.write(data)
        if partial.stat().st_size != item["size"] or digest(partial) != item["sha256"]:
            raise RuntimeError("File verification failed: " + item["path"])
        os.replace(partial, dest)
        print("VERIFIED " + item["path"], flush=True)
    (args.output / "download_revision.json").write_text(
        json.dumps({"repo": REPO, "revision": REVISION, "files": items}, indent=2)
    )
    print("MODEL READY " + str(args.output), flush=True)


if __name__ == "__main__":
    main()
