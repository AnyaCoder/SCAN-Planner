"""Read and write messages for the resident TensorRT bridge."""

import json
import struct
import time


def read_exact(stream, count):
    chunks = bytearray()
    while len(chunks) < count:
        data = stream.read(count - len(chunks))
        if not data:
            raise EOFError("TensorRT bridge exited")
        chunks.extend(data)
    return bytes(chunks)


def receive(process):
    header = json.loads(
        read_exact(process.stdout, struct.unpack("<I", read_exact(process.stdout, 4))[0])
    )
    payloads = {}
    for item in header.get("outputs", []):
        if isinstance(item, dict):
            item["data"] = read_exact(process.stdout, item["bytes"]) if item["bytes"] else b""
            payloads[item["name"]] = item
    return header, payloads


def trt_request(process, inputs, fetches, keep=(), copy_to_host=(), release=()):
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
        {
            "inputs": entries,
            "fetches": fetches,
            "keep_device": list(keep),
            "copy_to_host": list(copy_to_host),
            "release": list(release),
        }
    ).encode()
    start = time.perf_counter()
    process.stdin.write(struct.pack("<I", len(packet)) + packet + b"".join(payloads))
    process.stdin.flush()
    header, outputs = receive(process)
    return header, outputs, (time.perf_counter() - start) * 1000
