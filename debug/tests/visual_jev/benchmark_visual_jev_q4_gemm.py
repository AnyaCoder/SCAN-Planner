"""Benchmark Marlin FP16 x packed INT4 after adapting its grouping to 32."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import onnx
import torch
from torch.utils.cpp_extension import load


def pack(q, scales):
    from q4_weights import reorder

    n, k = q.shape
    source = q[:, 0::2] | (q[:, 1::2] << 4)
    packed, s = reorder(source, scales, k, n, 32)
    return torch.from_numpy(packed).cuda(), torch.from_numpy(s).cuda()


def unpack_reference(q, scales):
    return (
        torch.from_numpy(q.astype(np.float32) - 8).cuda().half()
        * torch.from_numpy(scales.T.astype(np.float16)).cuda().repeat_interleave(32, dim=0).T
    ).half()


def measure(call, repeats=8):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for _ in range(2):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    values = []
    for _ in range(repeats):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000)
    return float(np.median(values))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.cuda.set_device(args.device)
    torch.manual_seed(731)
    root = args.repo.resolve()
    sys.path.insert(0, str(root / "perception/visual_jev"))
    model = onnx.load(args.model, load_external_data=False)
    module = load(
        name="visual_jev_q4_bench",
        sources=[str(root / "debug/tests/visual_jev/visual_jev_q4_bench.cu")],
        extra_include_paths=[str(root / "perception/visual_jev/trt")],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )
    external = {}
    for init in model.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            info = {x.key: x.value for x in init.external_data}
            external[init.name] = (
                args.model.parent / info["location"],
                int(info.get("offset", 0)),
                tuple(init.dims),
                onnx.helper.tensor_dtype_to_np_dtype(init.data_type),
            )

    def read(name):
        if name in external:
            file, offset, shape, dtype = external[name]
            return np.memmap(file, mode="r", dtype=dtype, offset=offset, shape=shape)
        return onnx.numpy_helper.to_array(
            next(x for x in model.graph.initializer if x.name == name)
        )

    results = []
    layers = [n for n in model.graph.node if n.op_type == "MatMulNBits"]
    wanted = []
    for k, n in [(2560, 9728), (2560, 4096)]:
        for node in layers:
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if (attrs["K"], attrs["N"]) == (k, n):
                wanted.append(node)
                break
    for node in wanted:
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        K, N, block = attrs["K"], attrs["N"], attrs["block_size"]
        packed_bytes = np.asarray(read(node.input[1])).view(np.uint8).reshape(N, K // 2)
        q = np.empty((N, K), np.uint8)
        q[:, 0::2] = packed_bytes & 15
        q[:, 1::2] = packed_bytes >> 4
        scales = np.asarray(read(node.input[2])).reshape(N, K // block)
        B, s = pack(q, scales)
        weight = unpack_reference(q, scales)
        workspace = torch.zeros(N // 128 * 16, dtype=torch.int32, device="cuda")
        for M in [1, 7, 13, 38, 63, 101, 180, 234, 335]:
            A = torch.randn((M, K), device="cuda", dtype=torch.float16)
            C = torch.empty((M, N), device="cuda", dtype=torch.float16)
            expected = A @ weight.T
            for tileK, tileN in ([(64, 256), (128, 128)] if M <= 16 else [(64, 256)]):

                run = partial(module.mul, A, B, C, s, workspace, tileK, tileN)

                run()
                torch.cuda.synchronize()
                error = (C.float() - expected.float()).abs()
                torch.testing.assert_close(C, expected, rtol=0.02, atol=0.03)
                result = {
                    "K": K,
                    "N": N,
                    "M": M,
                    "tileK": tileK,
                    "tileN": tileN,
                    "max_error": float(error.max()),
                    "mean_error": float(error.mean()),
                    "q4_us": measure(run, args.repeats),
                    "torch_fp16_us": measure(partial(torch.matmul, A, weight.T), args.repeats),
                }
                results.append(result)
                print(json.dumps(result), flush=True)
    args.output.write_text(
        json.dumps({"gpu": torch.cuda.get_device_name(), "results": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
