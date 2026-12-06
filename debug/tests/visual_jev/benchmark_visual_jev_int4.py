"""Benchmark fused Go2 INT4 kernels against full layer dequantization + cuBLAS."""

import argparse
import json
import statistics
from functools import partial
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def quantized_case(k, n, block, device):
    generator = torch.Generator(device=device).manual_seed(k + n)
    blocks = (k + block - 1) // block
    packed_values = torch.randint(
        0, 256, (n, blocks, block // 2), dtype=torch.uint8, device=device, generator=generator
    )
    scales = torch.rand((n, blocks), dtype=torch.float32, device=device, generator=generator) * 0.2
    low = (packed_values & 15).to(torch.int16) - 8
    high = (packed_values >> 4).to(torch.int16) - 8
    values = torch.stack((low, high), dim=-1).flatten(-2).reshape(n, blocks * block)[:, :k]
    weight = (values.float() * scales.repeat_interleave(block, dim=1)[:, :k]).half()
    return packed_values, scales, weight


def benchmark(call, device, iterations=20, replays=12):
    for _ in range(5):
        call()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iterations):
            call()
    torch.cuda.synchronize(device)
    samples = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(replays):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / iterations)
    return {"median_us": statistics.median(samples), "min_us": min(samples), "samples_us": samples}


def run(args):
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    repo = Path(args.repo).resolve()
    module = load(
        name="visual_jev_fused_int4_bench",
        sources=[str(repo / "debug/tests/visual_jev/visual_jev_kernel_bench.cu")],
        extra_include_paths=[str(repo / "debug/tests/visual_jev")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )
    cases = []
    shapes = [
        (2560, 4096, 32, [1, 8, 64, 180]),
        (2560, 9728, 32, [1, 8, 64, 180]),
        (4096, 2560, 32, [1, 8, 64, 180]),
    ]
    for k, n, block, row_counts in shapes:
        packed, scales, weight = quantized_case(k, n, block, device)
        for rows in row_counts:
            activation = torch.randn((rows, k), dtype=torch.float16, device=device)
            expected = activation @ weight.T
            actual = module.fused(activation, packed, scales, block)
            torch.cuda.synchronize(device)
            abs_error = (actual.float() - expected.float()).abs()
            record = {
                "K": k,
                "N": n,
                "block": block,
                "rows": rows,
                "max_absolute_error": abs_error.max().item(),
                "mean_absolute_error": abs_error.mean().item(),
                "fused": benchmark(
                    partial(module.fused, activation, packed, scales, block), device
                ),
                "dequantize_plus_gemm": benchmark(
                    partial(module.legacy, activation, packed, scales, block), device
                ),
                "predequantized_gemm": benchmark(
                    partial(torch.matmul, activation, weight.T), device
                ),
            }
            record["speedup_vs_dequantize_plus_gemm"] = (
                record["dequantize_plus_gemm"]["median_us"] / record["fused"]["median_us"]
            )
            record["speedup_vs_predequantized_gemm"] = (
                record["predequantized_gemm"]["median_us"] / record["fused"]["median_us"]
            )
            cases.append(record)
            print(json.dumps(record), flush=True)
        del packed, scales, weight
        torch.cuda.empty_cache()
    return {
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = run(args)
    serialized = json.dumps(results, indent=2)
    if args.output:
        args.output.write_text(serialized + "\n")
    print(serialized)
