"""Find faster cuBLAS tensor-op algorithms for a real Visual Jev layer shape."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from benchmark_visual_jev_int4 import benchmark, quantized_case
from torch.utils.cpp_extension import load

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    repo = Path(args.repo).resolve()
    module = load(
        name="visual_jev_fused_int4_bench",
        sources=[str(repo / "debug/tests/visual_jev/visual_jev_kernel_bench.cu")],
        extra_include_paths=[str(repo / "debug/tests/visual_jev")],
        extra_ldflags=["-lcublas"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )
    k, n, rows, block = 2560, 9728, 180, 32
    packed, scales, weight = quantized_case(k, n, block, device)
    del packed, scales
    activation = torch.randn((rows, k), dtype=torch.float16, device=device)
    reference = torch.matmul(activation, weight.T)
    algos = [-1, 99, *range(12), *range(100, 112)]
    results = []
    for algo in algos:
        try:
            output = module.cublas_gemm(activation, weight, algo)
            error = (output.float() - reference.float()).abs().max().item()
            latency = benchmark(
                partial(module.cublas_gemm, activation, weight, algo),
                device,
                iterations=8,
                replays=6,
            )
            results.append(
                {
                    "algorithm": algo,
                    "gpu_ms": latency["median_us"] / 1000,
                    "max_absolute_error": error,
                }
            )
        except RuntimeError as error:
            results.append({"algorithm": algo, "error": str(error).splitlines()[0]})
        print(json.dumps(results[-1]), flush=True)
    results.sort(key=lambda x: x.get("gpu_ms", float("inf")))
    report = {
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "K": k,
        "N": n,
        "rows": rows,
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
