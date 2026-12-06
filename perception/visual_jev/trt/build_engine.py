#!/usr/bin/env python3
"""Build lowered Visual Jev text/vision graphs with TensorRT 8.5+."""

import argparse
import ctypes
import json
import time
from pathlib import Path


def main():
    import tensorrt as trt

    p = argparse.ArgumentParser()
    p.add_argument("--plugin", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    ctypes.CDLL(args.plugin, mode=ctypes.RTLD_GLOBAL)
    logger = trt.Logger(trt.Logger.INFO)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    start = time.monotonic()
    if not parser.parse_from_file(args.model):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    print(
        json.dumps(
            {"event": "parsed", "seconds": time.monotonic() - start, "layers": network.num_layers}
        ),
        flush=True,
    )
    config = builder.create_builder_config()
    full_graph = any(
        network.get_input(i).name == "image_indices" for i in range(network.num_inputs)
    )
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, (8192 if full_graph else 512) << 20)
    config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    dynamic = False
    for i in range(network.num_inputs):
        tensor = network.get_input(i)
        name = tensor.name
        if all(dim >= 0 for dim in tensor.shape):
            continue
        dynamic = True
        if name == "position_ids":
            shapes = [(3, 1, 1), (3, 1, 128), (3, 1, 768)]
        elif name == "attention_mask":
            shapes = [(1, 1), (1, 256), (1, 1792)]
        elif name == "branch_ids":
            shapes = [(1, 1), (1, 128), (1, 768)]
        elif name.startswith("past_key_values."):
            shapes = [(1, 8, 0, 128), (1, 8, 256, 128), (1, 8, 1024, 128)]
        elif name == "readout_indices":
            shapes = [(1, 2), (4, 2), (32, 2)]
        elif name == "option_mask":
            shapes = [(1, 16), (4, 16), (32, 16)]
        else:
            shapes = [(1, 1, 2560), (1, 128, 2560), (1, 768, 2560)]
        if full_graph and name not in ("readout_indices", "option_mask"):
            if name == "position_ids":
                shapes = [(3, 1, 1), (3, 1, 384), (3, 1, 4096)]
            elif name in ("attention_mask", "branch_ids"):
                shapes = [(1, 1), (1, 384), (1, 4096)]
            elif name == "inputs_embeds":
                shapes = [(1, 1, 2560), (1, 384, 2560), (1, 4096, 2560)]
        result = profile.set_shape(name, *shapes)
        if result is False:
            raise RuntimeError("Invalid profile for " + name)
    if dynamic:
        config.add_optimization_profile(profile)
    cache_path = args.output.with_suffix(".timing")
    timing = config.create_timing_cache(cache_path.read_bytes() if cache_path.exists() else b"")
    config.set_timing_cache(timing, False)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(bytes(serialized))
    cache_path.write_bytes(bytes(config.get_timing_cache().serialize()))
    print(
        json.dumps(
            {
                "event": "engine_ready",
                "seconds": time.monotonic() - start,
                "bytes": args.output.stat().st_size,
                "path": str(args.output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
