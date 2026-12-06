"""Benchmark the real HF Qwen3-VL decoder with the same dequantized Jev weights.

This compares decoder compute, excluding vision, preprocessing and IPC. It does
not substitute the unquantized upstream checkpoint for the deployed Jev model.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from transformers import Qwen3VLTextConfig
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel


class DenseDeepstackTextModel(Qwen3VLTextModel):
    """Use ONNX's dense zero-padded DeepStack inputs to avoid GPU nonzero()."""

    def _deepstack_process(self, hidden_states, visual_pos_masks, visual_embeds):
        return hidden_states + visual_embeds


def fixture(path):
    blob = path.read_bytes()
    count = struct.unpack("<I", blob[:4])[0]
    metadata = json.loads(blob[4 : 4 + count])
    offset = 4 + count
    values = {}
    for item in metadata["records"]:
        if not item.get("bytes"):
            continue
        dtype = np.dtype(item["type"])
        values[item["name"]] = (
            np.frombuffer(blob, dtype, item["bytes"] // dtype.itemsize, offset)
            .reshape(item["dims"])
            .copy()
        )
        offset += item["bytes"]
    return metadata, values


def benchmark(call, repeats):
    for _ in range(3):
        call()
    torch.cuda.synchronize()

    def measure(fn):
        elapsed = []
        for _ in range(repeats):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            fn()
            end.record()
            end.synchronize()
            elapsed.append(start.elapsed_time(end))
        return float(np.median(elapsed))

    result = {"eager_ms": measure(call)}
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            output = call()
        result["cuda_graph_ms"] = measure(graph.replay)
        # Retain graph outputs until all replays finish.
        del output
    except RuntimeError as error:
        result["cuda_graph_error"] = str(error)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inputs-file", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    root = args.root.resolve()
    models = root / "models/visual_jev_4b_onnx"
    sys.path.insert(0, str(root / "perception/visual_jev"))
    from prepare_graph import NativeWeights

    graph = onnx.load(models / "text_trt_native.onnx", load_external_data=False)
    # NativeWeights.read only needs the source directory, without opening an output.
    reader = NativeWeights.__new__(NativeWeights)
    reader.source_dir = models
    config = Qwen3VLTextConfig(
        vocab_size=1,
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
        attention_bias=False,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 5000000.0,
            "mrope_section": [24, 20, 20],
        },
    )
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = DenseDeepstackTextModel(config)
    model.embed_tokens = torch.nn.Identity()
    state, inv_freq = {}, None
    for value in graph.graph.initializer:
        if value.name == "model.inv_freq":
            inv_freq = torch.from_numpy(np.array(reader.read(value))).cuda()
        if not (value.name.startswith("model.layers.") or value.name == "model.norm.weight"):
            continue
        name = value.name.removeprefix("model.").replace(".attn.", ".self_attn.")
        name = name.replace(".MatMul.weight_Q4_fp16", ".weight").replace(
            ".layernorm.weight", ".weight"
        )
        if name == "layers.36.final_norm_layernorm.weight":
            name = "norm.weight"
        state[name] = torch.from_numpy(np.array(reader.read(value))).cuda().half()
    missing, extra = model.load_state_dict(state, strict=False, assign=True)
    assert not missing and not extra, (missing, extra)
    assert inv_freq is not None
    model.rotary_emb.inv_freq = inv_freq
    model.rotary_emb.original_inv_freq = inv_freq.clone()
    model.eval()
    metadata, arrays = fixture(args.inputs_file)
    tensor = lambda name: torch.from_numpy(arrays[name]).cuda()
    length = metadata["length"]
    prefix_args = {
        "inputs_embeds": tensor("inputs_embeds").half(),
        "position_ids": tensor("position_ids"),
        "attention_mask": torch.triu(
            torch.full((1, 1, length, length), float("-inf"), device="cuda", dtype=torch.float16), 1
        ),
        "deepstack_visual_embeds": [tensor(f"deepstack_{i}").half() for i in range(3)],
        "use_cache": True,
    }
    prefix = model(**prefix_args)
    prefix_cache = [(layer.keys, layer.values) for layer in prefix.past_key_values.layers]
    results = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "attention": "HF Qwen3VLTextModel / torch SDPA",
        "weights": "same INT4 source expanded to FP16",
        "prefix": benchmark(lambda: model(**prefix_args), args.repeats),
        "branches": [],
    }
    rows = (
        torch.from_numpy(
            np.fromfile(models / "option_rows.f16", np.float16).reshape(16, 2560).copy()
        )
        .cuda()
        .float()
    )

    def suffix(embeds, positions, branch_lengths, question_indices):
        total = sum(branch_lengths)
        ids = torch.repeat_interleave(
            torch.arange(len(branch_lengths), device="cuda"),
            torch.tensor(branch_lengths, device="cuda"),
        )
        causal = torch.ones((total, total), dtype=torch.bool, device="cuda").tril()
        allowed = torch.cat(
            (
                torch.ones((total, length), dtype=torch.bool, device="cuda"),
                causal & (ids[:, None] == ids[None, :]),
            ),
            dim=1,
        )
        mask = torch.zeros(
            (1, 1, total, length + total), device="cuda", dtype=torch.float16
        ).masked_fill_(~allowed, float("-inf"))

        def call():
            cache = DynamicCache(config=config)
            for layer, (k, v) in enumerate(prefix_cache):
                cache.update(k, v, layer)
            return model(
                inputs_embeds=embeds,
                position_ids=positions,
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
            )

        output = call().last_hidden_state
        scores = []
        offset = 0
        for index, n in enumerate(branch_lengths):
            count = len(
                next(
                    item
                    for item in metadata["records"]
                    if item["name"] == f"branch_{question_indices[index]}"
                )["options"]
            )
            probability = (rows[:count] @ output[0, offset + n - 1].float()).softmax(-1)
            offset += n
            scores.append(
                {"choice": int(probability.argmax()), "probability": float(probability.max())}
            )
        return {**benchmark(call, args.repeats), "answers": scores}

    lengths = [arrays[f"branch_{i}_embeds"].shape[1] for i in range(2)]
    for i, size in enumerate(lengths):
        # Independent timing; the packed pass below supplies the aligned readout.
        result = suffix(
            tensor(f"branch_{i}_embeds").half(), tensor(f"branch_{i}_position_ids"), [size], [i]
        )
        result["length"] = size
        results["branches"].append(result)
    results["packed"] = suffix(
        torch.cat([tensor(f"branch_{i}_embeds").half() for i in range(2)], 1),
        torch.cat([tensor(f"branch_{i}_position_ids") for i in range(2)], 2),
        lengths,
        [0, 1],
    )
    (root / "results/torch_decoder_benchmark.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
