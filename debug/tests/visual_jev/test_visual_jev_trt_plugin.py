#!/usr/bin/env python3
"""Run the INT4 plugin on Jetson and compare CUDA output with a NumPy reference."""

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np

CASES = [
    ("int4_plugin", 64, 64, 32, [1, 7, 13]),
    ("int4_tail", 70, 35, 32, [1, 7, 65]),
    ("int4_tile", 256, 160, 128, [1, 13, 127]),
    ("int4_model_wide", 2560, 9728, 32, [1, 8, 64, 180]),
]


def prepare(fixtures):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    fixtures.mkdir(parents=True, exist_ok=True)
    for name, K, N, block, _ in CASES:
        rng = np.random.default_rng(K)
        blocks = (K + block - 1) // block
        q = rng.integers(0, 16, size=(N, blocks * block), dtype=np.uint8)
        scales = rng.uniform(-0.3, 0.3, size=(N, blocks)).astype(np.float32)
        packed = (q[:, 0::2] | q[:, 1::2] << 4).copy().view(np.int32).reshape(N, blocks, block // 8)
        np.savez(fixtures / (name + "_reference.npz"), q=q, scales=scales)
        for kind, dtype in [("float", TensorProto.FLOAT), ("half", TensorProto.FLOAT16)]:
            node = helper.make_node(
                "VisualJevMatMulNBits",
                ["A", "weight", "scales"],
                ["Y"],
                K=K,
                N=N,
                block_size=block,
                bits=4,
            )
            graph = helper.make_graph(
                [node],
                name,
                [helper.make_tensor_value_info("A", dtype, ["rows", K])],
                [helper.make_tensor_value_info("Y", dtype, ["rows", N])],
                [
                    numpy_helper.from_array(packed, "weight"),
                    numpy_helper.from_array(scales, "scales"),
                ],
            )
            model = helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
            )
            onnx.save(model, fixtures / (name + "_" + kind + ".onnx"))
    sample = np.load(fixtures / "int4_plugin_reference.npz")
    weight = (
        ((sample["q"].astype(np.float32) - 8) * sample["scales"].repeat(32, axis=1))
        .astype(np.float16)
        .astype(np.float32)
    )
    bridge = []
    for rows in [1, 13]:
        activation = np.random.default_rng(rows).normal(size=(rows, 64)).astype(np.float32)
        reference = activation.astype(np.float16).astype(np.float32) @ weight.T
        chained = reference.astype(np.float16).astype(np.float32) @ weight.T
        bridge.append(
            {
                "rows": rows,
                "activation": activation.ravel().tolist(),
                "reference": reference.ravel().tolist(),
                "chained": chained.ravel().tolist(),
            }
        )
    (fixtures / "bridge_reference.json").write_text(json.dumps(bridge))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plugin")
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_only:
        prepare(args.fixtures)
        return
    if not args.plugin:
        parser.error("--plugin is required for execution")
    import tensorrt as trt

    ctypes.CDLL(args.plugin, mode=ctypes.RTLD_GLOBAL)
    cuda = ctypes.CDLL("libcudart.so")
    cuda.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cuda.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    cuda.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    cuda.cudaFree.argtypes = [ctypes.c_void_p]
    cuda.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    cuda.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    cuda.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    cuda.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    cuda.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cuda.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
    cuda.cudaEventElapsedTime.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    cuda.cudaEventDestroy.argtypes = [ctypes.c_void_p]
    cuda.cudaStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cuda.cudaStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    cuda.cudaGraphInstantiateWithFlags.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_ulonglong,
    ]
    cuda.cudaGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cuda.cudaGraphExecDestroy.argtypes = [ctypes.c_void_p]
    cuda.cudaGraphDestroy.argtypes = [ctypes.c_void_p]
    logger = trt.Logger(trt.Logger.WARNING)
    results = []
    for case in CASES:
        results.extend(run_case(args.fixtures, case, trt, cuda, logger))
    print(json.dumps({"passed": len(results), "results": results}, indent=2))


def run_case(fixtures, case, trt, cuda, logger):
    name, K, N, block, row_cases = case
    fixture = np.load(fixtures / (name + "_reference.npz"))
    weight = ((fixture["q"].astype(np.float32) - 8) * fixture["scales"].repeat(block, axis=1))[
        :, :K
    ].astype(np.float16)
    results = []
    for kind, dtype in [("float", np.float32), ("half", np.float16)]:
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        onnx_parser = trt.OnnxParser(network, logger)
        if not onnx_parser.parse((fixtures / (name + "_" + kind + ".onnx")).read_bytes()):
            raise RuntimeError(
                "\n".join(str(onnx_parser.get_error(i)) for i in range(onnx_parser.num_errors))
            )
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 << 20)
        profile = builder.create_optimization_profile()
        profile.set_shape("A", (1, K), (32, K), (256, K))
        config.add_optimization_profile(profile)
        serialized = builder.build_serialized_network(network, config)
        assert serialized is not None, "engine build failed"
        (fixtures / (name + "_" + kind + ".engine")).write_bytes(bytes(serialized))
        # Deserialization also checks plugin serialization and registration.
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialized)
        context = engine.create_execution_context()
        stream = ctypes.c_void_p()
        assert cuda.cudaStreamCreate(ctypes.byref(stream)) == 0
        start_event, end_event = ctypes.c_void_p(), ctypes.c_void_p()
        assert cuda.cudaEventCreate(ctypes.byref(start_event)) == 0
        assert cuda.cudaEventCreate(ctypes.byref(end_event)) == 0
        for rows in row_cases:
            activation = np.random.default_rng(rows).normal(size=(rows, K)).astype(dtype)
            reference = (
                activation.astype(np.float16).astype(np.float32) @ weight.astype(np.float32).T
            )
            output = np.empty((rows, N), dtype=dtype)
            modern_api = hasattr(context, "set_input_shape")
            if modern_api:
                assert context.set_input_shape("A", activation.shape)
            else:
                context.set_binding_shape(engine.get_binding_index("A"), activation.shape)
            pointers = []
            try:
                for array in [activation, output]:
                    ptr = ctypes.c_void_p()
                    assert cuda.cudaMalloc(ctypes.byref(ptr), array.nbytes) == 0
                    pointers.append(ptr)
                assert (
                    cuda.cudaMemcpyAsync(
                        pointers[0], activation.ctypes.data, activation.nbytes, 1, stream
                    )
                    == 0
                )
                if modern_api:
                    assert context.set_tensor_address("A", pointers[0].value)
                    assert context.set_tensor_address("Y", pointers[1].value)
                else:
                    bindings = [0] * engine.num_bindings
                    bindings[engine.get_binding_index("A")] = pointers[0].value
                    bindings[engine.get_binding_index("Y")] = pointers[1].value
                assert cuda.cudaEventRecord(start_event, stream) == 0
                submit_started = time.perf_counter()
                ok = (
                    context.execute_async_v3(stream.value)
                    if modern_api
                    else context.execute_async_v2(bindings, stream.value)
                )
                submit_ms = (time.perf_counter() - submit_started) * 1000
                assert ok
                assert cuda.cudaEventRecord(end_event, stream) == 0
                assert cuda.cudaEventSynchronize(end_event) == 0
                elapsed_ms = ctypes.c_float()
                assert (
                    cuda.cudaEventElapsedTime(ctypes.byref(elapsed_ms), start_event, end_event) == 0
                )
                assert (
                    cuda.cudaMemcpyAsync(output.ctypes.data, pointers[1], output.nbytes, 2, stream)
                    == 0
                )
                assert cuda.cudaStreamSynchronize(stream) == 0
                np.testing.assert_allclose(output, reference, rtol=2e-3, atol=8e-3)
                results.append(
                    {
                        "case": name,
                        "K": K,
                        "N": N,
                        "block": block,
                        "dtype": kind,
                        "rows": rows,
                        "gpu_ms": elapsed_ms.value,
                        "host_submit_ms": submit_ms,
                        "max_absolute_error": float(np.max(np.abs(output - reference))),
                    }
                )
                if name == "int4_model_wide" and kind == "half" and rows == 180:
                    assert cuda.cudaStreamSynchronize(stream) == 0
                    assert cuda.cudaStreamBeginCapture(stream, 1) == 0  # thread-local capture
                    captured = context.execute_async_v3(stream.value)
                    graph = ctypes.c_void_p()
                    capture_status = cuda.cudaStreamEndCapture(stream, ctypes.byref(graph))
                    if not captured or capture_status != 0 or not graph.value:
                        results[-1]["cuda_graph_capture"] = {
                            "execute_ok": bool(captured),
                            "cuda_status": int(capture_status),
                            "graph_created": bool(graph.value),
                        }
                        if graph.value:
                            cuda.cudaGraphDestroy(graph)
                        continue
                    graph_exec = ctypes.c_void_p()
                    assert (
                        cuda.cudaGraphInstantiateWithFlags(ctypes.byref(graph_exec), graph, 0) == 0
                    )
                    assert cuda.cudaEventRecord(start_event, stream) == 0
                    for _ in range(20):
                        assert cuda.cudaGraphLaunch(graph_exec, stream) == 0
                    assert cuda.cudaEventRecord(end_event, stream) == 0
                    assert cuda.cudaEventSynchronize(end_event) == 0
                    graph_ms = ctypes.c_float()
                    assert (
                        cuda.cudaEventElapsedTime(ctypes.byref(graph_ms), start_event, end_event)
                        == 0
                    )
                    assert (
                        cuda.cudaMemcpyAsync(
                            output.ctypes.data, pointers[1], output.nbytes, 2, stream
                        )
                        == 0
                    )
                    assert cuda.cudaStreamSynchronize(stream) == 0
                    np.testing.assert_allclose(output, reference, rtol=2e-3, atol=8e-3)
                    results[-1]["cuda_graph_gpu_ms"] = graph_ms.value / 20
                    cuda.cudaGraphExecDestroy(graph_exec)
                    cuda.cudaGraphDestroy(graph)
            finally:
                for ptr in pointers:
                    cuda.cudaFree(ptr)
        cuda.cudaEventDestroy(start_event)
        cuda.cudaEventDestroy(end_event)
        assert cuda.cudaStreamDestroy(stream) == 0
    return results


if __name__ == "__main__":
    main()
