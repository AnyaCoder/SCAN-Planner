"""Check FP32 RMSNorm/residual fusion, including values overflowing FP16 squares."""

import ctypes
import json
import sys
from pathlib import Path

import numpy as np
import tensorrt as trt
from onnx import TensorProto, helper, numpy_helper


def main(root):
    plugin = root / "build/trt-sm86/libvisual_jev_trt.so"
    ctypes.CDLL(str(plugin), mode=ctypes.RTLD_GLOBAL)
    cuda = ctypes.CDLL("libcudart.so")
    cuda.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cuda.cudaFree.argtypes = [ctypes.c_void_p]
    cuda.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    cuda.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    cuda.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    cuda.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    logger = trt.Logger(trt.Logger.ERROR)
    trt.init_libnvinfer_plugins(logger, "")
    results = []
    for width in [128, 1024, 2560]:
        for mode in ["rms", "residual", "layer"]:
            residual, center = int(mode == "residual"), int(mode == "layer")
            rng = np.random.default_rng(width + residual)
            gamma = rng.normal(size=width).astype(np.float32)
            bias = rng.normal(size=width).astype(np.float32)
            input_names = ["x", "skip"] if residual else ["x"]
            output_names = ["y", "sum"] if residual else ["y"]
            node = helper.make_node(
                "VisualJevRmsNorm",
                [*input_names, "gamma", *(["bias"] if center else [])],
                output_names,
                epsilon=1e-6,
                residual=residual,
                center=center,
            )
            graph = helper.make_graph(
                [node],
                "rms_norm",
                [
                    helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, "rows", width])
                    for name in input_names
                ],
                [
                    helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, "rows", width])
                    for name in output_names
                ],
                [
                    numpy_helper.from_array(gamma, "gamma"),
                    *([numpy_helper.from_array(bias, "bias")] if center else []),
                ],
            )
            model = helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
            )
            builder = trt.Builder(logger)
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            )
            parser = trt.OnnxParser(network, logger)
            assert parser.parse(model.SerializeToString()), [
                str(parser.get_error(i)) for i in range(parser.num_errors)
            ]
            config = builder.create_builder_config()
            config.set_flag(trt.BuilderFlag.FP16)
            profile = builder.create_optimization_profile()
            for name in input_names:
                profile.set_shape(name, (1, 1, width), (1, 7, width), (1, 234, width))
            config.add_optimization_profile(profile)
            serialized = builder.build_serialized_network(network, config)
            assert serialized is not None
            runtime = trt.Runtime(logger)
            engine = runtime.deserialize_cuda_engine(serialized)
            context = engine.create_execution_context()
            stream = ctypes.c_void_p()
            assert cuda.cudaStreamCreate(ctypes.byref(stream)) == 0
            for rows in [1, 7, 63, 234]:
                host = {
                    name: (rng.normal(size=(1, rows, width)) * 1000).astype(np.float32)
                    for name in input_names
                }
                host.update({name: np.empty((1, rows, width), np.float32) for name in output_names})
                pointers = []
                try:
                    for name in input_names:
                        assert context.set_input_shape(name, (1, rows, width))
                    for name, array in host.items():
                        pointer = ctypes.c_void_p()
                        assert cuda.cudaMalloc(ctypes.byref(pointer), array.nbytes) == 0
                        pointers.append(pointer)
                        assert context.set_tensor_address(name, pointer.value)
                        if name in input_names:
                            assert cuda.cudaMemcpy(pointer, array.ctypes.data, array.nbytes, 1) == 0
                    assert context.execute_async_v3(stream.value)
                    assert cuda.cudaStreamSynchronize(stream) == 0
                    for pointer, (name, array) in zip(pointers, host.items()):
                        if name in output_names:
                            assert cuda.cudaMemcpy(array.ctypes.data, pointer, array.nbytes, 2) == 0
                    summed = host["x"] + host["skip"] if residual else host["x"]
                    normalized = summed - summed.mean(axis=-1, keepdims=True) if center else summed
                    reference = (
                        normalized
                        / np.sqrt(np.mean(normalized * normalized, axis=-1, keepdims=True) + 1e-6)
                    ) * gamma
                    if center:
                        reference += bias
                    np.testing.assert_allclose(host["y"], reference, rtol=2e-6, atol=3e-6)
                    if residual:
                        np.testing.assert_array_equal(host["sum"], summed)
                    assert np.isfinite(host["y"]).all() and np.abs(host["y"]).mean() > 0.1
                    results.append(
                        {
                            "width": width,
                            "mode": mode,
                            "rows": rows,
                            "max_absolute_error": float(np.abs(host["y"] - reference).max()),
                        }
                    )
                finally:
                    for pointer in pointers:
                        cuda.cudaFree(pointer)
            cuda.cudaStreamDestroy(stream)
    print(json.dumps({"passed": len(results), "results": results}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
