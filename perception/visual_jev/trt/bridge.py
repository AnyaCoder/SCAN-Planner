#!/usr/bin/env python3
"""TensorRT 8.5+ tensor bridge with resident KV and reusable CUDA graphs."""

import argparse
import ctypes
import json
import struct
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np


def read_exact(count):
    value = sys.stdin.buffer.read(count)
    if len(value) != count:
        raise EOFError()
    return value


def send(header, arrays=()):
    data = json.dumps(header).encode()
    sys.stdout.buffer.write(struct.pack("<I", len(data)))
    sys.stdout.buffer.write(data)
    for array in arrays:
        sys.stdout.buffer.write(memoryview(array).cast("B"))
    sys.stdout.buffer.flush()


def cuda_runtime():
    cuda = ctypes.CDLL("libcudart.so")
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    signatures = {
        "cudaMalloc": [ctypes.POINTER(ptr), size],
        "cudaFree": [ptr],
        "cudaMemcpyAsync": [ptr, ptr, size, ctypes.c_int, ptr],
        "cudaStreamCreate": [ctypes.POINTER(ptr)],
        "cudaStreamSynchronize": [ptr],
        "cudaStreamDestroy": [ptr],
        "cudaStreamBeginCapture": [ptr, ctypes.c_int],
        "cudaStreamEndCapture": [ptr, ctypes.POINTER(ptr)],
        "cudaGraphInstantiateWithFlags": [ctypes.POINTER(ptr), ptr, ctypes.c_ulonglong],
        "cudaGraphLaunch": [ptr, ptr],
        "cudaGraphExecDestroy": [ptr],
        "cudaGraphDestroy": [ptr],
        "cudaEventCreate": [ctypes.POINTER(ptr)],
        "cudaEventRecord": [ptr, ptr],
        "cudaEventElapsedTime": [ctypes.POINTER(ctypes.c_float), ptr, ptr],
        "cudaEventDestroy": [ptr],
        "cudaGetLastError": [],
    }
    for name, signature in signatures.items():
        getattr(cuda, name).argtypes = signature
    return cuda


def check(status):
    if status:
        raise RuntimeError("CUDA status " + str(status))


def main():
    import tensorrt as trt

    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--plugin", required=True)
    args = parser.parse_args()
    ctypes.CDLL(args.plugin, mode=ctypes.RTLD_GLOBAL)
    cuda = cuda_runtime()
    logger = trt.Logger(trt.Logger.ERROR)
    trt.init_libnvinfer_plugins(logger, "")
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(Path(args.engine).read_bytes())
    if engine is None:
        raise RuntimeError("Could not deserialize TensorRT engine")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Could not create TensorRT execution context")
    # Named tensor I/O and enqueueV3 were introduced in the Go2 target, TRT 8.5.
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inputs = {n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT}
    outputs = [n for n in names if n not in inputs]
    dtypes = {n: np.dtype(trt.nptype(engine.get_tensor_dtype(n))) for n in names}
    stream, start_event, end_event = [ctypes.c_void_p() for _ in range(3)]
    check(cuda.cudaStreamCreate(ctypes.byref(stream)))
    check(cuda.cudaEventCreate(ctypes.byref(start_event)))
    check(cuda.cudaEventCreate(ctypes.byref(end_event)))
    buffers, resident, graphs, failed_graphs = {}, {}, OrderedDict(), set()
    current_shapes, next_reference = {}, 0

    def clear_graphs():
        for executable, graph in graphs.values():
            check(cuda.cudaGraphExecDestroy(executable))
            check(cuda.cudaGraphDestroy(graph))
        graphs.clear()
        failed_graphs.clear()

    def allocate(key, size):
        size = max(size, 4)
        if key in buffers and buffers[key][1] < size:
            clear_graphs()
            check(cuda.cudaFree(buffers.pop(key)[0]))
        if key not in buffers:
            pointer = ctypes.c_void_p()
            check(cuda.cudaMalloc(ctypes.byref(pointer), size))
            buffers[key] = (pointer, size)
        return buffers[key][0]

    def resident_slot(name):
        occupied = {item["slot"] for item in resident.values()}
        index = 0
        while (name, index) in occupied:
            index += 1
        return name, index

    send({"ready": True, "inputs": sorted(inputs), "outputs": outputs})
    try:
        while True:
            request = json.loads(read_exact(struct.unpack("<I", read_exact(4))[0]))
            for reference in request.get("release", []):
                resident.pop(reference, None)
            selected = request.get("fetches") or outputs
            kept, copied = set(request.get("keep_device", [])), set(request.get("copy_to_host", []))
            host_inputs, pointers, shapes, slots = {}, {}, {}, {}
            for item in request["inputs"]:
                name, shape = item["name"], tuple(item["dims"])
                if name not in inputs:
                    raise RuntimeError("Unknown input: " + name)
                if current_shapes.get(name) != shape:
                    if not context.set_input_shape(name, shape):
                        raise RuntimeError("Shape outside profile: " + name)
                    current_shapes[name] = shape
                if "reference" in item:
                    cached = resident[item["reference"]]
                    if cached["dims"] != list(shape) or cached["dtype"] != str(dtypes[name]):
                        raise RuntimeError("Resident tensor metadata mismatch")
                    pointer = buffers[cached["slot"]][0]
                else:
                    array = np.frombuffer(read_exact(item["bytes"]), dtype=item["dtype"]).reshape(
                        shape
                    )
                    host_inputs[name] = np.ascontiguousarray(array, dtype=dtypes[name])
                    array = host_inputs[name]
                    pointer = allocate(("input", name), array.nbytes)
                    if array.nbytes:
                        check(
                            cuda.cudaMemcpyAsync(
                                pointer, array.ctypes.data, array.nbytes, 1, stream
                            )
                        )
                pointers[name] = pointer
                shapes[name] = shape
                if not context.set_tensor_address(name, pointer.value):
                    raise RuntimeError("Could not bind " + name)
            missing = context.infer_shapes()
            if missing:
                raise RuntimeError("Missing tensor dimensions: " + ", ".join(missing))
            host_outputs = {}
            for name in outputs:
                shape = tuple(context.get_tensor_shape(name))
                if any(dim < 0 for dim in shape):
                    raise RuntimeError("Unresolved output: " + name)
                size = int(np.prod(shape)) * dtypes[name].itemsize
                slot = resident_slot(name) if name in kept else ("output", name)
                pointer = allocate(slot, size)
                pointers[name] = pointer
                shapes[name] = shape
                slots[name] = slot
                if not context.set_tensor_address(name, pointer.value):
                    raise RuntimeError("Could not bind " + name)
                if name in selected and (name not in kept or name in copied):
                    host_outputs[name] = np.empty(shape, dtypes[name])

            signature = tuple((name, shapes[name], pointers[name].value) for name in names)
            replay = signature in graphs
            check(cuda.cudaEventRecord(start_event, stream))
            if replay:
                executable, graph = graphs.pop(signature)
                graphs[signature] = (executable, graph)
                check(cuda.cudaGraphLaunch(executable, stream))
            elif not context.execute_async_v3(stream.value):
                raise RuntimeError("TensorRT execution failed")
            check(cuda.cudaEventRecord(end_event, stream))
            for name, array in host_outputs.items():
                if array.nbytes:
                    check(
                        cuda.cudaMemcpyAsync(
                            array.ctypes.data, pointers[name], array.nbytes, 2, stream
                        )
                    )
            check(cuda.cudaStreamSynchronize(stream))
            elapsed = ctypes.c_float()
            check(cuda.cudaEventElapsedTime(ctypes.byref(elapsed), start_event, end_event))

            if not replay and signature not in failed_graphs:
                graph, executable = ctypes.c_void_p(), ctypes.c_void_p()
                captured = False
                if cuda.cudaStreamBeginCapture(stream, 1) == 0:
                    executed = context.execute_async_v3(stream.value)
                    status = cuda.cudaStreamEndCapture(stream, ctypes.byref(graph))
                    if executed and status == 0 and graph.value:
                        captured = (
                            cuda.cudaGraphInstantiateWithFlags(ctypes.byref(executable), graph, 0)
                            == 0
                        )
                if captured:
                    graphs[signature] = (executable, graph)
                    if len(graphs) > 16:
                        old_exec, old_graph = graphs.popitem(last=False)[1]
                        cuda.cudaGraphExecDestroy(old_exec)
                        cuda.cudaGraphDestroy(old_graph)
                else:
                    if graph.value:
                        cuda.cudaGraphDestroy(graph)
                    cuda.cudaGetLastError()
                    failed_graphs.add(signature)

            descriptions, arrays = [], []
            for name in selected:
                item = {
                    "name": name,
                    "dtype": str(dtypes[name]),
                    "dims": list(shapes[name]),
                    "bytes": 0,
                }
                if name in kept:
                    item["reference"] = str(next_reference)
                    next_reference += 1
                    resident[item["reference"]] = {
                        "slot": slots[name],
                        "dims": item["dims"],
                        "dtype": item["dtype"],
                    }
                if name in host_outputs:
                    item["bytes"] = host_outputs[name].nbytes
                    arrays.append(host_outputs[name])
                descriptions.append(item)
            send(
                {"outputs": descriptions, "cuda_graph_replay": replay, "gpu_ms": elapsed.value},
                arrays,
            )
    except EOFError:
        pass
    finally:
        clear_graphs()
        for pointer, _ in buffers.values():
            cuda.cudaFree(pointer)
        cuda.cudaEventDestroy(start_event)
        cuda.cudaEventDestroy(end_event)
        cuda.cudaStreamDestroy(stream)


if __name__ == "__main__":
    main()
