"""Reorder original ONNX nibbles for Marlin W4A16 without requantizing them."""

import numpy as np
from onnx import TensorProto, numpy_helper


class NativeWeights:
    """Stream RTN constants to FP16, or supply external reads to Q4 packing."""

    def __init__(self, source_dir, output):
        self.source_dir, self.output = source_dir, output
        self.stream = output.open("wb")
        self.cache = {}

    def read(self, tensor):
        if tensor.data_location != TensorProto.EXTERNAL:
            return numpy_helper.to_array(tensor)
        info = {item.key: item.value for item in tensor.external_data}
        import onnx

        dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type)
        return np.memmap(
            self.source_dir / info["location"],
            mode="r",
            dtype=dtype,
            offset=int(info.get("offset", 0)),
            shape=tuple(tensor.dims),
        )

    def write(self, packed_tensor, scale_tensor, attrs):
        if packed_tensor.name in self.cache:
            return self.cache[packed_tensor.name]
        k, n, block = attrs["K"], attrs["N"], attrs["block_size"]
        packed = self.read(packed_tensor).reshape(n, -1, block // 2)
        scales = self.read(scale_tensor).reshape(n, -1)
        offset = self.stream.tell()
        for start in range(0, n, 128):
            values = packed[start : start + 128]
            quant = np.empty((*values.shape[:2], block), np.int8)
            quant[..., 0::2] = (values & 15).astype(np.int8) - 8
            quant[..., 1::2] = (values >> 4).astype(np.int8) - 8
            weight = quant.astype(np.float32) * scales[start : start + 128, :, None]
            self.stream.write(weight.reshape(len(values), -1)[:, :k].astype(np.float16).tobytes())
        tensor = TensorProto(
            name=packed_tensor.name + "_fp16", data_type=TensorProto.FLOAT16, dims=[n, k]
        )
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in [
            ("location", self.output.name),
            ("offset", str(offset)),
            ("length", str(n * k * 2)),
        ]:
            tensor.external_data.add(key=key, value=value)
        self.cache[packed_tensor.name] = tensor
        return tensor

    def close(self):
        self.stream.close()


def permutations():
    values = []
    for i in range(32):
        tile = []
        for block in [0, 1]:
            for row in [2 * (i % 4), 2 * (i % 4) + 1, 2 * (i % 4 + 4), 2 * (i % 4 + 4) + 1]:
                tile.append(16 * row + i // 4 + 8 * block)
        for j in range(4):
            values.extend(x + 256 * j for x in tile)
    weights = np.asarray(values).reshape(-1, 8)[:, [0, 2, 4, 6, 1, 3, 5, 7]].ravel()
    scales = np.asarray([i + 8 * j for i in range(8) for j in range(8)])
    return weights, scales


def reorder(packed, scales, k, n, block):
    """Keep every nibble, including q=0 and negative scales, in the new layout."""
    source = packed.reshape(n, -1, block // 2)
    q = np.empty((n, source.shape[1], block), np.uint8)
    q[..., 0::2] = source & 15
    q[..., 1::2] = source >> 4
    q = q.reshape(n, -1)[:, :k].T.copy()
    q = q.reshape(k // 16, 16, n // 16, 16).transpose(0, 2, 1, 3).reshape(k // 16, n * 16)
    wp, sp = permutations()
    q = q.reshape(-1, len(wp))[:, wp].reshape(k // 16, n * 16)
    result = np.zeros((k // 16, n * 2), np.uint32)
    for i in range(8):
        result |= q[:, i::8].astype(np.uint32) << (4 * i)
    s = scales.reshape(n, k // block).T.copy()
    s = s.reshape(-1, len(sp))[:, sp].reshape(k // block, n)
    return result.view(np.int32), s.astype(np.float16)


class PackedWeights(NativeWeights):
    def write_array(self, value, name):
        offset = self.stream.tell()
        self.stream.write(value.tobytes())
        dtype = TensorProto.INT32 if value.dtype == np.int32 else TensorProto.FLOAT16
        tensor = TensorProto(name=name, data_type=dtype, dims=value.shape)
        tensor.data_location = TensorProto.EXTERNAL
        for key, entry in [
            ("location", self.output.name),
            ("offset", str(offset)),
            ("length", str(value.nbytes)),
        ]:
            tensor.external_data.add(key=key, value=entry)
        return tensor

    def write(self, packed, scales, attrs):
        if packed.name in self.cache:
            return self.cache[packed.name]
        k, n, block = attrs["K"], attrs["N"], attrs["block_size"]
        if k % 128 or n % 256 or block not in (32, 128):
            raise ValueError(f"Unsupported Q4 GEMM dimensions: K={k}, N={n}, block={block}")
        source = self.read(packed)
        source_scales = self.read(scales).reshape(n, k // block)
        # A wider source group has the same value in each of its 32-wide
        # subgroups. Repeating the scale changes no quantized weight value.
        if block == 128:
            source_scales = source_scales.repeat(4, axis=1)
        weights, groups = reorder(source, source_scales, k, n, 32)
        result = (
            self.write_array(weights, packed.name + "_marlin"),
            self.write_array(groups, scales.name + "_marlin"),
        )
        self.cache[packed.name] = result
        return result
