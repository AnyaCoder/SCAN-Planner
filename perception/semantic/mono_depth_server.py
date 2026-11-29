"""Run the Go2 TensorRT depth engine on the frame supplied by ProFocus."""

import argparse
import ctypes
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt

from tensorrt_service import CudaRuntime


class DepthEngine:
    def __init__(self, path):
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(Path(path).read_bytes())
        self.context = self.engine.create_execution_context()
        self.input = self.engine.get_binding_index("pixel_values")
        self.output = self.engine.get_binding_index("predicted_depth")
        self.depth = np.empty(tuple(self.engine.get_binding_shape(self.output)), np.float32)
        self.shape = tuple(self.engine.get_binding_shape(self.input))
        self.cuda = CudaRuntime()
        self.stream = self.cuda.stream()
        self.buffers = [0] * self.engine.num_bindings
        self.device_input = self.cuda.malloc(int(np.prod(self.shape)) * 4)
        self.device_output = self.cuda.malloc(self.depth.nbytes)
        self.buffers[self.input] = self.device_input.value
        self.buffers[self.output] = self.device_output.value

    def infer(self, image):
        _, _, h, w = self.shape
        resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        mean = np.float32([.485, .456, .406])
        std = np.float32([.229, .224, .225])
        tensor = np.ascontiguousarray(((rgb - mean) / std).transpose(2, 0, 1))
        self.cuda.copy(self.device_input, ctypes.c_void_p(tensor.ctypes.data),
                       tensor.nbytes, 1, self.stream)
        if not self.context.execute_async_v2(self.buffers, self.stream.value):
            raise RuntimeError("TensorRT depth inference failed")
        self.cuda.copy(ctypes.c_void_p(self.depth.ctypes.data), self.device_output,
                       self.depth.nbytes, 2, self.stream)
        self.cuda.synchronize(self.stream)
        return self.depth[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    engine = DepthEngine(args.engine)

    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def do_POST(self):
            if self.path != "/depth":
                self.send_error(404)
                return
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2_000_000:
                self.send_error(400, "Expected a JPEG frame")
                return
            jpeg = np.frombuffer(self.rfile.read(size), dtype=np.uint8)
            image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            if image is None:
                self.send_error(400, "Invalid JPEG")
                return
            depth = engine.infer(image)
            ok, png = cv2.imencode(".png", np.rint(depth * 1000).astype(np.uint16))
            if not ok:
                self.send_error(500, "Depth encoding failed")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(png.nbytes))
            self.end_headers()
            self.wfile.write(png.tobytes())

    with HTTPServer((args.host, args.port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
