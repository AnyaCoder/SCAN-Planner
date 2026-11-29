"""Convert the SAM2.1 Tiny INT8 export for ONNX Runtime CPU kernels."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import numpy_helper


def convert(directory, name):
    model = onnx.load(directory / f"{name}_int8.onnx")
    initializers = {item.name: item for item in model.graph.initializer}
    converted = set()
    for node in model.graph.node:
        if node.op_type != "ConvInteger":
            continue
        for key in (node.input[1], node.input[3]):
            if key in converted:
                continue
            tensor = initializers[key]
            values = numpy_helper.to_array(tensor)
            if values.dtype != np.int8:
                continue
            unsigned = (values.astype(np.int16) + 128).astype(np.uint8)
            tensor.CopyFrom(numpy_helper.from_array(unsigned, key))
            converted.add(key)
    with TemporaryDirectory(dir=directory) as temp:
        output = Path(temp) / f"{name}_cpu.onnx"
        onnx.save_model(model, output, save_as_external_data=True, location=output.name + "_data")
        onnx.checker.check_model(str(output))
        for asset in sorted(output.parent.iterdir(), key=lambda path: path.suffix == ".onnx"):
            asset.replace(directory / asset.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for name in ("vision_encoder", "prompt_encoder_mask_decoder"):
        convert(args.directory, name)


if __name__ == "__main__":
    main()
