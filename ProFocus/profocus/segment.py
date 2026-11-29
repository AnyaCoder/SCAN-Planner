"""Box-prompted SAM2 masks for the front-camera semantic map."""

from pathlib import Path

import cv2
import numpy as np

from .vision import normalized_box


class Sam2:
    def __init__(self, model_dir):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        directory = Path(model_dir)
        provider = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(
            str(directory / "vision_encoder_cpu.onnx"), options, providers=provider)
        self.decoder = ort.InferenceSession(
            str(directory / "prompt_encoder_mask_decoder_cpu.onnx"), options, providers=provider)

    def masks(self, image, objects):
        if not objects:
            return []
        size = 1024
        resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        rgb = (rgb - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        embeddings = self.encoder.run(None, {
            "pixel_values": np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]),
        })
        boxes = np.float32([normalized_box(item["box"]) for item in objects]) * size
        inputs = {f"image_embeddings.{i}": feature for i, feature in enumerate(embeddings)}
        inputs.update(input_boxes=boxes[None], input_points=np.empty((1, 1, 0, 2), np.float32),
                      input_labels=np.empty((1, 1, 0), np.int64))
        scores, logits = self.decoder.run(["iou_scores", "pred_masks"], inputs)
        best = scores[0].argmax(axis=1)
        return logits[0, np.arange(len(objects)), best] > 0
