"""PDF417 barcode detection and masking for passport/ID OCR preprocessing.

Runs a fine-tuned YOLOX-Tiny ONNX model (`pdf417_yolox_tiny.onnx`) on CPU via
ONNX Runtime with zero PyTorch dependency. Designed to mask out PDF417 barcodes
before document alignment or MRZ detection so dense 2D barcodes do not trigger
false positives.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "pdf417_yolox_tiny.onnx"


@dataclass(frozen=True)
class Detection:
    """Axis-aligned bounding box in original image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
    """Standard greedy Non-Maximum Suppression over `(N, 4)` xyxy boxes."""
    if len(boxes) == 0:
        return []

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[idx], x1[order[1:]])
        yy1 = np.maximum(y1[idx], y1[order[1:]])
        xx2 = np.minimum(x2[idx], x2[order[1:]])
        yy2 = np.minimum(y2[idx], y2[order[1:]])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[order[1:]] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)

        order = order[1:][iou <= iou_threshold]

    return keep


class PDF417Guard:
    """Detect and mask PDF417 barcodes using a YOLOX-Tiny ONNX model."""

    _STRIDES = (8, 16, 32)

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        conf_threshold: float = 0.80,
        nms_threshold: float = 0.45,
        input_size: tuple[int, int] = (640, 640),
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size
        self.session = ort.InferenceSession(str(self.model_path), providers=list(providers))
        self.input_name = self.session.get_inputs()[0].name
        self._grids, self._strides_arr = self._build_grid(input_size)

    @classmethod
    def _build_grid(cls, input_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        grids = []
        expanded_strides = []
        for stride in cls._STRIDES:
            hsize = input_size[0] // stride
            wsize = input_size[1] // stride
            xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
            grid = np.stack((xv, yv), axis=2).reshape((-1, 2))
            grids.append(grid)
            expanded_strides.append(np.full((grid.shape[0], 1), stride, dtype=np.float32))
        return np.concatenate(grids, axis=0).astype(np.float32), np.concatenate(expanded_strides, axis=0)

    def _preprocess(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        h0, w0 = image_bgr.shape[:2]
        in_h, in_w = self.input_size
        ratio = min(in_h / h0, in_w / w0)

        padded = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        resized = cv2.resize(
            image_bgr,
            (int(w0 * ratio), int(h0 * ratio)),
            interpolation=cv2.INTER_LINEAR,
        )
        padded[: int(h0 * ratio), : int(w0 * ratio)] = resized
        chw = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32)
        return chw[None, :, :, :], ratio

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        """Return detected PDF417 barcode boxes in original image coordinates."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        h0, w0 = image_bgr.shape[:2]
        tensor, ratio = self._preprocess(image_bgr)
        outputs = self.session.run(None, {self.input_name: tensor})[0][0]

        decoded_xy = (outputs[:, :2] + self._grids) * self._strides_arr
        decoded_wh = np.exp(outputs[:, 2:4]) * self._strides_arr

        max_class_scores = np.max(outputs[:, 5:], axis=1)
        scores = outputs[:, 4] * max_class_scores

        keep_mask = scores > self.conf_threshold
        if not np.any(keep_mask):
            return []

        decoded_xy = decoded_xy[keep_mask]
        decoded_wh = decoded_wh[keep_mask]
        scores = scores[keep_mask]

        x1 = np.clip((decoded_xy[:, 0] - decoded_wh[:, 0] / 2.0) / ratio, 0, w0)
        y1 = np.clip((decoded_xy[:, 1] - decoded_wh[:, 1] / 2.0) / ratio, 0, h0)
        x2 = np.clip((decoded_xy[:, 0] + decoded_wh[:, 0] / 2.0) / ratio, 0, w0)
        y2 = np.clip((decoded_xy[:, 1] + decoded_wh[:, 1] / 2.0) / ratio, 0, h0)

        boxes = np.stack([x1, y1, x2, y2], axis=1)
        kept = nms(boxes, scores, iou_threshold=self.nms_threshold)
        return [
            Detection(
                x1=float(boxes[idx, 0]),
                y1=float(boxes[idx, 1]),
                x2=float(boxes[idx, 2]),
                y2=float(boxes[idx, 3]),
                confidence=float(scores[idx]),
            )
            for idx in kept
        ]

    def mask(
        self,
        image_bgr: np.ndarray,
        pad_px: int = 6,
        color: tuple[int, int, int] = (255, 255, 255),
    ) -> tuple[np.ndarray, list[Detection]]:
        """Detect PDF417 barcodes and fill them with `color` on a copy of `image_bgr`."""
        detections = self.detect(image_bgr)
        masked = image_bgr.copy()
        h0, w0 = masked.shape[:2]

        for det in detections:
            x1 = max(0, int(det.x1) - pad_px)
            y1 = max(0, int(det.y1) - pad_px)
            x2 = min(w0, int(det.x2) + pad_px)
            y2 = min(h0, int(det.y2) + pad_px)
            cv2.rectangle(masked, (x1, y1), (x2, y2), color, thickness=-1)

        return masked, detections


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect and mask PDF417 barcodes in passport images.")
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument("--output", default=None, help="Optional path to save masked image.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to YOLOX-Tiny ONNX model.")
    parser.add_argument("--conf", type=float, default=0.80, help="Confidence threshold (default: 0.80).")
    parser.add_argument("--pad", type=int, default=6, help="Mask padding in pixels (default: 6).")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    guard = PDF417Guard(model_path=args.model, conf_threshold=args.conf)
    masked, detections = guard.mask(img, pad_px=args.pad)

    print(f"Detected {len(detections)} PDF417 region(s):")
    for i, det in enumerate(detections, 1):
        print(f"  [{i}] box=({det.x1:.1f}, {det.y1:.1f}, {det.x2:.1f}, {det.y2:.1f}) conf={det.confidence:.3f}")

    if args.output:
        cv2.imwrite(args.output, masked)
        print(f"Saved masked image to {args.output}")


if __name__ == "__main__":
    main()
