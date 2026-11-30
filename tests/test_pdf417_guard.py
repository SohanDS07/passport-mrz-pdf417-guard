import numpy as np
import pytest

from pdf417_guard import DEFAULT_MODEL_PATH, Detection, PDF417Guard, nms


def test_nms_suppresses_overlapping_boxes():
    boxes = np.array(
        [
            [10.0, 10.0, 100.0, 50.0],
            [12.0, 12.0, 102.0, 52.0],  # high overlap with box 0
            [200.0, 200.0, 300.0, 250.0],  # separate box
        ],
        dtype=np.float32,
    )
    scores = np.array([0.95, 0.85, 0.90], dtype=np.float32)

    kept = nms(boxes, scores, iou_threshold=0.45)
    assert kept == [0, 2]


def test_nms_handles_empty_input():
    boxes = np.empty((0, 4), dtype=np.float32)
    scores = np.empty((0,), dtype=np.float32)
    assert nms(boxes, scores) == []


def test_missing_model_raises():
    with pytest.raises(FileNotFoundError):
        PDF417Guard(model_path="nonexistent_model.onnx")


def test_onnx_inference_and_mask_on_blank_image():
    guard = PDF417Guard(model_path=DEFAULT_MODEL_PATH, conf_threshold=0.80)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    masked, detections = guard.mask(blank)

    assert masked.shape == blank.shape
    assert detections == []


def test_mask_paints_detected_region(monkeypatch):
    guard = PDF417Guard(model_path=DEFAULT_MODEL_PATH)
    monkeypatch.setattr(
        guard,
        "detect",
        lambda _img: [Detection(x1=20.0, y1=30.0, x2=120.0, y2=70.0, confidence=0.92)],
    )

    img = np.zeros((200, 200, 3), dtype=np.uint8)
    masked, detections = guard.mask(img, pad_px=5, color=(255, 255, 255))

    assert len(detections) == 1
    assert np.all(masked[30:70, 20:120] == 255)
    assert np.all(masked[0:10, 0:10] == 0)
    assert np.all(img == 0)  # original image is not mutated


def test_detect_rejects_empty_and_none_images():
    guard = PDF417Guard(model_path=DEFAULT_MODEL_PATH)
    with pytest.raises(ValueError, match="empty"):
        guard.detect(None)
    with pytest.raises(ValueError, match="empty"):
        guard.detect(np.empty((0, 0, 3), dtype=np.uint8))


def test_preprocess_letterbox_preserves_aspect_ratio():
    guard = PDF417Guard(model_path=DEFAULT_MODEL_PATH)
    wide_img = np.full((320, 1280, 3), 50, dtype=np.uint8)
    tensor, ratio = guard._preprocess(wide_img)

    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert ratio == pytest.approx(0.5)
    # Bottom half should be letterbox-padded with 114.0
    assert np.all(tensor[0, :, 160:, :] == 114.0)
