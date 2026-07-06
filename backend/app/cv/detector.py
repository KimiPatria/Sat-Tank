"""Frozen tank detector — inference only.

The backend never trains: training/ produces models/tank_detector.onnx offline
(YOLO11n on 4x-upsampled chips) and this module just runs it via onnxruntime.
If no model file exists yet, detection is reported as unavailable and the
system falls back to the OSM tank registry — the live demo works either way.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

from app.config import get_settings

UPSAMPLE = 4  # must match training/build_dataset.py
IMG_SIZE = 640
CONF_THRESHOLD = 0.30
IOU_THRESHOLD = 0.45
TILE_OVERLAP = 128


@dataclass
class DetectedBox:
    x: float  # chip-pixel coords (top-left)
    y: float
    w: float
    h: float
    confidence: float


class DetectorUnavailable(RuntimeError):
    pass


@lru_cache
def _load_session():
    import onnxruntime as ort

    path = get_settings().detector_onnx_path
    if not path.exists():
        raise DetectorUnavailable(
            f"no trained model at {path}; run the offline training pipeline "
            "(training/) to produce it. Falling back to the OSM registry."
        )
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def _run_tile(sess, tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """YOLO ONNX export: input (1,3,S,S) 0..1, output (1, 4+nc, N)."""
    inp = tile.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0]  # (4+nc, N)
    cxcywh, scores = out[:4].T, out[4:].max(axis=0)
    mask = scores >= CONF_THRESHOLD
    cxcywh, scores = cxcywh[mask], scores[mask]
    xyxy = np.column_stack(
        [
            cxcywh[:, 0] - cxcywh[:, 2] / 2,
            cxcywh[:, 1] - cxcywh[:, 3] / 2,
            cxcywh[:, 0] + cxcywh[:, 2] / 2,
            cxcywh[:, 1] + cxcywh[:, 3] / 2,
        ]
    )
    return xyxy, scores


def detect_tanks_in_chip(rgb_u8: np.ndarray) -> list[DetectedBox]:
    """Tile the 4x-upsampled chip into 640px windows, detect, merge with NMS,
    return boxes in original chip-pixel coordinates."""
    sess = _load_session()
    big = np.asarray(
        Image.fromarray(rgb_u8).resize(
            (rgb_u8.shape[1] * UPSAMPLE, rgb_u8.shape[0] * UPSAMPLE), Image.BICUBIC
        )
    )
    H, W = big.shape[:2]
    step = IMG_SIZE - TILE_OVERLAP
    all_boxes, all_scores = [], []
    for ty in range(0, max(H - TILE_OVERLAP, 1), step):
        for tx in range(0, max(W - TILE_OVERLAP, 1), step):
            tile = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            sub = big[ty : ty + IMG_SIZE, tx : tx + IMG_SIZE]
            tile[: sub.shape[0], : sub.shape[1]] = sub
            xyxy, scores = _run_tile(sess, tile)
            if len(xyxy):
                xyxy[:, [0, 2]] += tx
                xyxy[:, [1, 3]] += ty
                all_boxes.append(xyxy)
                all_scores.append(scores)
    if not all_boxes:
        return []
    boxes = np.vstack(all_boxes)
    scores = np.concatenate(all_scores)
    keep = _nms(boxes, scores, IOU_THRESHOLD)
    return [
        DetectedBox(
            x=float(boxes[i, 0] / UPSAMPLE),
            y=float(boxes[i, 1] / UPSAMPLE),
            w=float((boxes[i, 2] - boxes[i, 0]) / UPSAMPLE),
            h=float((boxes[i, 3] - boxes[i, 1]) / UPSAMPLE),
            confidence=float(scores[i]),
        )
        for i in keep
    ]


def detector_available() -> bool:
    return get_settings().detector_onnx_path.exists()
