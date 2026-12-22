"""Normalize backend outputs once: one (N, 6) array per input image.

Columns are x1, y1, x2, y2, confidence, class. Empty detections are (0, 6).
Backend imports are deferred, so editing configs and CPU tests need no models.
"""

import numpy as np
import torch


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _check_batch(results, images):
    if len(results) != len(images):
        raise ValueError(f"detector returned {len(results)} results for {len(images)} images")
    return results


class YOLODetector:
    def __init__(self, cfg, model=None):
        if model is None:
            from ultralytics import YOLO
            model = YOLO(cfg.weights_path).to(cfg.device)
        self.model = model

    @torch.no_grad()
    def predict(self, images, image_size, confidence):
        raw = self.model.predict(images, imgsz=image_size, conf=confidence, verbose=False)
        results = []
        for result in raw:
            if result.boxes is None or len(result.boxes) == 0:
                results.append(np.empty((0, 6), dtype=np.float32))
            else:
                results.append(_numpy(result.boxes.data)[:, :6])
        return _check_batch(results, images)


class MMDetectionDetector:
    def __init__(self, cfg, model=None):
        if model is None:
            from mmdetection import FasterRCNNDetector
            model = FasterRCNNDetector(config_path=cfg.detector_config,
                                       checkpoint_path=cfg.weights_path,
                                       score_thr=cfg.conf_thres, device=cfg.device)
        self.model = model

    @torch.no_grad()
    def predict(self, images, image_size, confidence):
        raw = self.model.get_predictions(images, [image_size, image_size], confidence)
        if isinstance(raw, dict):
            raw = [raw]
        results = []
        for result in raw:
            boxes = result["bboxes"]
            if boxes is None or len(boxes) == 0:
                results.append(np.empty((0, 6), dtype=np.float32))
            else:
                results.append(np.concatenate((
                    _numpy(boxes), _numpy(result["scores"]).reshape(-1, 1),
                    _numpy(result["labels"]).reshape(-1, 1)), axis=1))
        return _check_batch(results, images)


def load_detector(cfg):
    if cfg.detector == "yolo":
        return YOLODetector(cfg)
    if cfg.detector == "fasterrcnn":
        return MMDetectionDetector(cfg)
    raise ValueError(f"unknown detector: {cfg.detector}")
