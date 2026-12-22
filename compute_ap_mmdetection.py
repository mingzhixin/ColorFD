#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute AP@IoU for a specified class on a YOLO-format dataset (one image <-> one label txt),
with OPTIONAL "target subset" evaluation by (image_id : obj_ids).

Target subset file format (one line per image):
  00162:0
  01150:0,1,2
  00179:all
  13304:none
- Left side is image_id (filename stem, without extension)
- Matching prefers the full stem, then the first five leading digits.
  Example: 00075-iter100-ratio0.15-mul3_output.png -> 00075.
  Label lookup prefers the first five digits (00075.txt), then the full stem.
  Label filenames and contents are unchanged.
  AP keeps separate records for each full image name, including attack variants.
- Right side is either:
    - "all"  -> all GT objects of target_class in that image participate
    - "none" -> skip this image entirely (no GT counted, no detections evaluated)
    - comma-separated integers -> only those GT object indices participate

Notes on "obj_id" / "目标编号":
- Here we define obj_id as the index among GT objects of `target_class` in that image AFTER class filtering,
  in the same order they appear in the label txt (0-based).
- If you want obj_id to be the raw line index in the label file (before class filtering), adjust accordingly.

Evaluation semantics when a subset is provided:
- Only images appearing in the subset file are evaluated.
- Only selected GT targets contribute to recall (denominator).
- Detections are matched (TP) only against selected GTs.
- Detections that do NOT match any selected GT but DO overlap an "ignored GT"
  (i.e., target_class GTs that are not selected) with IoU>=iou_thres are IGNORED
  (neither TP nor FP). This prevents penalizing detections on un-evaluated targets.

Assumptions:
- Images are resized to fixed square size (default 800x800), matching label normalization.

Ground-truth labels (YOLO txt):
  cls x_center y_center w h   (normalized)

Predictions:
  Ultralytics YOLO -> boxes.xyxy (pixels), boxes.conf, boxes.cls

AP computation:
- Greedy 1-to-1 matching at IoU >= --iou_thres
- VOC integral AP (precision envelope)

Example:
  python compute_ap_with_target_filter.py \
    --weights yolov5lu_best.pt \
    --images_dir result_images/value0.85_16_0.3_expand1.0 \
    --labels_dir data/samples_labels \
    --target_class 2 \
    --conf 0.3 \
    --iou_thres 0.5 \
    --targets_txt twin-engine_jet_aircraft.txt
"""
import os
import re
import cv2
import torch
import argparse
from typing import Dict, List, Tuple, Optional, Set, Union

import numpy as np
from tqdm import tqdm
from mmdetection import FasterRCNNDetector


def yolo_xywhn_to_xyxy_abs(xc: float, yc: float, w: float, h: float, img_w: int, img_h: int) -> List[float]:
    x_c = xc * img_w
    y_c = yc * img_h
    bw = w * img_w
    bh = h * img_h
    return [x_c - bw / 2.0, y_c - bh / 2.0, x_c + bw / 2.0, y_c + bh / 2.0]


def compute_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def voc_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return float(ap)


def parse_targets_txt(path: str) -> Dict[str, Union[str, Set[int]]]:
    mapping: Dict[str, Union[str, Set[int]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            left, right = line.split(":", 1)
            image_id = left.strip()
            rhs = right.strip().lower()
            if rhs == "all":
                mapping[image_id] = "all"
                continue
            if rhs in {"none", "null", "nil", "no", "n/a"}:
                mapping[image_id] = "none"
                continue
            parts = [p.strip() for p in rhs.split(",") if p.strip()]
            ids: Set[int] = set()
            ok = True
            for p in parts:
                if not re.fullmatch(r"-?\d+", p):
                    ok = False
                    break
                ids.add(int(p))
            if ok:
                mapping[image_id] = ids
    return mapping


def read_all_gt_boxes_for_class(label_path: str, target_class: int, img_w: int, img_h: int) -> List[np.ndarray]:
    gts: List[np.ndarray] = []
    if not os.path.exists(label_path):
        return gts
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            if cls != target_class:
                continue
            xc, yc, w, h = map(float, parts[1:5])
            gts.append(np.array(yolo_xywhn_to_xyxy_abs(xc, yc, w, h, img_w, img_h), dtype=float))
    return gts


def list_images(images_dir: str) -> List[str]:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

    return sorted([
        f for f in os.listdir(images_dir)
        if (
            f.lower().endswith(exts)
            and not os.path.splitext(f)[0].lower().endswith("_with_box")
        )
    ])


def image_id_candidates(image_file: str) -> List[str]:
    """Full filename stem first, then its leading five-digit original ID."""
    stem = os.path.splitext(os.path.basename(image_file))[0]
    prefix = re.match(r"^[0-9]{5}", stem)
    if prefix is not None and prefix.group(0) != stem:
        return [stem, prefix.group(0)]
    return [stem]


def resolve_target_id(image_file: str, targets_map: Dict[str, Union[str, Set[int]]]) -> Optional[str]:
    """Use an exact ID when available; otherwise match the first five digits."""
    return next((candidate for candidate in image_id_candidates(image_file)
                 if candidate in targets_map), None)


def resolve_label_path(image_file: str, labels_dir: str) -> str:
    """Prefer the leading five-digit-ID label; retain full-stem compatibility."""
    candidates = list(reversed(image_id_candidates(image_file)))
    for candidate in candidates:
        label_path = os.path.join(labels_dir, f"{candidate}.txt")
        if os.path.isfile(label_path):
            return label_path
    # Keep the previous missing-label behavior in read_all_gt_boxes_for_class.
    return os.path.join(labels_dir, f"{candidates[0]}.txt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="epoch_25.pth")
    parser.add_argument("--config", type=str, default="mmdetection/configs/faster_rcnn/faster-rcnn_r101_fpn_1x_dior.py")
    parser.add_argument("--images_dir", type=str, default="D:\Physical_Attack\AP-PA\patch_applier/new_results\ship\eval/fasterrcnn/images")
    parser.add_argument("--labels_dir", type=str, default="data/ship/eval/labels")
    parser.add_argument("--target_class", type=int, default=13)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--conf_thres", type=float, default=0.3, help="confidence threshold for collecting predictions")
    parser.add_argument("--iou_thres", type=float, default=0.5, help="IoU threshold for TP/FP matching")
    parser.add_argument("--max_det", type=int, default=300)
    parser.add_argument("--targets_txt", type=str, default="data/ship/eval/small_workboat_extra.txt",
                        help="Optional: target subset txt (image_id:obj_ids). If set, only listed images are evaluated.")
    args = parser.parse_args()
    # args.images_dir = "D:/Digital_Attack/ColorFD结果记录/超参实验结果/ratio/fasterrcnn/baseline_ratio0.14"
    # "D:/Physical_Attack/AP-PA-main/patch_applier/yolov5lu_patch150_120_0.5_0.5_iou0.3"
    # "D:/Digital_Attack/Bbox-Att-Detector-main/plane_attack_100/kron_multi_fitness_adap_scale"
    # "E:/BADEI-main/patch_applier/yolov5lu_size300_100_0.11_0.11_conf0.3_iou0.3"

    model = FasterRCNNDetector(config_path=args.config, checkpoint_path=args.weights, score_thr=args.conf_thres,device=args.device)

    targets_map: Optional[Dict[str, Union[str, Set[int]]]] = None
    if args.targets_txt:
        if not os.path.exists(args.targets_txt):
            raise FileNotFoundError(f"--targets_txt not found: {args.targets_txt}")
        targets_map = parse_targets_txt(args.targets_txt)

    image_files = list_images(args.images_dir)
    if len(image_files) == 0:
        raise FileNotFoundError(f"No images found in: {args.images_dir}")

    target_ids = {}
    if targets_map is not None:
        # Resolve once so image filtering and object selection use the same rule.
        target_ids = {filename: resolve_target_id(filename, targets_map) for filename in image_files}
        image_files = [filename for filename in image_files
                       if target_ids[filename] is not None
                       and targets_map[target_ids[filename]] != "none"]
        if len(image_files) == 0:
            raise RuntimeError("No images matched the provided --targets_txt mapping (after excluding \"none\").")
    detections: List[Tuple[float, str, np.ndarray]] = []
    eval_gt_boxes: Dict[str, List[np.ndarray]] = {}
    ignore_gt_boxes: Dict[str, List[np.ndarray]] = {}
    gt_matched: Dict[str, np.ndarray] = {}
    total_gts = 0

    for image_file in tqdm(image_files, desc="Collecting GT & predictions"):
        image_id, _ = os.path.splitext(image_file)
        img_path = os.path.join(args.images_dir, image_file)
        label_path = resolve_label_path(image_file, args.labels_dir)

        all_gts = read_all_gt_boxes_for_class(label_path, args.target_class, args.imgsz, args.imgsz)

        sel: Union[str, Set[int]] = "all"
        if targets_map is not None:
            sel = targets_map[target_ids[image_file]]

        if sel == "none":
            # Explicitly skip this image: it participates in neither GT counting nor detection matching.
            continue
        if sel == "all":
            eval_list = all_gts
            ign_list = []
        else:
            eval_list = [gt for idx, gt in enumerate(all_gts) if idx in sel]
            ign_list = [gt for idx, gt in enumerate(all_gts) if idx not in sel]

        eval_gt_boxes[image_id] = eval_list
        ignore_gt_boxes[image_id] = ign_list
        gt_matched[image_id] = np.zeros(len(eval_list), dtype=bool)
        total_gts += len(eval_list)

        results=model.detect(img_path, args.conf_thres)

        boxes = results["bboxes"].astype(int)
        confs = results["scores"]
        clss = results["labels"].astype(int)

        if boxes is None or len(boxes) == 0:
            continue

        for box, conf, cls in zip(boxes, confs, clss):
            if cls != args.target_class:
                continue
            detections.append((float(conf), image_id, box))

    if total_gts == 0:
        print(f"[WARN] No selected GT objects of class={args.target_class} found. AP undefined (set to 0).")
        print(f"AP@{args.iou_thres:.2f} for class {args.target_class} = 0.0000")
        return

    detections.sort(key=lambda x: x[0], reverse=True)

    tp = np.zeros(len(detections), dtype=float)
    fp = np.zeros(len(detections), dtype=float)
    ig = np.zeros(len(detections), dtype=bool)

    for i, (_, image_id, det_box) in enumerate(tqdm(detections, desc="Matching detections")):
        gts = eval_gt_boxes.get(image_id, [])
        matched = gt_matched.get(image_id, np.zeros(0, dtype=bool))

        # try match evaluable GTs
        best_iou = -1.0
        best_j = -1
        if len(gts) > 0:
            for j, gt in enumerate(gts):
                if matched[j]:
                    continue
                iou = compute_iou_xyxy(det_box, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j

        if best_iou >= args.iou_thres and best_j >= 0:
            tp[i] = 1.0
            matched[best_j] = True
            continue

        # not matched -> ignore if overlaps ignored GTs
        ign_gts = ignore_gt_boxes.get(image_id, [])
        if len(ign_gts) > 0:
            best_ign = 0.0
            for gt in ign_gts:
                best_ign = max(best_ign, compute_iou_xyxy(det_box, gt))
            if best_ign >= args.iou_thres:
                ig[i] = True
                continue

        # otherwise FP (including images with zero evaluable GT)
        fp[i] = 1.0

    keep = ~ig
    tp_cum = np.cumsum(tp[keep])
    fp_cum = np.cumsum(fp[keep])
    rec = tp_cum / (total_gts + 1e-12)
    prec = tp_cum / (tp_cum + fp_cum + 1e-12)

    ap = voc_ap(rec, prec)

    print("\n====================")
    print(f"Images evaluated: {len(image_files)}")
    print(f"Class: {args.target_class}")
    print(f"Selected GT count: {total_gts}")
    print(f"Detections (class-filtered): {len(detections)} (ignored: {int(ig.sum())})")
    print(f"IoU threshold: {args.iou_thres:.2f}")
    if args.targets_txt:
        print(f"Targets subset: {args.targets_txt}")
    print(f"AP@{args.iou_thres:.2f} for class {args.target_class} = {ap:.4f}")
    print("====================\n")


if __name__ == "__main__":
    main()
