#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute Target-level ASR (Attack Success Rate) for object detection,
with OPTIONAL "target subset" evaluation by (image_id : obj_ids).

ASR definition (target-level):
For each selected GT object of the target class:
- If in the (adversarial) image there exists NO detection box that:
    1) has the correct class (== target_class)
    2) IoU >= iou_thres with this GT object
    3) confidence >= conf_thres
  then this GT object is counted as a successful attack.

ASR = (# successfully attacked selected GT objects) / (total # selected GT objects)

Target subset file format (same as twin-engine_jet_aircraft.txt):
  00162:0
  01150:0,1,2
  00179:all
  13304:none
- Left side is image_id (filename stem, without extension)
- Matching prefers the full stem, then the first five leading digits.
  Example: 00075-iter100-ratio0.15-mul3_output.png -> 00075.
  Label lookup prefers the first five digits (00075.txt), then the full stem.
  Label filenames and contents are unchanged.
- Right side is either:
    - "all"  -> all GT objects of target_class in that image participate
    - comma-separated integers -> only those GT object indices participate
    - "none" -> this image is skipped (no targets evaluated)

IMPORTANT obj_id definition (matches your use case):
- obj_id is the index among GT objects of `target_class` in that image AFTER class filtering,
  in the same order they appear in the label txt (0-based).

Subset semantics (when --targets_txt is provided):
- Only images appearing in the subset file are evaluated.
- Only selected GT targets contribute to ASR.

Defaults:
- conf_thres = 0.3
- iou_thres = 0.3
"""
import os
import re
import argparse
from typing import Dict, List, Optional, Set, Union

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
            # Support lines like: 13304:none  (skip this image in evaluation)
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
            parts = line.strip().split()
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
    return sorted([f for f in os.listdir(images_dir) if f.lower().endswith(exts)])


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
    parser.add_argument("--iou_thres", type=float, default=0.3, help="IoU threshold for TP/FP matching")
    parser.add_argument("--max_det", type=int, default=300)
    parser.add_argument("--targets_txt", type=str, default="data/ship/eval/small_workboat_extra.txt",#"data/plane/eval/twin-engine_jet_aircraft_extra.txt",
                        help="Optional: target subset txt (image_id:obj_ids). If set, only listed images are evaluated.")
    args = parser.parse_args()
    # args.images_dir = "D:/Physical_Attack/BADEI-main/patch_applier/fasterrcnn_dlc_size300_100_0.11_0.11_conf0.3_iou0.3"
    # "D:/Digital_Attack/Bbox-Att-Detector-main/plane_attack_100/kron_multi_fitness_adap_scale"
    # "result_images/random_noise_common_value0.85_16_0.3_3+1/"
    model = FasterRCNNDetector(config_path=args.config, checkpoint_path=args.weights, score_thr=args.conf_thres,
                               device=args.device)

    targets_map: Optional[Dict[str, Union[str, Set[int]]]] = None
    if args.targets_txt:
        if not os.path.exists(args.targets_txt):
            raise FileNotFoundError(f"--targets_txt not found: {args.targets_txt}")
        targets_map = parse_targets_txt(args.targets_txt)

    image_files = list_images(args.images_dir)
    if len(image_files) == 0:
        raise FileNotFoundError(f"No images found in {args.images_dir}")

    target_ids = {}
    if targets_map is not None:
        # Resolve once so image filtering and object selection use the same rule.
        target_ids = {filename: resolve_target_id(filename, targets_map) for filename in image_files}
        image_files = [filename for filename in image_files
                       if target_ids[filename] is not None
                       and targets_map[target_ids[filename]] != "none"]
        if len(image_files) == 0:
            raise RuntimeError("No images matched the provided --targets_txt mapping.")

    total_targets = 0
    successful_attacks = 0

    for image_file in tqdm(image_files, desc="Evaluating ASR"):
        image_id, _ = os.path.splitext(image_file)
        img_path = os.path.join(args.images_dir, image_file)
        label_path = resolve_label_path(image_file, args.labels_dir)

        all_gts = read_all_gt_boxes_for_class(label_path, args.target_class, args.imgsz, args.imgsz)
        if len(all_gts) == 0:
            continue

        sel: Union[str, Set[int]] = "all"
        if targets_map is not None:
            sel = targets_map[target_ids[image_file]]
            if sel == "none":
                # Explicitly skip this image (no corresponding subtype targets)
                continue

        if sel == "all":
            gt_boxes = all_gts
        else:
            gt_boxes = [gt for idx, gt in enumerate(all_gts) if idx in sel]

        if len(gt_boxes) == 0:
            continue

        total_targets += len(gt_boxes)

        results = model.detect(img_path, args.conf_thres)

        det_boxes = results["bboxes"].astype(float)
        det_confs = results["scores"].astype(float)
        det_clss = results["labels"].astype(int)

        if det_boxes is None or len(det_boxes) == 0:
            successful_attacks += len(gt_boxes)
            continue

        for gt in gt_boxes:
            defended = False
            for box, conf, cls in zip(det_boxes, det_confs, det_clss):
                if cls != args.target_class:
                    continue
                if conf < args.conf_thres:
                    continue
                if compute_iou_xyxy(gt, box) >= args.iou_thres:
                    defended = True
                    break
            if not defended:
                successful_attacks += 1

    if total_targets == 0:
        print("[WARN] No selected GT objects of the target class found.")
        return

    asr = successful_attacks / total_targets

    print("\n====================")
    print(f"Target class: {args.target_class}")
    print(f"Images evaluated: {len(image_files)}")
    if args.targets_txt:
        print(f"Targets subset: {args.targets_txt}")
    print(f"Total selected GT targets: {total_targets}")
    print(f"Successfully attacked targets: {successful_attacks}")
    print(f"Conf threshold: {args.conf_thres}")
    print(f"IoU threshold: {args.iou_thres}")
    print(f"Target-level ASR: {asr:.4f}")
    print("====================\n")


if __name__ == "__main__":
    main()
