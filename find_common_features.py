#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
find_common_features_1.py (standalone)

obj_id 是 YOLO 中目标类别过滤后的原始序号；尺寸/子类别过滤不改变编号。
angles 支持只保存目标子类的稀疏编号，文件列格式保持不变。

软绑定版本（方案A）：
- key_bbox 标注每行包含 obj_id：
    obj_id, x1, y1, x2, y2
- 每个 obj 的 key_bbox 数量可变（2/3/4...）。
- 若某个 obj 没有任何 key_bbox：该 obj 直接跳过，不计入 cnt。

你提供的最新 key_bbox 示例符合该格式。  # e.g. "0, 266, 270, 306, 310"  fileciteturn1file0

目录约定（与原脚本一致）：
  images_dir   = data/samples
  obj_bbox_dir = data/labels        (YOLO: cls cx cy w h)
  key_bbox_dir = data/keyregions    (obj_id, x1, y1, x2, y2)
  angles_dir   = data/angles        (obj_id hx hy tx ty)
输出：
  result/ 下的单体热图叠加图、共性热图与叠加图、以及 common_heat_avg.npy
"""

import argparse
import os
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np


# -----------------------
# Config & Data Classes
# -----------------------

@dataclass(frozen=True)
class HeatmapConfig:
    img_w: int = 800
    img_h: int = 800
    heatmap_size: int = 256
    blur_sigma: float = 6.0
    overlay_alpha: float = 0.1
    target_classes: Tuple[int, ...] = (2,)
    expand_px: int = 10
    max_rel_wh: float = 0.18


@dataclass
class ObjectAnn:
    obj_bbox: List[float]                 # [x1,y1,x2,y2] full image
    key_bboxes: List[List[float]]         # variable length
    key_obbs: List[np.ndarray]            # variable length
    angle_rad: float
    angle_deg: float
    head_xy: Tuple[float, float]  # (hx, hy) in full image coords
    tail_xy: Tuple[float, float]  # (tx, ty) in full image coords
    obj_id: int                 # original class-filtered ID, before size filtering


@dataclass
class SampleAnn:
    image_id: str
    objects: List[ObjectAnn]


# -----------------------
# I/O: read annotations
# -----------------------

def read_yolo_bboxes_with_ids_from_txt(txt_path: str, img_w: int, img_h: int,
                                      cfg: HeatmapConfig) -> Dict[int, List[float]]:
    """YOLO -> {原始 obj_id: 像素 xyxy}，先编号，再尺寸过滤/expand。"""
    bboxes: Dict[int, List[float]] = {}
    target_classes = set(cfg.target_classes)
    next_obj_id = 0
    with open(txt_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                raise ValueError(f"Invalid YOLO bbox in {txt_path}: {line}")

            cls_id = int(float(parts[0]))
            if cls_id not in target_classes:
                continue

            obj_id = next_obj_id
            next_obj_id += 1
            cx, cy, w, h = map(float, parts[1:5])
            if not np.isfinite([cx, cy, w, h]).all() or w <= 0 or h <= 0:
                raise ValueError(f"Invalid YOLO coordinates in {txt_path}: {line}")

            if w > cfg.max_rel_wh or h > cfg.max_rel_wh:
                continue

            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h

            x1 = max(x1 - cfg.expand_px, 0)
            y1 = max(y1 - cfg.expand_px, 0)
            x2 = min(x2 + cfg.expand_px, img_w)
            y2 = min(y2 + cfg.expand_px, img_h)

            bboxes[obj_id] = [x1, y1, x2, y2]

    return bboxes


def read_yolo_bboxes_from_txt(txt_path: str, img_w: int, img_h: int,
                             cfg: HeatmapConfig) -> List[List[float]]:
    """保留旧的仅 bbox 接口；需要关联 obj_id 时使用带 IDs 的读取函数。"""
    return list(read_yolo_bboxes_with_ids_from_txt(txt_path, img_w, img_h, cfg).values())


def read_key_bboxes_grouped_from_txt(txt_path: str) -> Dict[int, List[List[float]]]:
    """
    读取 key_bbox（每行带 obj_id）并按 obj_id 分组。
    支持逗号或空格分隔：
      obj_id, x1, y1, x2, y2
      obj_id x1 y1 x2 y2
    """
    groups: Dict[int, List[List[float]]] = {}
    with open(txt_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            line = line.replace(",", " ")
            parts = line.split()
            if len(parts) < 5:
                raise ValueError(f"Invalid key bbox in {txt_path}: {line}")

            obj_id = int(float(parts[0]))
            x1, y1, x2, y2 = map(float, parts[1:5])
            groups.setdefault(obj_id, []).append([x1, y1, x2, y2])
    return groups


def read_angles_from_txt(txt_path: str) -> Dict[int, Dict[str, float]]:
    """
    每行: obj_id head_x head_y tail_x tail_y  (全图像素坐标)
    返回 dict[obj_id] = {
        "theta": 弧度,
        "hx":..., "hy":..., "tx":..., "ty":...
    }
    """
    angles: Dict[int, Dict[str, float]] = {}
    with open(txt_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Invalid angle line: {line}")

            obj_id = int(parts[0])
            hx, hy, tx, ty = map(float, parts[1:])
            if obj_id < 0 or obj_id in angles:
                raise ValueError(f"{txt_path}: negative/duplicate angle obj_id {obj_id}")
            if not np.isfinite([hx, hy, tx, ty]).all() or (hx == tx and hy == ty):
                raise ValueError(f"{txt_path}: invalid head/tail coordinates for obj {obj_id}")

            dy = -(hy - ty)
            dx = hx - tx
            theta = float(np.arctan2(dy, dx))

            angles[obj_id] = {"theta": theta, "hx": hx, "hy": hy, "tx": tx, "ty": ty}

    return angles



def read_subtype_whitelist_with_all(txt_path):
    """
    txt 格式（每行）:
      image_id:all
      image_id:0,1,2
      image_id:none          # 表示该图像没有对应细分类别目标（整张图跳过）

    返回:
      dict[image_id] = "all" / "none" / set(obj_id)
    """
    whitelist = {}

    with open(txt_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            if ":" not in line:
                raise ValueError(f"Invalid whitelist line (missing ':'): {line}")

            image_id, rhs = line.split(":", 1)
            image_id = image_id.strip()
            rhs = rhs.strip().lower()
            if not image_id or image_id in whitelist:
                raise ValueError(f"{txt_path}: empty/duplicate image_id {image_id!r}")

            # 允许中文逗号
            rhs = rhs.replace("，", ",")

            if rhs == "all":
                whitelist[image_id] = "all"
            elif rhs in ("none", "null", "nil", "no", "n/a"):
                whitelist[image_id] = "none"
            else:
                # 允许 "0,1,2" 或 "0 1 2"
                ids = set(int(x) for x in rhs.replace(",", " ").split())
                if any(i < 0 for i in ids):
                    raise ValueError(f"{txt_path}: negative whitelist obj_id for {image_id}")
                whitelist[image_id] = ids

    return whitelist


def select_bboxes_by_subtype(image_id, obj_bboxes, subtype_whitelist=None):
    """按图片 ID 精确匹配和原始飞机 ID 筛选，保留稀疏编号。"""
    if subtype_whitelist is None:
        return obj_bboxes
    rule = subtype_whitelist.get(image_id, "none")
    if rule == "none":
        return {}
    if rule == "all":
        return obj_bboxes
    return {obj_id: box for obj_id, box in obj_bboxes.items() if obj_id in rule}


def rad2deg(theta: float) -> float:
    return float(theta) * 180.0 / np.pi


def bbox_to_obb(bbox_xyxy: List[float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox_xyxy
    return np.array([[x1, y1],
                     [x2, y1],
                     [x2, y2],
                     [x1, y2]], dtype=np.float32)


def load_dataset(obj_bbox_dir, key_bbox_dir, angles_dir, cfg, subtype_whitelist=None) -> List[SampleAnn]:
    """有白名单时校验参与统计目标的角度；无白名单时以 angles 作为目标集合。"""

    obj_files = {os.path.splitext(f)[0]: f for f in os.listdir(obj_bbox_dir) if f.endswith(".txt")}
    key_files = {os.path.splitext(f)[0]: f for f in os.listdir(key_bbox_dir) if f.endswith(".txt")}

    common_ids = sorted(set(obj_files) & set(key_files))
    if not common_ids:
        raise RuntimeError("No matching bbox txt files between obj_bbox_dir and key_bbox_dir.")

    dataset: List[SampleAnn] = []
    for image_id in common_ids:
        if subtype_whitelist is not None and image_id not in subtype_whitelist:
            continue
        if subtype_whitelist is not None and subtype_whitelist.get(image_id) == "none":
            continue
        obj_path = os.path.join(obj_bbox_dir, obj_files[image_id])
        key_path = os.path.join(key_bbox_dir, key_files[image_id])
        angle_path = os.path.join(angles_dir, f"{image_id}.txt")
        obj_bboxes = read_yolo_bboxes_with_ids_from_txt(obj_path, cfg.img_w, cfg.img_h, cfg)
        obj_bboxes = select_bboxes_by_subtype(image_id, obj_bboxes, subtype_whitelist)
        if not obj_bboxes:
            continue
        key_groups = read_key_bboxes_grouped_from_txt(key_path)
        # 无关键区域的目标不参与统计，也不需要角度。
        obj_bboxes = {oid: box for oid, box in obj_bboxes.items() if key_groups.get(oid)}
        if not obj_bboxes:
            continue
        if not os.path.exists(angle_path):
            if subtype_whitelist is not None:
                raise FileNotFoundError(angle_path)
            continue
        angles = read_angles_from_txt(angle_path)

        objects: List[ObjectAnn] = []
        for obj_id, obj_bbox in obj_bboxes.items():
            if obj_id not in angles:
                if subtype_whitelist is not None:
                    raise KeyError(f"{image_id}: missing angle for selected obj {obj_id}")
                continue

            keys = key_groups[obj_id]
            key_obbs = [bbox_to_obb(k) for k in keys]
            ang_info = angles[obj_id]
            ang = ang_info["theta"]
            objects.append(ObjectAnn(
                obj_id=obj_id,
                obj_bbox=obj_bbox,
                key_bboxes=keys,
                key_obbs=key_obbs,
                angle_rad=ang,
                angle_deg=rad2deg(ang),
                head_xy=(ang_info["hx"], ang_info["hy"]),
                tail_xy=(ang_info["tx"], ang_info["ty"]),
            ))

        if objects:
            dataset.append(SampleAnn(image_id=image_id, objects=objects))

    return dataset


# -----------------------
# Geometry / transform
# -----------------------

def crop_obj_image(img: np.ndarray, bbox: List[float]):
    x1, y1, x2, y2 = map(int, bbox)
    crop = img[y1:y2, x1:x2].copy()
    return crop, (x1, y1)


def shift_points(pts: np.ndarray, ox: float, oy: float):
    out = pts.copy()
    out[:, 0] -= ox
    out[:, 1] -= oy
    return out


def _apply_affine(points: np.ndarray, M: np.ndarray) -> np.ndarray:
    ones = np.ones((points.shape[0], 1), dtype=np.float32)
    pts_h = np.hstack([points.astype(np.float32), ones])
    return (pts_h @ M.T).astype(np.float32)

# # 非扩展画布
# def rotate_obj_crop(img: np.ndarray, obbs: List[np.ndarray], angle_rad: float):
#     h, w = img.shape[:2]
#     cx, cy = w * 0.5, h * 0.5
#     angle_deg = -angle_rad * 180.0 / np.pi  # 保持你原脚本的符号约定
#     M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
#
#     rotated_img = cv2.warpAffine(
#         img, M, (w, h),
#         flags=cv2.INTER_LINEAR,
#         borderMode=cv2.BORDER_CONSTANT,
#         borderValue=(0, 0, 0)
#     )
#     rotated_obbs = [_apply_affine(obb, M) for obb in obbs]
#     return rotated_img, rotated_obbs

# 扩展画布
def rotate_obj_crop(img: np.ndarray, obbs: List[np.ndarray], angle_rad: float):
    h, w = img.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    angle_deg = -angle_rad * 180.0 / np.pi

    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)

    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    corners_rot = _apply_affine(corners, M)
    x_min, y_min = corners_rot[:, 0].min(), corners_rot[:, 1].min()
    x_max, y_max = corners_rot[:, 0].max(), corners_rot[:, 1].max()
    new_w = int(np.ceil(x_max - x_min))
    new_h = int(np.ceil(y_max - y_min))

    M[0, 2] -= x_min
    M[1, 2] -= y_min

    rotated_img = cv2.warpAffine(
        img, M, (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )
    rotated_obbs = [_apply_affine(obb, M) for obb in obbs]

    return rotated_img, rotated_obbs, M


def translate_img_and_obbs(img: np.ndarray, obbs: List[np.ndarray], dx: float, dy: float):
    h, w = img.shape[:2]
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    img_t = cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )
    obbs_t = [_apply_affine(obb, M) for obb in obbs]
    return img_t, obbs_t


def resize_and_pad(img: np.ndarray, obbs: List[np.ndarray], target_size: int):
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    img_rs = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    obbs_rs = [obb * scale for obb in obbs]

    pad_x = target_size - new_w
    pad_y = target_size - new_h
    pad_left = pad_x // 2
    pad_top = pad_y // 2

    img_pad = cv2.copyMakeBorder(
        img_rs, pad_top, pad_y - pad_top, pad_left, pad_x - pad_left,
        borderType=cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )

    obbs_pad = []
    for obb in obbs_rs:
        obb2 = obb.copy()
        obb2[:, 0] += pad_left
        obb2[:, 1] += pad_top
        obbs_pad.append(obb2)

    return img_pad, obbs_pad


# -----------------------
# Heatmap & Visualization
# -----------------------

def overlay_heatmap_on_image(img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.3):
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap, 0, 1))
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)


def obb_to_mask(obb: np.ndarray, mask_size: int):
    mask = np.zeros((mask_size, mask_size), dtype=np.float32)
    poly = np.round(obb).astype(np.int32)
    cv2.fillPoly(mask, [poly], 1.0)
    return mask


def obbs_to_region_heatmap(obbs: List[np.ndarray], heatmap_size: int, blur_sigma: float, mode: str = "sum"):
    """
    将多个 OBB 转成 heatmap。
    改动点：
      - 先构造 union_mask（所有关键区域并集，0/1）
      - 再对 heatmap 做 Gaussian blur
      - 最后 heatmap *= union_mask，把 blur 的外扩严格裁回关键区域内部
    """
    # raw heat（用于统计：sum/union）
    heat_raw = np.zeros((heatmap_size, heatmap_size), dtype=np.float32)
    union_mask = np.zeros((heatmap_size, heatmap_size), dtype=np.float32)

    for obb in obbs:
        mask = obb_to_mask(obb, heatmap_size)     # 0/1
        union_mask = np.maximum(union_mask, mask) # 并集 0/1

        if mode == "union":
            # union 模式：raw 也只保留并集
            heat_raw = union_mask
        else:
            # sum 模式：一个 obj 内多个关键部位会在 raw 上叠加（统计更像“覆盖密度”）
            heat_raw += mask

    # blur（会外扩）
    if blur_sigma > 0:
        heat_blur = cv2.GaussianBlur(heat_raw, ksize=(0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    else:
        heat_blur = heat_raw

    # 关键：把外扩裁回 union 内部
    heat = heat_blur * union_mask

    # 归一化（保持你原先风格：每个 obj 的 heatmap max=1）
    m = float(heat.max())
    if m > 0:
        heat /= m

    return heat


def enhance_heatmap_for_display(heat: np.ndarray, p_low: float = 70, p_high: float = 99, gamma: float = 0.8):
    h = heat.astype(np.float32).copy()
    lo = float(np.percentile(h, p_low))
    hi = float(np.percentile(h, p_high))
    if hi <= lo:
        out = np.clip(h, 0, 1)
    else:
        out = (h - lo) / (hi - lo + 1e-6)
        out = np.clip(out, 0, 1)
    out = np.power(out, gamma)
    return out


# -----------------------
# Core pipeline
# -----------------------


def align_object(img_bgr: np.ndarray, obj: ObjectAnn, cfg: HeatmapConfig):
    crop, (ox, oy) = crop_obj_image(img_bgr, obj.obj_bbox)
    local_obbs = [shift_points(obb, ox, oy) for obb in obj.key_obbs]

    hx, hy = obj.head_xy
    tx, ty = obj.tail_xy
    head_local = np.array([[hx - ox, hy - oy]], dtype=np.float32)
    tail_local = np.array([[tx - ox, ty - oy]], dtype=np.float32)

    rot_img, rot_obbs, M = rotate_obj_crop(crop, local_obbs, obj.angle_rad)

    head_rot = _apply_affine(head_local, M)[0]
    tail_rot = _apply_affine(tail_local, M)[0]
    anchor = tail_rot + 0.45 * (head_rot - tail_rot)
    h2, w2 = rot_img.shape[:2]
    target = np.array([w2 * 0.5, h2 * 0.5], dtype=np.float32)
    dx, dy = float(target[0] - anchor[0]), float(target[1] - anchor[1])

    trans_img, trans_obbs = translate_img_and_obbs(rot_img, rot_obbs, dx, dy)
    final_img, final_obbs = resize_and_pad(trans_img, trans_obbs, cfg.heatmap_size)

    return final_img, final_obbs


# def align_object(img_bgr: np.ndarray, obj: ObjectAnn, cfg: HeatmapConfig):
#     crop, (ox, oy) = crop_obj_image(img_bgr, obj.obj_bbox)
#     local_obbs = [shift_points(obb, ox, oy) for obb in obj.key_obbs]
#     rot_img, rot_obbs = rotate_obj_crop(crop, local_obbs, obj.angle_rad)
#     trans_img, trans_obbs = translate_img_and_obbs(rot_img, rot_obbs, 0, 0)
#     final_img, final_obbs = resize_and_pad(trans_img, trans_obbs, cfg.heatmap_size)
#     return final_img, final_obbs


def rotate_obj_and_save(image_path: str, obj: ObjectAnn, output_path: str, cfg: HeatmapConfig, mode: str ="sum"):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)

    final_img, final_obbs = align_object(img, obj, cfg)
    heatmap = obbs_to_region_heatmap(final_obbs, cfg.heatmap_size, cfg.blur_sigma, mode=mode)
    vis_heat = overlay_heatmap_on_image(final_img, heatmap, alpha=0.5)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    heat_path = output_path.replace(".png", "_heat.png")
    cv2.imwrite(heat_path, vis_heat)


def accumulate_common_heatmap(dataset: List[SampleAnn], images_dir: str, cfg: HeatmapConfig, mode: str ="sum"):
    total = np.zeros((cfg.heatmap_size, cfg.heatmap_size), dtype=np.float32)
    cnt = 0
    bg_img: Optional[np.ndarray] = None

    for sample in dataset:
        image_path = os.path.join(images_dir, f"{sample.image_id}.jpg")
        img = cv2.imread(image_path)
        if img is None:
            continue

        for c, obj in enumerate(sample.objects):
            final_img, final_obbs = align_object(img, obj, cfg)
            if sample.image_id=="00179" and c==0:
                bg_img = final_img.copy()
            # if bg_img is None:
            #     bg_img = final_img.copy()

            heat = obbs_to_region_heatmap(final_obbs, cfg.heatmap_size, cfg.blur_sigma, mode=mode)
            total += heat
            cnt += 1

    if cnt > 0:
        total /= cnt

    return total, cnt, bg_img


# -----------------------
# Main
# -----------------------

def main():
    parser = argparse.ArgumentParser(description="Accumulate common features with stable aircraft IDs")
    parser.add_argument("--images_dir", default="data/ship/extract/images")
    parser.add_argument("--angles_dir", default="data/ship/extract/angles")
    parser.add_argument("--obj_bbox_dir", default="data/ship/extract/labels")
    parser.add_argument("--key_bbox_dir", default="data/ship/extract/keyregions/keyregions/yolov3u/yolov3u_noexpand_ratio0.15_mul3_iter100")
    parser.add_argument("--result_dir", default="common_features/ship/extract/yolov3u")
    parser.add_argument("--subtype_whitelist", default="data/ship/extract/small_workboat_extra.txt")
    parser.add_argument("--no-whitelist", action="store_true")
    args = parser.parse_args()
    images_dir, angles_dir = args.images_dir, args.angles_dir
    obj_bbox_dir, key_bbox_dir = args.obj_bbox_dir, args.key_bbox_dir
    result_dir = args.result_dir

    cfg = HeatmapConfig(
        img_w=800,
        img_h=800,
        heatmap_size=256,
        blur_sigma=6.0,
        overlay_alpha=0.4,
        target_classes=(13,),
        expand_px=10,
        max_rel_wh=0.8
    )
    subtype_whitelist = (None if args.no_whitelist
                         else read_subtype_whitelist_with_all(args.subtype_whitelist))
    dataset = load_dataset(obj_bbox_dir, key_bbox_dir, angles_dir, cfg, subtype_whitelist)
    print(f"Loaded {len(dataset)} samples")

    # 单体可视化（sanity check）
    for sample in dataset:
        image_id = sample.image_id
        # if image_id!='17550': continue
        image_path = os.path.join(images_dir, f"{image_id}.jpg")
        for obj in sample.objects:
            out_path = os.path.join(result_dir, f"{image_id}_obj{obj.obj_id}_crop_rot0.png")
            rotate_obj_and_save(image_path=image_path, obj=obj, output_path=out_path, cfg=cfg, mode="union")

    total_heat, cnt, bg_img = accumulate_common_heatmap(dataset, images_dir, cfg, mode="sum")
    print(f"Accumulated {cnt} objects (only objs with >=1 key_bbox are counted)")

    os.makedirs(result_dir, exist_ok=True)

    heat_avg = total_heat
    heat_vis = enhance_heatmap_for_display(heat_avg, p_low=86, p_high=97.8, gamma=0.5)  # 80,99,0.5

    heat_uint8 = np.uint8(255 * heat_vis)
    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(result_dir, f"common_heat_color_enhanced_{len(dataset)}.png"), heat_color)

    if bg_img is not None:
        overlay = overlay_heatmap_on_image(bg_img, heat_vis, alpha=cfg.overlay_alpha)
        cv2.imwrite(os.path.join(result_dir, "common_heat_overlay_bg_first.png"), overlay)

    np.save(os.path.join(result_dir, f"common_heat_avg_{len(dataset)}.npy"), heat_avg)
    print("Saved outputs to:", os.path.abspath(result_dir))


if __name__ == "__main__":
    main()
