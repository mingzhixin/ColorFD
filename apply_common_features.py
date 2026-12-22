#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
apply_common_features_1.py

将共有特征热图（canonical 256x256）映射到每张图的每个目标上，
输出每个目标在原图坐标系下的共有特征区域 bbox（4个连通域）。

输出格式：obj_id,x1,y1,x2,y2
输出文件：out/common_features_applied/{image_id}.txt

依赖：numpy, opencv-python
并复用 find_common_features_1.py 中的数据加载与角度/标注解析逻辑。
obj_id 使用尺寸/子类别过滤前的原始飞机编号；输出格式不变。
"""

import os
import argparse
import numpy as np
import cv2
from typing import Tuple, List

import find_common_features as fcf


# -----------------------
# Matrix helpers
# -----------------------

def _affine2x3_to_3x3(M2x3: np.ndarray) -> np.ndarray:
    M = np.eye(3, dtype=np.float32)
    M[:2, :3] = M2x3.astype(np.float32)
    return M

def _invert_affine_3x3(A: np.ndarray) -> np.ndarray:
    return np.linalg.inv(A).astype(np.float32)

def _apply_homography_to_points(A3x3: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """
    pts_xy: (N,2)
    return: (N,2)
    """
    pts = np.asarray(pts_xy, dtype=np.float32)
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    pts_h = np.hstack([pts, ones])  # (N,3)
    out = (A3x3 @ pts_h.T).T
    return out[:, :2]

# -----------------------
# Load dataset
# -----------------------

def load_dataset_no_key(
    obj_bbox_dir: str,
    angles_dir: str,
    cfg: fcf.HeatmapConfig,
    subtype_whitelist=None,
):
    """
    加载数据集（不依赖 key_bboxes）
    仅使用 obj_bbox + angles，用于 apply common heatmap
    有白名单时按图片和飞机 ID 精确筛选，并校验选中飞机的角度。
    无白名单时只处理有角度的飞机，兼容仅标注目标子类的数据。
    """
    samples = []

    obj_files = sorted([
        f for f in os.listdir(obj_bbox_dir)
        if f.endswith(".txt")
    ])

    for fname in obj_files:
        image_id = os.path.splitext(fname)[0]

        if subtype_whitelist is not None and (
            image_id not in subtype_whitelist or subtype_whitelist[image_id] == "none"
        ):
            continue

        obj_path = os.path.join(obj_bbox_dir, fname)
        angle_path = os.path.join(angles_dir, f"{image_id}.txt")

        obj_bboxes = fcf.read_yolo_bboxes_with_ids_from_txt(
            obj_path, cfg.img_w, cfg.img_h, cfg
        )
        obj_bboxes = fcf.select_bboxes_by_subtype(image_id, obj_bboxes, subtype_whitelist)
        if not obj_bboxes:
            continue
        if not os.path.exists(angle_path):
            if subtype_whitelist is not None:
                raise FileNotFoundError(angle_path)
            continue
        angles = fcf.read_angles_from_txt(angle_path)

        objects = []
        for obj_id, obj_bbox in obj_bboxes.items():
            if obj_id not in angles:
                if subtype_whitelist is not None:
                    raise KeyError(f"{image_id}: missing angle for selected obj {obj_id}")
                continue

            ang_info = angles[obj_id]
            ang = ang_info["theta"]

            obj_ann = fcf.ObjectAnn(
                obj_id=obj_id,
                obj_bbox=obj_bbox,
                key_bboxes=[],  # ← 关键：留空
                key_obbs=[],  # ← 关键：留空
                angle_rad=ang,
                angle_deg=fcf.rad2deg(ang),
                head_xy=(ang_info["hx"], ang_info["hy"]),
                tail_xy=(ang_info["tx"], ang_info["ty"]),
            )

            objects.append(obj_ann)

        if not objects:
            continue

        samples.append(
            fcf.SampleAnn(
                image_id=image_id,
                objects=objects
            )
        )

    return samples

# -----------------------
# Build transform chain (full -> canonical 256)
# -----------------------

def build_full_to_canonical_transform(
    img_bgr: np.ndarray,
    obj: fcf.ObjectAnn,
    cfg: fcf.HeatmapConfig
) -> Tuple[np.ndarray, dict]:
    """
    复刻 find_common_features.align_object 的几何步骤，
    返回 full->canonical 的 3x3 矩阵 A_full2can，以及中间信息（便于debug）。

    Pipeline:
      full -> crop (subtract ox,oy)
           -> rotate (cv2.getRotationMatrix2D + expand canvas)
           -> translate (anchor -> center)
           -> resize+pad to 256
    """
    h_img, w_img = img_bgr.shape[:2]

    # 1) crop
    crop, (ox, oy) = fcf.crop_obj_image(img_bgr, obj.obj_bbox)
    A_crop = np.array([
        [1, 0, -float(ox)],
        [0, 1, -float(oy)],
        [0, 0, 1]
    ], dtype=np.float32)

    # 2) rotate with expanded canvas (same as rotate_obj_crop)
    # We need the exact M used in rotate_obj_crop, including canvas expansion shifts.
    # We'll reproduce it here to also obtain M precisely.
    ch, cw = crop.shape[:2]
    cx, cy = cw * 0.5, ch * 0.5
    angle_deg = -obj.angle_rad * 180.0 / np.pi
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0).astype(np.float32)  # 2x3

    corners = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32)
    corners_rot = fcf._apply_affine(corners, M)
    x_min, y_min = corners_rot[:, 0].min(), corners_rot[:, 1].min()
    x_max, y_max = corners_rot[:, 0].max(), corners_rot[:, 1].max()
    new_w = int(np.ceil(x_max - x_min))
    new_h = int(np.ceil(y_max - y_min))

    # shift to keep all content
    M[0, 2] -= x_min
    M[1, 2] -= y_min

    A_rot = _affine2x3_to_3x3(M)

    # For anchor calculation, reproduce head/tail local -> rotate
    hx, hy = obj.head_xy
    tx, ty = obj.tail_xy
    head_local = np.array([[hx - ox, hy - oy]], dtype=np.float32)
    tail_local = np.array([[tx - ox, ty - oy]], dtype=np.float32)

    head_rot = fcf._apply_affine(head_local, M)[0]
    tail_rot = fcf._apply_affine(tail_local, M)[0]
    anchor = tail_rot + 0.45 * (head_rot - tail_rot)

    # 3) translate: move anchor to center of rotated canvas
    target = np.array([new_w * 0.5, new_h * 0.5], dtype=np.float32)
    dx, dy = float(target[0] - anchor[0]), float(target[1] - anchor[1])

    A_trans = np.array([
        [1, 0, dx],
        [0, 1, dy],
        [0, 0, 1]
    ], dtype=np.float32)

    # 4) resize+pad to cfg.heatmap_size
    # in resize_and_pad: scale = target_size / max(h,w)  (here h,w are translated image size == new_h,new_w)
    target_size = int(cfg.heatmap_size)
    scale = target_size / float(max(new_h, new_w))
    rs_w = int(round(new_w * scale))
    rs_h = int(round(new_h * scale))
    pad_x = target_size - rs_w
    pad_y = target_size - rs_h
    pad_left = pad_x // 2
    pad_top = pad_y // 2

    A_rsp = np.array([
        [scale, 0, float(pad_left)],
        [0, scale, float(pad_top)],
        [0, 0, 1]
    ], dtype=np.float32)

    # Compose: full -> crop -> rot -> trans -> rsp
    A_full2can = A_rsp @ A_trans @ A_rot @ A_crop

    info = {
        "ox": ox, "oy": oy,
        "new_w": new_w, "new_h": new_h,
        "dx": dx, "dy": dy,
        "scale": scale,
        "pad_left": pad_left, "pad_top": pad_top,
        "A_full2can": A_full2can
    }
    return A_full2can, info


# -----------------------
# Heatmap -> connected components -> bboxes in canonical space
# -----------------------

def heatmap_to_topk_cc_bboxes(
    heat: np.ndarray,
    k: int = 4,
    start_percentile: float = 92.0,
    min_percentile: float = 70.0,
    step: float = 2.0,
    min_area: int = 20
) -> List[Tuple[int, int, int, int]]:
    """
    在 canonical heatmap 上做阈值 + 连通域，取面积最大的 k 个bbox。
    若连通域不足 k，会自动降低阈值直到够用或降到 min_percentile。

    返回 canonical bbox: (x1,y1,x2,y2)，x2/y2为开区间上界（方便裁剪），但写txt会转成闭区间风格也没问题。
    """
    H, W = heat.shape[:2]
    heat_f = heat.astype(np.float32)
    # Robust normalize to [0,1] (avoid visual-enhance artifacts; you use npy so it's fine)
    mn, mx = float(heat_f.min()), float(heat_f.max())
    if mx > mn:
        heat_n = (heat_f - mn) / (mx - mn)
    else:
        heat_n = np.zeros_like(heat_f, dtype=np.float32)

    perc = start_percentile
    best = []

    while perc >= min_percentile:
        thr = np.percentile(heat_n, perc)
        mask = (heat_n >= thr).astype(np.uint8)

        # clean tiny noise a bit
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        comps = []
        for i in range(1, num):  # skip background
            x, y, w, h, area = stats[i]
            if area < min_area:
                continue
            comps.append((area, x, y, w, h))

        comps.sort(reverse=True, key=lambda t: t[0])
        bboxes = []
        for area, x, y, w, h in comps[:k]:
            x1 = int(np.clip(x, 0, W - 1))
            y1 = int(np.clip(y, 0, H - 1))
            x2 = int(np.clip(x + w, 1, W))
            y2 = int(np.clip(y + h, 1, H))
            if x2 <= x1 or y2 <= y1:
                continue
            bboxes.append((x1, y1, x2, y2))

        if len(bboxes) >= k:
            return bboxes[:k]

        # keep best-so-far (in case never reaches k)
        if len(bboxes) > len(best):
            best = bboxes

        perc -= step

    return best[:k]


# -----------------------
# Canonical bbox -> full-image bbox via inverse transform
# -----------------------

def canonical_bbox_to_full_aabb(
    bbox_can: Tuple[int, int, int, int],
    A_can2full: np.ndarray,
    img_w: int,
    img_h: int
) -> Tuple[int, int, int, int]:
    """
    将 canonical bbox 映射回原图，输出 axis-aligned bbox (x1,y1,x2,y2)，并裁剪到图像范围。
    """
    x1, y1, x2, y2 = bbox_can
    corners = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2],
    ], dtype=np.float32)

    pts = _apply_homography_to_points(A_can2full, corners)

    xs = pts[:, 0]
    ys = pts[:, 1]

    fx1 = int(np.floor(xs.min()))
    fy1 = int(np.floor(ys.min()))
    fx2 = int(np.ceil(xs.max()))
    fy2 = int(np.ceil(ys.max()))

    # clip
    fx1 = max(0, min(img_w - 1, fx1))
    fy1 = max(0, min(img_h - 1, fy1))
    fx2 = max(0, min(img_w, fx2))
    fy2 = max(0, min(img_h, fy2))

    # ensure valid
    if fx2 <= fx1:
        fx2 = min(img_w, fx1 + 1)
    if fy2 <= fy1:
        fy2 = min(img_h, fy1 + 1)

    return fx1, fy1, fx2, fy2


# -----------------------
# Main
# -----------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", default="data/ship/extract/images")
    parser.add_argument("--obj_bbox_dir", default="data/ship/extract/labels")
    parser.add_argument("--key_bbox_dir", default="data/ship/extract/keyregions/nolead_4")
    parser.add_argument("--angles_dir", default="data/ship/extract/angles")
    parser.add_argument("--heat_npy", default="common_features/ship/small-workboat/yolov5lu/common_heat_avg_77.npy")
    parser.add_argument("--out_dir", default="common_features_applied/ship/small-workboat/extract/yolov5lu")
    parser.add_argument("--k", type=int, default=4) # plane 3 ship 4
    parser.add_argument("--start_percentile", type=float, default=88.0) # plane 93.0 ship yolov5lu 88.0
    parser.add_argument("--subtype_whitelist", default="data/ship/extract/small_workboat_extra.txt")
    parser.add_argument("--no-whitelist", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # cfg must match your heatmap building cfg for geometry consistency
    cfg = fcf.HeatmapConfig(
        img_w=800,
        img_h=800,
        heatmap_size=256,
        blur_sigma=6.0,
        overlay_alpha=0.5,
        target_classes=(13,),
        expand_px=10,
        max_rel_wh=0.8
    )

    if not os.path.exists(args.heat_npy):
        raise FileNotFoundError(f"Heatmap npy not found: {args.heat_npy}")
    heat = np.load(args.heat_npy)
    if heat.ndim != 2:
        raise ValueError(f"Heatmap should be 2D (H,W). Got {heat.shape}")

    # load dataset (same logic as find_common_features)
    subtype_whitelist = (None if args.no_whitelist
                         else fcf.read_subtype_whitelist_with_all(args.subtype_whitelist))
    dataset = load_dataset_no_key(
        args.obj_bbox_dir,
        args.angles_dir,
        cfg,
        subtype_whitelist
    )

    print(f"[apply_common_features] Loaded {len(dataset)} samples")

    # precompute canonical bboxes once (same heatmap for all)
    can_bboxes = heatmap_to_topk_cc_bboxes(
        heat,
        k=args.k,
        start_percentile=args.start_percentile
    )
    if len(can_bboxes) < args.k:
        print(f"[warn] only found {len(can_bboxes)} connected components bboxes (requested {args.k}).")
    print("[apply_common_features] canonical bboxes:", can_bboxes)

    for sample in dataset:
        image_id = sample.image_id
        # if image_id < '05751': continue
        img_path = os.path.join(args.images_dir, f"{image_id}.jpg")
        if not os.path.exists(img_path):
            print(f"[skip] missing image: {img_path}")
            continue

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[skip] failed to read: {img_path}")
            continue

        ih, iw = img.shape[:2]
        out_path = os.path.join(args.out_dir, f"{image_id}.txt")

        lines_out = []
        for obj in sample.objects:
            # keep same filters as dataset already applied; we just generate for each obj
            A_full2can, _ = build_full_to_canonical_transform(img, obj, cfg)
            A_can2full = _invert_affine_3x3(A_full2can)

            for bbox_can in can_bboxes:
                fx1, fy1, fx2, fy2 = canonical_bbox_to_full_aabb(bbox_can, A_can2full, iw, ih)
                lines_out.append(f"{obj.obj_id},{fx1},{fy1},{fx2},{fy2}")

        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines_out) + ("\n" if lines_out else ""))
        print(f"[ok] wrote {out_path} ({len(lines_out)} lines)")

    print("[done]")


if __name__ == "__main__":
    main()
