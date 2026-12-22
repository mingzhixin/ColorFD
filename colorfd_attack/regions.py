"""Color occlusion search and heatmap region selection."""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import AttackConfig
from utils import compute_iou
from find_top_area_heatmap_value_area import find_hot_region


def get_fod_conv_stride(box_w: int, box_h: int, conv_size: int, num_colors: int, cfg: AttackConfig) -> int:
    """
    按预算反推 FOD 滑窗步长（完全动态），控制每个关键区域的检测次数不要过大。
        stride = ceil( sqrt(area) / sqrt(max_windows) )
    Include endpoint windows in the budget. If the budget is too small, endpoint
    coverage takes precedence (at most four windows per color as the minimum).
    The one post-patch verification query is separate from the occlusion budget.
    """
    area = int(max(1, box_w) * max(1, box_h))
    budget = int(getattr(cfg, 'fod_budget_per_region', 40000))
    M = max(1, int(num_colors))
    span_x, span_y = max(0, box_w - conv_size), max(0, box_h - conv_size)
    min_windows = (2 if span_x else 1) * (2 if span_y else 1)
    max_windows = max(min_windows, budget // M)
    stride = int(math.ceil(math.sqrt(area) / (math.sqrt(max_windows) + 1e-12)))
    stride = max(1, stride)
    def count_windows(step):
        return ((span_x + step - 1) // step + 1) * ((span_y + step - 1) // step + 1)

    if count_windows(stride) > max_windows:
        lo, hi = stride, max(stride, span_x, span_y)
        while lo < hi:
            mid = (lo + hi) // 2
            if count_windows(mid) <= max_windows:
                hi = mid
            else:
                lo = mid + 1
        stride = lo
    return int(stride)


def _window_positions(start, end, window_size, stride):
    """Unique starts, including the last window touching the exclusive end."""
    last = max(start, end - window_size)
    positions = list(range(start, last + 1, stride))
    if positions[-1] != last:
        positions.append(last)
    return positions


def _matched_score(prediction, label, iou_threshold):
    """Use the same class and IoU matching as the attack objective."""
    return max((float(row[4]) for row in prediction
                if row[5] == label[0] and compute_iou(label[1:5], row[:4]) > iou_threshold),
               default=0.0)

def search_regions(img, detector, labels, save_dir, fod_colors, cfg, obj_ids):
    """Search regions and return {original_obj_id: [xyxy, ...]}.

    All xyxy regions are half-open and large enough for the object's patch.
    The input tensor is a private working copy. Each selected color patch is
    applied before searching the next region; heatmap outputs retain old names.
    """
    if len(obj_ids) != len(labels) or len(set(obj_ids)) != len(obj_ids):
        raise ValueError('obj_ids must contain one unique original ID per filtered label')
    os.makedirs(save_dir, exist_ok=True)
    groups = {}
    if not isinstance(fod_colors[0], list):
        fod_colors = [fod_colors]
    num_colors_total = len(fod_colors)
    txt_path = os.path.join(save_dir, 'regions.txt')
    with open(txt_path, 'w') as f:
        for (label_idx, label) in enumerate(labels):
            obj_id = obj_ids[label_idx]
            (cls, x1, y1, x2, y2, num_patch, patch_size) = label
            p = int(patch_size)
            conv_size = max(1, int(p * cfg.conv_ratio))
            if cfg.fod_expand:
                expand_area = int(patch_size * cfg.fod_expand_ratio)
                x1 = max(x1 - expand_area, 0)
                x2 = min(x2 + expand_area, cfg.image_size)
                y1 = max(y1 - expand_area, 0)
                y2 = min(y2 + expand_area, cfg.image_size)
            (H, W) = (int(img.shape[-2]), int(img.shape[-1]))
            x1, x2 = max(0, int(x1)), min(W, int(x2))
            y1, y2 = max(0, int(y1)), min(H, int(y2))
            (box_w, box_h) = (x2 - x1, y2 - y1)
            if p < 1 or box_w < p or box_h < p:
                raise ValueError(f'object {obj_id}: search bounds {(x1, y1, x2, y2)} '
                                 f'cannot fit patch size {p}')
            # The occlusion window may differ from the optimized patch size.
            region_min_size = max(p, min(conv_size, box_w, box_h))
            conv_stride_obj = get_fod_conv_stride(box_w, box_h, conv_size, num_colors_total, cfg)
            x_positions = _window_positions(x1, x2, conv_size, conv_stride_obj)
            y_positions = _window_positions(y1, y2, conv_size, conv_stride_obj)
            for region_idx in range(num_patch):
                print(f'===> Label {label_idx + 1} 搜索第 {region_idx + 1} 个重要区域')
                num_colors = len(fod_colors)
                fod_score_map_colors = [torch.zeros_like(img[0, 0], device=cfg.device) for _ in range(num_colors)]
                fod_score_map_colors_count = [torch.zeros_like(img[0, 0], device=cfg.device) for _ in range(num_colors)]
                # Keep search memory bounded even when DE uses a full batch.
                chunk_size = cfg.chunk_size if cfg.chunk_size > 0 else len(x_positions) * len(y_positions) * num_colors
                masked_imgs = []
                region_meta = []

                def run_inference(masked_imgs, region_meta):
                    if len(masked_imgs) == 0:
                        return
                    masked_batch = torch.cat(masked_imgs, dim=0)
                    results_masked = detector.predict(masked_batch, cfg.image_size, 0.1)
                    for (i, prediction) in enumerate(results_masked):
                        (c_idx, x1_, y1_, x2_, y2_) = region_meta[i]
                        matched_score = _matched_score(prediction, label, cfg.iou_thres)
                        fod_score = 1 - matched_score
                        fod_score_map_colors[c_idx][y1_:y2_, x1_:x2_] += fod_score
                        fod_score_map_colors_count[c_idx][y1_:y2_, x1_:x2_] += 1
                    masked_imgs.clear()
                    region_meta.clear()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                for sub_y1 in y_positions:
                    for sub_x1 in x_positions:
                        sub_x2 = min(sub_x1 + conv_size, x2)
                        sub_y2 = min(sub_y1 + conv_size, y2)
                        for (c_idx, color) in enumerate(fod_colors):
                            img_c = img.clone()
                            color_tensor = torch.tensor(color, dtype=torch.float32, device=cfg.device).view(1, 3, 1, 1) / 255.0
                            img_c[:, :, sub_y1:sub_y2, sub_x1:sub_x2] = color_tensor
                            masked_imgs.append(img_c)
                            region_meta.append((c_idx, sub_x1, sub_y1, sub_x2, sub_y2))
                            if len(masked_imgs) == chunk_size:
                                run_inference(masked_imgs, region_meta)
                run_inference(masked_imgs, region_meta)
                fod_score_map_global_max = torch.zeros_like(fod_score_map_colors[0])
                # All colors use the same windows; retain the counts as coverage.
                coverage = fod_score_map_colors_count[0] > 0
                for c_idx in range(num_colors):
                    count = fod_score_map_colors_count[c_idx]
                    fod_score_map_colors[c_idx] = fod_score_map_colors[c_idx] / count.clamp_min(1)
                    max_mask = fod_score_map_colors[c_idx] > fod_score_map_global_max
                    fod_score_map_global_max[max_mask] = fod_score_map_colors[c_idx][max_mask]
                    fod_score_map_np = fod_score_map_colors[c_idx].cpu().numpy()
                    map_mask = fod_score_map_np != 0
                    (nonzero_min, nonzero_max) = (0, 1.0)
                    fod_score_map_norm = np.zeros_like(fod_score_map_np)
                    fod_score_map_norm[map_mask] = (fod_score_map_np[map_mask] - nonzero_min) / (nonzero_max - nonzero_min + 1e-08)
                    fod_score_gray = (fod_score_map_norm * 255).astype(np.uint8)
                    Image.fromarray(fod_score_gray).save(os.path.join(save_dir, f'label{label_idx + 1}_region{region_idx + 1}_color{c_idx + 1}.png'))
                fod_score_map_global_max_np = fod_score_map_global_max.cpu().numpy()
                map_mask = fod_score_map_global_max_np != 0
                nonzero_values = fod_score_map_global_max_np[map_mask]
                (nonzero_min, nonzero_max) = (0, 1) if len(nonzero_values) < 2 else (nonzero_values.min(), nonzero_values.max())
                fod_score_map_norm = np.zeros_like(fod_score_map_global_max_np)
                if nonzero_max > nonzero_min:
                    fod_score_map_norm[map_mask] = (fod_score_map_global_max_np[map_mask] - nonzero_min) / (nonzero_max - nonzero_min + 1e-08)
                else:
                    # Constant positive responses must not collapse to an empty map.
                    fod_score_map_norm[map_mask] = np.clip(fod_score_map_global_max_np[map_mask], 0, 1)
                fod_score_gray = (fod_score_map_norm * 255).astype(np.uint8)
                Image.fromarray(fod_score_gray).save(os.path.join(save_dir, f'label{label_idx + 1}_region{region_idx + 1}_max.png'))
                (max_pos, region) = find_hot_region(
                    fod_score_gray, bounds=(x1, y1, x2, y2), threshold_ratio=0.85,
                    min_size=region_min_size, max_size=max(region_min_size, conv_size * 2),
                    valid_mask=coverage.cpu().numpy())
                (H, W) = (int(fod_score_map_global_max.shape[0]), int(fod_score_map_global_max.shape[1]))
                p = int(patch_size)
                (bx1, by1, bx2, by2) = (int(x1), int(y1), int(x2), int(y2))
                bx1 = max(0, min(bx1, W - 1))
                bx2 = max(0, min(bx2, W))
                by1 = max(0, min(by1, H - 1))
                by2 = max(0, min(by2, H))
                roi = fod_score_map_global_max[by1:by2, bx1:bx2]
                if roi.numel() > 0:
                    roi_mean = roi.mean()
                    roi_std = roi.std()
                    roi_max = roi.max()
                    peakiness = (roi_max - roi_mean) / (roi_std + 1e-06)
                else:
                    peakiness = torch.tensor(0.0, device=cfg.device)
                region_big = [int(region[0]), int(region[1]), int(region[2]), int(region[3])]

                def _shift_box_into_bounds(left: int, top: int, p: int, bx1: int, by1: int, bx2: int, by2: int, H: int, W: int):
                    bx1 = max(0, min(int(bx1), W - 1))
                    bx2 = max(0, min(int(bx2), W))
                    by1 = max(0, min(int(by1), H - 1))
                    by2 = max(0, min(int(by2), H))
                    bw = bx2 - bx1
                    bh = by2 - by1
                    if p > bw or p > bh:
                        raise ValueError(f'object {obj_id}: search bounds cannot fit patch size {p}')
                    left = max(bx1, min(int(left), bx2 - p))
                    top = max(by1, min(int(top), by2 - p))
                    return [left, top, left + p, top + p]

                def _center_box_in_bounds(cy: int, cx: int, p: int, bx1: int, by1: int, bx2: int, by2: int, H: int, W: int):
                    top = int(round(cy - p / 2))
                    left = int(round(cx - p / 2))
                    return _shift_box_into_bounds(left, top, p, bx1, by1, bx2, by2, H, W)
                use_C = bool(float(peakiness.detach().cpu()) < float(cfg.fod_peakiness_th))
                if use_C:
                    print('using C')
                    (cy, cx) = (int(max_pos[0]), int(max_pos[1]))
                    region_small = _center_box_in_bounds(cy, cx, p, bx1, by1, bx2, by2, H, W)
                    region_big = region_small.copy()
                else:
                    (rx1, ry1, rx2, ry2) = region_big
                    x_lo = max(bx1, rx1)
                    y_lo = max(by1, ry1)
                    x_hi = min(bx2 - p, rx2 - p)
                    y_hi = min(by2 - p, ry2 - p)
                    if x_hi < x_lo or y_hi < y_lo:
                        (cy, cx) = (int(max_pos[0]), int(max_pos[1]))
                        region_small = _center_box_in_bounds(cy, cx, p, bx1, by1, bx2, by2, H, W)
                        region_big = region_small.copy()
                    else:
                        score = fod_score_map_global_max.unsqueeze(0).unsqueeze(0)
                        s = int(cfg.region_small_stride) if int(cfg.region_small_stride) > 0 else 1
                        pooled = F.avg_pool2d(score, kernel_size=p, stride=s)
                        pooled2d = pooled[0, 0]
                        pooled_valid = F.avg_pool2d(coverage.float()[None, None], kernel_size=p, stride=s)[0, 0] > 0
                        px_lo = (x_lo + s - 1) // s
                        py_lo = (y_lo + s - 1) // s
                        px_hi = x_hi // s
                        py_hi = y_hi // s
                        sub = pooled2d[py_lo:py_hi + 1, px_lo:px_hi + 1]
                        sub_valid = pooled_valid[py_lo:py_hi + 1, px_lo:px_hi + 1]
                        if sub.numel() == 0 or not bool(sub_valid.any()):
                            (cy, cx) = (int(max_pos[0]), int(max_pos[1]))
                            region_small = _center_box_in_bounds(cy, cx, p, bx1, by1, bx2, by2, H, W)
                            region_big = region_small.copy()
                        else:
                            flat = torch.argmax(sub.masked_fill(~sub_valid, -torch.inf))
                            (sub_h, sub_w) = sub.shape
                            dy = int((flat // sub_w).item())
                            dx = int((flat % sub_w).item())
                            left = int((px_lo + dx) * s)
                            top = int((py_lo + dy) * s)
                            region_small = _shift_box_into_bounds(left, top, p, bx1, by1, bx2, by2, H, W)
                (rsx1, rsy1, rsx2, rsy2) = region_small
                best_color_idx = np.argmax([fod_score_map_colors[i].cpu()[max_pos[0], max_pos[1]] for i in range(num_colors)])
                best_color = fod_colors[best_color_idx]
                color_tensor = torch.tensor(best_color, dtype=torch.float32, device=img.device).view(1, 3, 1, 1) / 255.0
                img[:, :, rsy1:rsy2, rsx1:rsx2] = color_tensor
                img_show = img.clone()[0]
                img_show = img_show.permute(1, 2, 0)
                img_uint8 = (img_show.cpu().numpy() * 255).astype(np.uint8)
                Image.fromarray(img_uint8).save(os.path.join(save_dir, f'label{label_idx + 1}_region{region_idx + 1}.png'))
                groups.setdefault(obj_id, []).append(region_big)
                f.write(f'{obj_id}, {region_big[0]}, {region_big[1]}, {region_big[2]}, {region_big[3]}\n')
                # A heatmap maximum summarizes trial windows, not this actual patch.
                prediction = detector.predict(img, cfg.image_size, cfg.conf_thres)[0]
                if _matched_score(prediction, label, cfg.iou_thres) <= cfg.conf_thres:
                    if region_idx < num_patch - 1:
                        print(f'现在是第{region_idx + 1}个区域，已经攻击成功了')
                    break
    return groups
