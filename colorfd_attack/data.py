"""Labels, stable target IDs, optional selections, and external regions."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Tuple, Set, Union

from .config import AttackConfig
from utils import xywh_to_xyxy

def load_target_subset(txt_path: str) -> Dict[str, Union[str, Set[int]]]:
    """Read image_id:all/none/0,1,... without renumbering original targets."""
    selection = {}
    with open(txt_path, 'r', encoding='utf-8-sig') as handle:
        for line_number, raw in enumerate(handle, 1):
            line = raw.split('#', 1)[0].strip()
            if not line:
                continue
            if ':' not in line:
                raise ValueError(f"{txt_path}:{line_number}: expected image_id:all/none/obj_ids")
            image_name, rule = (part.strip() for part in line.split(':', 1))
            if not image_name or '/' in image_name or '\\' in image_name:
                raise ValueError(f"{txt_path}:{line_number}: invalid image ID {image_name!r}")
            image_id = Path(image_name).stem
            if not image_id or image_id in selection:
                raise ValueError(f"{txt_path}:{line_number}: empty or duplicate image ID {image_id!r}")
            rule = rule.lower()
            if rule == 'all':
                selection[image_id] = 'all'
            elif rule in ('none', 'null', 'nil', 'no', 'n/a'):
                selection[image_id] = 'none'
            else:
                tokens = rule.replace('，', ',').replace(',', ' ').split()
                if not tokens:
                    raise ValueError(f"{txt_path}:{line_number}: empty target selection; use 'none'")
                try:
                    ids = [int(token) for token in tokens]
                except ValueError as exc:
                    raise ValueError(f"{txt_path}:{line_number}: object IDs must be integers") from exc
                if any(obj_id < 0 for obj_id in ids) or len(set(ids)) != len(ids):
                    raise ValueError(f"{txt_path}:{line_number}: object IDs must be unique and nonnegative")
                selection[image_id] = set(ids)
    if not selection:
        raise ValueError(f"{txt_path}: target selection file is empty")
    return selection


def read_fod_areas_grouped_from_txt(txt_path: str) -> Dict[int, List[List[int]]]:
    """
    读取外部导入的 fod_areas 文本，格式（空格或逗号都支持）：
      obj_id x1 y1 x2 y2
      obj_id, x1, y1, x2, y2

    坐标统一为左闭右开的 xyxy，区域宽高为 x2-x1、y2-y1。

    返回：
      groups[obj_id] = [[x1,y1,x2,y2], ...]   # 数量可变
    """
    groups: Dict[int, List[List[int]]] = {}
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            line = line.replace(',', ' ')
            parts = line.split()
            if len(parts) < 5:
                raise ValueError(f'Invalid external fod_areas line in {txt_path}: {line}')
            obj_id = int(float(parts[0]))
            (x1, y1, x2, y2) = map(float, parts[1:5])
            groups.setdefault(obj_id, []).append([int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))])
    return groups

def load_external_fod_areas_for_image(name: str, cfg: AttackConfig) -> Dict[int, List[List[int]]]:
    """
    从 cfg.external_fod_areas_dir 加载外部 fod_areas（按 obj_id 分组）。
    兼容三种常见组织方式（依次尝试）：
      1) {external_fod_areas_dir}/{name}.txt
      2) {external_fod_areas_dir}/{name}/{external_fod_areas_filename}   (例如 regions.txt)
      3) {external_fod_areas_dir}/{external_fod_areas_filename}          (单文件用于所有图，不推荐但兼容)
    """
    cand1 = os.path.join(cfg.external_fod_areas_dir, f'{name}.txt')
    cand2 = os.path.join(cfg.external_fod_areas_dir, name, cfg.external_fod_areas_filename)
    cand3 = os.path.join(cfg.external_fod_areas_dir, cfg.external_fod_areas_filename)
    for p in (cand1, cand2, cand3):
        if os.path.exists(p):
            return read_fod_areas_grouped_from_txt(p)
    raise FileNotFoundError(f'External fod_areas file not found. Tried: {cand1} | {cand2} | {cand3}')

def apply_external_fod_areas_to_labels(filtered_labels: List[List[int]], fod_groups: Dict[int, List[List[int]]], cfg: AttackConfig, obj_ids: List[int]) -> Tuple[List[List[int]], List[List[int]]]:
    """
    将外部导入的 fod_areas 绑定到 filtered_labels（软绑定）：

    - obj_ids 是类别过滤后、尺寸过滤前的原始编号，不能用列表索引代替。
    - 每个 obj 的 num_patch 改为该 obj 在 txt 中的区域数量（可变）
    - 若某个 obj 在 txt 中没有任何区域：该 obj 直接跳过（不参与后续攻击）
    - 返回：
        new_labels: 过滤/更新后的 labels（num_patch 已更新）
        attack_areas_flat: 按 labels 顺序展开的区域列表，用于 generate_dynamic_bounds_by_keyregions
    """
    new_labels: List[List[int]] = []
    attack_areas_flat: List[List[int]] = []
    if len(obj_ids) != len(filtered_labels) or len(set(obj_ids)) != len(obj_ids):
        raise ValueError('obj_ids must contain one unique original ID per filtered label')
    for (obj_id, label) in zip(obj_ids, filtered_labels):
        regions = fod_groups.get(obj_id, [])
        if len(regions) == 0:
            continue
        label2 = label.copy()
        label2[5] = len(regions)
        new_labels.append(label2)
        expanded_regions = []
        pad = int(math.ceil(cfg.external_fod_areas_px * label[-1]))
        for region in regions:
            (x1, y1, x2, y2) = region
            x1 -= pad
            y1 -= pad
            x2 += pad
            y2 += pad
            x1 = max(0, min(x1, cfg.image_size - 1))
            y1 = max(0, min(y1, cfg.image_size - 1))
            x2 = max(0, min(x2, cfg.image_size))
            y2 = max(0, min(y2, cfg.image_size))
            expanded_regions.append([x1, y1, x2, y2])
        attack_areas_flat.extend(expanded_regions)
    return (new_labels, attack_areas_flat)

def load_fod_colors(color_file: str='16color.txt') -> List[List[int]]:
    """读取 fod 颜色文件，每行格式：r,g,b (int)。"""
    colors: List[List[int]] = []
    with open(color_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            colors.append([int(x.strip()) for x in line.split(',')])
    return colors

def list_image_files(images_dir: str) -> List[str]:
    """列出 images_dir 下的 jpg/png 文件名（与原脚本一致）。"""
    return [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.png'))]

def _read_filtered_labels(label_path: str, cfg: AttackConfig, selected_obj_ids=None):
    """Return seven-field labels and original IDs after optional ID/size filters.

    Number only target_class objects in file order, before either filter.
    An explicitly selected ID must exist, even if its box is excluded by size.
    """
    filtered_labels = []
    filtered_obj_ids = []
    next_obj_id = 0
    with open(label_path, 'r', encoding='utf-8-sig') as f:
        lines = f.readlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        if cls_id not in cfg.target_class:
            continue
        obj_id = next_obj_id
        next_obj_id += 1
        if selected_obj_ids is not None and obj_id not in selected_obj_ids:
            continue
        x_center = float(parts[1]) * cfg.image_size
        y_center = float(parts[2]) * cfg.image_size
        w = float(parts[3]) * cfg.image_size
        h = float(parts[4]) * cfg.image_size
        if cfg.min_size <= w <= cfg.max_size and cfg.min_size <= h <= cfg.max_size:
            num_patch = 4
            patch_size = round(math.sqrt(w * h) * cfg.patch_ratio)
            (x1, y1, x2, y2) = xywh_to_xyxy(x_center, y_center, w, h)
            filtered_labels.append([cls_id, x1, y1, x2, y2, num_patch, patch_size])
            filtered_obj_ids.append(obj_id)
    if selected_obj_ids is not None:
        invalid_ids = sorted(set(selected_obj_ids) - set(range(next_obj_id)))
        if invalid_ids:
            raise ValueError(f"{label_path}: selected original object IDs {invalid_ids} do not exist "
                             f"among {next_obj_id} target_class objects")
    return (filtered_labels, filtered_obj_ids)
