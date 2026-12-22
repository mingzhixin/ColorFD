"""Shared perturbation, DE objective, bounds, and initialization."""
from __future__ import annotations

import numpy as np
import torch

from utils import compute_loss

def perturb_image(xs, img, labels, cfg, mask=None):
    """
    高速版：减少循环、避免重复分配tensor,并放到GPU上进行加速
    img: [3,H,W] 或 [1,3,H,W]
    """
    xs = np.asarray(xs)
    if xs.ndim < 2:
        xs = np.array([xs])
    batch = len(xs)
    imgs = img.repeat(batch, 1, 1, 1).to(cfg.device)
    xs = torch.tensor(xs, dtype=torch.int32, device=cfg.device)
    label_offsets = []
    pixel_idx = 0
    for label in labels:
        (num_patch, patch_size) = label[-2:]
        label_offsets.append((pixel_idx, pixel_idx + num_patch, patch_size))
        pixel_idx += num_patch
    for count in range(batch):
        patch = torch.zeros_like(imgs[count])
        patch_mask = torch.zeros_like(imgs[count, :1])
        pixels = xs[count].view(-1, 5)
        for (start, end, patch_size) in label_offsets:
            group = pixels[start:end]
            (x_pos, y_pos, r, g, b) = group.T
            for i in range(len(group)):
                (x, y) = (x_pos[i], y_pos[i])
                color = torch.tensor([r[i], g[i], b[i]], device=cfg.device) / 255.0
                patch[:, y:y + patch_size, x:x + patch_size] = color[:, None, None]
                patch_mask[:, y:y + patch_size, x:x + patch_size] = 1
        if mask is not None:
            patch = patch * mask.to(cfg.device)
            patch_mask = patch_mask * mask.to(cfg.device)
        imgs[count] = imgs[count] * (1 - patch_mask) + patch
    return imgs

def exchange(x, trail, index, labels):
    pixel_idx = 0
    for idx in range(len(labels)):
        num_patch = labels[idx][-2]
        if idx == index:
            x[pixel_idx * 5:pixel_idx * 5 + num_patch * 5] = trail[pixel_idx * 5:pixel_idx * 5 + num_patch * 5]
        pixel_idx += num_patch
    return x

def generate_dynamic_bounds_by_target(filtered_labels, cfg):
    bounds = []
    for filtered_label in filtered_labels:
        (x1, y1, x2, y2, num_patch, patch_size) = filtered_label[1:]
        if cfg.attack_expand:
            expand_area = patch_size * cfg.attack_expand_ratio
            xmin = max(x1 - expand_area, 0)
            xmax = min(x2 - patch_size + expand_area, cfg.image_size - patch_size)
            ymin = max(y1 - expand_area, 0)
            ymax = min(y2 - patch_size + expand_area, cfg.image_size - patch_size)
        else:
            xmin = x1
            xmax = x2 - patch_size
            ymin = y1
            ymax = y2 - patch_size
        for _ in range(num_patch):
            bounds += [(xmin, xmax), (ymin, ymax), (0, 255), (0, 255), (0, 255)]
    return bounds

def generate_dynamic_bounds_by_keyregions(filtered_labels, attack_areas, cfg):
    bounds = []
    pixel_idx = 0
    for filtered_label in filtered_labels:
        (num_patch, patch_size) = filtered_label[-2:]
        for i in range(num_patch):
            (x1, y1, x2, y2) = attack_areas[pixel_idx + i]
            if x2 - x1 < patch_size or y2 - y1 < patch_size:
                print('补丁大小超过网格')
            if cfg.attack_expand:
                expand_area = patch_size * cfg.attack_expand_ratio
                xmin = max(x1 - expand_area, 0)
                xmax = min(x2 - patch_size + expand_area, cfg.image_size - patch_size)
                ymin = max(y1 - expand_area, 0)
                ymax = min(y2 - patch_size + expand_area, cfg.image_size - patch_size)
            else:
                xmin = x1
                xmax = x2 - patch_size
                ymin = y1
                ymax = y2 - patch_size
            bounds += [(xmin, xmax), (ymin, ymax), (0, 255), (0, 255), (0, 255)]
        pixel_idx += num_patch
    return bounds

def initialization(inits, labels, bounds, cfg, probabilities=None, init_method='random'):
    for init in inits:
        pixel_idx = 0
        if init_method == 'random':
            for label in labels:
                num_patch = label[5]
                for i in range(num_patch):
                    idx = pixel_idx + i
                    init[idx * 5 + 0] = np.random.uniform(bounds[idx * 5 + 0][0], bounds[idx * 5 + 0][1])
                    init[idx * 5 + 1] = np.random.uniform(bounds[idx * 5 + 1][0], bounds[idx * 5 + 1][1])
                    init[idx * 5 + 2] = np.random.normal(128, 127)
                    init[idx * 5 + 3] = np.random.normal(128, 127)
                    init[idx * 5 + 4] = np.random.normal(128, 127)
                pixel_idx += num_patch
        elif init_method == 'fod':
            if probabilities is None:
                raise ValueError(f'your cfg.init_method is {cfg.init_method},but your probabilities is None!')
            temperature = 0.02
            for (cnt, (label, fod_map)) in enumerate(zip(labels, probabilities)):
                (x1, y1, x2, y2, num_patch) = label[1:6]
                fod_map = np.array(fod_map)
                fod_map = np.concatenate(fod_map, axis=0)
                weights = np.exp(fod_map / temperature)
                probs = weights / np.sum(weights)
                for num_p in range(num_patch):
                    index = np.random.choice(len(fod_map), p=probs)
                    (i, j) = (index % 3, index // 3)
                    (box_w, box_h) = (x2 - x1, y2 - y1)
                    step_x = box_w // cfg.divide_number
                    step_y = box_h // cfg.divide_number
                    sub_x1 = x1 + i * step_x
                    sub_y1 = y1 + j * step_y
                    sub_x2 = x1 + (i + 1) * step_x if i < cfg.divide_number - 1 else x2
                    sub_y2 = y1 + (j + 1) * step_y if j < cfg.divide_number - 1 else y2
                    idx = pixel_idx + num_p
                    xmin = max(bounds[idx * 5 + 0][0], sub_x1)
                    xmax = min(bounds[idx * 5 + 0][1], sub_x2)
                    ymin = max(bounds[idx * 5 + 1][0], sub_y1)
                    ymax = min(bounds[idx * 5 + 1][1], sub_y2)
                    init[idx * 5 + 0] = np.random.uniform(xmin, xmax)
                    init[idx * 5 + 1] = np.random.uniform(ymin, ymax)
                    init[idx * 5 + 2] = np.random.normal(128, 127)
                    init[idx * 5 + 3] = np.random.normal(128, 127)
                    init[idx * 5 + 4] = np.random.normal(128, 127)
                pixel_idx += num_patch
        elif init_method == 'feature':
            raise NotImplementedError('feature initialization is not implemented')
        else:
            raise ValueError(f'unsupported init_method: {init_method}')


def predict_score(xs, img, detector, labels, cfg, mask=None):
    """Generate and evaluate one population chunk at a time."""
    xs = np.atleast_2d(xs)
    losses = []
    target_scores = np.ones((len(xs), len(labels)), dtype=np.float32)
    chunk_size = len(xs) if cfg.chunk_size == -1 else cfg.chunk_size
    if not len(xs):
        return losses, target_scores
    for start in range(0, len(xs), chunk_size):
        images = perturb_image(xs[start:start + chunk_size], img, labels, cfg, mask)
        predictions = detector.predict(images, cfg.image_size, cfg.conf_thres)
        chunk_losses, chunk_scores = score_predictions(predictions, labels, cfg.iou_thres)
        losses.extend(chunk_losses)
        target_scores[start:start + len(predictions)] = chunk_scores
        del images, predictions
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return losses, target_scores


def score_predictions(predictions, labels, iou_threshold):
    """Compute exactly the legacy loss, including empty detections."""
    losses = []
    target_scores = np.ones((len(predictions), len(labels)), dtype=np.float32)
    for index, prediction in enumerate(predictions):
        if len(prediction) == 0:
            losses.append(0.0)
            target_scores[index] = 0
        else:
            losses.append(compute_loss(labels, prediction, loss_box_min=target_scores[index],
                                       iou_threshold=iou_threshold))
    return losses, target_scores


def attack_success(x, img, detector, labels, cfg, mask=None):
    losses, target_scores = predict_score(x, img, detector, labels, cfg, mask)
    success = sum(losses) < len(labels) * 0.01
    remaining = np.count_nonzero(target_scores[0]) if len(target_scores) else 0
    print(f"loss_sum: {sum(losses):.6f}; success={success}; remaining_targets={remaining}")
    return bool(success)


def compute_obj_asr(x, img, detector, labels, cfg, mask=None):
    if not labels:
        return 0, 0, 0.0
    _, target_scores = predict_score(x, img, detector, labels, cfg, mask)
    success = int(np.count_nonzero(target_scores[0] == 0))
    total = len(labels)
    return success, total, success / total


def build_bounds(labels, regions, cfg):
    if cfg.bounds_method == "keyregions":
        if sum(label[-2] for label in labels) != len(regions):
            raise ValueError("region count does not match the number of patches")
        bounds = generate_dynamic_bounds_by_keyregions(labels, regions, cfg)
    elif cfg.bounds_method == "target":
        bounds = generate_dynamic_bounds_by_target(labels, cfg)
    else:
        raise ValueError(f"unsupported bounds_method: {cfg.bounds_method}")
    if not bounds or any(not np.isfinite([lo, hi]).all() or lo > hi for lo, hi in bounds):
        raise ValueError("invalid patch bounds; check region coordinates and patch size")
    return bounds


def optimize_image(image, detector, labels, regions, cfg, mask=None):
    """Run the existing DE solver with shared callbacks for either backend."""
    from differential_evolution import differential_evolution

    bounds = build_bounds(labels, regions, cfg)
    population = np.zeros((cfg.popmul * len(bounds), len(bounds)))
    initialization(population, labels, bounds, cfg, init_method=cfg.init_method)
    return differential_evolution(
        lambda xs: predict_score(xs, image, detector, labels, cfg, mask), bounds,
        maxiter=cfg.maxiter, popsize=cfg.popmul, strategy=cfg.de_strategy,
        stagnation_patience=cfg.stagnation_patience,
        exchange=lambda x, trial, index: exchange(x, trial, index, labels),
        callback=lambda x, convergence: attack_success(x, image, detector, labels, cfg, mask),
        recombination=1, atol=-1, polish=False, init=population, disp=True,
    )
