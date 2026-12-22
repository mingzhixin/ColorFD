"""Dataset loop, image processing, and experiment outputs shared by both models."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm

from .config import AttackConfig
from .data import (
    _read_filtered_labels, apply_external_fod_areas_to_labels,
    list_image_files, load_external_fod_areas_for_image, load_fod_colors,
    load_target_subset,
)
from .detectors import load_detector
from .engine import optimize_image, perturb_image, score_predictions


@dataclass(frozen=True)
class ImageResult:
    image: str
    success: int
    total: int
    elapsed: float
    status: str = "attacked"

    @property
    def asr(self):
        return self.success / self.total if self.total else 0.0


def init_environment(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    elif cfg.device.startswith("cuda"):
        raise RuntimeError("CUDA is unavailable; use --device cpu or select a CUDA environment")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_image(path, cfg):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    if image.shape[:2] != (cfg.image_size, cfg.image_size):
        raise ValueError(f"{path}: actual size {image.shape[:2]} differs from image_size={cfg.image_size}; "
                         "labels and external regions must use the same pixel coordinates")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div(255).to(cfg.device)


def prepare_regions(image, detector, labels, obj_ids, name, colors, cfg):
    if cfg.fod_areas_source == "external":
        groups = load_external_fod_areas_for_image(name, cfg)
        return apply_external_fod_areas_to_labels(labels, groups, cfg, obj_ids)

    from .regions import search_regions

    search_dir = (Path(cfg.fod_save_dir) if cfg.fod_save_dir else cfg.result_dir / "fod_areas") / name
    groups = search_regions(image.unsqueeze(0).clone(), detector, labels,
                            str(search_dir), colors, cfg, obj_ids)
    # Searched regions already have their final pixel bounds. Early stopping can
    # yield fewer regions than requested; bind the actual counts to each label.
    return apply_external_fod_areas_to_labels(
        labels, groups, replace(cfg, external_fod_areas_px=0.0), obj_ids)


def save_attack_images(image_batch, predictions, name, cfg):
    root = cfg.result_dir
    attack_dir = root / "attack_imgs" if cfg.split_outputs else root
    detection_dir = root / "attack_imgs_detection" if cfg.split_outputs else root
    attack_dir.mkdir(parents=True, exist_ok=True)
    detection_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{name}-iter{cfg.maxiter}-ratio{cfg.patch_ratio}-mul{cfg.popmul}"
    rgb = (image_batch[0].detach().permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    attack_path = attack_dir / f"{stem}_output.png"
    if not cv2.imwrite(str(attack_path), image):
        raise OSError(f"failed to save attack image: {attack_path}")
    for prediction in predictions[0]:
        x1, y1, x2, y2 = prediction[:4].astype(int)
        score, class_id = prediction[4:]
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"{int(class_id)} {score:.2f}", (x1, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    detection_path = detection_dir / f"{stem}_output_with_box.png"
    if not cv2.imwrite(str(detection_path), image):
        raise OSError(f"failed to save detection image: {detection_path}")


def process_one_image(image_file, detector, colors, cfg, target_subset=None):
    """Keep original IDs through filtering and run one complete attack."""
    started = time.perf_counter()
    name = Path(image_file).stem
    label_path = Path(cfg.data_dir) / cfg.labels_subdir / f"{name}.txt"

    def result(success=0, total=0, status="attacked"):
        return ImageResult(image_file, success, total, time.perf_counter() - started, status)

    if target_subset is None and getattr(cfg, "targets_txt", None):
        target_subset = load_target_subset(cfg.targets_txt)
    rule = target_subset.get(name, 'none') if target_subset is not None else 'all'
    if rule == 'none':
        return result(status="not_selected")
    if not label_path.is_file():
        return result(status="missing_label")
    labels, obj_ids = _read_filtered_labels(
        label_path, cfg, selected_obj_ids=None if rule == 'all' else rule)
    if not labels:
        return result(status="no_selected_targets_after_size_filter" if rule != 'all'
                      else "no_targets_after_size_filter")
    image = load_image(Path(cfg.data_dir) / cfg.images_subdir / image_file, cfg)
    labels, regions = prepare_regions(image, detector, labels, obj_ids, name, colors, cfg)
    if not labels:
        return result(status="no_matched_regions")
    if cfg.extract_only_fod_areas:
        return result(status="regions_only")

    attack = optimize_image(image, detector, labels, regions, cfg)
    image_batch = perturb_image(attack.x, image, labels, cfg)
    # Reuse final predictions for both visualization and ASR.
    predictions = detector.predict(image_batch, cfg.image_size, cfg.conf_thres)
    _, target_scores = score_predictions(predictions, labels, cfg.iou_thres)
    success = int(np.count_nonzero(target_scores[0] == 0))
    save_attack_images(image_batch, predictions, name, cfg)
    return result(success, len(labels))


def run_attack(cfg: AttackConfig, detector=None):
    """Run a full dataset or the configured subset, saving reproducible settings."""
    cfg.validate()
    target_subset = load_target_subset(cfg.targets_txt) if cfg.targets_txt else None
    images_dir = Path(cfg.data_dir) / cfg.images_subdir
    labels_dir = Path(cfg.data_dir) / cfg.labels_subdir
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"check image and label directories: {images_dir}, {labels_dir}")
    images = sorted(list_image_files(images_dir))
    if cfg.image_ids is not None:
        selected = {Path(name).stem for name in cfg.image_ids}
        missing = selected - {Path(name).stem for name in images}
        if missing:
            raise FileNotFoundError(f"requested images not found: {sorted(missing)}")
        images = [name for name in images if Path(name).stem in selected]
    if target_subset is not None:
        images = [name for name in images if target_subset.get(Path(name).stem, 'none') != 'none']
    if not images:
        raise ValueError("no images selected")
    colors = load_fod_colors(cfg.color_file) if cfg.fod_areas_source == "search" else []
    init_environment(cfg)
    detector = detector if detector is not None else load_detector(cfg)
    root = cfg.result_dir
    print(f"[Output] {root.resolve()}")
    times_dir = root / "times"
    times_dir.mkdir(parents=True, exist_ok=True)
    (root / "run_config.json").write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    results = []
    started = time.perf_counter()
    # Stream records, so completed images remain recorded if a later image fails.
    with (root / "asr_results.txt").open("w", encoding="utf-8") as asr_file, \
            (root / "image_status.csv").open("w", encoding="utf-8") as status_file:
        asr_file.write("Image, Success, Total, ASR\n")
        status_file.write("image,status,success,total,seconds\n")
        for image in tqdm(images, desc="ColorFD"):
            result = process_one_image(image, detector, colors, cfg, target_subset=target_subset)
            results.append(result)
            status_file.write(f"{image},{result.status},{result.success},{result.total},{result.elapsed:.2f}\n")
            status_file.flush()
            if result.status != "regions_only":
                asr_file.write(f"{image}, {result.success}, {result.total}, {result.asr:.4f}\n")
                asr_file.flush()
            (times_dir / f"{Path(image).stem}.txt").write_text(
                f"image: {image}\ntime: {result.elapsed:.2f} seconds\n", encoding="utf-8")
            print(f"[ASR] {image}: {result.success}/{result.total}, {result.asr:.4f}; {result.status}")
        success = sum(result.success for result in results)
        total = sum(result.total for result in results)
        if total:
            summary = f"Success {success}/{total} = {success / total:.4f}"
            asr_file.write(f"\n==== Dataset-level ASR ====\n{summary}\n")
            print(summary)
    print(f"Elapsed: {time.perf_counter() - started:.2f}s")
    return results
