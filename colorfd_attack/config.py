"""Common parameters; detector-specific defaults live in the two entry scripts."""

from dataclasses import asdict, dataclass, replace
from typing import Optional, Tuple
import argparse
import json
from pathlib import Path


@dataclass(frozen=True)
class AttackConfig:
    # Reproducibility and data. Labels and region files use image_size pixels.
    seed: int = 42
    device: str = "cuda:0"
    data_dir: str = "./data"
    images_subdir: str = "samples"
    labels_subdir: str = "samples_labels"
    image_size: int = 800
    image_ids: Optional[Tuple[str, ...]] = None
    target_class: Tuple[int, ...] = (2,)
    targets_txt: Optional[str] = None  # Optional image_id: original_obj_ids selection.
    min_size: int = 20
    max_size: int = 500

    # Detector. Only the selected backend is imported when the attack starts.
    detector: str = "fasterrcnn"
    weights_path: str = "epoch_25.pth"
    detector_config: str = "mmdetection/configs/faster_rcnn/faster-rcnn_r101_fpn_1x_dior.py"
    conf_thres: float = 0.3
    iou_thres: float = 0.3
    chunk_size: int = 64  # -1 means one batch; positive values limit memory.

    # Differential evolution and square color patches.
    popmul: int = 3
    maxiter: int = 100
    stagnation_patience: int = 20  # Consecutive DE generations without improvement; 0 disables.
    de_strategy: str = "randtobest1bin"
    patch_ratio: float = 0.15
    init_method: str = "random"
    bounds_method: str = "keyregions"
    attack_expand: bool = False
    attack_expand_ratio: float = 0.5

    # Key regions, loaded externally or searched by color occlusion.
    key_area_method: str = "fod_color"
    fod_areas_source: str = "external"
    external_fod_areas_dir: str = "./data/fasterrcnn_keyregions_valuearea0.85_16_0.3"
    external_fod_areas_filename: str = "regions.txt"
    external_fod_areas_px: float = 1.0
    extract_only_fod_areas: bool = False
    color_file: str = "16color.txt"
    fod_expand: bool = True
    fod_expand_ratio: float = 0.5
    divide_number: int = 5
    conv_ratio: float = 1.0
    conv_stride: int = 3  # Kept for old configurations; stride uses the budget below.
    fod_budget_per_region: int = 40000
    fod_peakiness_th: float = 2.0
    region_small_stride: int = 1
    fod_save_dir: Optional[str] = None

    # Directory prefix; the four experiment parameters are appended automatically.
    save_dir: str = "./result"
    split_outputs: bool = True

    def validate(self):
        if self.detector not in ("yolo", "fasterrcnn"):
            raise ValueError("detector must be 'yolo' or 'fasterrcnn'")
        if self.chunk_size == 0 or self.chunk_size < -1:
            raise ValueError("chunk_size must be -1 or positive")
        if self.image_size <= 0 or not 0 < self.min_size <= self.max_size:
            raise ValueError("image_size and label size limits must be positive")
        if not 0 < self.patch_ratio <= 1 or self.popmul < 1 or self.maxiter < 0:
            raise ValueError("invalid patch_ratio, popmul, or maxiter")
        if type(self.stagnation_patience) is not int or self.stagnation_patience < 0:
            raise ValueError("stagnation_patience must be a nonnegative integer")
        if not 0 <= self.conf_thres <= 1 or not 0 <= self.iou_thres <= 1:
            raise ValueError("confidence and IoU thresholds must be in [0, 1]")
        if self.fod_areas_source not in ("external", "search"):
            raise ValueError("fod_areas_source must be 'external' or 'search'")
        if self.bounds_method not in ("target", "keyregions"):
            raise ValueError("bounds_method must be 'target' or 'keyregions'; feature is unimplemented")
        if self.init_method != "random":
            raise ValueError("only random initialization is supported by the attack pipeline")
        if self.key_area_method != "fod_color":
            raise ValueError("only fod_color region search is implemented")
        if self.conv_ratio <= 0 or self.fod_budget_per_region <= 0:
            raise ValueError("conv_ratio and fod_budget_per_region must be positive")
        if self.external_fod_areas_px < 0 or self.attack_expand_ratio < 0 or self.fod_expand_ratio < 0:
            raise ValueError("region expansion parameters must be nonnegative")
        if not self.target_class:
            raise ValueError("target_class must not be empty")
        if any(type(class_id) is not int or class_id < 0 for class_id in self.target_class):
            raise ValueError("target_class must contain nonnegative integer class IDs")
        if len(set(self.target_class)) != len(self.target_class):
            raise ValueError("target_class must not contain duplicate IDs")
        if self.targets_txt is not None and (not isinstance(self.targets_txt, str) or not self.targets_txt.strip()):
            raise ValueError("targets_txt must be a nonempty path string or null")
        return self

    @property
    def result_dir(self):
        """Resolve the experiment directory after all configuration overrides."""
        base = Path(self.save_dir)
        name = (f"{base.name or 'result'}_ratio{self.patch_ratio}_mul{self.popmul}"
                f"_iter{self.maxiter}_{self.fod_areas_source}")
        return base.parent / name

    def to_dict(self):
        values = asdict(self)
        values["result_dir"] = str(self.result_dir)
        return values


def parse_config(defaults, argv=None):
    """Override entry-script defaults using JSON and a few common CLI switches."""
    parser = argparse.ArgumentParser(description="ColorFD color-patch attack")
    parser.add_argument("--config", type=Path, help="JSON file overriding AttackConfig fields")
    parser.add_argument("--image-ids", nargs="+", help="Only process these stems or filenames")
    parser.add_argument("--all-images", action="store_true", help="Clear the configured image_ids filter")
    parser.add_argument("--device")
    parser.add_argument("--target-class", type=int, nargs="+", help="Target class IDs, e.g. --target-class 2 or --target-class 2 3")
    targets_group = parser.add_mutually_exclusive_group()
    targets_group.add_argument("--targets-txt", help="Optional image_id: original_obj_ids selection file")
    targets_group.add_argument("--no-targets", action="store_true", help="Disable the targets_txt selection from JSON/defaults")
    parser.add_argument("--save-dir", help="Directory prefix; experiment parameters are appended automatically")
    parser.add_argument("--patch-ratio", type=float, help="Patch side-length ratio, in (0, 1]")
    parser.add_argument("--popmul", type=int, help="DE population multiplier, at least 1")
    parser.add_argument("--maxiter", type=int, help="Maximum DE iterations, at least 0")
    parser.add_argument("--stagnation-patience", type=int,
                        help="Stop after this many DE generations without improvement; 0 disables")
    parser.add_argument("--fod-areas-source", choices=("external", "search"),
                        help="Load external key regions or search them")
    args = parser.parse_args(argv)
    updates = {}
    if args.config:
        updates.update(json.loads(args.config.read_text(encoding="utf-8-sig")))
        # Saved run configs include this derived path; recalculate it from the
        # current parameters instead of treating it as an editable setting.
        updates.pop("result_dir", None)
    for key in ("device", "target_class", "targets_txt", "save_dir", "patch_ratio", "popmul", "maxiter", "stagnation_patience", "fod_areas_source"):
        if getattr(args, key) is not None:
            updates[key] = getattr(args, key)
    if args.no_targets:
        updates["targets_txt"] = None
    if args.all_images and args.image_ids:
        parser.error("--all-images and --image-ids cannot be combined")
    if args.all_images:
        updates["image_ids"] = None
    elif args.image_ids:
        updates["image_ids"] = tuple(Path(name).stem for name in args.image_ids)
    for key in ("target_class", "image_ids"):
        if updates.get(key) is not None:
            updates[key] = tuple(updates[key])
    return replace(defaults, **updates).validate()
