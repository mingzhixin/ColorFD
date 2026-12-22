"""YOLO entry point. Configure defaults here or pass --config experiment.json."""

from dataclasses import dataclass
from typing import Optional

from colorfd_attack.config import AttackConfig as CommonAttackConfig, parse_config


@dataclass(frozen=True)
class AttackConfig(CommonAttackConfig):
    # 常用实验参数：可直接在这里修改，也可通过命令行覆盖。
    patch_ratio: float = 0.15
    popmul: int = 3
    maxiter: int = 100
    stagnation_patience: int = 20  # 连续多少代总体最优适应度未改善就停止；0 关闭
    fod_areas_source: str = "external"  # external 或 search
    target_class: tuple = (2,)  # 目标类别 ID，支持多个，例如 (2, 3)
    targets_txt: Optional[str] = None  # 可选：图像及目标原始序号清单；None 表示不筛选

    detector: str = "yolo"
    seed: int = 420
    images_subdir: str = "simulation_sample"
    labels_subdir: str = "simulation_sample_label"
    image_size: int = 640
    chunk_size: int = 32
    # 模型路径：可在 JSON 中用同名字段覆盖。
    weights_path: str = "./yolov5lu_best.pt"
    detector_config: str = ""
    external_fod_areas_dir: str = "./data/simulation_sample_keyregions"
    save_dir: str = "./result_simulation"
    # Preserve the previous data0-only run; --all-images clears this filter.
    image_ids: tuple = ("data0",)


def main(cfg=None, argv=None):
    config = cfg if cfg is not None else parse_config(AttackConfig(), argv)
    from colorfd_attack.runner import run_attack
    return run_attack(config)


if __name__ == "__main__":
    main()
