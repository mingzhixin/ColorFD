"""Faster R-CNN entry point. Shared attack logic lives in colorfd_attack/."""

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

    # Common defaults match the original Faster R-CNN script.
    detector: str = "fasterrcnn"
    # 模型路径：可在 JSON 中用同名字段覆盖。
    weights_path: str = "epoch_25.pth"
    detector_config: str = "mmdetection/configs/faster_rcnn/faster-rcnn_r101_fpn_1x_dior.py"


def main(cfg=None, argv=None):
    config = cfg if cfg is not None else parse_config(AttackConfig(), argv)
    from colorfd_attack.runner import run_attack
    return run_attack(config)


if __name__ == "__main__":
    main()
