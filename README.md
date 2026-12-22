# ColorFD

ColorFD 用于评估遥感图像中目标检测器对彩色方块扰动的鲁棒性。它可以读取已有关键区域，也可以通过颜色遮挡搜索区域，再用差分进化优化方块的位置与颜色。仓库提供飞机和船舶实验配置，支持 YOLOv3u、YOLOv5lu 和 Faster R-CNN。

ColorFD evaluates object detector robustness to colored patches in remote sensing imagery. It supports precomputed or searched regions, differential evolution, and target-level evaluation with YOLO and Faster R-CNN.

[快速开始](#快速开始) · [输入格式](#输入格式) · [实验配置](#实验配置) · [结果与评估](#结果与评估) · [Faster R-CNN](#faster-r-cnn) · [代码导航](#代码导航)

> 仓库提供代码和实验配置。图像、标注、模型权重、外部区域、目标清单和搜索用的颜色表需自行准备。只查看命令行帮助和解析配置无需这些文件。

## 快速开始

以下命令均在仓库根目录运行。首次使用建议先选 YOLO，确认一张图像能完成处理，再运行整组实验。

### 1. 创建环境

参考环境 `onepixel` 使用 Python 3.8.20、PyTorch 1.13.1+cu117、torchvision 0.14.1+cu117 和 Ultralytics 8.3.205。[requirements.txt](requirements.txt) 仅记录主要依赖。已有该环境可直接运行 `conda activate onepixel`，然后跳到[检查安装](#2-检查安装)。

以下命令适用于使用 CUDA 11.7 版 PyTorch 的 Windows 或 Linux 环境。其他平台及 CPU 版本请按 [PyTorch 历史版本安装说明](https://pytorch.org/get-started/previous-versions/) 选择对应的安装命令。

```bash
git clone https://github.com/mingzhixin/ColorFD.git
cd ColorFD
conda create -n onepixel python=3.8.20 -y
conda activate onepixel
python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
```

默认安装公共依赖和 YOLO 后端。使用 Faster R-CNN 时还需完成[额外安装与适配](#faster-r-cnn)。

### 2. 检查安装

```bash
python -c "import torch, torchvision, ultralytics, cv2, scipy; from colorfd_attack import runner, regions; print(torch.__version__, torch.cuda.is_available())"
python attack_colorfod.py --help
```

第一条命令输出 PyTorch 版本和 CUDA 可用状态。若输出 `False`，可在运行 YOLO 时指定 `--device cpu`。部分配置使用 `cuda:1`，只有一张显卡时请指定 `--device cuda:0`。

### 3. 运行一个样本

以 [YOLOv5lu 飞机评估配置](configs/attack_yolov5lu_eval.json) 为例，将下面的完整示例保存为 `configs/local.json`，并按需调整路径。所有相对路径均从仓库根目录解析。

```json
{
  "weights_path": "./weights/yolov5lu_best.pt",
  "data_dir": "./data/plane/eval",
  "images_subdir": "images",
  "labels_subdir": "labels",
  "image_size": 800,
  "image_ids": null,
  "target_class": [2],
  "fod_areas_source": "external",
  "external_fod_areas_dir": "./data/plane/eval/keyregions",
  "save_dir": "./results/plane/demo"
}
```

按下方结构准备一个真实样本。示例中的 `00001` 可替换为自己的图像编号，权重的类别顺序须与标签一致。

```text
weights/yolov5lu_best.pt
data/plane/eval/
├── images/00001.jpg
├── labels/00001.txt
└── keyregions/00001.txt
```

```bash
python attack_colorfod.py --config configs/local.json --image-ids 00001 --device cuda:0
```

终端会打印实际输出目录。先查看 `image_status.csv`，确认该图的状态为 `attacked`。处理整个目录时，去掉 `--image-ids 00001`，并用 `--save-dir ./results/plane/full` 区分两次运行。

## 输入格式

| 输入 | 格式与约定 |
| --- | --- |
| 图像 | 主程序读取 `.jpg` 和 `.png`。宽和高都必须等于 `image_size`，随附配置均为 800 × 800。 |
| 标签 | 每张图对应一个同名 `.txt`。每行是 YOLO 格式的 `class_id center_x center_y width height`，后四项归一化到图像宽高。 |
| 外部区域 | 每行是 `obj_id x1 y1 x2 y2`，支持空格或逗号。使用像素坐标，左上角包含、右下角不包含。同一目标可有多行。 |
| 目标清单 | 可选的 `targets_txt` 文件。每行指定一个图像编号及其目标序号，保留图像编号的前导零。 |
| 颜色表 | 仅搜索模式需要。默认读取根目录的 `16color.txt`，每行写一组逗号分隔的 RGB 整数，例如 `255,0,0`。可用 JSON 字段 `color_file` 指向其他路径。 |

**如何确定目标序号？**

`target_class` 选择类别。程序按标签文件顺序，只给选中类别的目标从 0 开始编号，得到 `obj_id`。尺寸筛选和目标清单筛选都不会重新编号。例如，飞机类别为 2 时，第一架飞机的区域可写为 `0 360 380 440 420`。外部模式会跳过没有匹配区域的目标。

<details>
<summary>按图像选择目标</summary>

```text
00001:all
00002:0,2
00003:none
```

上例选择第一张图中的所有合格目标、第二张图中的第 0 和第 2 号目标，并跳过第三张图。启用清单后，未列出的图像也会跳过。`--image-ids` 与清单取交集。`--all-images` 清除图像编号过滤，`--no-targets` 解除清单过滤。

</details>

## 实验配置

[configs/](configs/) 中有 20 份预设。文件名中的 `<model>` 可替换为 `yolov3u`、`yolov5lu` 或 `fasterrcnn`。飞机和船舶配置使用的类别编号分别为 2 和 13。

| 文件名                                                                                              |  数量 | 实验用途                      |
| ------------------------------------------------------------------------------------------------ | --: | ------------------------- |
| `attack_<model>_eval.json`                                                                       |   3 | 飞机评估集，使用预计算的共有特征区域        |
| `attack_<model>_eval_plane.json`                                                                 |   3 | 飞机评估集，使用目标清单和 `nolead` 区域 |
| `attack_<model>_eval_ship.json`、`attack_<model>_eval_ship_nolead.json`                           |   6 | 船舶评估集，两种区域来源              |
| `attack_<model>_extract_ship.json`、`attack_<model>_extract_ship_nolead.json`                     |   6 | 船舶提取集，两种区域来源              |
| `attack_yolov5lu_extract_plane_hyperparam.json`、`attack_yolov5lu_extract_plane_hyperparam2.json` |   2 | 飞机提取集，比较不同的补丁尺寸比例         |

参数优先级从高到低为命令行、JSON、入口脚本、[公共默认值](colorfd_attack/config.py)。YOLO 入口不传配置时默认仅处理 `data0`，并使用 640 × 640 的模拟图像设置。

### 选择区域来源

所有预设按当前入口解析后均使用 `external`。`extract` 表示数据划分。需要重新搜索关键区域时，应显式选择 `search`。

- **external** 从 `external_fod_areas_dir` 依次查找 `<图像编号>.txt`、`<图像编号>/regions.txt`、`regions.txt`。最后一种布局会让所有图像共用一份区域文件。
- **search** 读取颜色表并搜索区域，默认将结果写入 `fod_areas/<图像编号>/`。如只需生成区域，可在 JSON 中设置 `"extract_only_fod_areas": true`。

```bash
python attack_colorfod.py --config configs/attack_yolov3u_eval.json --device cuda:0
python attack_colorfod.py --config configs/attack_yolov5lu_extract_ship.json --fod-areas-source search --device cuda:0
```

### 常用参数

| 命令行选项 | 作用 |
| --- | --- |
| `--target-class` | 一个或多个类别编号，按空格分隔 |
| `--patch-ratio` | 方块边长相对于目标框面积平方根的比例 |
| `--popmul`、`--maxiter` | 差分进化的种群倍数及最大迭代次数 |
| `--stagnation-patience` | 连续多少代无改善后停止，设为 0 关闭。各预设取值不同 |
| `--save-dir` | 输出目录前缀，程序会追加实验参数 |

显存不足时可在 JSON 中减小 `chunk_size`。使用不同权重、类别或目标清单时，建议同时修改 `save_dir`。

## 结果与评估

输出目录按 `{save_dir}_ratio{patch_ratio}_mul{popmul}_iter{maxiter}_{fod_areas_source}` 命名。快速开始示例的默认结果目录为 `results/plane/demo_ratio0.15_mul3_iter100_external/`。

| 文件或目录 | 内容 |
| --- | --- |
| `run_config.json` | 本次运行的完整配置，可传给 `--config` 复用 |
| `image_status.csv` | 每张图的处理状态、成功数、目标数和耗时 |
| `asr_results.txt` | 逐图统计和本次运行的目标级攻击成功率（ASR） |
| `attack_imgs/`、`attack_imgs_detection/` | 扰动图像和带检测框的预览图 |
| `times/`、`fod_areas/` | 每张图的耗时及搜索模式下的区域结果 |

> 同一路径再次运行会重写配置和统计日志，已有图像可能保留。比较不同实验或子集时请使用独立的输出目录。

### 独立计算 AP 和 ASR

AP 是指定类别在给定 IoU 阈值下的平均精度。独立 ASR 脚本统计选中标注中未被同类检测框匹配的比例。主程序只统计实际参与处理的目标。独立脚本使用选中的标注，未先筛除原图本来就没有检出的目标。比较结果前请统一图像、目标清单和阈值。

下面以船舶评估集为例。脚本有本地默认路径，请显式提供输入参数。评估扰动结果时，将 `--images_dir` 改为本次运行的 `attack_imgs` 目录，标签仍使用原始标注。

```bash
python compute_ap.py --weights yolov5lu_best.pt --images_dir data/ship/eval/images --labels_dir data/ship/eval/labels --targets_txt data/ship/eval/small_workboat_extra.txt --target_class 13 --imgsz 800 --conf 0.3 --iou_thres 0.5
python compute_asr_target.py --weights yolov5lu_best.pt --images_dir data/ship/eval/images --labels_dir data/ship/eval/labels --targets_txt data/ship/eval/small_workboat_extra.txt --target_class 13 --imgsz 800 --conf_thres 0.3 --iou_thres 0.3
```

Faster R-CNN 对应脚本为 [compute_ap_mmdetection.py](compute_ap_mmdetection.py) 和 [compute_asr_target_mmdetection.py](compute_asr_target_mmdetection.py)。两者均用 `--conf_thres` 设置置信度阈值，用 `--config` 指定检测器的 Python 配置文件。

## Faster R-CNN

该后端依赖自定义的 MMDetection 推理接口和 DIOR 数据集注册。建议在独立环境中完成以下步骤，避免影响其他项目。

1. 按快速开始安装公共依赖。对 PyTorch 1.13.1 和 CUDA 11.7 的组合，使用以下额外依赖。其他组合请查阅 [MMCV 安装说明](https://mmcv.readthedocs.io/en/latest/get_started/installation.html)。

   ```bash
   python -m pip install mmengine==0.10.7
   python -m pip install mmcv==2.0.0rc4 -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13/index.html
   python -m pip install mmdet==3.3.0
   ```

2. 备份当前环境中下表右侧的文件，再将仓库中的对应文件复制到这些位置。安装目录可通过 `python -c "import mmengine, mmdet; print(mmengine.__file__, mmdet.__file__)"` 查询。

   | 仓库文件 | 当前环境中的目标位置 |
   | --- | --- |
   | [base_model.py](mmdetection/base_model.py) | `mmengine/model/base_model/base_model.py` |
   | [base.py](mmdetection/base.py) | `mmdet/models/detectors/base.py` |
   | [two_stage.py](mmdetection/two_stage.py) | `mmdet/models/detectors/two_stage.py` |

3. [DIOR 配置](mmdetection/configs/_base_/datasets/dior_voc.py) 引用了 `DIORDataset`。仓库未附该数据集类，请使用已注册此类的 MMDetection 环境，或先在自己的环境中提供并注册相应实现。仅安装上述三个包无法补全这个类。检查配置中的 `data_root` 和本地路径。

4. 检查自定义接口和数据集注册，确认 `weights_path` 与实际文件名一致后运行。不同预设分别使用 `epoch_25.pth` 或 `fasterrcnn_25.pth`。

   ```bash
   python -c "from mmengine.model import BaseModel; from mmdet.models.detectors import TwoStageDetector; import mmdet.datasets; from mmdet.registry import DATASETS; assert hasattr(BaseModel, 'attack_result_step') and hasattr(TwoStageDetector, 'predict_attack'); assert DATASETS.get('DIORDataset') is not None; print('OK')"
   python attack_colorfod_mmdetection.py --config configs/attack_fasterrcnn_eval.json --device cuda:0
   ```

## 代码导航

| 模块 | 用途 |
| --- | --- |
| [attack_colorfod.py](attack_colorfod.py) · [attack_colorfod_mmdetection.py](attack_colorfod_mmdetection.py) | YOLO 与 Faster R-CNN 入口 |
| [colorfd_attack/](colorfd_attack/) | 参数解析、数据读取、检测器适配、区域搜索和实验调度 |
| [differential_evolution.py](differential_evolution.py) · [utils.py](utils.py) | 基于 SciPy 实现的差分进化、框匹配和损失计算 |
| [find_common_features.py](find_common_features.py) · [apply_common_features.py](apply_common_features.py) | 根据方向标注和关键区域生成共有热力图，再映射到其他目标。用 `--heat_npy` 指定生成的 `.npy` 文件 |
| [tools/audit_attack_obj_ids.py](tools/audit_attack_obj_ids.py) | 使用飞机评估集的标注、区域和已有日志核查目标编号，默认路径见脚本中的 `MODELS` |
