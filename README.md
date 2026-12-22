## Usage Method 使用方法

两个攻击入口共用 `colorfd_attack/`，修改一次公共逻辑即可同时作用于 YOLO 和 Faster R-CNN。

| 文件 | 职责 |
| --- | --- |
| `attack_colorfod.py` | YOLO 入口和原有参数默认值 |
| `attack_colorfod_mmdetection.py` | Faster R-CNN 入口和默认值 |
| `colorfd_attack/config.py` | 公共参数、参数校验和命令行覆盖 |
| `colorfd_attack/detectors.py` | 延迟加载检测器，统一输出为每图 `N×6` 数组 |
| `colorfd_attack/data.py` | 标签读取、原始编号、外部区域匹配 |
| `colorfd_attack/engine.py` | 扰动、损失、动态边界、初始化和差分进化 |
| `colorfd_attack/regions.py` | 颜色遮挡搜索和区域选择 |
| `colorfd_attack/runner.py` | 单图处理、数据集循环、可视化和日志 |

保留了两个旧脚本中的参数默认值。YOLO 原来写死的 `data0` 筛选现在是入口中的
`image_ids=("data0",)`，可用 `--all-images` 取消，也可在 JSON 中设置 `"image_ids": null`。
原来不可用的 `feature` 分支和缺少概率图的 `fod` 初始化会在启动时明确报错。

在项目根目录运行。以下配置使用 800×800 eval 图像和对应模型的关键区域，结果目录
以 `*_result_refactored` 为前缀，自动追加实验参数：

```powershell
python attack_colorfod.py --config configs/attack_yolov5lu_eval.json
python attack_colorfod_mmdetection.py --config configs/attack_fasterrcnn_eval.json
```

只运行指定图像时：

```powershell
python attack_colorfod.py --config configs/attack_yolov5lu_eval.json --image-ids 16493 20795
python attack_colorfod_mmdetection.py --config configs/attack_fasterrcnn_eval.json --image-ids 16493 20795
```

`patch_ratio`、`popmul`、`maxiter`、`fod_areas_source` 已在两个入口脚本的
`AttackConfig` 中显式列出，可直接修改，也可运行时覆盖：

```powershell
python attack_colorfod.py --config configs/attack_yolov5lu_eval.json --patch-ratio 0.2 --popmul 4 --maxiter 200 --fod-areas-source external
python attack_colorfod_mmdetection.py --config configs/attack_fasterrcnn_eval.json --patch-ratio 0.2 --popmul 4 --maxiter 200 --fod-areas-source external
```

`fod_areas_source` 可选 `external`（读取外部区域）或 `search`（搜索区域）。
配置优先级为：**命令行 > JSON > 入口脚本默认值 > 公共默认值**。
JSON 中可覆盖 `AttackConfig` 的任意参数。也可直接修改入口中的默认值，或通过 Python 调用
`main(cfg=AttackConfig(...))`。导入入口或查看 `--help` 不会加载权重或启动攻击。

正式攻击的 DE 阶段增加停滞提前终止参数 `stagnation_patience`，两个入口及各实验 JSON
默认均为 `20`，可通过 `--stagnation-patience 20` 覆盖。设为 `0` 关闭此规则。

```json
"stagnation_patience": 20
```

以初始化种群的总体最优适应度为起点，每代完成父子代选择及逐目标交换后检查总体最优值。
分数严格降低就重置计数；连续 20 代没有改善就在第 20 个停滞代结束时停止，并输出
`[EarlyStop]` 日志，保留当前最优攻击图和检测结果。使用未舍入的实际适应度比较，
任何幅度的改善都计入。原有攻击成功提前终止条件优先，`maxiter` 仍是最大代数。
这项规则不增加检测查询，也不控制关键区域的滑窗搜索阶段。

攻击目标类别 `target_class` 已在两个入口及对应 JSON 中显式列出。入口使用
`target_class: tuple = (2,)`；JSON 使用 `"target_class": [2]`，多个类别则写为 `[2, 3]`。
也可用 `--target-class 2` 或 `--target-class 2 3` 覆盖，命令行优先于 JSON。
填写模型和标签实际使用的类别 ID；该参数表示类别编号，外部区域文件中的 `obj_id` 表示目标序号。

可选的目标序号清单通过 `targets_txt` 指定。默认 `null`，表示按原逻辑处理目标类别中的
所有合格目标。三个船舶 `*_extract_ship.json` 已启用以下配置：

```json
{
  "target_class": [13],
  "targets_txt": "./data/ship/extract/small_workboat_extra.txt"
}
```

清单示例：

```text
00006:all
00103:1
01572:0,1
99999:none
```

`all` 选择该图像中目标类别的全部目标；数字选择指定原始序号；`none` 和未列出的图像
均跳过。序号从 0 开始，按标签文件中属于 `target_class` 的行顺序编号，再执行尺寸和
清单筛选；其他类别不占编号，筛选也不会重新编号。多个目标类别共用这个序号序列。
不存在的序号、重复图像和非法格式会报错；既有尺寸筛选继续生效。

该筛选同时用于 `search` 关键区域搜索、`external` 区域绑定、后续 DE 攻击及 ASR 目标统计。
`regions.txt` 保留原始 `obj_id`。如果同时设置 `image_ids`，实际处理两种图像筛选条件的交集。
可以用 `--targets-txt 文件路径` 覆盖 JSON，或用 `--no-targets` 临时关闭清单筛选；
也可将 JSON 的 `targets_txt` 改为 `null`。例如：

```powershell
python attack_colorfod.py --config configs/attack_yolov5lu_extract_ship.json
python attack_colorfod_mmdetection.py --config configs/attack_fasterrcnn_extract_ship.json
python attack_colorfod.py --config configs/attack_yolov5lu_extract_ship.json --no-targets
```

切换清单或恢复全目标实验时，可设置不同的 `save_dir` 区分实验；现有自动目录名仍由
`patch_ratio`、`popmul`、`maxiter` 和 `fod_areas_source` 组成。

模型路径也可直接在对应 JSON 中修改，运行时通过 `--config` 加载。YOLO 使用
`configs/attack_yolov5lu_eval.json` 中的 `weights_path`：

```json
{
  "weights_path": "./yolov5lu_best.pt"
}
```

Faster R-CNN 使用 `configs/attack_fasterrcnn_eval.json` 中的权重及模型结构配置：

```json
{
  "weights_path": "epoch_25.pth",
  "detector_config": "mmdetection/configs/faster_rcnn/faster-rcnn_r101_fpn_1x_dior.py"
}
```

这些字段已加入上述完整配置，修改字段值即可。可使用绝对路径；相对路径以运行命令时的
工作目录为基准，建议在项目根目录运行。JSON 中的路径建议使用 `/`，Windows 的反斜杠需写成 `\\`。

`save_dir`（以及 `--save-dir`）现在表示目录名前缀，实际目录 `result_dir` 自动命名为：

```text
{save_dir}_ratio{patch_ratio}_mul{popmul}_iter{maxiter}_{fod_areas_source}
```

例如 Faster R-CNN eval 默认配置的结果目录为
`results/plane/eval/fasterrcnn/fasterrcnn_result_refactored_ratio0.15_mul3_iter100_external`。
修改上述任一参数都会使用新的目录名，无需手动修改 `save_dir`。
同一组参数会使用相同目录；命令行和 JSON 覆盖后的最终参数决定目录名。

结果目录包括：

```text
result_dir/
  attack_imgs/             # 攻击图像，保留 *_output.png 文件名
  attack_imgs_detection/   # 检测可视化，保留 *_output_with_box.png 文件名
  times/                   # 每图耗时，保持原格式
  asr_results.txt          # 每图和本次运行的总 ASR，保持原格式
  run_config.json          # 本次使用的完整配置
  image_status.csv         # attacked、missing_label、no_matched_regions 等状态
  fod_areas/               # search 模式默认保存的热力图和区域，按图像编号分目录
```

`run_config.json` 同时保存目录前缀 `save_dir` 和实际目录 `result_dir`；重新加载该配置时，
会根据最终实验参数重新计算实际目录，不会重复追加后缀。设置 `fod_save_dir` 可以单独指定搜索产物路径。
每次运行会重写同一参数组输出目录中的日志；指定图像子集时，ASR 汇总只包含本次选择的图像，
不会合并旧日志。`split_outputs=false` 可恢复图像直接写入结果根目录的旧布局。
标签、关键区域和输入图像必须使用相同像素坐标；不匹配的图像尺寸会直接报错。
搜索模式会按实际生成的区域数量更新补丁数量，兼容提前停止和稀疏原始编号。
搜索结果和外部 `regions.txt` 统一使用左闭右开的 `x1,y1,x2,y2`，
宽高为 `x2-x1`、`y2-y1`，右/下边界可以等于图像宽/高。
搜索区域的宽高至少等于补丁边长；边缘处通过平移保持区域尺寸，
搜索范围本身放不下补丁时会在推理前报出目标编号和尺寸。
旧版本已保存的区域文件不会自动转换；受奇数补丁尺寸问题影响的区域需重新生成。
搜索仍使用 `1 - 最大匹配置信度` 评分，并逐次叠加选中的颜色补丁。
是否提前停止由实际贴图后的检测结果决定，使用配置的 `conf_thres`、`iou_thres` 和目标类别。
常量响应热图保留其响应，未扫描像素不参与峰值选择；黑色补丁与其他颜色一样按覆盖位置生效。
滑窗补齐右/下末端且不重复，预算计算包含末端窗口；极小预算优先保证端点覆盖
（每种颜色最多需要四个窗口作为最低数量），每个区域另增加一次实际贴图复检。

运行本次相关回归测试（CPU，使用模拟检测器，不加载真实权重）：

```powershell
python -m unittest discover -s tests -p "test_attack*.py" -v
python -m unittest discover -s tests -p "test_region*.py" -v
```

## 目标编号与结果核查

外部关键区域的 `obj_id` 使用目标类别（飞机为 class 2）内从 0 开始的原始编号；
其他类别不占用编号，尺寸筛选也不能改变后续飞机的编号。两套攻击代码在读取标签时
同时返回七字段标签和原始编号，用原始编号匹配外部区域；搜索区域时也写出原始编号。

运行 `python tools/audit_attack_obj_ids.py` 可核查 eval 数据的编号匹配，逐图 CSV 和
汇总 JSON 保存在 `reports/attack_obj_id_audit/`，不会修改实验结果。默认按本项目 eval
图像的 800×800 坐标核查，可用 `--image-size` 指定其他尺寸。核查使用当前标签、区域和
类别/尺寸筛选条件重建旧匹配，并与已保存的 ASR 目标数比对，不能代替重新推理。

当前这两组 eval 结果中，`16493.jpg` 存在错配，`20795.jpg` 被跳过；修复后应重跑这两张
并重新汇总指标。运行前仍需设置对应实验的数据、关键区域和输出路径及图像尺寸；
当前 YOLO 脚本默认配置指向另一组 640 像素的 simulation 数据。

## Requirements:

* Pytorch 1.13.1

* Python 3.8

* MMDetection3.x
