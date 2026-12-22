import cv2
import torch
import numpy as np
from scipy import ndimage


def find_hot_region(input, bounds=None, threshold_ratio=0.7, min_size=12, max_size=40, valid_mask=None):
    """找到以最大值为中心的高值矩形区域。

    兼容原接口与返回值：
      - 返回 max_pos: (cy, cx)
      - 返回 region: (x_min, y_min, x_max, y_max)，左闭右开。
        bounds 使用同一约定；宽高分别为 x_max-x_min、y_max-y_min。

    新增功能：
      - 当存在多个最大值像素时：
        1) 先对高响应 mask 做连通域；
        2) 只在“包含最大值”的连通域集合里选面积(像素数)最大的那个；
        3) max_pos 取该连通域内某个最大值像素（选离连通域质心最近的最大值像素，保证是最大值点）。

    注意：mask 在 bounds 内生效，且使用 >= 以确保最大值像素不会被排除。
    valid_mask 可标记实际扫描的像素，未扫描位置不参与峰值和连通域选择。
    """

    if isinstance(input, torch.Tensor):
        x = input.clone().cpu().numpy()
    else:
        x = np.asarray(input)

    H, W = x.shape
    if isinstance(valid_mask, torch.Tensor):
        valid_mask = valid_mask.detach().cpu().numpy()
    valid = np.ones_like(x, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid.shape != x.shape:
        raise ValueError("valid_mask must have the same shape as the heatmap")

    min_size, max_size = int(min_size), int(max_size)
    if not 1 <= min_size <= max_size:
        raise ValueError("region sizes must satisfy 1 <= min_size <= max_size")

    # 左闭右开边界，与 NumPy/PyTorch 切片及补丁位置边界保持一致。
    if bounds is not None:
        xmin_b, ymin_b, xmax_b, ymax_b = bounds
    else:
        xmin_b, ymin_b, xmax_b, ymax_b = 0, 0, W, H

    xmin_b, ymin_b = max(0, int(xmin_b)), max(0, int(ymin_b))
    xmax_b, ymax_b = min(W, int(xmax_b)), min(H, int(ymax_b))
    if xmax_b - xmin_b < min_size or ymax_b - ymin_b < min_size:
        raise ValueError("heatmap bounds cannot fit min_size region")
    roi = x[ymin_b:ymax_b, xmin_b:xmax_b]
    valid_roi = valid[ymin_b:ymax_b, xmin_b:xmax_b]
    if not valid_roi.any():
        raise ValueError("no scanned pixels in heatmap bounds")

    # 仅在 bounds 内找最大值（更符合调用侧语义）
    max_val = float(roi[valid_roi].max())
    # 所有最大值点（全局坐标）
    max_ys, max_xs = np.where((roi == max_val) & valid_roi)
    max_points = list(zip((max_ys + ymin_b).tolist(), (max_xs + xmin_b).tolist()))  # [(y,x), ...]

    # 阈值 mask（只在 bounds 内生效；用 >= 确保最大值包含进来）
    thr = max_val * float(threshold_ratio)
    mask = np.zeros_like(x, dtype=bool)
    mask_roi = (roi >= thr) & valid_roi
    mask[ymin_b:ymax_b, xmin_b:xmax_b] = mask_roi

    labeled, num = ndimage.label(mask)

    # 收集“包含最大值”的连通域 id
    candidate_ids = []
    for (yy, xx) in max_points:
        lab = int(labeled[yy, xx])
        if lab != 0:
            candidate_ids.append(lab)

    # 选择面积最大的那个连通域（面积=mask中像素数）
    best_id = None
    best_area = -1
    # 去重后遍历
    for lab in set(candidate_ids):
        area = int(np.sum(labeled == lab))
        if area > best_area:
            best_area = area
            best_id = lab
    label_id = int(best_id)

    region_mask = (labeled == label_id)
    ys, xs = np.where(region_mask)

    # 在被选连通域内选择一个“最大值点”作为 max_pos（保证是最大值）
    # 规则：选离连通域质心最近的最大值像素（更稳定）
    ry = float(ys.mean())
    rx = float(xs.mean())
    max_in_region = [(yy, xx) for (yy, xx) in max_points if region_mask[yy, xx]]

    d2 = [(yy - ry) ** 2 + (xx - rx) ** 2 for (yy, xx) in max_in_region]
    max_pos = max_in_region[int(np.argmin(d2))]
    cy, cx = max_pos

    # 连通域 bbox
    y_min0, y_max0 = int(ys.min()), int(ys.max())
    x_min0, x_max0 = int(xs.min()), int(xs.max())

    h = y_max0 - y_min0 + 1
    w = x_max0 - x_min0 + 1

    # 先确定完整宽高，再平移进 bounds。奇数边长不会因半径取整而少一像素。
    region_h = min(max(h, min_size), max_size, ymax_b - ymin_b)
    region_w = min(max(w, min_size), max_size, xmax_b - xmin_b)
    y_min = max(ymin_b, min(cy - region_h // 2, ymax_b - region_h))
    x_min = max(xmin_b, min(cx - region_w // 2, xmax_b - region_w))
    y_max = y_min + region_h
    x_max = x_min + region_w

    return max_pos, (x_min, y_min, x_max, y_max)


def find_dense_hotspot(tensor, thr_ratio=0.7, min_size=12, max_size=50):
    from sklearn.cluster import DBSCAN

    x = tensor.cpu().numpy()
    H, W = x.shape

    thr = x.max() * thr_ratio
    pts = np.column_stack(np.where(x > thr))  # (y,x)

    clustering = DBSCAN(eps=3, min_samples=5).fit(pts)
    labels = clustering.labels_

    best_score = -1
    best_box = None

    for lab in set(labels):
        if lab == -1:
            continue  # noise
        mask = (labels == lab)
        ys, xs = pts[mask][:, 0], pts[mask][:, 1]
        vals = x[ys, xs]

        score = vals.mean() * len(vals)  # 综合密度 & 数量
        y1, y2 = ys.min(), ys.max()
        x1, x2 = xs.min(), xs.max()

        if score > best_score:
            best_score = score
            best_box = (x1, y1, x2, y2)

    return best_box


if __name__ == "__main__":
    # 示例
    image_path = "./yolov3u_result/fodcolor_valuearea0.85_16_0.3/00812/label2_region3_max.png"
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    image_tensor = torch.tensor(image)

    index, region = find_hot_region(image_tensor, bounds=(0, 1, 800, 800), threshold_ratio=0.85)
    print("最值点:", index)
    print("矩形区域:", region)
