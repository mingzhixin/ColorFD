import numpy as np


def get_top3_boxes_dbscan(regions, eps=0.1, min_samples=2):
    from sklearn.cluster import DBSCAN

    if len(regions) == 0:
        return []
    scores = np.array([r[0] for r in regions])
    boxes = np.array([[r[1], r[2], r[3], r[4]] for r in regions])
    centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2,
                        (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
    centers_norm = (centers - centers.min(0)) / (centers.max(0) - centers.min(0) + 1e-8)

    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(centers_norm)
    unique_labels = [l for l in np.unique(labels) if l != -1]  # 忽略噪声点

    clusters = []
    for cid in unique_labels:
        cluster_mask = labels == cid
        cluster_boxes = boxes[cluster_mask]
        cluster_scores = scores[cluster_mask]
        x1, y1 = cluster_boxes[:, 0].min(), cluster_boxes[:, 1].min()
        x2, y2 = cluster_boxes[:, 2].max(), cluster_boxes[:, 3].max()
        mean_score = cluster_scores.mean()
        clusters.append((mean_score, x1, y1, x2, y2))

    # 若聚类数少于3，直接按得分补齐
    if len(clusters) < 3:
        print("当前聚类数小于3，使用最高得分区域补齐")
        sorted_by_score = sorted(regions, key=lambda r: r[0], reverse=True)
        for r in sorted_by_score:
            if len(clusters) >= 3:
                break
            clusters.append((r[0], r[1], r[2], r[3], r[4]))

    # 按平均得分取前3个
    clusters = sorted(clusters, key=lambda x: x[0], reverse=True)[:3]
    return [(x1, y1, x2, y2) for (_, x1, y1, x2, y2) in clusters]


def compute_iou(box1, box2):
    """计算两个xyxy框的IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def compute_loss(ori_labels, pred_labels, loss_box_min=None, iou_threshold=0.3):
    # 计算一张图片的loss
    # 针对每个label去和pred做匹配
    # loss_box是对框来说，loss_img是对一张图片
    loss_img = []
    for ori_label in ori_labels:
        label_cls = ori_label[0]
        label_box = ori_label[1:5]  # [x1,y1,x2,y2]
        loss_box = 0.0
        for pred_label in pred_labels:
            pred_box = pred_label[:4]
            pred_score = pred_label[4]
            pred_cls = pred_label[5]
            # 如果类别没匹配上，说明攻击成功，loss_box+=0.0
            if label_cls != pred_cls:
                continue
            iou = compute_iou(label_box, pred_box)
            # 如果类别匹配上了，框也匹配上，计算losses+=iou
            if iou > iou_threshold:
                loss_box = max(loss_box, pred_score)  # 取最大置信度的框
            # 如果类别匹配上了，框没匹配上，说明攻击成功，loss_box+=0.0
            # continue
        loss_img.append(loss_box)

    if loss_box_min is not None:
        for i in range(len(ori_labels)):
            if loss_img[i] < loss_box_min[i]:
                loss_box_min[i] = loss_img[i]

    return sum(loss_img)


def xywh_to_xyxy(x_c, y_c, w, h):
    """
    将单个 bbox 从 [x_center, y_center, w, h] 转换为 [x_min, y_min, x_max, y_max]
    参数:
        box: list 或 ndarray，形状为 [4]，表示 [x_center, y_center, w, h]
    返回:
        x_min, y_min, x_max, y_max
    """
    x_min = x_c - w / 2
    y_min = y_c - h / 2
    x_max = x_c + w / 2
    y_max = y_c + h / 2
    return round(x_min), round(y_min), round(x_max), round(y_max)
