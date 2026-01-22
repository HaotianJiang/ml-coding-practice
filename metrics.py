import math
import torch
from collections import defaultdict
from torch import Tensor
from typing import Dict, Optional


def binary_classsification_metrics(y_true: Tensor, y_pred: Tensor) -> Dict[str, float]:
    """
    计算二分类任务的 Precision、Recall 和 F1 指标。
    
    Args:
        y_true (Tensor): 真实标签，形状为 (n,)，值为 0 或 1
        y_pred (Tensor): 预测标签，形状为 (n,)，值为 0 或 1
    
    Returns:
        Dict[str, float]: 包含 precision、recall、f1 的字典
    
    Example:
        >>> y_true = torch.tensor([0, 1, 1, 0, 1])
        >>> y_pred = torch.tensor([0, 1, 0, 0, 1])
        >>> binary_classsification_metrics(y_true, y_pred)
        {'precision': 1.0, 'recall': 0.6667, 'f1': 0.8}
    
    Notes:
        - Precision = TP / (TP + FP)，表示预测为正例中实际为正例的比例
        - Recall = TP / (TP + FN)，表示实际正例中被正确预测的比例
        - F1 = 2 * Precision * Recall / (Precision + Recall)
        - 处理边界情况：当分母为0时返回0.0
    """
    y_true = torch.as_tensor(y_true, dtype=torch.int)
    y_pred = torch.as_tensor(y_pred, dtype=torch.int)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    
    unique_values = torch.unique(y_true)
    if not torch.all((unique_values == 0) | (unique_values == 1)):
        raise ValueError("y_true must contain only binary values (0 and 1).")
    
    # precision = tp / (tp + fp)
    # recall = tp / (tp + fn)
    tp = torch.sum((y_true == 1) & (y_pred == 1)).item()
    fp = torch.sum((y_true == 0) & (y_pred == 1)).item()
    fn = torch.sum((y_true == 1) & (y_pred == 0)).item()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def single_label_multiclass_metrics(y_true: Tensor, y_pred: Tensor) -> Dict[str, float]:
    """
    计算单标签多分类任务的 Micro 和 Macro 指标（Precision、Recall、F1）。
    
    Args:
        y_true (Tensor): 真实标签，形状为 (n,)，每个样本只有一个类别
        y_pred (Tensor): 预测标签，形状为 (n,)，每个样本只有一个类别
    
    Returns:
        Dict[str, float]: 包含 micro_precision、micro_recall、micro_f1、
                          macro_precision、macro_recall、macro_f1 的字典
    
    Example:
        >>> y_true = torch.tensor([0, 2, 1, 0, 1])
        >>> y_pred = torch.tensor([0, 1, 1, 0, 1])
        >>> single_label_multiclass_metrics(y_true, y_pred)
    
    Notes:
        - Micro 指标：先将所有类的 TP/FP/FN 相加，再计算 P/R/F1
          （对每个样本平等对待，适合类别不平衡情况）
        - Macro 指标：先对每个类计算 P/R/F1，再取平均
          （对每个类平等对待）
        - 在单标签多分类中，micro-precision = micro-recall = accuracy
          因为每个错误样本同时贡献一个 FP 和一个 FN
    """
    y_true = torch.as_tensor(y_true, dtype=torch.int)
    y_pred = torch.as_tensor(y_pred, dtype=torch.int)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    
    classes = torch.unique(torch.cat([y_true, y_pred]), dim=0)

    if len(classes) == 0:
        return {
            "micro_precision": 0.0,
            "micro_recall": 0.0,
            "micro_f1": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0
        }

    total_tp = 0
    total_fp = 0
    total_fn = 0
    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0  

    for c in classes:
        # 对每个类 c，计算「是否属于类 c」的二分类 TP/FP/FN
        tp = torch.sum((y_true == c) & (y_pred == c)).item()
        fp = torch.sum((y_true != c) & (y_pred == c)).item()
        fn = torch.sum((y_true == c) & (y_pred != c)).item()

        total_tp += tp
        total_fp += fp
        total_fn += fn

        precision_c = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_c = (2 * precision_c * recall_c) / (precision_c + recall_c) if (precision_c + recall_c) > 0 else 0.0

        macro_precision += precision_c
        macro_recall += recall_c
        macro_f1 += f1_c

    # 计算 Micro 指标
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_precision * micro_recall) / (micro_precision + micro_recall) if (
                micro_precision + micro_recall) > 0 else 0.0

    # 计算 Macro 指标（取所有类的平均）
    num_classes = len(classes)
    macro_precision /= num_classes
    macro_recall /= num_classes
    macro_f1 /= num_classes

    return {
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1
    }


def multilabel_classification_metrics(y_true: Tensor, y_pred: Tensor) -> Dict[str, float]:
    """
    计算多标签分类任务的 Micro 和 Macro 指标（Precision、Recall、F1）。
    
    Args:
        y_true (Tensor): 真实标签，形状为 (n_samples, n_classes)，二值矩阵
                         每个样本可以有多个标签（1表示有该标签，0表示无）
        y_pred (Tensor): 预测标签，形状为 (n_samples, n_classes)，二值矩阵
    
    Returns:
        Dict[str, float]: 包含 micro_precision、micro_recall、micro_f1、
                          macro_precision、macro_recall、macro_f1 的字典
    
    Example:
        >>> y_true = torch.tensor([
        ...     [1, 0, 1],    # 样本1：有标签0和2
        ...     [0, 1, 0],    # 样本2：有标签1
        ...     [1, 1, 1]     # 样本3：有标签0、1和2
        ... ])
        >>> y_pred = torch.tensor([
        ...     [1, 0, 0],
        ...     [0, 1, 0],
        ...     [1, 0, 1]
        ... ])
        >>> multilabel_classification_metrics(y_true, y_pred)
    
    Notes:
        - 与单标签多分类不同，每个样本可以同时属于多个类别
        - 对每个类别独立计算二分类指标，然后汇总
        - Micro：汇总所有类别的 TP/FP/FN 后计算
        - Macro：每个类别独立计算后取平均
    """
    y_true = torch.as_tensor(y_true, dtype=torch.int)
    y_pred = torch.as_tensor(y_pred, dtype=torch.int)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    
    num_samples, num_classes = y_true.shape

    total_tp = 0
    total_fp = 0
    total_fn = 0
    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0  

    # 对每个类别（标签）独立计算
    for c in range(num_classes):
        tp = torch.sum((y_true[:, c] == 1) & (y_pred[:, c] == 1)).item()
        fp = torch.sum((y_true[:, c] == 0) & (y_pred[:, c] == 1)).item()
        fn = torch.sum((y_true[:, c] == 1) & (y_pred[:, c] == 0)).item()

        total_tp += tp
        total_fp += fp
        total_fn += fn

        precision_c = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_c = (2 * precision_c * recall_c) / (precision_c + recall_c) if (precision_c + recall_c) > 0 else 0.0

        macro_precision += precision_c
        macro_recall += recall_c
        macro_f1 += f1_c

    # 计算 Micro 指标
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_precision * micro_recall) / (micro_precision + micro_recall) if (
                micro_precision + micro_recall) > 0 else 0.0

    # 计算 Macro 指标
    macro_precision /= num_classes
    macro_recall /= num_classes
    macro_f1 /= num_classes

    return {
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1
    }


def multiclass_confusion_matrix(y_true: Tensor, y_pred: Tensor) -> Tensor:
    """
    计算多分类任务的混淆矩阵。
    
    Args:
        y_true (Tensor): 真实标签，形状为 (n,)
        y_pred (Tensor): 预测标签，形状为 (n,)
    
    Returns:
        Tensor: 混淆矩阵，形状为 (num_classes, num_classes)
                行表示真实类别，列表示预测类别
                confusion_matrix[i][j] 表示真实类别 i 被预测为类别 j 的样本数
    
    Example:
        >>> y_true = torch.tensor([0, 2, 1, 0, 1])
        >>> y_pred = torch.tensor([0, 1, 1, 0, 1])
        >>> multiclass_confusion_matrix(y_true, y_pred)
        tensor([[2, 0, 0],
                [0, 2, 0],
                [0, 1, 0]])
    
    Notes:
        - 对角线元素表示正确预测的数量（TP for each class）
        - 非对角线元素表示错误预测
        - 行和表示每个真实类别的样本总数
        - 列和表示每个预测类别的样本总数
    """
    y_true = torch.as_tensor(y_true, dtype=torch.int)
    y_pred = torch.as_tensor(y_pred, dtype=torch.int)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    
    # 获取所有出现过的类别
    classes = torch.unique(torch.cat([y_true, y_pred]), dim=0)
    num_classes = len(classes)
    class_to_index = {c.item(): i for i, c in enumerate(classes)}

    # 初始化混淆矩阵
    confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int)

    # 填充混淆矩阵
    for true_label, pred_label in zip(y_true, y_pred):
        true_index = class_to_index[true_label.item()]
        pred_index = class_to_index[pred_label.item()]
        confusion_matrix[true_index, pred_index] += 1

    return confusion_matrix


#生成 ROC 曲线点
def roc_curve_points(y_true: Tensor, y_scores: Tensor) -> Tensor:
    """
    计算 ROC 曲线的点 (FPR, TPR)。
    
    Args:
        y_true (Tensor): 真实标签，形状为 (n,)，值为 0 或 1
        y_scores (Tensor): 预测得分，形状为 (n,)，值为概率或置信度
    
    Returns:
        Tensor: ROC 曲线点，形状为 (m, 2)，每行表示一个点 (FPR, TPR)
    
    Example:
        >>> y_true = torch.tensor([0, 0, 1, 1])
        >>> y_scores = torch.tensor([0.1, 0.4, 0.35, 0.8])
        >>> roc_curve_points(y_true, y_scores)
    
    Notes:
        - FPR（False Positive Rate）= FP / (FP + TN)
        - TPR（True Positive Rate）= TP / (TP + FN)
        - ROC 曲线通过改变阈值计算不同的 FPR 和 TPR 点
    """
    y_true = torch.as_tensor(y_true, dtype=torch.int)
    y_scores = torch.as_tensor(y_scores, dtype=torch.float)

    if y_true.shape != y_scores.shape:
        raise ValueError("y_true and y_scores must have the same shape.")

    roc_points = []

    P = torch.sum(y_true == 1).item()
    N = torch.sum(y_true == 0).item()

    sorted_idx = torch.argsort(y_scores, descending=True)
    labels_sorted = y_true[sorted_idx]
    
    is_pos = (labels_sorted == 1).float()
    is_neg = (labels_sorted == 0).float()
    tp_cum = torch.cumsum(is_pos, dim=0)
    fp_cum = torch.cumsum(is_neg, dim=0)
    
    tpr = tp_cum / P # (n,)
    fpr = fp_cum / N # (n,)

    roc_points = torch.cat([
        torch.tensor([[0.0, 0.0]]),
        torch.stack((fpr, tpr), dim=1)
    ])

    return roc_points

### 计算AUC under ROC
# 用 **梯形法则** 近似积分，算曲线下面积 AUC
def auc_under_roc(roc_points: Tensor) -> float:
    """
    计算 ROC 曲线下面积 AUC（Area Under the Curve）。
    
    Args:
        roc_points (Tensor): ROC 曲线点，形状为 (m, 2)，每行表示一个点 (FPR, TPR)
    
    Returns:
        float: AUC 值，范围在 [0, 1] 之间
    
    Example:
        >>> roc_points = torch.tensor([[0.0, 0.0],
        ...                            [0.0, 0.5],
        ...                            [0.5, 0.5],
        ...                            [1.0, 1.0]])
        >>> auc_under_roc(roc_points)
        0.625
    
    Notes:
        - AUC 表示模型区分正负样本的能力
        - AUC = 1 表示完美分类器，AUC = 0.5 表示随机猜测
        - 使用梯形法则近似积分计算 AUC
    """
    roc_points = torch.as_tensor(roc_points, dtype=torch.float)

    if roc_points.ndim != 2 or roc_points.shape[1] != 2:
        raise ValueError("roc_points must be of shape (m, 2).")

    fpr = roc_points[:, 0]
    tpr = roc_points[:, 1]

    # 以防roc_points是乱序的，先排序
    sorted_indices = torch.argsort(fpr)
    fpr = fpr[sorted_indices]
    tpr = tpr[sorted_indices]

    auc = 0.0
    for i in range(1, len(fpr)):
        x_diff = fpr[i] - fpr[i - 1] # 梯形的高
        y_avg = (tpr[i] + tpr[i - 1]) / 2 # 梯形的平均宽度，上底 + 下底
        auc += x_diff * y_avg

    return auc.item()

# Binary Log Loss
def binary_log_loss(y_true: Tensor, y_pred_probs: Tensor, eps: float = 1e-15) -> float:
    """
    计算二分类任务的对数损失（Log Loss）。
    
    Args:
        y_true (Tensor): 真实标签，形状为 (n,)，值为 0 或 1
        y_pred_probs (Tensor): 预测为正类的概率，形状为 (n,)，值在 [0, 1] 之间
        eps (float): 用于数值稳定性的微小值，防止 log(0)
    
    Returns:
        float: 对数损失值
    
    Example:
        >>> y_true = torch.tensor([0, 1, 1, 0])
        >>> y_pred_probs = torch.tensor([0.1, 0.9, 0.8, 0.2])
        >>> binary_log_loss(y_true, y_pred_probs)
        0.16425203371047974
    
    Notes:
        - Log Loss 衡量预测概率与真实标签之间的差异
        - Log Loss 越小表示模型性能越好
        - 使用 eps 防止 log(0) 导致的数值不稳定
    """
    y_true = torch.as_tensor(y_true, dtype=torch.float32)
    y_pred_probs = torch.as_tensor(y_pred_probs, dtype=torch.float32)

    if y_true.shape != y_pred_probs.shape:
        raise ValueError("y_true and y_pred_probs must have the same shape.")
    
    if not torch.all((y_true == 0) | (y_true == 1)):
        raise ValueError("y_true must contain only binary values (0 and 1).")
    
    # 裁剪预测概率，防止 log(0)
    y_pred_probs = torch.clamp(y_pred_probs, eps, 1 - eps)

    log_loss = -torch.mean(
        y_true * torch.log(y_pred_probs) + (1 - y_true) * torch.log(1 - y_pred_probs)
    )

    return log_loss


# NDCG@k
def ndcg_at_k(y_true: Tensor, y_scores: Tensor, k: int) -> float:
    """
    计算 NDCG@k（Normalized Discounted Cumulative Gain at k）。
    
    Args:
        y_true (Tensor): 真实相关性标签，形状为 (n,)，值为非负整数
        y_scores (Tensor): 预测得分，形状为 (n,)，值为实数
        k (int): 截断位置 k
        DCG@k = Σ_{i=0..k-1} (2^rel_i - 1) / log2(i + 2)
    """
    y_true = torch.as_tensor(y_true, dtype=torch.long)
    y_scores = torch.as_tensor(y_scores, dtype=torch.float32)

    if y_true.shape != y_scores.shape:
        raise ValueError("y_true and y_scores must have the same shape.")
    
    n = y_true.shape[0]
    if n == 0 or k <= 0:
        return 0.0
    k = min(k, n)

    _, topk_indices = torch.topk(y_scores, k=k, largest=True, sorted=True)
    dcg = 0.0
    for rank in range(k):
        idx = topk_indices[rank]
        rel = y_true[idx].item()
        dcg += (2 ** rel - 1) / math.log2(rank + 2.0)
    
    ideal_rels, _ = torch.sort(y_true, descending=True)
    idcg = 0.0
    for rank in range(k):
        rel = ideal_rels[rank].item()
        idcg += (2 ** rel - 1) / math.log2(rank + 2.0)

    ndcg = dcg / idcg if idcg > 0 else 0.0

    return ndcg


def ndcg_at_k_vectorized(y_true: Tensor, y_scores: Tensor, k: int) -> float:
    """
    计算 NDCG@k（Normalized Discounted Cumulative Gain at k）- 向量化优化版本。
    
    Args:
        y_true (Tensor): 真实相关性标签，形状为 (n,)，值为非负整数
        y_scores (Tensor): 预测得分，形状为 (n,)，值为实数
        k (int): 截断位置 k
        
    Returns:
        float: NDCG@k 值，范围在 [0, 1] 之间
        
    Notes:
        - 使用向量化操作替代循环，性能更优
        - DCG@k = Σ_{i=0..k-1} (2^rel_i - 1) / log2(i + 2)
    """
    y_true = torch.as_tensor(y_true, dtype=torch.float32)
    y_scores = torch.as_tensor(y_scores, dtype=torch.float32)

    if y_true.shape != y_scores.shape:
        raise ValueError("y_true and y_scores must have the same shape.")
    
    n = y_true.shape[0]
    if n == 0 or k <= 0:
        return 0.0
    k = min(k, n)

    # 计算 DCG@k - 向量化操作
    _, topk_indices = torch.topk(y_scores, k=k, largest=True, sorted=True)
    topk_rels = y_true[topk_indices]
    
    # 创建 discount 向量
    ranks = torch.arange(k, dtype=torch.float32)
    discounts = torch.log2(ranks + 2.0)
    
    # 向量化计算 DCG
    dcg = torch.sum((torch.pow(2.0, topk_rels) - 1.0) / discounts).item()
    
    # 计算 IDCG@k - 向量化操作
    _, topk_indices = torch.topk(y_true, k=k, largest=True, sorted=True)
    ideal_rels = y_true[topk_indices]
    
    # 向量化计算 IDCG
    idcg = torch.sum((torch.pow(2.0, ideal_rels) - 1.0) / discounts).item()

    ndcg = dcg / idcg if idcg > 0 else 0.0

    return ndcg

# precision_at_k
def precision_at_k(y_true: Tensor, y_scores: Tensor, k: int) -> float:
    """
    计算 Precision@k。
    
    Args:
        y_true (Tensor): 真实相关性标签，形状为 (n,)，值为非负整数
        y_scores (Tensor): 预测得分，形状为 (n,)，值为实数
        k (int): 截断位置 k
        
    """
    y_true = torch.as_tensor(y_true, dtype=torch.float32)
    y_scores = torch.as_tensor(y_scores, dtype=torch.float32)

    if y_true.shape != y_scores.shape:
        raise ValueError("y_true and y_scores must have the same shape.")
    
    n = y_true.shape[0]
    if n == 0 or k <= 0:
        return 0.0
    k = min(k, n)

    _, topk_indices = torch.topk(y_scores, k=k, largest=True, sorted=True)

    hit_cnt = torch.sum((y_true[topk_indices] > 0)).item()
    
    return hit_cnt / k

def recall_at_k(y_true: Tensor, y_scores: Tensor, k: int) -> float:
    """
    计算 Recall@k。
    
    Args:
        y_true (Tensor): 真实相关性标签，形状为 (n,)，值为非负整数
        y_scores (Tensor): 预测得分，形状为 (n,)，值为实数
        k (int): 截断位置 k
    """
    y_true = torch.as_tensor(y_true, dtype=torch.float32)
    y_scores = torch.as_tensor(y_scores, dtype=torch.float32)

    if y_true.shape != y_scores.shape:
        raise ValueError("y_true and y_scores must have the same shape.")
    
    n = y_true.shape[0]
    if n == 0 or k <= 0:
        return 0.0
    k = min(k, n)

    total_relevant = torch.sum(y_true > 0).item()
    if total_relevant == 0:
        return 0.0

    _, topk_indices = torch.topk(y_scores, k=k, largest=True, sorted=True)

    hit_cnt = torch.sum((y_true[topk_indices] > 0)).item()
    
    return hit_cnt / total_relevant


def hit_at_k(y_true: Tensor, y_scores: Tensor, k: int) -> float:
    """
    计算 Hit@k。
    
    Args:
        y_true (Tensor): 真实相关性标签，形状为 (n,)，值为非负整数
        y_scores (Tensor): 预测得分，形状为 (n,)，值为实数
        k (int): 截断位置 k
    """
    y_true = torch.as_tensor(y_true, dtype=torch.float32)
    y_scores = torch.as_tensor(y_scores, dtype=torch.float32)

    if y_true.shape != y_scores.shape:
        raise ValueError("y_true and y_scores must have the same shape.")
    
    n = y_true.shape[0]
    if n == 0 or k <= 0:
        return 0.0
    k = min(k, n)

    # _, sorted_indices = torch.sort(y_scores, descending=True)
    # topk_indices = sorted_indices[:k]

    _, topk_indices = torch.topk(y_scores, k=k, largest=True, sorted=True)
    if torch.any(y_true[topk_indices] > 0):
        return 1.0
    
    return 0.0

def mrr_at_k(y_true: Tensor, y_scores: Tensor, k: int) -> float:
    """
    计算 MRR@k（Mean Reciprocal Rank at k）。
    
    Args:
        y_true (Tensor): 真实相关性标签，形状为 (n,)，值为非负整数
        y_scores (Tensor): 预测得分，形状为 (n,)，值为实数
        k (int): 截断位置 k
    """
    y_true = torch.as_tensor(y_true, dtype=torch.float32)
    y_scores = torch.as_tensor(y_scores, dtype=torch.float32)

    if y_true.shape != y_scores.shape:
        raise ValueError("y_true and y_scores must have the same shape.")
    
    n = y_true.shape[0]
    if n == 0 or k <= 0:
        return 0.0
    k = min(k, n)

    _, topk_indices = torch.topk(y_scores, k=k, largest=True, sorted=True)
    rel = (y_true[topk_indices] > 0).float()

    if torch.any(rel):
        rank = torch.argmax(rel).item()
        return 1.0 / (rank + 1)
    
    return 0.0




