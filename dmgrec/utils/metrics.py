import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def calculate_auc(y_true, y_pred):
    """
    计算AUC
    
    Args:
        y_true: 真实标签，形状为 [n_samples]
        y_pred: 预测分数，形状为 [n_samples]
    
    Returns:
        auc: AUC值
    """
    return roc_auc_score(y_true, y_pred)


def calculate_gauc(user_ids, y_true, y_pred):
    """
    计算GAUC
    
    Args:
        user_ids: 用户ID，形状为 [n_samples]
        y_true: 真实标签，形状为 [n_samples]
        y_pred: 预测分数，形状为 [n_samples]
    
    Returns:
        gauc: GAUC值
    """
    # 按用户分组
    user_scores = {}
    user_labels = {}
    
    for user_id, label, score in zip(user_ids, y_true, y_pred):
        if user_id not in user_scores:
            user_scores[user_id] = []
            user_labels[user_id] = []
        user_scores[user_id].append(score)
        user_labels[user_id].append(label)
    
    # 计算每个用户的AUC
    user_aucs = []
    for user_id in user_scores:
        if len(user_scores[user_id]) > 1:
            user_auc = roc_auc_score(user_labels[user_id], user_scores[user_id])
            user_aucs.append(user_auc)
    
    return np.mean(user_aucs) if user_aucs else 0.0


def calculate_mrr(y_true, y_pred, k=10):
    """
    计算MRR@K
    
    Args:
        y_true: 真实标签，形状为 [n_samples]
        y_pred: 预测分数，形状为 [n_samples]
        k: 截断值
    
    Returns:
        mrr: MRR@K值
    """
    # 按预测分数排序
    sorted_indices = np.argsort(y_pred)[::-1]
    sorted_labels = y_true[sorted_indices]
    
    # 找到第一个相关项目的位置
    for i in range(min(k, len(sorted_labels))):
        if sorted_labels[i] == 1:
            return 1.0 / (i + 1)
    
    return 0.0


def calculate_precision_at_k(y_true, y_pred, k=10):
    """
    计算Precision@K
    
    Args:
        y_true: 真实标签，形状为 [n_samples]
        y_pred: 预测分数，形状为 [n_samples]
        k: 截断值
    
    Returns:
        precision: Precision@K值
    """
    # 按预测分数排序
    sorted_indices = np.argsort(y_pred)[::-1]
    sorted_labels = y_true[sorted_indices]
    
    # 计算前K个项目中的相关项目数
    relevant = np.sum(sorted_labels[:k])
    
    return relevant / k


def calculate_recall_at_k(y_true, y_pred, k=10):
    """
    计算Recall@K
    
    Args:
        y_true: 真实标签，形状为 [n_samples]
        y_pred: 预测分数，形状为 [n_samples]
        k: 截断值
    
    Returns:
        recall: Recall@K值
    """
    # 按预测分数排序
    sorted_indices = np.argsort(y_pred)[::-1]
    sorted_labels = y_true[sorted_indices]
    
    # 计算前K个项目中的相关项目数
    relevant = np.sum(sorted_labels[:k])
    
    # 计算总相关项目数
    total_relevant = np.sum(y_true)
    
    return relevant / total_relevant if total_relevant > 0 else 0.0


def calculate_novelty_at_k(item_ids, y_pred, k=10):
    """
    计算Novelty@K
    
    Args:
        item_ids: 物品ID，形状为 [n_samples]
        y_pred: 预测分数，形状为 [n_samples]
        k: 截断值
    
    Returns:
        novelty: Novelty@K值
    """
    # 按预测分数排序
    sorted_indices = np.argsort(y_pred)[::-1]
    top_k_items = item_ids[sorted_indices[:k]]
    
    # 计算物品频率
    item_freq = {}
    for item_id in item_ids:
        if item_id not in item_freq:
            item_freq[item_id] = 0
        item_freq[item_id] += 1
    
    # 计算新颖度
    novelty = 0.0
    for item_id in top_k_items:
        if item_id in item_freq:
            prob = item_freq[item_id] / len(item_ids)
            novelty += -np.log2(prob)
    
    return novelty / k


def calculate_metrics(y_true, y_pred, user_ids=None, item_ids=None, k_values=[10]):
    """
    计算所有评估指标
    
    Args:
        y_true: 真实标签，形状为 [n_samples]
        y_pred: 预测分数，形状为 [n_samples]
        user_ids: 用户ID，形状为 [n_samples]，用于计算GAUC
        item_ids: 物品ID，形状为 [n_samples]，用于计算Novelty
        k_values: 截断值列表
    
    Returns:
        metrics: 评估指标字典
    """
    metrics = {}
    
    # AUC
    metrics['auc'] = calculate_auc(y_true, y_pred)
    
    # GAUC
    if user_ids is not None:
        metrics['gauc'] = calculate_gauc(user_ids, y_true, y_pred)
    
    # MRR, Precision@K, Recall@K, Novelty@K
    for k in k_values:
        metrics[f'mrr@{k}'] = calculate_mrr(y_true, y_pred, k)
        metrics[f'precision@{k}'] = calculate_precision_at_k(y_true, y_pred, k)
        metrics[f'recall@{k}'] = calculate_recall_at_k(y_true, y_pred, k)
        if item_ids is not None:
            metrics[f'novelty@{k}'] = calculate_novelty_at_k(item_ids, y_pred, k)
    
    return metrics
