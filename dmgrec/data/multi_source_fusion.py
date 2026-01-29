import torch
import torch.nn as nn
import numpy as np

class MultiSourceBehaviorFusion(nn.Module):
    """
    多源行为融合模块
    """
    def __init__(self, embedding_dim, num_behaviors=4):
        """
        初始化多源行为融合模块
        
        Args:
            embedding_dim: 嵌入维度
            num_behaviors: 行为类型数量
        """
        super(MultiSourceBehaviorFusion, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.num_behaviors = num_behaviors
        
        # 行为特定的变换矩阵
        self.behavior_transforms = nn.ModuleList([
            nn.Linear(embedding_dim, embedding_dim) for _ in range(num_behaviors)
        ])
        
        # 行为权重参数
        self.behavior_weights = nn.Parameter(torch.ones(num_behaviors) / num_behaviors)
        
        # 激活函数
        self.activation = nn.ReLU()
        
        # Dropout层
        self.dropout = nn.Dropout(p=0.2)
    
    def forward(self, user_emb, item_embs, behavior_data):
        """
        前向传播
        
        Args:
            user_emb: 用户嵌入，形状为 [batch_size, embedding_dim]
            item_embs: 物品嵌入，形状为 [batch_size, max_seq_length, embedding_dim]
            behavior_data: 行为数据，形状为 [batch_size, max_seq_length, num_behaviors]
        
        Returns:
            fused_user_emb: 融合后的用户嵌入，形状为 [batch_size, embedding_dim]
        """
        batch_size, max_seq_length, _ = item_embs.shape
        
        # 计算每种行为的贡献
        behavior_contributions = []
        
        for i in range(self.num_behaviors):
            # 获取第i种行为的数据
            behavior = behavior_data[:, :, i].unsqueeze(-1)  # [batch_size, max_seq_length, 1]
            
            # 应用行为特定的变换
            transformed_item_embs = self.activation(self.behavior_transforms[i](item_embs))
            
            # 计算加权和
            weighted_item_embs = behavior * transformed_item_embs
            
            # 对序列维度求和
            summed_item_embs = torch.sum(weighted_item_embs, dim=1)  # [batch_size, embedding_dim]
            
            behavior_contributions.append(summed_item_embs)
        
        # 计算行为权重
        normalized_weights = nn.functional.softmax(self.behavior_weights, dim=0)
        
        # 加权融合
        fused_item_embs = sum(w * contrib for w, contrib in zip(normalized_weights, behavior_contributions))
        
        # 与用户嵌入融合
        fused_user_emb = self.activation(user_emb + fused_item_embs)
        
        # 应用Dropout
        fused_user_emb = self.dropout(fused_user_emb)
        
        return fused_user_emb

def calculate_behavior_weights(user_behaviors):
    """
    计算用户行为权重
    
    Args:
        user_behaviors: 用户行为数据，形状为 [num_behaviors]
    
    Returns:
        weights: 行为权重，形状为 [num_behaviors]
    """
    # 计算每种行为的频率
    behavior_counts = np.sum(user_behaviors, axis=0)
    
    # 避免除零
    total_count = np.sum(behavior_counts)
    if total_count == 0:
        return np.ones_like(behavior_counts) / len(behavior_counts)
    
    # 计算权重
    weights = behavior_counts / total_count
    
    return weights
