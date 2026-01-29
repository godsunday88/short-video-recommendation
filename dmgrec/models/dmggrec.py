import torch
import torch.nn as nn
import torch.nn.functional as F
from dmgrec.data.multi_source_fusion import MultiSourceBehaviorFusion

class GraphConvolution(nn.Module):
    """
    图卷积层
    """
    def __init__(self, in_features, out_features, dropout=0.2):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()
    
    def reset_parameters(self):
        """
        初始化参数
        """
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
    
    def forward(self, input, adj):
        """
        前向传播
        
        Args:
            input: 输入特征，形状为 [batch_size, in_features]
            adj: 邻接矩阵，形状为 [batch_size, batch_size]
        
        Returns:
            output: 输出特征，形状为 [batch_size, out_features]
        """
        input = self.dropout(input)
        support = torch.mm(input, self.weight)
        output = torch.mm(adj, support)
        output = output + self.bias
        return F.relu(output)

class DynamicTemporalInterestEvolutionGCN(nn.Module):
    """
    动态时间兴趣演化图卷积网络
    """
    def __init__(self, embedding_dim, hidden_dim, num_layers=3, dropout=0.2):
        super(DynamicTemporalInterestEvolutionGCN, self).__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 图卷积层
        self.gcn_layers = nn.ModuleList()
        self.gcn_layers.append(GraphConvolution(embedding_dim, hidden_dim, dropout))
        for _ in range(num_layers - 2):
            self.gcn_layers.append(GraphConvolution(hidden_dim, hidden_dim, dropout))
        self.gcn_layers.append(GraphConvolution(hidden_dim, embedding_dim, dropout))
        
        # 时间卷积层
        self.temporal_conv = nn.Conv1d(embedding_dim, embedding_dim, kernel_size=3, padding=1)
        
        # GRU用于动态更新权重
        self.gru = nn.GRU(embedding_dim, embedding_dim, batch_first=True)
        
        # 注意力机制用于短期兴趣
        self.attention = nn.Linear(embedding_dim, 1)
    
    def forward(self, user_emb, item_embs, timestamps, seq_lengths):
        """
        前向传播
        
        Args:
            user_emb: 用户嵌入，形状为 [batch_size, embedding_dim]
            item_embs: 物品嵌入序列，形状为 [batch_size, max_seq_length, embedding_dim]
            timestamps: 时间戳序列，形状为 [batch_size, max_seq_length]
            seq_lengths: 序列长度，形状为 [batch_size]
        
        Returns:
            long_term_interest: 长期兴趣表示，形状为 [batch_size, embedding_dim]
            short_term_interest: 短期兴趣表示，形状为 [batch_size, embedding_dim]
        """
        batch_size, max_seq_length, _ = item_embs.shape
        
        # 构建时间感知的邻接矩阵
        adj = self._build_temporal_adj(timestamps, seq_lengths)
        
        # 应用图卷积
        x = item_embs.view(-1, self.embedding_dim)  # [batch_size * max_seq_length, embedding_dim]
        for i, layer in enumerate(self.gcn_layers):
            x = layer(x, adj.view(-1, batch_size * max_seq_length))
        x = x.view(batch_size, max_seq_length, self.embedding_dim)
        
        # 应用时间卷积
        x = x.permute(0, 2, 1)  # [batch_size, embedding_dim, max_seq_length]
        x = self.temporal_conv(x)
        x = x.permute(0, 2, 1)  # [batch_size, max_seq_length, embedding_dim]
        
        # 计算长期兴趣（均值池化）
        long_term_interest = []
        for i in range(batch_size):
            seq_len = seq_lengths[i]
            if seq_len > 0:
                long_term = torch.mean(x[i, :seq_len], dim=0)
            else:
                long_term = torch.zeros(self.embedding_dim, device=x.device)
            long_term_interest.append(long_term)
        long_term_interest = torch.stack(long_term_interest)  # [batch_size, embedding_dim]
        
        # 计算短期兴趣（注意力机制）
        attention_scores = self.attention(x).squeeze(-1)  # [batch_size, max_seq_length]
        
        # 对padding部分进行mask
        masks = torch.zeros_like(attention_scores)
        for i in range(batch_size):
            masks[i, :seq_lengths[i]] = 1
        attention_scores = attention_scores * masks - 1e9 * (1 - masks)
        
        attention_weights = F.softmax(attention_scores, dim=1).unsqueeze(-1)  # [batch_size, max_seq_length, 1]
        short_term_interest = torch.sum(attention_weights * x, dim=1)  # [batch_size, embedding_dim]
        
        return long_term_interest, short_term_interest
    
    def _build_temporal_adj(self, timestamps, seq_lengths):
        """
        构建时间感知的邻接矩阵
        
        Args:
            timestamps: 时间戳序列，形状为 [batch_size, max_seq_length]
            seq_lengths: 序列长度，形状为 [batch_size]
        
        Returns:
            adj: 邻接矩阵，形状为 [batch_size, max_seq_length, batch_size, max_seq_length]
        """
        batch_size, max_seq_length = timestamps.shape
        adj = torch.zeros(batch_size, max_seq_length, batch_size, max_seq_length, device=timestamps.device)
        
        for i in range(batch_size):
            seq_len = seq_lengths[i]
            for j in range(seq_len):
                for k in range(seq_len):
                    # 基于时间差计算相似度
                    time_diff = abs(timestamps[i, j] - timestamps[i, k])
                    similarity = torch.exp(-time_diff / (24 * 3600))  # 以天为单位
                    adj[i, j, i, k] = similarity
        
        return adj

class MultiTaskContrastiveDisentanglement(nn.Module):
    """
    多任务对比解耦学习
    """
    def __init__(self, embedding_dim, temperature=0.1, delta=0.5):
        super(MultiTaskContrastiveDisentanglement, self).__init__()
        self.embedding_dim = embedding_dim
        self.temperature = temperature
        self.delta = delta
        
        # 融合网络
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embedding_dim, embedding_dim)
        )
    
    def forward(self, long_term_interest, short_term_interest, user_embs):
        """
        前向传播
        
        Args:
            long_term_interest: 长期兴趣表示，形状为 [batch_size, embedding_dim]
            short_term_interest: 短期兴趣表示，形状为 [batch_size, embedding_dim]
            user_embs: 用户嵌入，形状为 [batch_size, embedding_dim]
        
        Returns:
            final_emb: 最终用户表示，形状为 [batch_size, embedding_dim]
            loss: 对比损失
        """
        batch_size = long_term_interest.shape[0]
        
        # 计算长期兴趣对比损失
        long_term_loss = self._compute_contrastive_loss(long_term_interest, long_term_interest)
        
        # 计算短期兴趣对比损失
        short_term_loss = self._compute_contrastive_loss(short_term_interest, short_term_interest)
        
        # 计算分离正则化损失
        separation_loss = self._compute_separation_loss(long_term_interest, short_term_interest)
        
        # 融合长期和短期兴趣
        combined = torch.cat([long_term_interest, short_term_interest], dim=1)
        final_emb = self.fusion(combined)
        
        return final_emb, long_term_loss, short_term_loss, separation_loss
    
    def _compute_contrastive_loss(self, embeddings, positives):
        """
        计算对比损失
        
        Args:
            embeddings: 嵌入向量，形状为 [batch_size, embedding_dim]
            positives: 正样本嵌入，形状为 [batch_size, embedding_dim]
        
        Returns:
            loss: 对比损失
        """
        batch_size = embeddings.shape[0]
        
        # 计算相似度矩阵
        similarity_matrix = F.cosine_similarity(embeddings.unsqueeze(1), positives.unsqueeze(0), dim=2) / self.temperature
        
        # 构建标签（对角线为正样本）
        labels = torch.arange(batch_size, device=embeddings.device)
        
        # 计算损失
        loss = F.cross_entropy(similarity_matrix, labels)
        
        return loss
    
    def _compute_separation_loss(self, long_term, short_term):
        """
        计算分离正则化损失
        
        Args:
            long_term: 长期兴趣表示，形状为 [batch_size, embedding_dim]
            short_term: 短期兴趣表示，形状为 [batch_size, embedding_dim]
        
        Returns:
            loss: 分离正则化损失
        """
        # 计算长期和短期兴趣之间的距离
        distance = torch.norm(long_term - short_term, dim=1)
        
        # 当距离小于delta时，产生损失
        loss = F.relu(self.delta - distance).mean()
        
        return loss

class DMGRec(nn.Module):
    """
    Dynamic Multi-source Graph-based Recommendation model
    """
    def __init__(self, num_users, num_items, embedding_dim=128, hidden_dim=256, num_layers=3, 
                 dropout=0.2, temperature=0.1, alpha=0.7, beta=0.3, gamma=0.1, delta=0.5):
        super(DMGRec, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.temperature = temperature
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        
        # 用户和物品嵌入
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # 初始化嵌入
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        
        # 多源行为融合模块
        self.multi_source_fusion = MultiSourceBehaviorFusion(embedding_dim)
        
        # 动态时间兴趣演化GCN
        self.dynamic_temporal_gcn = DynamicTemporalInterestEvolutionGCN(embedding_dim, hidden_dim, num_layers, dropout)
        
        # 多任务对比解耦学习
        self.contrastive_disentanglement = MultiTaskContrastiveDisentanglement(embedding_dim, temperature, delta)
        
        # 预测层
        self.predictor = nn.Linear(embedding_dim, 1)
    
    def forward(self, user_ids, history_video_ids, history_timestamps, 
                history_watch_ratios, history_likes, history_comments, history_favorites, 
                target_video_ids, seq_lengths):
        """
        前向传播
        
        Args:
            user_ids: 用户ID，形状为 [batch_size]
            history_video_ids: 历史视频ID序列，形状为 [batch_size, max_seq_length]
            history_timestamps: 历史时间戳序列，形状为 [batch_size, max_seq_length]
            history_watch_ratios: 历史观看比例序列，形状为 [batch_size, max_seq_length]
            history_likes: 历史点赞序列，形状为 [batch_size, max_seq_length]
            history_comments: 历史评论序列，形状为 [batch_size, max_seq_length]
            history_favorites: 历史收藏序列，形状为 [batch_size, max_seq_length]
            target_video_ids: 目标视频ID，形状为 [batch_size]
            seq_lengths: 序列长度，形状为 [batch_size]
        
        Returns:
            predictions: 预测分数，形状为 [batch_size]
            loss: 总损失
        """
        batch_size, max_seq_length = history_video_ids.shape
        
        # 获取用户和物品嵌入
        user_emb = self.user_embedding(user_ids)  # [batch_size, embedding_dim]
        item_embs = self.item_embedding(history_video_ids)  # [batch_size, max_seq_length, embedding_dim]
        target_item_emb = self.item_embedding(target_video_ids)  # [batch_size, embedding_dim]
        
        # 构建行为数据
        behavior_data = torch.stack([
            history_watch_ratios,
            history_likes,
            history_comments,
            history_favorites
        ], dim=-1)  # [batch_size, max_seq_length, 4]
        
        # 多源行为融合
        fused_user_emb = self.multi_source_fusion(user_emb, item_embs, behavior_data)
        
        # 动态时间兴趣演化
        long_term_interest, short_term_interest = self.dynamic_temporal_gcn(
            fused_user_emb,
            item_embs,
            history_timestamps,
            seq_lengths
        )
        
        # 多任务对比解耦学习
        final_user_emb, long_term_loss, short_term_loss, separation_loss = self.contrastive_disentanglement(
            long_term_interest,
            short_term_interest,
            fused_user_emb
        )
        
        # 计算预测分数
        predictions = torch.sum(final_user_emb * target_item_emb, dim=1)  # [batch_size]
        
        # 计算BPR损失
        # 这里简化处理，使用二分类交叉熵损失
        # 在实际应用中，应该使用负采样和BPR损失
        
        # 计算总损失
        contrastive_loss = self.beta * (long_term_loss + short_term_loss)
        reg_loss = self.gamma * separation_loss
        
        return predictions, contrastive_loss, reg_loss
    
    def compute_bpr_loss(self, user_embs, pos_item_embs, neg_item_embs):
        """
        计算BPR损失
        
        Args:
            user_embs: 用户嵌入，形状为 [batch_size, embedding_dim]
            pos_item_embs: 正样本物品嵌入，形状为 [batch_size, embedding_dim]
            neg_item_embs: 负样本物品嵌入，形状为 [batch_size, embedding_dim]
        
        Returns:
            bpr_loss: BPR损失
        """
        pos_scores = torch.sum(user_embs * pos_item_embs, dim=1)
        neg_scores = torch.sum(user_embs * neg_item_embs, dim=1)
        
        # 计算BPR损失
        bpr_loss = -torch.mean(torch.log(torch.sigmoid(pos_scores - neg_scores)))
        
        return bpr_loss
