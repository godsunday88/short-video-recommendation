import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import roc_auc_score, average_precision_score
import numpy as np
from tqdm import tqdm

class Trainer:
    """
    模型训练器
    """
    def __init__(self, model, train_loader, val_loader, test_loader, config):
        """
        初始化训练器
        
        Args:
            model: 模型实例
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            test_loader: 测试数据加载器
            config: 配置字典
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        
        # 设备
        self.device = torch.device(config['misc']['device'] if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # 优化器
        self.optimizer = optim.Adam(self.model.parameters(), 
                                   lr=config['training']['learning_rate'],
                                   weight_decay=config['training']['weight_decay'])
        
        # 学习率调度器
        self.scheduler = ReduceLROnPlateau(self.optimizer, 
                                         mode='max',
                                         factor=config['training']['factor'],
                                         patience=config['training']['patience'],
                                         verbose=True)
        
        # 早停机制
        self.early_stopping_patience = config['training']['patience']
        self.early_stopping_counter = 0
        self.best_val_auc = 0.0
        
        # 模型保存目录
        self.save_dir = config['misc']['save_dir']
        os.makedirs(self.save_dir, exist_ok=True)
    
    def train_epoch(self):
        """
        训练一个epoch
        
        Returns:
            train_loss: 训练损失
            train_auc: 训练AUC
        """
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        
        with tqdm(total=len(self.train_loader), desc='Training') as pbar:
            for batch in self.train_loader:
                # 移动数据到设备
                user_ids = batch['user_id'].to(self.device)
                history_video_ids = batch['history_video_ids'].to(self.device)
                history_timestamps = batch['history_timestamps'].to(self.device)
                history_watch_ratios = batch['history_watch_ratios'].to(self.device)
                history_likes = batch['history_likes'].to(self.device)
                history_comments = batch['history_comments'].to(self.device)
                history_favorites = batch['history_favorites'].to(self.device)
                target_video_ids = batch['target_video_id'].to(self.device)
                target_clicks = batch['target_click'].to(self.device)
                seq_lengths = batch['seq_length'].to(self.device)
                
                # 清零梯度
                self.optimizer.zero_grad()
                
                # 前向传播
                predictions, contrastive_loss, reg_loss = self.model(
                    user_ids,
                    history_video_ids,
                    history_timestamps,
                    history_watch_ratios,
                    history_likes,
                    history_comments,
                    history_favorites,
                    target_video_ids,
                    seq_lengths
                )
                
                # 计算BPR损失
                # 简化处理，使用二分类交叉熵损失
                bpr_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    predictions,
                    target_clicks.float()
                )
                
                # 计算总损失
                total_batch_loss = self.config['model']['alpha'] * bpr_loss + contrastive_loss + reg_loss
                
                # 反向传播
                total_batch_loss.backward()
                
                # 更新参数
                self.optimizer.step()
                
                # 记录损失
                total_loss += total_batch_loss.item()
                
                # 记录预测和目标
                all_preds.extend(predictions.detach().cpu().numpy())
                all_targets.extend(target_clicks.cpu().numpy())
                
                # 更新进度条
                pbar.update(1)
                pbar.set_postfix({'loss': total_batch_loss.item()})
        
        # 计算训练AUC
        train_auc = roc_auc_score(all_targets, all_preds)
        
        return total_loss / len(self.train_loader), train_auc
    
    def evaluate(self, loader):
        """
        评估模型
        
        Args:
            loader: 数据加载器
        
        Returns:
            metrics: 评估指标字典
        """
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        user_preds = {}
        user_targets = {}
        
        with torch.no_grad():
            with tqdm(total=len(loader), desc='Evaluating') as pbar:
                for batch in loader:
                    # 移动数据到设备
                    user_ids = batch['user_id'].to(self.device)
                    history_video_ids = batch['history_video_ids'].to(self.device)
                    history_timestamps = batch['history_timestamps'].to(self.device)
                    history_watch_ratios = batch['history_watch_ratios'].to(self.device)
                    history_likes = batch['history_likes'].to(self.device)
                    history_comments = batch['history_comments'].to(self.device)
                    history_favorites = batch['history_favorites'].to(self.device)
                    target_video_ids = batch['target_video_id'].to(self.device)
                    target_clicks = batch['target_click'].to(self.device)
                    seq_lengths = batch['seq_length'].to(self.device)
                    
                    # 前向传播
                    predictions, contrastive_loss, reg_loss = self.model(
                        user_ids,
                        history_video_ids,
                        history_timestamps,
                        history_watch_ratios,
                        history_likes,
                        history_comments,
                        history_favorites,
                        target_video_ids,
                        seq_lengths
                    )
                    
                    # 计算BPR损失
                    bpr_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        predictions,
                        target_clicks.float()
                    )
                    
                    # 计算总损失
                    total_batch_loss = self.config['model']['alpha'] * bpr_loss + contrastive_loss + reg_loss
                    
                    # 记录损失
                    total_loss += total_batch_loss.item()
                    
                    # 记录预测和目标
                    batch_preds = predictions.detach().cpu().numpy()
                    batch_targets = target_clicks.cpu().numpy()
                    batch_user_ids = user_ids.cpu().numpy()
                    
                    all_preds.extend(batch_preds)
                    all_targets.extend(batch_targets)
                    
                    # 按用户分组
                    for user_id, pred, target in zip(batch_user_ids, batch_preds, batch_targets):
                        if user_id not in user_preds:
                            user_preds[user_id] = []
                            user_targets[user_id] = []
                        user_preds[user_id].append(pred)
                        user_targets[user_id].append(target)
                    
                    # 更新进度条
                    pbar.update(1)
                    pbar.set_postfix({'loss': total_batch_loss.item()})
        
        # 计算评估指标
        metrics = {}
        
        # AUC
        metrics['auc'] = roc_auc_score(all_targets, all_preds)
        
        # GAUC
        user_aucs = []
        for user_id in user_preds:
            if len(user_preds[user_id]) > 1:
                user_auc = roc_auc_score(user_targets[user_id], user_preds[user_id])
                user_aucs.append(user_auc)
        metrics['gauc'] = np.mean(user_aucs) if user_aucs else 0.0
        
        # MRR, Precision@K, Recall@K, Novelty@K
        # 这里简化处理，实际应用中需要更复杂的计算
        metrics['mrr'] = 0.0
        metrics['precision@10'] = 0.0
        metrics['recall@10'] = 0.0
        metrics['novelty@10'] = 0.0
        
        # 损失
        metrics['loss'] = total_loss / len(loader)
        
        return metrics
    
    def train(self):
        """
        训练模型
        """
        num_epochs = self.config['training']['epochs']
        
        for epoch in range(num_epochs):
            print(f"Epoch {epoch+1}/{num_epochs}")
            
            # 训练
            train_loss, train_auc = self.train_epoch()
            print(f"Train Loss: {train_loss:.4f}, Train AUC: {train_auc:.4f}")
            
            # 验证
            val_metrics = self.evaluate(self.val_loader)
            print(f"Val Loss: {val_metrics['loss']:.4f}, Val AUC: {val_metrics['auc']:.4f}, Val GAUC: {val_metrics['gauc']:.4f}")
            
            # 更新学习率
            self.scheduler.step(val_metrics['auc'])
            
            # 早停机制
            if val_metrics['auc'] > self.best_val_auc:
                self.best_val_auc = val_metrics['auc']
                self.early_stopping_counter = 0
                # 保存最佳模型
                model_path = os.path.join(self.save_dir, 'best_model.pth')
                torch.save(self.model.state_dict(), model_path)
                print(f"Saved best model to {model_path}")
            else:
                self.early_stopping_counter += 1
                if self.early_stopping_counter >= self.early_stopping_patience:
                    print("Early stopping triggered")
                    break
        
        # 加载最佳模型并测试
        print("\nTesting with best model")
        best_model_path = os.path.join(self.save_dir, 'best_model.pth')
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path))
            test_metrics = self.evaluate(self.test_loader)
            print(f"Test Loss: {test_metrics['loss']:.4f}, Test AUC: {test_metrics['auc']:.4f}, Test GAUC: {test_metrics['gauc']:.4f}")
            return test_metrics
        else:
            print("Best model not found")
            return None
