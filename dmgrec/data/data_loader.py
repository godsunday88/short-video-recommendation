import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder

class ShortVideoDataset(Dataset):
    """
    短视频推荐数据集类
    """
    def __init__(self, data_dir, dataset_name='kuairec', max_seq_length=50, split='train'):
        """
        初始化数据集
        
        Args:
            data_dir: 数据目录
            dataset_name: 数据集名称，可选：kuairec, wechat
            max_seq_length: 用户历史序列最大长度
            split: 数据分割，可选：train, val, test
        """
        self.data_dir = data_dir
        self.dataset_name = dataset_name
        self.max_seq_length = max_seq_length
        self.split = split
        
        # 加载数据
        self.data = self._load_data()
        
        # 编码用户和视频ID
        self.user_encoder = LabelEncoder()
        self.video_encoder = LabelEncoder()
        
        self.data['user_id'] = self.user_encoder.fit_transform(self.data['user_id'])
        self.data['video_id'] = self.video_encoder.fit_transform(self.data['video_id'])
        
        # 构建用户历史序列
        self.user_sequences = self._build_user_sequences()
        
        # 分割数据
        self.sequences = self._split_data()
    
    def _load_data(self):
        """
        加载数据集
        """
        if self.dataset_name == 'kuairec':
            # 假设数据文件名为 'kuairec.csv'
            data_path = os.path.join(self.data_dir, 'kuairec.csv')
            if not os.path.exists(data_path):
                # 生成模拟数据
                return self._generate_synthetic_data()
            else:
                return pd.read_csv(data_path)
        elif self.dataset_name == 'wechat':
            # 假设数据文件名为 'wechat.csv'
            data_path = os.path.join(self.data_dir, 'wechat.csv')
            if not os.path.exists(data_path):
                # 生成模拟数据
                return self._generate_synthetic_data()
            else:
                return pd.read_csv(data_path)
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")
    
    def _generate_synthetic_data(self):
        """
        生成模拟数据
        """
        np.random.seed(42)
        
        # 生成用户和视频
        num_users = 1000
        num_videos = 5000
        num_interactions = 100000
        
        user_ids = np.random.randint(0, num_users, num_interactions)
        video_ids = np.random.randint(0, num_videos, num_interactions)
        timestamps = np.sort(np.random.randint(0, 86400 * 30, num_interactions))  # 30天的时间戳
        
        # 生成多源行为数据
        watch_time = np.random.uniform(0, 60, num_interactions)  # 观看时间（秒）
        video_duration = np.random.uniform(10, 60, num_interactions)  # 视频时长（秒）
        watch_ratio = watch_time / video_duration
        watch_ratio = np.clip(watch_ratio, 0, 1)
        
        # 生成点赞、评论、收藏行为
        like = np.random.binomial(1, 0.3, num_interactions)
        comment = np.random.binomial(1, 0.1, num_interactions)
        favorite = np.random.binomial(1, 0.15, num_interactions)
        
        # 生成点击标签（基于观看比例）
        click = (watch_ratio > 0.5).astype(int)
        
        # 构建数据框
        data = pd.DataFrame({
            'user_id': user_ids,
            'video_id': video_ids,
            'timestamp': timestamps,
            'watch_time': watch_time,
            'video_duration': video_duration,
            'watch_ratio': watch_ratio,
            'like': like,
            'comment': comment,
            'favorite': favorite,
            'click': click
        })
        
        # 保存模拟数据
        save_path = os.path.join(self.data_dir, f'{self.dataset_name}.csv')
        data.to_csv(save_path, index=False)
        print(f"Generated synthetic data saved to {save_path}")
        
        return data
    
    def _build_user_sequences(self):
        """
        构建用户历史序列
        """
        user_sequences = {}
        
        # 按用户分组
        grouped = self.data.groupby('user_id')
        
        for user_id, group in grouped:
            # 按时间排序
            sorted_group = group.sort_values('timestamp')
            
            # 提取序列
            video_ids = sorted_group['video_id'].tolist()
            timestamps = sorted_group['timestamp'].tolist()
            watch_ratios = sorted_group['watch_ratio'].tolist()
            likes = sorted_group['like'].tolist()
            comments = sorted_group['comment'].tolist()
            favorites = sorted_group['favorite'].tolist()
            clicks = sorted_group['click'].tolist()
            
            # 构建序列字典
            user_sequences[user_id] = {
                'video_ids': video_ids,
                'timestamps': timestamps,
                'watch_ratios': watch_ratios,
                'likes': likes,
                'comments': comments,
                'favorites': favorites,
                'clicks': clicks
            }
        
        return user_sequences
    
    def _split_data(self):
        """
        分割数据为训练集、验证集和测试集
        """
        all_sequences = []
        
        for user_id, seq in self.user_sequences.items():
            video_ids = seq['video_ids']
            timestamps = seq['timestamps']
            watch_ratios = seq['watch_ratios']
            likes = seq['likes']
            comments = seq['comments']
            favorites = seq['favorites']
            clicks = seq['clicks']
            
            # 为每个用户生成多个训练样本
            for i in range(1, len(video_ids)):
                # 截取历史序列
                start_idx = max(0, i - self.max_seq_length)
                history_video_ids = video_ids[start_idx:i]
                history_timestamps = timestamps[start_idx:i]
                history_watch_ratios = watch_ratios[start_idx:i]
                history_likes = likes[start_idx:i]
                history_comments = comments[start_idx:i]
                history_favorites = favorites[start_idx:i]
                
                # 目标视频和标签
                target_video_id = video_ids[i]
                target_click = clicks[i]
                
                # 填充序列到最大长度
                padded_video_ids = self._pad_sequence(history_video_ids, self.max_seq_length, 0)
                padded_timestamps = self._pad_sequence(history_timestamps, self.max_seq_length, 0)
                padded_watch_ratios = self._pad_sequence(history_watch_ratios, self.max_seq_length, 0)
                padded_likes = self._pad_sequence(history_likes, self.max_seq_length, 0)
                padded_comments = self._pad_sequence(history_comments, self.max_seq_length, 0)
                padded_favorites = self._pad_sequence(history_favorites, self.max_seq_length, 0)
                
                # 记录序列长度
                seq_length = min(i, self.max_seq_length)
                
                all_sequences.append({
                    'user_id': user_id,
                    'history_video_ids': padded_video_ids,
                    'history_timestamps': padded_timestamps,
                    'history_watch_ratios': padded_watch_ratios,
                    'history_likes': padded_likes,
                    'history_comments': padded_comments,
                    'history_favorites': padded_favorites,
                    'target_video_id': target_video_id,
                    'target_click': target_click,
                    'seq_length': seq_length
                })
        
        # 分割数据
        total = len(all_sequences)
        train_size = int(total * 0.7)
        val_size = int(total * 0.1)
        
        if self.split == 'train':
            return all_sequences[:train_size]
        elif self.split == 'val':
            return all_sequences[train_size:train_size+val_size]
        elif self.split == 'test':
            return all_sequences[train_size+val_size:]
        else:
            raise ValueError(f"Unknown split: {self.split}")
    
    def _pad_sequence(self, seq, max_length, pad_value):
        """
        填充序列到指定长度
        """
        if len(seq) >= max_length:
            return seq[-max_length:]
        else:
            return [pad_value] * (max_length - len(seq)) + seq
    
    def __len__(self):
        """
        返回数据集大小
        """
        return len(self.sequences)
    
    def __getitem__(self, idx):
        """
        获取单个样本
        """
        seq = self.sequences[idx]
        
        # 转换为张量
        user_id = torch.tensor(seq['user_id'], dtype=torch.long)
        history_video_ids = torch.tensor(seq['history_video_ids'], dtype=torch.long)
        history_timestamps = torch.tensor(seq['history_timestamps'], dtype=torch.float32)
        history_watch_ratios = torch.tensor(seq['history_watch_ratios'], dtype=torch.float32)
        history_likes = torch.tensor(seq['history_likes'], dtype=torch.float32)
        history_comments = torch.tensor(seq['history_comments'], dtype=torch.float32)
        history_favorites = torch.tensor(seq['history_favorites'], dtype=torch.float32)
        target_video_id = torch.tensor(seq['target_video_id'], dtype=torch.long)
        target_click = torch.tensor(seq['target_click'], dtype=torch.float32)
        seq_length = torch.tensor(seq['seq_length'], dtype=torch.long)
        
        return {
            'user_id': user_id,
            'history_video_ids': history_video_ids,
            'history_timestamps': history_timestamps,
            'history_watch_ratios': history_watch_ratios,
            'history_likes': history_likes,
            'history_comments': history_comments,
            'history_favorites': history_favorites,
            'target_video_id': target_video_id,
            'target_click': target_click,
            'seq_length': seq_length
        }
    
    @property
    def num_users(self):
        """
        返回用户数量
        """
        return len(self.user_encoder.classes_)
    
    @property
    def num_videos(self):
        """
        返回视频数量
        """
        return len(self.video_encoder.classes_)

def get_data_loaders(data_dir, dataset_name='kuairec', max_seq_length=50, batch_size=512):
    """
    获取数据加载器
    
    Args:
        data_dir: 数据目录
        dataset_name: 数据集名称
        max_seq_length: 用户历史序列最大长度
        batch_size: 批次大小
    
    Returns:
        train_loader, val_loader, test_loader: 训练、验证和测试数据加载器
    """
    # 创建数据集
    train_dataset = ShortVideoDataset(data_dir, dataset_name, max_seq_length, 'train')
    val_dataset = ShortVideoDataset(data_dir, dataset_name, max_seq_length, 'val')
    test_dataset = ShortVideoDataset(data_dir, dataset_name, max_seq_length, 'test')
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader, train_dataset
