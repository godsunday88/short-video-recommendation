import os
import yaml
import torch
from dmgrec.data.data_loader import get_data_loaders
from dmgrec.models.dmggrec import DMGRec
from dmgrec.trainers.trainer import Trainer


def main():
    """
    主函数
    """
    # 加载配置文件
    config_path = 'configs/model_config.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    print("=== DMGRec Training ===")
    print(f"Dataset: {config['data']['dataset_name']}")
    print(f"Batch Size: {config['data']['batch_size']}")
    print(f"Embedding Dimension: {config['model']['embedding_dim']}")
    print(f"Hidden Dimension: {config['model']['hidden_dim']}")
    print(f"Number of Layers: {config['model']['num_layers']}")
    print(f"Learning Rate: {config['training']['learning_rate']}")
    print("=====================")
    
    # 确保数据目录存在
    data_dir = 'data'
    os.makedirs(data_dir, exist_ok=True)
    
    # 获取数据加载器
    print("Loading data...")
    train_loader, val_loader, test_loader, dataset = get_data_loaders(
        data_dir=data_dir,
        dataset_name=config['data']['dataset_name'],
        max_seq_length=config['data']['max_seq_length'],
        batch_size=config['data']['batch_size']
    )
    
    print(f"Number of users: {dataset.num_users}")
    print(f"Number of videos: {dataset.num_videos}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # 创建模型
    print("Creating model...")
    model = DMGRec(
        num_users=dataset.num_users,
        num_items=dataset.num_videos,
        embedding_dim=config['model']['embedding_dim'],
        hidden_dim=config['model']['hidden_dim'],
        num_layers=config['model']['num_layers'],
        dropout=config['model']['dropout'],
        temperature=config['model']['temperature'],
        alpha=config['model']['alpha'],
        beta=config['model']['beta'],
        gamma=config['model']['gamma'],
        delta=config['model']['delta']
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config
    )
    
    # 训练模型
    print("Starting training...")
    test_metrics = trainer.train()
    
    # 打印测试结果
    if test_metrics:
        print("=== Test Results ===")
        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}")
    
    print("Training completed!")


if __name__ == '__main__':
    main()
