import os
import torch
import numpy as np
from dmgrec.models.dmggrec import DMGRec
from dmgrec.data.data_loader import ShortVideoDataset


def test_model_forward():
    """
    测试模型前向传播
    """
    print("Testing model forward pass...")
    
    # 创建一个小型模型
    num_users = 100
    num_items = 500
    embedding_dim = 64
    
    model = DMGRec(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=embedding_dim,
        hidden_dim=128,
        num_layers=2,
        dropout=0.2
    )
    
    # 创建测试数据
    batch_size = 32
    max_seq_length = 20
    
    user_ids = torch.randint(0, num_users, (batch_size,))
    history_video_ids = torch.randint(0, num_items, (batch_size, max_seq_length))
    history_timestamps = torch.randint(0, 86400 * 30, (batch_size, max_seq_length)).float()
    history_watch_ratios = torch.rand(batch_size, max_seq_length)
    history_likes = torch.randint(0, 2, (batch_size, max_seq_length)).float()
    history_comments = torch.randint(0, 2, (batch_size, max_seq_length)).float()
    history_favorites = torch.randint(0, 2, (batch_size, max_seq_length)).float()
    target_video_ids = torch.randint(0, num_items, (batch_size,))
    seq_lengths = torch.randint(1, max_seq_length + 1, (batch_size,))
    
    # 前向传播
    predictions, contrastive_loss, reg_loss = model(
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
    
    # 验证输出形状
    assert predictions.shape == (batch_size,), f"Expected predictions shape {(batch_size,)}, got {predictions.shape}"
    assert isinstance(contrastive_loss, torch.Tensor), f"Expected contrastive_loss to be a Tensor, got {type(contrastive_loss)}"
    assert isinstance(reg_loss, torch.Tensor), f"Expected reg_loss to be a Tensor, got {type(reg_loss)}"
    
    print("✓ Model forward pass test passed!")


def test_data_loader():
    """
    测试数据加载器
    """
    print("Testing data loader...")
    
    # 创建临时数据目录
    data_dir = 'test_data'
    os.makedirs(data_dir, exist_ok=True)
    
    # 创建数据集
    dataset = ShortVideoDataset(
        data_dir=data_dir,
        dataset_name='kuairec',
        max_seq_length=20,
        split='train'
    )
    
    # 验证数据集属性
    assert len(dataset) > 0, "Dataset is empty"
    assert dataset.num_users > 0, "Number of users is zero"
    assert dataset.num_videos > 0, "Number of videos is zero"
    
    # 验证数据样本
    sample = dataset[0]
    assert 'user_id' in sample, "Sample missing 'user_id'"
    assert 'history_video_ids' in sample, "Sample missing 'history_video_ids'"
    assert 'target_video_id' in sample, "Sample missing 'target_video_id'"
    assert 'target_click' in sample, "Sample missing 'target_click'"
    
    print("✓ Data loader test passed!")
    
    # 清理临时数据
    import shutil
    shutil.rmtree(data_dir)


def test_metrics():
    """
    测试评估指标计算
    """
    print("Testing metrics calculation...")
    
    from dmgrec.utils.metrics import calculate_auc, calculate_gauc, calculate_mrr
    from dmgrec.utils.metrics import calculate_precision_at_k, calculate_recall_at_k, calculate_novelty_at_k
    
    # 创建测试数据
    n_samples = 100
    y_true = np.random.randint(0, 2, n_samples)
    y_pred = np.random.rand(n_samples)
    user_ids = np.random.randint(0, 10, n_samples)
    item_ids = np.random.randint(0, 50, n_samples)
    
    # 测试AUC
    auc = calculate_auc(y_true, y_pred)
    assert 0.0 <= auc <= 1.0, f"AUC should be between 0 and 1, got {auc}"
    
    # 测试GAUC
    gauc = calculate_gauc(user_ids, y_true, y_pred)
    assert 0.0 <= gauc <= 1.0, f"GAUC should be between 0 and 1, got {gauc}"
    
    # 测试MRR
    mrr = calculate_mrr(y_true, y_pred, k=10)
    assert 0.0 <= mrr <= 1.0, f"MRR should be between 0 and 1, got {mrr}"
    
    # 测试Precision@K
    precision = calculate_precision_at_k(y_true, y_pred, k=10)
    assert 0.0 <= precision <= 1.0, f"Precision should be between 0 and 1, got {precision}"
    
    # 测试Recall@K
    recall = calculate_recall_at_k(y_true, y_pred, k=10)
    assert 0.0 <= recall <= 1.0, f"Recall should be between 0 and 1, got {recall}"
    
    # 测试Novelty@K
    novelty = calculate_novelty_at_k(item_ids, y_pred, k=10)
    assert novelty >= 0.0, f"Novelty should be non-negative, got {novelty}"
    
    print("✓ Metrics calculation test passed!")


def test_integration():
    """
    测试模型集成
    """
    print("Testing model integration...")
    
    # 导入必要的模块
    from dmgrec.data.data_loader import get_data_loaders
    from dmgrec.trainers.trainer import Trainer
    import yaml
    
    # 加载配置文件
    config_path = 'configs/model_config.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 修改配置以加快测试
    config['data']['batch_size'] = 32
    config['data']['max_seq_length'] = 20
    config['model']['embedding_dim'] = 64
    config['model']['hidden_dim'] = 128
    config['model']['num_layers'] = 2
    config['training']['epochs'] = 2
    config['training']['patience'] = 2
    
    # 创建临时数据目录
    data_dir = 'test_integration_data'
    os.makedirs(data_dir, exist_ok=True)
    
    # 获取数据加载器
    train_loader, val_loader, test_loader, dataset = get_data_loaders(
        data_dir=data_dir,
        dataset_name='kuairec',
        max_seq_length=config['data']['max_seq_length'],
        batch_size=config['data']['batch_size']
    )
    
    # 创建模型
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
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config
    )
    
    # 测试训练一个epoch
    train_loss, train_auc = trainer.train_epoch()
    assert isinstance(train_loss, float), f"Train loss should be a float, got {type(train_loss)}"
    assert 0.0 <= train_auc <= 1.0, f"Train AUC should be between 0 and 1, got {train_auc}"
    
    # 测试评估
    val_metrics = trainer.evaluate(val_loader)
    assert isinstance(val_metrics, dict), f"Validation metrics should be a dict, got {type(val_metrics)}"
    assert 'auc' in val_metrics, "Validation metrics missing 'auc'"
    assert 0.0 <= val_metrics['auc'] <= 1.0, f"Validation AUC should be between 0 and 1, got {val_metrics['auc']}"
    
    print("✓ Integration test passed!")
    
    # 清理临时数据
    import shutil
    shutil.rmtree(data_dir)
    if os.path.exists('checkpoints'):
        shutil.rmtree('checkpoints')


def main():
    """
    运行所有测试
    """
    print("=== Running Model Tests ===")
    
    try:
        test_model_forward()
        test_data_loader()
        test_metrics()
        test_integration()
        print("\n✅ All tests passed!")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
