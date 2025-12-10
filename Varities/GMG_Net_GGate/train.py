import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import os
import matplotlib.pyplot as plt
from utils.metrics import SegmentationMetrics
from utils.dataloader import MyDataset
from models.gmgnet_GGate import GMGNet_GGate
import numpy as np
import random
from sklearn.model_selection import KFold, train_test_split
import json
import numpy as np
from glob import glob

# 设置随机种子以确保可重复性
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def evaluate_with_metrics(model, data_loader, device):
    """
    使用SegmentationMetrics评估模型
    
    Args:
        model: 模型
        data_loader: 数据加载器
        device: 计算设备
    
    Returns:
        dict: 包含所有8个指标的字典，如果无法加载metrics模块则返回None
    """
    # 创建指标计算器
    metrics_calculator = SegmentationMetrics(
        threshold=0.5,
        foreground_threshold=0.5,
        smooth=1e-5
    )
    
    model.eval()
    
    with torch.no_grad():
        for batch in data_loader:
            images = batch[0].to(device)
            gts = batch[1].to(device)
            
            outputs = model(images)
            
            # 将数据移到CPU进行计算
            outputs_cpu = outputs.detach().cpu()
            gts_cpu = gts.detach().cpu()
            
            # 更新指标
            metrics_calculator.update(outputs_cpu, gts_cpu)
    
    # 获取所有指标
    all_metrics = metrics_calculator.get_all_metrics()
    
    return all_metrics

def train_one_fold(fold_idx, train_indices, val_indices, test_indices, dataset, 
                   n_folds=5, epochs=80, batch_size=3, lr=1e-4, 
                   model_save_base='GMG_Net_GGate/output_BUSI'):
    """
    在单一折上训练模型
    
    参数:
        fold_idx: 当前折的索引 (0-4)
        train_indices: 训练集索引
        val_indices: 验证集索引  
        test_indices: 测试集索引
        dataset: 完整数据集
        n_folds: 总折数
        epochs: 训练轮数
        batch_size: 批次大小
        lr: 学习率
        model_save_base: 模型保存基础路径
    """
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"开始第 {fold_idx+1}/{n_folds} 折训练")
    print(f"使用设备: {device}")
    
    # 创建子数据集
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # 初始化模型
    model = GMGNet_GGate(n_channels=3, n_classes=1).to(device)
    
    # 如果有多GPU，使用DataParallel
    if torch.cuda.device_count() > 1:
        print(f"使用 {torch.cuda.device_count()} 个GPU进行训练")
        model = nn.DataParallel(model)
    
    # 打印模型信息
    print("模型: GMG_Net (用于五折交叉验证)")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数数量: {total_params:,}")
    print(f"可训练参数数量: {trainable_params:,}")
    
    # 优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                   factor=0.5, patience=10)
    
    # 训练记录
    train_losses = []
    val_losses = []
    val_mious = []  # 记录每一轮的miou
    
    # 详细指标记录
    best_val_metrics = None  # 最佳验证集指标
    best_miou = 0.0  # 每一轮最佳mIoU
    best_epoch = 0
    
    #每一折的测试指标记录
    test_metrics=None #使用最佳模型测试
    
    # 训练循环
    for epoch in range(epochs):
        # ==================== 训练阶段 ====================
        model.train()
        epoch_train_loss = 0.0
        
        for i, batch in enumerate(train_loader):
            images = batch[0].to(device)
            gts = batch[1].to(device)
            
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, gts)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            # 添加梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_train_loss += loss.item()
            
            if (i + 1) % 20 == 0:
                print(f'Fold {fold_idx+1} | Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')
        
        avg_train_loss = epoch_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # ==================== 验证阶段 ====================
        model.eval()
        epoch_val_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch[0].to(device)
                gts = batch[1].to(device)
                
                outputs = model(images)
                loss = criterion(outputs, gts)
                
                epoch_val_loss += loss.item()
        
        #计算所有batch的平均损失率
        avg_val_loss = epoch_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        #累计所有的batch计算7个指标 
        val_metrics = evaluate_with_metrics(model, val_loader, device)
        current_miou=val_metrics['miou']
        val_mious.append(current_miou)
        
        # 更新学习率
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # 打印统计信息
        print(f'Fold {fold_idx+1} | Epoch [{epoch+1}/{epochs}]')
        print(f'  训练损失: {avg_train_loss:.4f}, 验证损失: {avg_val_loss:.4f}')
        print(f'  验证mIoU: {current_miou:.4f} ')
        
        if val_metrics:
            print(f'  验证mDice: {val_metrics.get("mdice", 0):.4f}, 验证mIoU: {val_metrics.get("miou", 0):.4f}')
        
        print(f'  学习率: {current_lr:.6f}')
        
        # 保存最佳模型（基于验证集mIoU）
        if current_miou > best_miou:
            best_miou = current_miou
            best_epoch = epoch
            best_val_metrics = val_metrics
            
            # 创建保存目录
            fold_save_dir = f'{model_save_base}/fold_{fold_idx+1}'
            os.makedirs(fold_save_dir, exist_ok=True)
            
            if isinstance(model, nn.DataParallel):
                torch.save(model.module.state_dict(), f'{fold_save_dir}/best_model.pth')
            else:
                torch.save(model.state_dict(), f'{fold_save_dir}/best_model.pth')
            
            print(f'  *** 保存最佳模型，验证mIoU: {best_miou:.4f} ***')
    
    # ==================== 使用最佳模型在测试集上评估 ====================
    best_model_path = f'{fold_save_dir}/best_model.pth'
    # 使用最佳模型在测试集上评估
    if os.path.exists(best_model_path):
       if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(torch.load(best_model_path))
       else:
        model.load_state_dict(torch.load(best_model_path))
       print(f'  *** 加载第{fold_idx+1}折最佳模型进行测试 ***')
    # 然后进行评估
    model.eval()
    test_metrics = evaluate_with_metrics(model, test_loader, device)
    
    print(f'  *** 测试集详细指标: ***')
    print(f'      测试mDice: {test_metrics.get("mdice", 0):.4f}')
    print(f'      测试mIoU: {test_metrics.get("miou", 0):.4f}')
    print(f'      测试精确度: {test_metrics.get("precision", 0):.4f}')
    print(f'      测试召回率: {test_metrics.get("recall", 0):.4f}')
    
    # ==================== 保存本折的训练结果 ====================
    fold_save_dir = f'{model_save_base}/fold_{fold_idx+1}'
    
    # 保存训练指标
    fold_metrics = {
        'fold_idx': fold_idx,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'val_mious': val_mious, 
        'best_val_miou': best_miou,
        'best_epoch': best_epoch,
        'test_miou': test_metrics.get('miou', 0) if test_metrics else 0,  # 添加测试IoU
    }
    
    # 添加详细的指标信息
    if best_val_metrics:
        fold_metrics['best_val_metrics'] = best_val_metrics
    if test_metrics:
        fold_metrics['test_metrics'] = test_metrics
    
    # 保存为JSON
    with open(f'{fold_save_dir}/training_metrics.json', 'w') as f:
        def convert_for_json(obj):
            """辅助函数：将numpy类型转换为Python标准类型"""
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, dict):
                return {k: convert_for_json(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_for_json(item) for item in obj]
            else:
                return obj
        
        json.dump(convert_for_json(fold_metrics), f, indent=4)
    
    # 保存为文本
    with open(f'{fold_save_dir}/training_metrics.txt', 'w') as f:
        f.write(f"Fold {fold_idx+1} 训练结果\n")
        f.write(f"最佳验证mIoU: {best_miou:.6f} (epoch {best_epoch+1})\n")
        f.write(f'  *** 最佳模型测试集详细指标: ***')
        if test_metrics:
            for metric_name, value in test_metrics.items():
                f.write(f"  {metric_name}: {value:.6f}\n")
        
        f.write("\nEpoch\tTrain_Loss\tVal_Loss\tVal_IoU\n")
        for e, (tl, vl, vi) in enumerate(zip(train_losses, val_losses, val_mious)):
            f.write(f"{e+1}\t{tl:.6f}\t{vl:.6f}\t{vi:.6f}\n")
            
    # 绘制本折的训练曲线
    plot_training_curves(fold_idx, train_losses, val_losses, val_mious, fold_save_dir)
    
    return fold_metrics

def plot_training_curves(fold_idx, train_losses, val_losses, val_ious, save_dir):
    """绘制训练曲线"""
    plt.figure(figsize=(15, 5))
    
    # 损失曲线
    plt.subplot(1, 3, 1)
    plt.plot(train_losses, 'b-', label='训练损失', linewidth=2)
    plt.plot(val_losses, 'r-', label='验证损失', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title(f'Fold {fold_idx+1} - 训练和验证损失')
    plt.grid(True, alpha=0.3)
    
    # IoU曲线
    plt.subplot(1, 3, 2)
    plt.plot(val_ious, 'g-', label='验证IoU', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.legend()
    plt.title(f'Fold {fold_idx+1} - 验证IoU')
    plt.grid(True, alpha=0.3)
    
    # 损失和IoU对比
    plt.subplot(1, 3, 3)
    ax1 = plt.gca()
    ax1.plot(train_losses, 'b-', label='训练损失', linewidth=2)
    ax1.plot(val_losses, 'r-', label='验证损失', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    
    ax2 = ax1.twinx()
    ax2.plot(val_ious, 'g-', label='验证IoU', linewidth=2)
    ax2.set_ylabel('IoU', color='g')
    ax2.tick_params(axis='y', labelcolor='g')
    
    plt.title(f'Fold {fold_idx+1} - 损失与IoU对比')
    plt.tight_layout()
    
    plt.savefig(f'{save_dir}/training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()

def main_kfold_training():
    """主函数：执行五折交叉验证，测试集比例为10%"""
    # 设置随机种子
    set_seed(42)
    
    # ==================== 参数设置 ====================
    n_folds = 5
    epochs = 80
    batch_size = 3
    lr = 1e-4
    data_path = 'data/BUSI'
    model_save_base = 'Varities/GMG_Net_GGate/output_BUSI'
    
    # 创建保存目录
    os.makedirs(model_save_base, exist_ok=True)
    
    print("="*60)
    print("五折交叉验证训练开始")
    print(f"总折数: {n_folds}")
    print(f"测试集比例: 10%")
    print(f"训练集+验证集比例: 90%")
    print(f"每折训练轮数: {epochs}")
    print(f"批次大小: {batch_size}")
    print(f"学习率: {lr}")
    print(f"数据路径: {data_path}")
    print("="*60)
    
    # ==================== 加载完整数据集 ====================
    image_root = f'{data_path}/image/'
    gt_root = f'{data_path}/mask/'
    
    print(f"图像路径: {image_root}")
    print(f"掩码路径: {gt_root}")
    
    try:
        dataset = MyDataset(image_root, gt_root, gt_boundary=None, trainsize=384)
        dataset_size = len(dataset)
        print(f"完整数据集大小: {dataset_size}")
        
        # 生成索引列表
        indices = list(range(dataset_size))
        
        # 首先，固定划分出10%的测试集（外循环测试集）
        # 剩余的90%用于交叉验证
        train_val_indices, test_indices = train_test_split(
            indices, 
            test_size=0.1,  # 10%作为测试集
            random_state=42,
            shuffle=True
        )
        
        print(f"\n固定测试集大小: {len(test_indices)} (10%)")
        print(f"交叉验证集大小: {len(train_val_indices)} (90%)")
        
        # 使用KFold在剩余的90%数据上进行交叉验证
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        # 存储所有折的结果
        all_fold_metrics = []
        fold_test_mious = []
        fold_detailed_metrics = []  # 详细的指标
        
        # ==================== 逐折训练 ====================
        for fold_idx, (fold_train_indices, fold_val_indices) in enumerate(kfold.split(train_val_indices)):
            print(f"\n{'='*60}")
            print(f"准备第 {fold_idx+1}/{n_folds} 折的数据划分")
            
            # 注意：这里的索引是相对于train_val_indices的
            # 我们需要映射回原始数据集索引
            train_indices = [train_val_indices[i] for i in fold_train_indices]
            val_indices = [train_val_indices[i] for i in fold_val_indices]
            
            print(f"训练集大小: {len(train_indices)} ({(len(train_indices)/len(train_val_indices))*100:.1f}% of CV set)")
            print(f"验证集大小: {len(val_indices)} ({(len(val_indices)/len(train_val_indices))*100:.1f}% of CV set)")
            print(f"测试集大小: {len(test_indices)} (10% of total)")
            
            print(f"总数据分布:")
            print(f"  训练集: {len(train_indices)} ({(len(train_indices)/dataset_size)*100:.1f}%)")
            print(f"  验证集: {len(val_indices)} ({(len(val_indices)/dataset_size)*100:.1f}%)")
            print(f"  测试集: {len(test_indices)} ({(len(test_indices)/dataset_size)*100:.1f}%)")
            
            # 训练本折
            fold_metrics = train_one_fold(
                fold_idx=fold_idx,
                train_indices=train_indices,
                val_indices=val_indices,
                test_indices=test_indices,  # 使用固定的测试集
                dataset=dataset,
                n_folds=n_folds,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                model_save_base=model_save_base
            )
            
            all_fold_metrics.append(fold_metrics)
            fold_test_mious.append(fold_metrics['test_miou'])
            
            # 收集详细指标
            if 'test_metrics' in fold_metrics:
                fold_detailed_metrics.append(fold_metrics['test_metrics'])
            
            print(f"第 {fold_idx+1} 折训练完成")
            print(f"最佳验证mIoU: {fold_metrics['best_val_miou']:.4f}")
            print(f"测试集mIoU: {fold_metrics['test_miou']:.4f}")
            
    except Exception as e:
        print(f"五折交叉验证失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main_kfold_training()