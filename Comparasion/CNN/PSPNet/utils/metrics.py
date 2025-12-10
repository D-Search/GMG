import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import torch.nn.functional as F
from typing import List, Dict, Optional

class SegmentationMetrics:
    """医学图像分割评估指标计算器（二分类，计算mDICE和mIOU）"""
    def __init__(self, 
                 threshold: float = 0.5,  # 预测二值化阈值
                 foreground_threshold: int = 0.5,  # GT中前景阈值（白色像素值）
                 smooth: float = 1e-5):
        """
        Args:
            threshold: 预测二值化阈值
            foreground_threshold: GT中前景像素阈值，大于此值的像素视为前景
            smooth: 平滑项，避免除零
        """
        self.threshold = threshold
        self.foreground_threshold = foreground_threshold
        self.smooth = smooth
        self.reset()
    
    def reset(self):
        """重置所有累积指标"""
        # 重置混淆矩阵（前景 vs 背景）
        self.tp = 0  # 真正例：预测为前景，实际为前景
        self.fp = 0  # 假正例：预测为前景，实际为背景  
        self.fn = 0  # 假反例：预测为背景，实际为前景
        self.tn = 0  # 真反例：预测为背景，实际为背景
        
        # 用于计算AUC等指标
        self.all_predictions = []  # 模型输出的概率值
        self.all_targets = []      # 二值化的真实标签
        
        # 用于计算体积指标（3D）
        self.volume_differences = []
        self.dice_per_slice = []   # 每层切片的Dice（3D图像）
        
        # 统计信息 - 保持原统计方法不变
        self.total_pixels = 0
        self.total_samples = 0
    
    def preprocess_target(self, target: torch.Tensor) -> torch.Tensor:
        """
        预处理真实标签：将255的白色像素转换为前景标签1，其他为背景0
        
        Args:
            target: 真实标签，形状为 [B, H, W] 或 [B, 1, H, W]
        
        Returns:
            二值化的标签，前景=1，背景=0
        """
        if len(target.shape) == 4:
            target = target.squeeze(1)  # [B, 1, H, W] -> [B, H, W]
        
        # 将大于阈值的像素（白色）标记为前景
        target_binary = (target > self.foreground_threshold).float()
        return target_binary
    
    def preprocess_prediction(self, prediction: torch.Tensor) -> torch.Tensor:
        """
        预处理模型预测：应用sigmoid获取概率，然后二值化
        
        Args:
            prediction: 模型输出，形状为 [B, 1, H, W]
        
        Returns:
            二值化的预测，前景=1，背景=0
        """
        # 应用sigmoid获取概率
        probs = torch.sigmoid(prediction)
        
        # 基于阈值二值化
        pred_binary = (probs > self.threshold).float()
        
        return pred_binary, probs
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """
        更新指标计算
        
        Args:
            predictions: 模型预测 [B, 1, H, W]
            targets: 真实标签 [B, H, W] 或 [B, 1, H, W]，前景为白色像素(255)
        """
        batch_size = predictions.shape[0]
        self.total_samples += batch_size
        
        # 预处理预测和标签
        pred_binary, pred_probs = self.preprocess_prediction(predictions)
        target_binary = self.preprocess_target(targets)
        
        # 展平张量用于计算
        pred_flat = pred_binary.contiguous().view(-1)
        target_flat = target_binary.contiguous().view(-1)
        prob_flat = pred_probs.contiguous().view(-1)
        
        # 计算混淆矩阵 - 保持原方法不变
        self.tp += ((pred_flat == 1) & (target_flat == 1)).float().sum().item()
        self.fp += ((pred_flat == 1) & (target_flat == 0)).float().sum().item()
        self.fn += ((pred_flat == 0) & (target_flat == 1)).float().sum().item()
        self.tn += ((pred_flat == 0) & (target_flat == 0)).float().sum().item()
        
        # 更新总像素数 - 保持原方法不变
        self.total_pixels += pred_flat.numel()
        
        # 保存用于计算AUC等指标
        self.all_predictions.extend(prob_flat.detach().cpu().numpy())
        self.all_targets.extend(target_flat.detach().cpu().numpy())
    
    def get_pixel_statistics(self) -> Dict[str, int]:
        """获取像素统计信息（保持原方法不变）"""
        return {
            'total_pixels': self.total_pixels,
            'foreground_pixels': self.tp + self.fn,  # 实际前景像素数
            'background_pixels': self.tn + self.fp,  # 实际背景像素数
            'predicted_foreground_pixels': self.tp + self.fp,  # 预测为前景的像素数
            'predicted_background_pixels': self.tn + self.fn,  # 预测为背景的像素数
        }
    
    def compute_dice_foreground(self) -> float:
        """计算前景Dice系数"""
        # 前景DICE = 2 * TP / (2 * TP + FP + FN)
        numerator = 2 * self.tp + self.smooth
        denominator = 2 * self.tp + self.fp + self.fn + self.smooth
        return numerator / denominator
    
    def compute_dice_background(self) -> float:
        """计算背景Dice系数"""
        # 背景DICE = 2 * TN / (2 * TN + FN + FP)
        numerator = 2 * self.tn + self.smooth
        denominator = 2 * self.tn + self.fn + self.fp + self.smooth
        return numerator / denominator
    
    def compute_mdice(self) -> float:
        """计算平均Dice系数 (mDICE)"""
        # mDICE = (前景DICE + 背景DICE) / 2
        dice_foreground = self.compute_dice_foreground()
        dice_background = self.compute_dice_background()
        mdice = (dice_foreground + dice_background) / 2.0
        return mdice
    
    def compute_iou_foreground(self) -> float:
        """计算前景IoU (Jaccard指数)"""
        # 前景IoU = TP / (TP + FP + FN)
        numerator = self.tp + self.smooth
        denominator = self.tp + self.fp + self.fn + self.smooth
        return numerator / denominator
    
    def compute_iou_background(self) -> float:
        """计算背景IoU (Jaccard指数)"""
        # 背景IoU = TN / (TN + FN + FP)
        numerator = self.tn + self.smooth
        denominator = self.tn + self.fn + self.fp + self.smooth
        return numerator / denominator
    
    def compute_miou(self) -> float:
        """计算平均IoU (mIOU)"""
        # mIOU = (前景IoU + 背景IoU) / 2
        iou_foreground = self.compute_iou_foreground()
        iou_background = self.compute_iou_background()
        miou = (iou_foreground + iou_background) / 2.0
        return miou
    
    def compute_precision_foreground(self) -> float:
        """计算前景精确度"""
        # 前景精确度 = TP / (TP + FP)
        numerator = self.tp + self.smooth
        denominator = self.tp + self.fp + self.smooth
        return numerator / denominator
    
    def compute_precision_background(self) -> float:
        """计算背景精确度"""
        # 背景精确度 = TN / (TN + FN)
        numerator = self.tn + self.smooth
        denominator = self.tn + self.fn + self.smooth
        return numerator / denominator
    
    def compute_recall_foreground(self) -> float:
        """计算前景召回率"""
        # 前景召回率 = TP / (TP + FN)
        numerator = self.tp + self.smooth
        denominator = self.tp + self.fn + self.smooth
        return numerator / denominator
    
    def compute_recall_background(self) -> float:
        """计算背景召回率"""
        # 背景召回率 = TN / (TN + FP)
        numerator = self.tn + self.smooth
        denominator = self.tn + self.fp + self.smooth
        return numerator / denominator
    
    def compute_accuracy(self) -> float:
        """计算准确率"""
        # 准确率 = (TP + TN) / 总像素数
        numerator = self.tp + self.tn + self.smooth
        denominator = self.tp + self.tn + self.fp + self.fn + self.smooth
        return numerator / denominator
    
    def compute_balanced_accuracy(self) -> float:
        """计算平衡准确率"""
        # 平衡准确率 = (前景召回率 + 背景召回率) / 2
        recall_foreground = self.compute_recall_foreground()
        recall_background = self.compute_recall_background()
        return (recall_foreground + recall_background) / 2.0
    
    def compute_class_distribution(self) -> Dict[str, float]:
        """计算类别分布统计（保持原方法不变）"""
        total = self.tp + self.fp + self.fn + self.tn + 1e-8
        
        return {
            'foreground_ratio': (self.tp + self.fn) / total,
            'background_ratio': (self.tn + self.fp) / total,
            'predicted_foreground_ratio': (self.tp + self.fp) / total,
            'predicted_background_ratio': (self.tn + self.fn) / total
        }
    
    def compute_auc(self) -> float:
        """计算AUC-ROC（前景类别）"""
        if len(self.all_targets) == 0:
            return 0.5
        
        try:
            targets_np = np.array(self.all_targets)
            predictions_np = np.array(self.all_predictions)
            
            # 确保目标是整数类型
            if np.issubdtype(targets_np.dtype, np.floating):
                targets_binary = (targets_np > 0.5).astype(np.int32)
            else:
                targets_binary = targets_np.astype(np.int32)
            
            # 检查是否有两个类别
            unique_classes = np.unique(targets_binary)
            if len(unique_classes) < 2:
                return 0.5
            
            return roc_auc_score(targets_binary, predictions_np)
        except Exception as e:
            print(f"Warning: AUC calculation failed: {e}")
            return 0.5
    
    def compute_auc_pr(self) -> float:
        """计算AUC-PR（精确度-召回率曲线下面积）"""
        if len(self.all_targets) == 0:
            return 0.0
        
        try:
            targets_np = np.array(self.all_targets)
            predictions_np = np.array(self.all_predictions)
            
            # 确保目标是整数类型
            if np.issubdtype(targets_np.dtype, np.floating):
                targets_binary = (targets_np > 0.5).astype(np.int32)
            else:
                targets_binary = targets_np.astype(np.int32)
            
            # 检查是否有正样本
            if np.sum(targets_binary) == 0:
                return 0.0
            
            return average_precision_score(targets_binary, predictions_np)
        except Exception as e:
            print(f"Warning: AUC-PR calculation failed: {e}")
            return 0.0
    
    def get_all_metrics(self) -> Dict[str, float]:
        """返回所有计算好的指标"""
        # 计算各项指标
        metrics = {
            # Dice相关指标
            'dice_foreground': self.compute_dice_foreground(),
            'dice_background': self.compute_dice_background(),
            'mdice': self.compute_mdice(),
            
            # IoU相关指标
            'iou_foreground': self.compute_iou_foreground(),
            'iou_background': self.compute_iou_background(),
            'miou': self.compute_miou(),
            
            # 精确度和召回率
            'precision_foreground': self.compute_precision_foreground(),
            'precision_background': self.compute_precision_background(),
            'recall_foreground': self.compute_recall_foreground(),
            'recall_background': self.compute_recall_background(),
            
            # 准确率
            'accuracy': self.compute_accuracy(),
            'balanced_accuracy': self.compute_balanced_accuracy(),
            
            # AUC指标
            'auc': self.compute_auc(),
            'auc_pr': self.compute_auc_pr(),
            
            # 统计信息（保持原方法）
            'samples': self.total_samples,
            'total_pixels': self.total_pixels,
        }
        
        # 添加类别分布信息（保持原方法）
        class_dist = self.compute_class_distribution()
        metrics.update(class_dist)
        
        return metrics
    
    def get_summary_metrics(self) -> Dict[str, float]:
        """获取摘要指标（主要关注mDICE和mIOU）"""
        return {
            'mdice': self.compute_mdice(),
            'miou': self.compute_miou(),
            'accuracy': self.compute_accuracy(),
            'balanced_accuracy': self.compute_balanced_accuracy(),
            'foreground_ratio': (self.tp + self.fn) / (self.tp + self.fp + self.fn + self.tn + 1e-8),
            'samples': self.total_samples,
            'total_pixels': self.total_pixels
        }
    
    def print_detailed_report(self):
        """打印详细指标报告"""
        metrics = self.get_all_metrics()
        pixel_stats = self.get_pixel_statistics()
        
        print("\n" + "="*60)
        print("医学图像分割评估报告（二分类）")
        print("="*60)
        
        print(f"\n数据集统计:")
        print(f"  测试图像数: {metrics['samples']}")
        print(f"  总像素数: {pixel_stats['total_pixels']:,}")
        print(f"  实际前景像素: {pixel_stats['foreground_pixels']:,} ({metrics['foreground_ratio']:.2%})")
        print(f"  实际背景像素: {pixel_stats['background_pixels']:,} ({metrics['background_ratio']:.2%})")
        
        print(f"\n分割性能指标:")
        print(f"  前景DICE: {metrics['dice_foreground']:.4f}")
        print(f"  背景DICE: {metrics['dice_background']:.4f}")
        print(f"  mDICE:    {metrics['mdice']:.4f}")
        print(f"\n  前景IoU:  {metrics['iou_foreground']:.4f}")
        print(f"  背景IoU:  {metrics['iou_background']:.4f}")
        print(f"  mIoU:     {metrics['miou']:.4f}")
        
        print(f"\n分类性能指标:")
        print(f"  前景精确度: {metrics['precision_foreground']:.4f}")
        print(f"  背景精确度: {metrics['precision_background']:.4f}")
        print(f"  前景召回率: {metrics['recall_foreground']:.4f}")
        print(f"  背景召回率: {metrics['recall_background']:.4f}")
        
        print(f"\n综合指标:")
        print(f"  准确率:          {metrics['accuracy']:.4f}")
        print(f"  平衡准确率:      {metrics['balanced_accuracy']:.4f}")
        print(f"  AUC-ROC:         {metrics['auc']:.4f}")
        print(f"  AUC-PR:          {metrics['auc_pr']:.4f}")
        
        print("="*60)