'''metrics.py'''
import torch
import numpy as np
from sklearn.metrics import average_precision_score
import torch.nn.functional as F
from typing import Dict

class SegmentationMetrics:
    """医学图像分割评估指标计算器（保留指定7个指标）"""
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
        # 混淆矩阵（前景 vs 背景）
        self.tp = 0  # 真正例：预测为前景，实际为前景
        self.fp = 0  # 假正例：预测为前景，实际为背景  
        self.fn = 0  # 假反例：预测为背景，实际为前景
        self.tn = 0  # 真反例：预测为背景，实际为背景
        
        # 用于计算AUC_PR指标
        self.all_predictions = []  # 模型输出的概率值
        self.all_targets = []      # 二值化的真实标签
        
        # 统计信息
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
    
    def preprocess_prediction(self, prediction: torch.Tensor):
        """
        预处理模型预测：应用sigmoid获取概率，然后二值化
        
        Args:
            prediction: 模型输出，形状为 [B, 1, H, W]
        
        Returns:
            pred_binary: 二值化的预测，前景=1，背景=0
            pred_probs: 原始概率值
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
        
        # 计算混淆矩阵
        self.tp += ((pred_flat == 1) & (target_flat == 1)).float().sum().item()
        self.fp += ((pred_flat == 1) & (target_flat == 0)).float().sum().item()
        self.fn += ((pred_flat == 0) & (target_flat == 1)).float().sum().item()
        self.tn += ((pred_flat == 0) & (target_flat == 0)).float().sum().item()
        
        # 更新总像素数
        self.total_pixels += pred_flat.numel()
        
        # 保存用于计算AUC_PR指标
        self.all_predictions.extend(prob_flat.detach().cpu().numpy())
        self.all_targets.extend(target_flat.detach().cpu().numpy())
    
    def compute_mdice(self) -> float:
        """计算平均Dice系数 (mDICE)"""
        # 前景Dice系数
        dice_foreground_numerator = 2 * self.tp + self.smooth
        dice_foreground_denominator = 2 * self.tp + self.fp + self.fn + self.smooth
        dice_foreground = dice_foreground_numerator / dice_foreground_denominator
        
        # 背景Dice系数
        dice_background_numerator = 2 * self.tn + self.smooth
        dice_background_denominator = 2 * self.tn + self.fn + self.fp + self.smooth
        dice_background = dice_background_numerator / dice_background_denominator
        
        # mDICE = (前景DICE + 背景DICE) / 2
        mdice = (dice_foreground + dice_background) / 2.0
        return mdice
    
    def compute_miou(self) -> float:
        """计算平均IoU (mIOU)"""
        # 前景IoU
        iou_foreground_numerator = self.tp + self.smooth
        iou_foreground_denominator = self.tp + self.fp + self.fn + self.smooth
        iou_foreground = iou_foreground_numerator / iou_foreground_denominator
        
        # 背景IoU
        iou_background_numerator = self.tn + self.smooth
        iou_background_denominator = self.tn + self.fn + self.fp + self.smooth
        iou_background = iou_background_numerator / iou_background_denominator
        
        # mIOU = (前景IoU + 背景IoU) / 2
        miou = (iou_foreground + iou_background) / 2.0
        return miou
    
    def compute_precision(self) -> float:
        """计算精确度（前景类别）"""
        numerator = self.tp + self.smooth
        denominator = self.tp + self.fp + self.smooth
        return numerator / denominator
    
    def compute_recall(self) -> float:
        """计算召回率（前景类别）"""
        numerator = self.tp + self.smooth
        denominator = self.tp + self.fn + self.smooth
        return numerator / denominator
    
    def compute_specificity(self) -> float:
        """计算特异度（背景类别召回率）"""
        numerator = self.tn + self.smooth
        denominator = self.tn + self.fp + self.smooth
        return numerator / denominator
    
    def compute_accuracy(self) -> float:
        """计算准确率"""
        numerator = self.tp + self.tn + self.smooth
        denominator = self.tp + self.tn + self.fp + self.fn + self.smooth
        return numerator / denominator
    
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
        """返回所有计算好的指标（只保留7个指定指标）"""
        metrics = {
            # 1. 平均Dice系数
            'mdice': self.compute_mdice(),
            
            # 2. 平均IoU
            'miou': self.compute_miou(),
            
            # 3. 精确度（前景）
            'precision': self.compute_precision(),
            
            # 4. 召回率（前景）
            'recall': self.compute_recall(),
            
            # 5. 特异度（背景）
            'specificity': self.compute_specificity(),
            
            # 6. 准确率
            'accuracy': self.compute_accuracy(),
            
            # 7. AUC-PR
            'auc_pr': self.compute_auc_pr()
        }
        
        return metrics
    
    def print_detailed_report(self):
        """打印详细指标报告"""
        metrics = self.get_all_metrics()
        
        print("\n" + "="*60)
        print("医学图像分割评估报告（7个关键指标）")
        print("="*60)
        
        print(f"\n分割性能指标:")
        print(f"  mDICE: {metrics['mdice']:.4f} - 平均Dice系数，衡量分割重叠度")
        print(f"  mIoU:  {metrics['miou']:.4f} - 平均交并比，衡量重叠区域")
        
        print(f"\n分类性能指标:")
        print(f"  精确度: {metrics['precision']:.4f} - 预测为正例中的真正例比例")
        print(f"  召回率: {metrics['recall']:.4f} - 真实正例中被正确预测的比例")
        print(f"  特异度: {metrics['specificity']:.4f} - 真实负例中被正确预测的比例")
        print(f"  准确率: {metrics['accuracy']:.4f} - 总体预测正确率")
        
        print(f"\n综合指标:")
        print(f"  AUC-PR: {metrics['auc_pr']:.4f} - 精确度-召回率曲线下面积")
        
        # 混淆矩阵信息
        print(f"\n统计信息:")
        print(f"  测试图像数: {self.total_samples}")
        print(f"  总像素数: {self.total_pixels:,}")
        if self.total_pixels > 0:
            foreground_ratio = (self.tp + self.fn) / self.total_pixels
            print(f"  前景比例: {foreground_ratio:.2%}")
        
        print("="*60)

# 使用示例
if __name__ == "__main__":
    print("测试7个关键指标计算...")
    
    # 创建指标计算器
    metrics = SegmentationMetrics(threshold=0.5, foreground_threshold=127)
    
    # 模拟数据
    batch_size = 2
    height, width = 128, 128
    
    # 预测：单通道logits
    predictions = torch.randn(batch_size, 1, height, width)
    
    # 目标：背景=0，前景=255
    targets = torch.zeros(batch_size, height, width)
    # 随机创建一些白色像素作为前景
    mask = torch.rand(batch_size, height, width) > 0.9  # 10%前景
    targets[mask] = 255
    
    # 更新指标
    metrics.update(predictions, targets)
    
    # 打印详细报告
    metrics.print_detailed_report()