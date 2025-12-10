import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import torch.nn.functional as F

class SegmentationMetrics:
    """医学图像分割评估指标计算器"""
    def __init__(self, threshold=0.5, smooth=1e-5):
        self.threshold = threshold
        self.smooth = smooth
        self.reset()
    
    def reset(self):
        """重置所有累积指标"""
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
        self.all_predictions = []
        self.all_targets = []
    
    def update(self, predictions, targets):
        """
        更新指标计算
        Args:
            predictions: 模型预测 [B, 1, H, W]
            targets: 真实标签 [B, H, W] or [B, 1, H, W]
        """
        # 确保targets有正确的形状
        if len(targets.shape) == 3:
            targets = targets.unsqueeze(1)
        
        # 应用sigmoid并二值化
        probs = torch.sigmoid(predictions)
        preds = (probs > self.threshold).float()
        
        # 确保目标是二值化的
        targets_binary = (targets > 0.5).float()
        
        # 展张张量
        preds_flat = preds.contiguous().view(-1)
        targets_flat = targets_binary.contiguous().view(-1)
        
        # 计算混淆矩阵
        self.tp += ((preds_flat == 1) & (targets_flat == 1)).float().sum().item()
        self.fp += ((preds_flat == 1) & (targets_flat == 0)).float().sum().item()
        self.fn += ((preds_flat == 0) & (targets_flat == 1)).float().sum().item()
        self.tn += ((preds_flat == 0) & (targets_flat == 0)).float().sum().item()
        
        # 保存用于计算AUC等指标（保存概率值和二值化目标）
        self.all_predictions.extend(probs.detach().cpu().numpy().flatten())
        self.all_targets.extend(targets_flat.detach().cpu().numpy().flatten())
    
    def compute_dice(self):
        """计算Dice系数"""
        dice = (2 * self.tp + self.smooth) / (2 * self.tp + self.fp + self.fn + self.smooth)
        return dice
    
    def compute_iou(self):
        """计算IoU (Jaccard指数)"""
        iou = (self.tp + self.smooth) / (self.tp + self.fp + self.fn + self.smooth)
        return iou
    
    def compute_precision(self):
        """计算精确度"""
        precision = (self.tp + self.smooth) / (self.tp + self.fp + self.smooth)
        return precision
    
    def compute_recall(self):
        """计算召回率"""
        recall = (self.tp + self.smooth) / (self.tp + self.fn + self.smooth)
        return recall
    
    def compute_specificity(self):
        """计算特异度"""
        specificity = (self.tn + self.smooth) / (self.tn + self.fp + self.smooth)
        return specificity
    
    def compute_accuracy(self):
        """计算准确率"""
        accuracy = (self.tp + self.tn + self.smooth) / (
            self.tp + self.tn + self.fp + self.fn + self.smooth
        )
        return accuracy
    
    def compute_auc(self):
        """计算AUC-ROC"""
        if len(self.all_targets) == 0:
            return 0.5
        
        try:
            targets_np = np.array(self.all_targets)
            predictions_np = np.array(self.all_predictions)
            
            # 确保目标是整数类型
            if np.issubdtype(targets_np.dtype, np.floating):
                targets_np = (targets_np > 0.5).astype(np.int32)
            else:
                targets_np = targets_np.astype(np.int32)
            
            # 检查是否有两个类别
            unique_classes = np.unique(targets_np)
            if len(unique_classes) < 2:
                return 0.5
            
            return roc_auc_score(targets_np, predictions_np)
        except Exception as e:
            print(f"Warning: AUC calculation failed: {e}")
            return 0.5
    
    def compute_auc_pr(self):
        """计算AUC-PR (精确度-召回率曲线下面积)"""
        if len(self.all_targets) == 0:
            return 0.0
        
        try:
            targets_np = np.array(self.all_targets)
            predictions_np = np.array(self.all_predictions)
            
            # 确保目标是整数类型
            if np.issubdtype(targets_np.dtype, np.floating):
                targets_np = (targets_np > 0.5).astype(np.int32)
            else:
                targets_np = targets_np.astype(np.int32)
            
            # 检查是否有正样本
            if np.sum(targets_np) == 0:
                return 0.0
            
            return average_precision_score(targets_np, predictions_np)
        except Exception as e:
            print(f"Warning: AUC-PR calculation failed: {e}")
            return 0.0
    
    def get_all_metrics(self):
        """返回所有计算好的指标"""
        return {
            'dice': self.compute_dice(),
            'iou': self.compute_iou(),
            'precision': self.compute_precision(),
            'recall': self.compute_recall(),
            'specificity': self.compute_specificity(),
            'accuracy': self.compute_accuracy(),
            'auc': self.compute_auc(),
            'auc_pr': self.compute_auc_pr()
        }

class AttentionMetrics:
    """空间注意力机制评估指标"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.attention_scores = []
    
    def update(self, attention_maps, targets):
        """
        评估注意力图的质量
        Args:
            attention_maps: 字典，包含各层注意力图
            targets: 真实分割标签
        """
        batch_size = targets.shape[0]
        
        for layer_name, att_map in attention_maps.items():
            # 将真实标签下采样到注意力图的大小
            target_resized = F.interpolate(
                targets.unsqueeze(1).float(), 
                size=att_map.shape[2:], 
                mode='bilinear', 
                align_corners=False
            )
            
            # 计算注意力集中度：高注意力区域与真实病灶的重合度
            attention_on_foreground = (att_map * target_resized).sum(dim=(1,2,3))
            total_attention = att_map.sum(dim=(1,2,3))
            
            # 避免除零
            valid_mask = total_attention > 1e-8
            if valid_mask.any():
                focus_score = (attention_on_foreground[valid_mask] / total_attention[valid_mask]).mean().item()
                self.attention_scores.append(focus_score)
    
    def compute_mean_attention_score(self):
        """计算平均注意力分数"""
        if not self.attention_scores:
            return 0.0
        return np.mean(self.attention_scores)

def calculate_hausdorff_distance(pred, target):
    """
    计算Hausdorff距离，评估边界分割精度
    """
    # 这里简化实现，实际使用时建议使用专门的库如medpy
    pred = (torch.sigmoid(pred) > 0.5).float()
    target = target.float()
    
    # 计算边界距离（简化版）
    pred_edges = F.conv2d(pred, torch.ones(1,1,3,3).to(pred.device), padding=1) 
    pred_edges = (pred_edges > 0) & (pred_edges < 9)
    
    target_edges = F.conv2d(target, torch.ones(1,1,3,3).to(target.device), padding=1)
    target_edges = (target_edges > 0) & (target_edges < 9)
    
    # 这里返回一个近似的边界距离
    return F.l1_loss(pred_edges.float(), target_edges.float())

# 使用示例
if __name__ == "__main__":
    # 测试代码
    metrics = SegmentationMetrics()
    
    # 模拟预测和真实标签
    pred = torch.randn(2, 1, 128, 128)
    target = torch.randint(0, 2, (2, 128, 128))
    
    metrics.update(pred, target)
    results = metrics.get_all_metrics()
    
    for metric_name, value in results.items():
        print(f"{metric_name}: {value:.4f}")