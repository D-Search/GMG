import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DiceLoss(nn.Module):
    """Dice Loss, 特别适合处理类别不平衡的医学图像分割"""
    def __init__(self, smooth=1e-5):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
        """
        Args:
            predictions: 模型预测结果 [B, C, H, W]
            targets: 真实标签 [B, H, W] or [B, 1, H, W]
        """
        # 如果targets是[B, H, W]格式，增加通道维度
        if len(targets.shape) == 3:
            targets = targets.unsqueeze(1)
            
        # 将预测值通过sigmoid并二值化
        predictions = torch.sigmoid(predictions)
        
        # 展张预测和标签
        predictions_flat = predictions.contiguous().view(-1)
        targets_flat = targets.contiguous().view(-1)
        
        # 计算交集和并集
        intersection = (predictions_flat * targets_flat).sum()
        union = predictions_flat.sum() + targets_flat.sum()
        
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        
        return 1 - dice

class CombinedLoss(nn.Module):
    """结合Dice Loss和BCE Loss的混合损失函数"""
    def __init__(self, dice_weight=0.7, bce_weight=0.3, smooth=1e-5):
        super(CombinedLoss, self).__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss(smooth=smooth)
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, predictions, targets):
        dice_loss = self.dice_loss(predictions, targets)
        bce_loss = self.bce_loss(predictions, targets.float())
        
        total_loss = self.dice_weight * dice_loss + self.bce_weight * bce_loss
        return total_loss

class FocalLoss(nn.Module):
    """Focal Loss，用于处理难易样本不平衡问题"""
    def __init__(self, alpha=0.8, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, predictions, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(
            predictions, targets.float(), reduction='none'
        )
        
        pt = torch.exp(-BCE_loss)  # 防止数值不稳定
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        
        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss

class BoundaryLoss(nn.Module):
    """边界损失，专门用于提升边缘分割精度"""
    def __init__(self):
        super(BoundaryLoss, self).__init__()

    def forward(self, predictions, targets):
        """
        计算预测边界和真实边界之间的距离
        """
        # 应用sigmoid
        pred = torch.sigmoid(predictions)
        
        # 计算梯度来获取边界
        pred_grad_x = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])
        pred_grad_y = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :])
        
        target_grad_x = torch.abs(targets[:, :, :, 1:] - targets[:, :, :, :-1])
        target_grad_y = torch.abs(targets[:, :, 1:, :] - targets[:, :, :-1, :])
        
        # 边界损失
        boundary_loss_x = F.l1_loss(pred_grad_x, target_grad_x)
        boundary_loss_y = F.l1_loss(pred_grad_y, target_grad_y)
        
        return boundary_loss_x + boundary_loss_y

class AttentionLoss(nn.Module):
    """注意力引导损失，确保注意力机制关注正确区域"""
    def __init__(self, attention_weight=0.1):
        super(AttentionLoss, self).__init__()
        self.attention_weight = attention_weight

    def forward(self, attention_maps, targets):
        """
        Args:
            attention_maps: 字典，包含各层的注意力图
            targets: 真实分割标签
        """
        attention_loss = 0.0
        batch_size = targets.shape[0]
        
        for layer_name, att_map in attention_maps.items():
            # 将真实标签下采样到注意力图的大小
            target_resized = F.interpolate(
                targets.unsqueeze(1).float(), 
                size=att_map.shape[2:], 
                mode='bilinear', 
                align_corners=False
            )
            
            # 计算注意力图与真实边界的相关性
            # 我们希望高注意力区域与真实病灶区域重合
            positive_correlation = (att_map * target_resized).sum() / (att_map.sum() + 1e-8)
            attention_loss += (1 - positive_correlation)
        
        return self.attention_weight * attention_loss / len(attention_maps)

def get_loss_function(loss_name='combined', **kwargs):
    """获取损失函数的工厂函数"""
    loss_dict = {
        'dice': DiceLoss(**kwargs),
        'bce': nn.BCEWithLogitsLoss(),
        'combined': CombinedLoss(**kwargs),
        'focal': FocalLoss(**kwargs),
        'boundary': BoundaryLoss()
    }
    
    if loss_name not in loss_dict:
        raise ValueError(f"Unsupported loss function: {loss_name}")
    
    return loss_dict[loss_name]