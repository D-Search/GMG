import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class PSPModule(nn.Module):
    """金字塔池化模块"""
    def __init__(self, features, out_features=1024, sizes=(1, 2, 3, 6)):
        super().__init__()
        self.stages = []
        self.stages = nn.ModuleList([self._make_stage(features, size) for size in sizes])
        self.bottleneck = nn.Conv2d(features * (len(sizes) + 1), out_features, kernel_size=1)
        self.relu = nn.ReLU()

    def _make_stage(self, features, size):
        prior = nn.AdaptiveAvgPool2d(output_size=(size, size))
        conv = nn.Conv2d(features, features, kernel_size=1, bias=False)
        return nn.Sequential(prior, conv)

    def forward(self, feats):
        h, w = feats.size(2), feats.size(3)
        priors = [F.interpolate(input=stage(feats), size=(h, w), mode='bilinear', 
                               align_corners=False) for stage in self.stages] + [feats]
        bottle = self.bottleneck(torch.cat(priors, 1))
        return self.relu(bottle)

class PSPUpsample(nn.Module):
    """上采样模块"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.PReLU()
        )

    def forward(self, x):
        h, w = 2 * x.size(2), 2 * x.size(3)
        p = F.interpolate(input=x, size=(h, w), mode='bilinear', align_corners=False)
        return self.conv(p)

class ResNetBackbone(nn.Module):
    """ResNet骨干网络"""
    def __init__(self, backend='resnet50'):
        super().__init__()
        if backend == 'resnet50':
            self.backbone = models.resnet50()
            self.expansion = 4
        else:
            raise NotImplementedError

    def features(self, pretrained=True):
        if pretrained:
            self.backbone.load_state_dict(torch.hub.load_state_dict_from_url(
                models.resnet.model_urls[self.backbone._get_name()], progress=True))
        
        # 移除最后的全连接层和平均池化层
        modules = list(self.backbone.children())[:-2]
        backbone = nn.Sequential(*modules)
        
        # 获取特征图通道数
        if hasattr(self.backbone, 'fc'):
            num_features = self.backbone.fc.in_features
        else:
            num_features = 512 * self.expansion
            
        return backbone, num_features

# 简化版本的PSPNet（更易于理解和使用）
class PSPNet(nn.Module):
    """PSPNet模型，适用于语义分割"""
    def __init__(self, n_channels=3, n_classes=1, backbone='resnet50', pretrained=True, debug=False):
        super().__init__()
        self.debug = debug  # 调试模式开关
        
        # 骨干网络选择
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            in_features = 2048
        else:
            raise ValueError("只支持resnet50")
        
        # 修改第一层卷积以适应不同的输入通道数
        if n_channels != 3:
            original_conv1 = self.backbone.conv1
            self.backbone.conv1 = nn.Conv2d(n_channels, 64, kernel_size=7, 
                                          stride=2, padding=3, bias=False)
            if n_channels > 3:
                with torch.no_grad():
                    self.backbone.conv1.weight[:, :3] = original_conv1.weight
                    self.backbone.conv1.weight[:, 3:] = original_conv1.weight[:, :1]
        
        # 移除最后的全连接层和平均池化层
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
        
        # 金字塔池化模块
        self.psp = PSPModule(in_features, 512)
        
        # 最终卷积层
        self.final_conv = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, n_classes, kernel_size=1)
        )
        
    def forward(self, x):
        if self.debug:
            print(f"输入图像大小: {x.shape}")
        
        # 骨干网络特征提取
        x_backbone = self.backbone(x)
        if self.debug:
            print(f"骨干网络输出大小: {x_backbone.shape}")
        
        # 金字塔池化
        x_psp = self.psp(x_backbone)
        if self.debug:
            print(f"金字塔池化输出大小: {x_psp.shape}")
        
        # 最终卷积
        x_final = self.final_conv(x_psp)
        if self.debug:
            print(f"最终卷积输出大小: {x_final.shape}")
        
        # 上采样到原图大小
        x_upsampled = F.interpolate(x_final, scale_factor=32, mode='bilinear', align_corners=False)
        if self.debug:
            print(f"上采样后输出大小: {x_upsampled.shape}")
            print("-" * 50)
        
        return x_upsampled