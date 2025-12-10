import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np

# 1. ASPP模块 (Atrous Spatial Pyramid Pooling)
class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels=256, rates=[1, 6, 12, 18]):
        super(ASPP, self).__init__()
        
        # 1x1卷积
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 3x3空洞卷积，不同rate
        self.conv3x3_1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=rates[0], dilation=rates[0], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.conv3x3_2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=rates[1], dilation=rates[1], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.conv3x3_3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=rates[2], dilation=rates[2], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 全局平均池化
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 融合卷积
        self.conv_fusion = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        
    def forward(self, x):
        x1 = self.conv1x1(x)
        x2 = self.conv3x3_1(x)
        x3 = self.conv3x3_2(x)
        x4 = self.conv3x3_3(x)
        
        # 全局平均池化并上采样到原尺寸
        x5 = self.global_avg_pool(x)
        x5 = F.interpolate(x5, size=x.size()[2:], mode='bilinear', align_corners=True)
        
        # 拼接所有特征
        x = torch.cat([x1, x2, x3, x4, x5], dim=1)
        x = self.conv_fusion(x)
        
        return x

# 2. 解码器模块
class Decoder(nn.Module):
    def __init__(self, num_classes, low_level_inplanes=256):
        super(Decoder, self).__init__()
        
        # 对低级特征的处理
        self.conv_low_level = nn.Sequential(
            nn.Conv2d(low_level_inplanes, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        
        # 融合后的卷积
        self.conv_fusion = nn.Sequential(
            nn.Conv2d(304, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, 1)
        )
        
    def forward(self, x, low_level_feat):
        # 处理低级特征
        low_level_feat = self.conv_low_level(low_level_feat)
        
        # 上采样ASPP输出
        x = F.interpolate(x, size=low_level_feat.size()[2:], mode='bilinear', align_corners=True)
        
        # 拼接特征
        x = torch.cat([x, low_level_feat], dim=1)
        x = self.conv_fusion(x)
        
        return x

# 3. 完整的DeeplabV3+模型
class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes, backbone='resnet50', pretrained=False, output_stride=16):
        super(DeepLabV3Plus, self).__init__()
        
        self.backbone = backbone
        self.output_stride = output_stride
        
        # 构建backbone
        if backbone == 'resnet50':
            resnet = models.resnet50(pretrained=pretrained)
            self.low_level_features = 256
            high_level_features = 2048
        elif backbone == 'resnet101':
            resnet = models.resnet101(pretrained=pretrained)
            self.low_level_features = 256
            high_level_features = 2048
        elif backbone == 'mobilenet':
            # 这里简化处理，实际使用时需要更复杂的实现
            raise NotImplementedError("MobileNet backbone not implemented in this example")
        else:
            raise ValueError("Unsupported backbone: {}".format(backbone))
        
        # 提取ResNet的前几个层
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        # 根据output_stride调整空洞卷积的rate
        if output_stride == 16:
            self._apply_dilation(rate=2)
        elif output_stride == 8:
            self._apply_dilation(rate=4)
        
        # ASPP模块
        self.aspp = ASPP(high_level_features)
        
        # 解码器
        self.decoder = Decoder(num_classes, self.low_level_features)
        
    def _apply_dilation(self, rate):
        """应用空洞卷积到layer4"""
        for layer in self.layer4:
            if isinstance(layer, nn.Conv2d):
                # 调整卷积的dilation和padding
                if layer.kernel_size == (3, 3):
                    layer.dilation = (rate, rate)
                    layer.padding = (rate, rate)
    
    def forward(self, x):
        # 编码器前向传播
        # 低级特征
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        low_level_feat = x  # 保存低级特征用于解码器
        
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # ASPP模块
        x = self.aspp(x)
        
        # 解码器
        x = self.decoder(x, low_level_feat)
        
        # 上采样到输入尺寸
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=True)
        
        return x
# 初始化模型
#    model = DeepLabV3Plus(num_classes=1, backbone='resnet50',pretrained=False).to(device)