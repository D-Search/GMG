import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as func

import torch
import torch.nn as nn
import torch.nn.functional as F



class GLCMApproximation(nn.Module):
    """使用卷积网络近似GLCM纹理特征"""
    
    def __init__(self, in_channels=64, feature_channels=64):
        super().__init__()
        
        # 多尺度纹理提取网络
        self.texture_net = nn.Sequential(
            # 第一阶段：通道自适应
            nn.Conv2d(in_channels, 32, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # 局部差异网络（近似对比度）- 调整groups参数
            nn.Conv2d(32, 32, 3, padding=1, groups=min(4, 32)),  # groups不能超过输入通道数
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # 多尺度纹理提取
            nn.Conv2d(32, 32, 3, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 32, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 32, 3, padding=4, dilation=4),
            nn.ReLU(inplace=True),
            
            # 多尺度特征融合
            nn.Conv2d(32*3, 64, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 最终特征映射
            nn.Conv2d(64, feature_channels, 1),
            nn.BatchNorm2d(feature_channels),
        )
        
        # 纹理描述子生成器
        self.descriptor_net = nn.Sequential(
            nn.Conv2d(feature_channels, feature_channels, 3, padding=1, 
                     groups=min(8, feature_channels)),  # 确保groups不超通道数
            nn.Conv2d(feature_channels, feature_channels, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        texture_feat = self.texture_net(x)
        texture_descriptor = self.descriptor_net(texture_feat)
        return texture_descriptor
    
class GLCMGuidedAttentionGate(nn.Module):
    """基于GLCM纹理的门控注意力机制"""
    
    def __init__(self, in_channels=64, reduction_ratio=8):
        super().__init__()
        
        self.in_channels = in_channels
        
        # 纹理特征提取器
        self.texture_extractor = GLCMApproximation(
            in_channels=in_channels, 
            feature_channels=in_channels
        )
        
        # 自适应门控网络
        # 输入是原始特征和纹理特征的拼接 [B, 2*in_channels, H, W]
        hidden_channels = max(8, in_channels // reduction_ratio)
        
        self.gate_network = nn.Sequential(
            nn.Conv2d(in_channels * 2, hidden_channels, 3, padding=1),  # 输入通道应该是 in_channels*2
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(hidden_channels, in_channels, 1),  # 输出通道应该是 in_channels
            nn.Sigmoid()
        )
        
        # 可学习权重
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
        
    def forward(self, x):
        """
        输入: [B, C, H, W]
        输出: [B, C, H, W]
        """
        B, C, H, W = x.shape
        
        # 1. 提取纹理特征
        texture_features = self.texture_extractor(x)  # [B, C, H, W]
        
        # 2. 特征拼接
        combined = torch.cat([x, texture_features], dim=1)  # [B, 2C, H, W]
        
        # 3. 生成注意力图
        attention_map = self.gate_network(combined)  # [B, C, H, W]
        
        # 4. 应用注意力
        attended_features = x * attention_map
        x_out = self.beta * x + self.alpha * attended_features
        
        return x_out, attention_map, texture_features
    
# 调试代码
def debug_module():
    # 测试不同输入通道数
    test_channels = [32, 64, 96]
    
    for channels in test_channels:
        print(f"\n测试输入通道数: {channels}")
        print("=" * 50)
        
        try:
            # 创建模块
            gate = GLCMGuidedAttentionGate(in_channels=channels)
            
            # 创建测试输入
            x = torch.randn(4, channels, 32, 32)
            
            # 前向传播
            output, attention, texture = gate(x)
            
            print(f"✓ 测试通过")
            print(f"  输入尺寸: {x.shape}")
            print(f"  输出尺寸: {output.shape}")
            print(f"  纹理特征: {texture.shape}")
            print(f"  注意力图: {attention.shape}")
            
        except Exception as e:
            print(f"✗ 测试失败: {e}")
            
            # 打印模块结构
            print("\n模块结构:")
            print(f"  in_channels: {channels}")
            
            gate = GLCMGuidedAttentionGate(in_channels=channels)
            texture_extractor = gate.texture_extractor
            
            # 检查gate_network的输入通道
            first_conv = gate.gate_network[0]
            print(f"  gate_network第一层期望输入通道: {first_conv.in_channels}")
            
            # 手动计算实际输入通道
            x = torch.randn(4, channels, 32, 32)
            texture = texture_extractor(x)
            combined = torch.cat([x, texture], dim=1)
            print(f"  实际拼接后的通道数: {combined.shape[1]}")
            
            # 期望输入 = in_channels * 2 = {channels*2}")
            print(f"  期望输入通道: {channels * 2}")

if __name__ == "__main__":
    debug_module()