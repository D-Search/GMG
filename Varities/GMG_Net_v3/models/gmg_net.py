import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as func

import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveGradientGate(nn.Module):
    def __init__(self, in_channels, reduction_ratio=4):
        super(AdaptiveGradientGate, self).__init__()
        self.in_channels = in_channels
        # 定义Sobel滤波器核
        sobel_kernel_x = torch.tensor([[-1., 0., 1.], 
                                       [-2., 0., 2.], 
                                       [-1., 0., 1.]]) / 8.0
        sobel_kernel_y = sobel_kernel_x.T
        # 为所有输入通道重复核
        kernel_x = sobel_kernel_x.view(1,1,3,3).repeat(in_channels,1,1,1)
        kernel_y = sobel_kernel_y.view(1,1,3,3).repeat(in_channels,1,1,1)
        self.register_buffer('kernel_x', kernel_x)
        self.register_buffer('kernel_y', kernel_y)
        # 自适应门控网络
        hidden_channels = max(4, in_channels // reduction_ratio)
        self.gate_network = nn.Sequential(
            nn.Conv2d(in_channels * 2, hidden_channels, 3, padding=1),  # 输入: 原始特征 + 梯度特征
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, 3, padding=1),
            nn.Sigmoid()  # 输出0-1的注意力权重
        )
        # 可学习的权重参数，让模型决定相信多少梯度信息
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 初始值为0.5
        self.beta = nn.Parameter(torch.tensor(0.5))   # 初始值为0.5
        
    def forward(self, x):
        # x: [B, C, H, W]
        # 计算梯度幅值
        grad_x = F.conv2d(x, self.kernel_x, padding=1, groups=self.in_channels)
        grad_y = F.conv2d(x, self.kernel_y, padding=1, groups=self.in_channels)
        magnitude = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
        # 对梯度幅值进行归一化
        B, C, H, W = magnitude.shape
        magnitude_normalized = magnitude / (magnitude.view(B, C, -1).max(dim=2)[0].view(B, C, 1, 1) + 1e-8)
        
        # 将原始特征和梯度特征拼接
        feature_cat = torch.cat([x, magnitude_normalized], dim=1)  # [B, 2C, H, W]
        
        # 通过门控网络生成自适应注意力图
        attention_map = self.gate_network(feature_cat)  # [B, C, H, W]
        
        # 应用注意力图到原始特征
        x_out = x * attention_map
        
        return x_out, attention_map  # 返回加权后的特征和注意力图用于可视化

class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes,eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat( (torch.max(x,1)[0].unsqueeze(1), torch.mean(x,1).unsqueeze(1)), dim=1 )

class SpatialGate(nn.Module):
    def __init__(self):
        super(SpatialGate, self).__init__()
        kernel_size = 7
        self.compress = ChannelPool()
        self.spatial = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size-1) // 2, relu=False)
    
    def forward(self, x):
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = torch.sigmoid(x_out)
        return x * scale, scale

class GSA_Gate(nn.Module):
    def __init__(self, in_channels, no_spatial=False, no_gradient=False,return_attention=False):
        super(GSA_Gate, self).__init__()
        self.no_gradient=no_gradient
        if not no_gradient:
            self.AdaptiveGradientGate = AdaptiveGradientGate(in_channels)
        self.no_spatial = no_spatial
        self.return_attention = return_attention
        if not no_spatial:
            self.SpatialGate = SpatialGate()
            
    def forward(self, x):
        # 使用自适应梯度门控
        spatial_attention = None
        grad_attention = None
        if self.no_gradient and not self.no_spatial:
            x_out,spatial_attention = self.SpatialGate(x)
        elif self.no_spatial and not self.no_gradient:
            x_out, grad_attention = self.AdaptiveGradientGate(x)
        elif self.no_gradient and self.no_spatial:
            x_out = x;
        else:
            x_out, grad_attention = self.AdaptiveGradientGate(x)
            x_out,spatial_attention = self.SpatialGate(x_out)
        
        if self.return_attention:
            return x_out, grad_attention,spatial_attention
        return x_out

class GMG_Net(nn.Module):
    def __init__(self, n_channels=3, n_classes=1, img_size=224, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        # 使用更小的embed_dim和更少的层
        embed_dim = 64
        depths = [2, 2]
        num_heads = [2, 4]
        self.patch_embed = nn.Conv2d(n_channels, embed_dim, kernel_size=4, stride=4)
        # 编码器
        self.enc1 = self._make_layer(embed_dim, embed_dim, num_heads[0], depths[0])
        self.enc2 = self._make_layer(embed_dim, embed_dim*2, num_heads[1], depths[1])
        # 瓶颈层
        self.bottleneck = self._make_layer(embed_dim*2, embed_dim*4, num_heads[1], 2)
        # 解码器
        self.dec1 = self._make_decoder_layer(embed_dim*4, embed_dim*2,num_heads[1])
        self.dec2 = self._make_decoder_layer(embed_dim*2, embed_dim,num_heads[0])
        # 自适应梯度门控注意力模块（用于跳跃连接）
        if use_attention:
            self.attention_enc1 = GSA_Gate(embed_dim ,no_spatial=False,no_gradient=True,return_attention=False)
            self.attention_enc2 = GSA_Gate(embed_dim*2,no_spatial=False,no_gradient=False, return_attention=False)
        
        self.out_conv = nn.Conv2d(embed_dim, n_classes, 1)
        
    def _make_layer(self, in_ch, out_ch, num_heads, depth):
        layers = []
        for i in range(depth):
            layers.append(
                TransConvBlock(in_ch if i == 0 else out_ch, out_ch, num_heads)
            )
        return nn.Sequential(*layers)
    
    def _make_decoder_layer(self, in_ch, out_ch,num_heads):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
            TransConvBlock(out_ch, out_ch, num_heads)
        )
    
    def forward(self, x):
        #print(f"=== 输入尺寸 ===")
        #print(f"输入 x: {x.shape}")  # [batch, channels, H, W]
        # 编码器
        #print(f"\n=== 编码器阶段 ===")
        x1 = self.patch_embed(x)
        #print(f"patch_embed后 x1: {x1.shape}")
        x1 = self.enc1(x1)
        #print(f"enc1后 x1: {x1.shape}")
        x2 = F.max_pool2d(x1, 2)
        #print(f"max_pool2d后 x2: {x2.shape}")
        x2 = self.enc2(x2)
        #print(f"enc2后 x2: {x2.shape}")
        # 瓶颈
        #print(f"\n=== 瓶颈阶段 ===")
        x3 = F.max_pool2d(x2, 2)
        #print(f"max_pool2d后 x3: {x3.shape}")
        x3 = self.bottleneck(x3)
        #print(f"bottleneck后 x3: {x3.shape}")
        # 注意力机制
        #print(f"\n=== 注意力机制 ===")
        if self.use_attention:
            x1_attn = self.attention_enc1(x1)
            x2_attn = self.attention_enc2(x2)
            #print(f"注意力后 x1_attn: {x1_attn.shape}")
            #print(f"注意力后 x2_attn: {x2_attn.shape}")
        else:
            x1_attn = x1
            x2_attn = x2
            #print(f"未使用注意力，x1_attn: {x1_attn.shape}")
            #print(f"未使用注意力，x2_attn: {x2_attn.shape}")
        
        # 解码器
        #print(f"\n=== 解码器阶段 ===")
        x = self.dec1(x3)
        #print(f"dec1后: {x.shape}")
        x = x + x2_attn  # 使用注意力增强的跳跃连接
        #print(f"与x2_attn相加后: {x.shape}")
        x = self.dec2(x)
        #print(f"dec2后: {x.shape}")
        x = x + x1_attn  # 使用注意力增强的跳跃连接
        #print(f"与x1_attn相加后: {x.shape}")
        x = self.out_conv(x)
        #print(f"out_conv后: {x.shape}")
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)
        #print(f"上采样4倍后: {x.shape}")
        #print(f"\n=== 最终输出 ===")
        #print(f"输出尺寸: {x.shape}")
        
        return x

class TransConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads, reduction_ratio=4):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # 路径一：局部特征路径 (CNN分支)
        self.local_path = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
        )
        
        # 路径二：全局上下文路径 (Transformer分支)
        self.global_path = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),  # 通道统一
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.attention = nn.MultiheadAttention(out_channels, num_heads, batch_first=True)
        
        # 自适应融合门控
        self.fusion_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels * 2, max(4, out_channels // reduction_ratio), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(4, out_channels // reduction_ratio), out_channels, 1),
            nn.Sigmoid()
        )
        self.activation = nn.GELU()

    def forward(self, x):
        shortcut = x
        # 路径一：提取局部细节特征
        local_feat = self.local_path(x)
        # 路径二：提取全局上下文特征
        global_feat = self.global_path(x)
        B, C, H, W = global_feat.shape
        # 全局注意力
        global_flat = global_feat.view(B, C, H * W).permute(0, 2, 1)
        global_attn, _ = self.attention(global_flat, global_flat, global_flat)
        global_attn = global_attn.permute(0, 2, 1).view(B, C, H, W)
        # 双分支特征融合
        fused_feat = self._feature_fusion(local_feat, global_attn)
        # 残差连接
        if shortcut.shape[1] == fused_feat.shape[1]:
            fused_feat = fused_feat + shortcut
        return self.activation(fused_feat)
    
    def _feature_fusion(self, local_feat, global_feat):
        """
        自适应特征融合：让模型自己学习如何平衡局部和全局信息
        """
        # 拼接两种特征
        feat_cat = torch.cat([local_feat, global_feat], dim=1)
        # 生成融合权重
        fusion_weights = self.fusion_gate(feat_cat)
        # 加权融合
        fused = local_feat * fusion_weights + global_feat * (1 - fusion_weights)
        return fused