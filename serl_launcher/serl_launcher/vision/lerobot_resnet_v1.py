# pytorch_resnet_v1.py
"""

对应 serl_launcher.vision.resnet_v1
"""

import functools as ft
from functools import partial
from typing import Any, Callable, Optional, Sequence, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class AddSpatialCoordinates(nn.Module):
    """添加空间坐标通道"""
    def __init__(self):
        super().__init__()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channel, height, width)
        batch, _, height, width = x.shape
        
        # 创建归一化的坐标网格 [-1, 1]
        y_coords = torch.linspace(-1, 1, height, device=x.device)
        x_coords = torch.linspace(-1, 1, width, device=x.device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # (2, height, width) -> (batch, 2, height, width)
        coords = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(batch, -1, -1, -1)
        
        return torch.cat([x, coords], dim=1)


class SpatialSoftmax(nn.Module):
    """空间 Softmax 池化"""
    def __init__(
        self,
        height: int,
        width: int,
        channel: int,
        temperature: float = 1.0,
        learnable_temperature: bool = False,
    ):
        super().__init__()
        self.height = height
        self.width = width
        self.channel = channel
        
        if learnable_temperature:
            self.temperature = nn.Parameter(torch.ones(1))
        else:
            self.register_buffer('temperature', torch.tensor(temperature))
        
        # 创建位置网格
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing='ij'
        )
        self.register_buffer('pos_x', pos_x.reshape(-1))
        self.register_buffer('pos_y', pos_y.reshape(-1))
        
        self.output_dim = channel * 2
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: (batch, channel, height, width)
        batch_size = features.shape[0]
        
        # Reshape: (batch, channel, height * width)
        features_flat = features.view(batch_size, self.channel, -1)
        
        # Softmax attention
        attention = F.softmax(features_flat / self.temperature, dim=-1)
        
        # 计算期望位置
        expected_x = (attention * self.pos_x).sum(dim=-1)  # (batch, channel)
        expected_y = (attention * self.pos_y).sum(dim=-1)  # (batch, channel)
        
        # 拼接
        expected_xy = torch.cat([expected_x, expected_y], dim=-1)  # (batch, channel * 2)
        
        return expected_xy


class SpatialLearnedEmbeddings(nn.Module):
    """空间学习嵌入"""
    def __init__(
        self,
        height: int,
        width: int,
        channel: int,
        num_features: int = 8,
    ):
        super().__init__()
        self.height = height
        self.width = width
        self.channel = channel
        self.num_features = num_features
        
        # 可学习的空间核
        self.kernel = nn.Parameter(
            torch.empty(height, width, channel, num_features)
        )
        nn.init.kaiming_normal_(self.kernel.view(-1, num_features))
        
        self.output_dim = channel * num_features
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: (batch, channel, height, width)
        batch_size = features.shape[0]
        
        # 转换为 (batch, height, width, channel)
        features = features.permute(0, 2, 3, 1)
        
        # 加权求和: (batch, h, w, c, 1) * (h, w, c, num_features) -> sum over h,w -> (batch, c, num_features)
        features = torch.sum(
            features.unsqueeze(-1) * self.kernel.unsqueeze(0),
            dim=(1, 2)
        )
        
        # Reshape: (batch, channel * num_features)
        features = features.view(batch_size, -1)
        
        return features


class MyGroupNorm(nn.GroupNorm):
    """GroupNorm 支持 3D 输入"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(0)
            x = super().forward(x)
            return x.squeeze(0)
        return super().forward(x)


class ResNetBlock(nn.Module):
    """ResNet 基础块"""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        norm: str = "group",
        act: str = "relu",
    ):
        super().__init__()
        
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, 
            stride=stride, padding=1, bias=False
        )
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        
        # Normalization
        if norm == "group":
            self.norm1 = MyGroupNorm(num_groups=4, num_channels=out_channels)
            self.norm2 = MyGroupNorm(num_groups=4, num_channels=out_channels)
        elif norm == "layer":
            self.norm1 = nn.GroupNorm(1, out_channels)  # LayerNorm for conv
            self.norm2 = nn.GroupNorm(1, out_channels)
        else:
            raise ValueError(f"Unknown norm: {norm}")
        
        # Activation
        self.act = getattr(F, act)
        
        # Shortcut
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            if norm == "group":
                shortcut_norm = MyGroupNorm(num_groups=4, num_channels=out_channels)
            else:
                shortcut_norm = nn.GroupNorm(1, out_channels)
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                shortcut_norm,
            )
        
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        
        out = self.act(out + residual)
        return out


class BottleneckResNetBlock(nn.Module):
    """Bottleneck ResNet 块"""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        norm: str = "group",
        act: str = "relu",
    ):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, 
            stride=stride, padding=1, bias=False
        )
        self.conv3 = nn.Conv2d(out_channels, out_channels * 4, kernel_size=1, bias=False)
        
        # Normalization
        if norm == "group":
            self.norm1 = MyGroupNorm(num_groups=4, num_channels=out_channels)
            self.norm2 = MyGroupNorm(num_groups=4, num_channels=out_channels)
            self.norm3 = MyGroupNorm(num_groups=4, num_channels=out_channels * 4)
        else:
            self.norm1 = nn.GroupNorm(1, out_channels)
            self.norm2 = nn.GroupNorm(1, out_channels)
            self.norm3 = nn.GroupNorm(1, out_channels * 4)
        
        self.act = getattr(F, act)
        
        # Shortcut
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels * 4:
            if norm == "group":
                shortcut_norm = MyGroupNorm(num_groups=4, num_channels=out_channels * 4)
            else:
                shortcut_norm = nn.GroupNorm(1, out_channels * 4)
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * 4, kernel_size=1, stride=stride, bias=False),
                shortcut_norm,
            )
        
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        # Zero init for last norm
        nn.init.zeros_(self.norm3.weight)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        out = self.act(out)
        
        out = self.conv3(out)
        out = self.norm3(out)
        
        out = self.act(out + residual)
        return out


class ResNetEncoder(nn.Module):
    """ResNet V1 Encoder"""
    def __init__(
        self,
        stage_sizes: Sequence[int] = (1, 1, 1, 1),
        block_cls: str = "basic",  # "basic" or "bottleneck"
        num_filters: int = 64,
        act: str = "relu",
        norm: str = "group",
        add_spatial_coordinates: bool = False,
        pooling_method: str = "avg",
        softmax_temperature: float = 1.0,
        num_spatial_blocks: int = 8,
        bottleneck_dim: Optional[int] = None,
        pre_pooling: bool = False,
        image_size: Tuple[int, int] = (128, 128),
    ):
        super().__init__()
        
        self.stage_sizes = stage_sizes
        self.num_filters = num_filters
        self.act = act
        self.norm = norm
        self.add_spatial_coordinates = add_spatial_coordinates
        self.pooling_method = pooling_method
        self.softmax_temperature = softmax_temperature
        self.num_spatial_blocks = num_spatial_blocks
        self.bottleneck_dim = bottleneck_dim
        self.pre_pooling = pre_pooling
        self.image_size = image_size
        
        # Block class
        if block_cls == "basic":
            self.block_cls = ResNetBlock
            self.expansion = 1
        elif block_cls == "bottleneck":
            self.block_cls = BottleneckResNetBlock
            self.expansion = 4
        else:
            self.block_cls = block_cls
            self.expansion = 4 if block_cls == BottleneckResNetBlock else 1
        
        # Spatial coordinates
        if add_spatial_coordinates:
            self.spatial_coords = AddSpatialCoordinates()
            in_channels = 3 + 2
        else:
            self.spatial_coords = None
            in_channels = 3
        
        # Initial conv
        self.conv_init = nn.Conv2d(
            in_channels, num_filters, kernel_size=7, stride=2, padding=3, bias=False
        )
        if norm == "group":
            self.norm_init = MyGroupNorm(num_groups=4, num_channels=num_filters)
        else:
            self.norm_init = nn.GroupNorm(1, num_filters)
        self.act_fn = getattr(F, act)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Stages
        self.stages = nn.ModuleList()
        in_ch = num_filters
        for i, block_size in enumerate(stage_sizes):
            out_ch = num_filters * (2 ** i)
            stage = self._make_stage(in_ch, out_ch, block_size, stride=2 if i > 0 else 1)
            self.stages.append(stage)
            in_ch = out_ch * self.expansion
        
        self.final_channels = in_ch
        
        # 计算 feature map 大小 (假设输入 128x128)
        # 128 -> 64 (conv) -> 32 (maxpool) -> 16 (stage1) -> 8 (stage2) -> 4 (stage3)
        self._feature_height = image_size[0] // 32
        self._feature_width = image_size[1] // 32
        
        # Pooling layers
        if not pre_pooling:
            if pooling_method == "spatial_learned_embeddings":
                self.pooling = SpatialLearnedEmbeddings(
                    height=self._feature_height,
                    width=self._feature_width,
                    channel=self.final_channels,
                    num_features=num_spatial_blocks,
                )
                self.dropout = nn.Dropout(0.1)
                pool_output_dim = self.final_channels * num_spatial_blocks
            elif pooling_method == "spatial_softmax":
                self.pooling = SpatialSoftmax(
                    height=self._feature_height,
                    width=self._feature_width,
                    channel=self.final_channels,
                    temperature=softmax_temperature,
                )
                self.dropout = None
                pool_output_dim = self.final_channels * 2
            elif pooling_method == "avg":
                self.pooling = nn.AdaptiveAvgPool2d(1)
                self.dropout = None
                pool_output_dim = self.final_channels
            elif pooling_method == "max":
                self.pooling = nn.AdaptiveMaxPool2d(1)
                self.dropout = None
                pool_output_dim = self.final_channels
            else:
                self.pooling = None
                self.dropout = None
                pool_output_dim = self.final_channels * self._feature_height * self._feature_width
        else:
            self.pooling = None
            self.dropout = None
            pool_output_dim = self.final_channels
        
        # Bottleneck
        if bottleneck_dim is not None and not pre_pooling:
            self.bottleneck = nn.Sequential(
                nn.Linear(pool_output_dim, bottleneck_dim),
                nn.LayerNorm(bottleneck_dim),
                nn.Tanh(),
            )
            self.output_dim = bottleneck_dim
        else:
            self.bottleneck = None
            self.output_dim = pool_output_dim
        
        self._init_weights()
        
    def _make_stage(
        self, 
        in_channels: int, 
        out_channels: int, 
        num_blocks: int, 
        stride: int
    ) -> nn.Sequential:
        layers = []
        layers.append(self.block_cls(
            in_channels, out_channels, stride=stride, norm=self.norm, act=self.act
        ))
        for _ in range(1, num_blocks):
            layers.append(self.block_cls(
                out_channels * self.expansion, out_channels, stride=1, 
                norm=self.norm, act=self.act
            ))
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        nn.init.kaiming_normal_(self.conv_init.weight, mode='fan_out', nonlinearity='relu')
        
    def forward(
        self,
        observations: torch.Tensor,
        train: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            observations: (batch, height, width, channel) 或 (batch, channel, height, width)
                         值范围 [0, 255]
        Returns:
            如果 pre_pooling: (batch, channel, height, width) feature maps
            否则: (batch, output_dim) 特征向量
        """
        if train:
            self.train()
        else:
            self.eval()
        
        x = observations
        
        # 处理输入格式: (B, H, W, C) -> (B, C, H, W)
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        elif x.ndim == 3 and x.shape[-1] == 3:
            x = x.permute(2, 0, 1).unsqueeze(0)
        
        # Resize if needed
        if x.shape[-2:] != self.image_size:
            x = F.interpolate(x, size=self.image_size, mode='bilinear', align_corners=False)
        
        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        x = (x.float() / 255.0 - mean) / std
        
        # Spatial coordinates
        if self.spatial_coords is not None:
            x = self.spatial_coords(x)
        
        # Initial conv
        x = self.conv_init(x)
        x = self.norm_init(x)
        x = self.act_fn(x)
        x = self.maxpool(x)
        
        # Stages
        for stage in self.stages:
            x = stage(x)
        
        # Pre-pooling: 返回 feature map
        if self.pre_pooling:
            return x.detach()  # stop gradient
        
        # Pooling
        if self.pooling is not None:
            if isinstance(self.pooling, (nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d)):
                x = self.pooling(x).flatten(1)
            else:
                x = self.pooling(x)
        else:
            x = x.flatten(1)
        
        # Dropout
        if self.dropout is not None:
            x = self.dropout(x)
        
        # Bottleneck
        if self.bottleneck is not None:
            x = self.bottleneck(x)
        
        return x


class PreTrainedResNetEncoder(nn.Module):
    """预训练 ResNet Encoder 包装器"""
    def __init__(
        self,
        pretrained_encoder: nn.Module,
        pooling_method: str = "spatial_learned_embeddings",
        softmax_temperature: float = 1.0,
        num_spatial_blocks: int = 8,
        bottleneck_dim: Optional[int] = None,
        feature_height: int = 4,
        feature_width: int = 4,
        feature_channels: int = 256,
    ):
        super().__init__()
        
        self.pretrained_encoder = pretrained_encoder
        self.pooling_method = pooling_method
        self.num_spatial_blocks = num_spatial_blocks
        self.bottleneck_dim = bottleneck_dim
        
        # Pooling
        if pooling_method == "spatial_learned_embeddings":
            self.pooling = SpatialLearnedEmbeddings(
                height=feature_height,
                width=feature_width,
                channel=feature_channels,
                num_features=num_spatial_blocks,
            )
            self.dropout = nn.Dropout(0.1)
            pool_output_dim = feature_channels * num_spatial_blocks
        elif pooling_method == "spatial_softmax":
            self.pooling = SpatialSoftmax(
                height=feature_height,
                width=feature_width,
                channel=feature_channels,
                temperature=softmax_temperature,
            )
            self.dropout = None
            pool_output_dim = feature_channels * 2
        elif pooling_method == "avg":
            self.pooling = nn.AdaptiveAvgPool2d(1)
            self.dropout = None
            pool_output_dim = feature_channels
        elif pooling_method == "max":
            self.pooling = nn.AdaptiveMaxPool2d(1)
            self.dropout = None
            pool_output_dim = feature_channels
        else:
            self.pooling = None
            self.dropout = None
            pool_output_dim = feature_channels * feature_height * feature_width
        
        # Bottleneck
        if bottleneck_dim is not None:
            self.bottleneck = nn.Sequential(
                nn.Linear(pool_output_dim, bottleneck_dim),
                nn.LayerNorm(bottleneck_dim),
                nn.Tanh(),
            )
            self.output_dim = bottleneck_dim
        else:
            self.bottleneck = None
            self.output_dim = pool_output_dim
            
    def forward(
        self,
        observations: torch.Tensor,
        encode: bool = True,
        train: bool = True,
    ) -> torch.Tensor:
        if train:
            self.train()
        else:
            self.eval()
        
        x = observations
        
        # 通过预训练 encoder
        if encode:
            with torch.no_grad():
                x = self.pretrained_encoder(x, train=False)
        
        # 处理格式: 如果是 (B, H, W, C) -> (B, C, H, W)
        if x.ndim == 4 and x.shape[1] > x.shape[-1]:
            pass  # 已经是 (B, C, H, W)
        elif x.ndim == 4:
            x = x.permute(0, 3, 1, 2)
        
        # Pooling
        if self.pooling is not None:
            if isinstance(self.pooling, (nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d)):
                x = self.pooling(x).flatten(1)
            else:
                x = self.pooling(x)
        else:
            x = x.flatten(1)
        
        # Dropout
        if self.dropout is not None:
            x = self.dropout(x)
        
        # Bottleneck
        if self.bottleneck is not None:
            x = self.bottleneck(x)
        
        return x


# ==================== 配置字典 ====================

def _create_resnet_config(
    stage_sizes: Sequence[int],
    block_cls: str,
    pre_pooling: bool = False,
    **kwargs
) -> Callable[..., ResNetEncoder]:
    """创建 ResNet 配置的工厂函数"""
    return partial(
        ResNetEncoder,
        stage_sizes=stage_sizes,
        block_cls=block_cls,
        pre_pooling=pre_pooling,
        **kwargs
    )


resnetv1_configs = {
    "resnetv1-10": _create_resnet_config(
        stage_sizes=(1, 1, 1, 1), 
        block_cls="basic",
    ),
    "resnetv1-10-frozen": _create_resnet_config(
        stage_sizes=(1, 1, 1, 1), 
        block_cls="basic", 
        pre_pooling=True,
    ),
    "resnetv1-18": _create_resnet_config(
        stage_sizes=(2, 2, 2, 2), 
        block_cls="basic",
    ),
    "resnetv1-18-frozen": _create_resnet_config(
        stage_sizes=(2, 2, 2, 2), 
        block_cls="basic", 
        pre_pooling=True,
    ),
    "resnetv1-34": _create_resnet_config(
        stage_sizes=(3, 4, 6, 3), 
        block_cls="basic",
    ),
    "resnetv1-50": _create_resnet_config(
        stage_sizes=(3, 4, 6, 3), 
        block_cls="bottleneck",
    ),
}


# ==================== 工具函数 ====================

def create_pretrained_resnet_encoder(
    encoder_type: str = "resnetv1-10-frozen",
    pooling_method: str = "spatial_learned_embeddings",
    num_spatial_blocks: int = 8,
    bottleneck_dim: int = 256,
    image_size: Tuple[int, int] = (128, 128),
) -> PreTrainedResNetEncoder:
    """创建预训练 ResNet Encoder"""
    
    # 创建 backbone
    pretrained_encoder = resnetv1_configs[encoder_type](
        pre_pooling=True,
        image_size=image_size,
    )
    
    # 计算 feature map 尺寸
    feature_height = image_size[0] // 32
    feature_width = image_size[1] // 32
    
    # 获取 channel 数
    if "10" in encoder_type or "18" in encoder_type or "34" in encoder_type:
        feature_channels = 512  # ResNet10/18/34 最后一层是 512 通道
    else:
        feature_channels = 2048  # ResNet50 最后一层是 2048 通道
    
    # 对于 stage_sizes=(1,1,1,1) 的 ResNet10
    if "10" in encoder_type:
        feature_channels = 256  # 64 * 2^2 * expansion(1)
    
    return PreTrainedResNetEncoder(
        pretrained_encoder=pretrained_encoder,
        pooling_method=pooling_method,
        num_spatial_blocks=num_spatial_blocks,
        bottleneck_dim=bottleneck_dim,
        feature_height=feature_height,
        feature_width=feature_width,
        feature_channels=feature_channels,
    )