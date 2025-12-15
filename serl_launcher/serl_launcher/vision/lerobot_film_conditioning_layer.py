# adapted from https://github.com/google-research/robotics_transformer/blob/master/film_efficientnet/film_conditioning_layer.py
import torch
import torch.nn as nn


class FilmConditioning(nn.Module):
    """
    FiLM (Feature-wise Linear Modulation) conditioning layer
    用于将条件信息注入到卷积特征图中
    """
    def __init__(self, num_channels: int, conditioning_size: int):
        """
        Args:
            num_channels: 卷积特征图的通道数
            conditioning_size: 条件向量的维度
        """
        super().__init__()
        
        # 初始化为零，与 Flax 版本保持一致
        self.dense_add = nn.Linear(conditioning_size, num_channels)
        self.dense_mult = nn.Linear(conditioning_size, num_channels)
        
        # 零初始化
        nn.init.zeros_(self.dense_add.weight)
        nn.init.zeros_(self.dense_add.bias)
        nn.init.zeros_(self.dense_mult.weight)
        nn.init.zeros_(self.dense_mult.bias)

    def forward(self, conv_filters: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        """
        Applies FiLM conditioning to a convolutional feature map.

        Args:
            conv_filters: A tensor of shape [batch_size, channels, height, width] (PyTorch 格式)
                         或 [batch_size, height, width, channels] (如果是 channel-last)
            conditioning: A tensor of shape [batch_size, conditioning_size]

        Returns:
            A tensor of shape [batch_size, channels, height, width]
        """
        projected_cond_add = self.dense_add(conditioning)    # [B, C]
        projected_cond_mult = self.dense_mult(conditioning)  # [B, C]

        # 扩展维度以匹配 conv_filters
        # PyTorch 默认是 channel-first: [B, C, H, W]
        projected_cond_add = projected_cond_add[:, :, None, None]   # [B, C, 1, 1]
        projected_cond_mult = projected_cond_mult[:, :, None, None] # [B, C, 1, 1]

        return conv_filters * (1 + projected_cond_add) + projected_cond_mult


if __name__ == "__main__":
    # 测试代码
    torch.manual_seed(0)
    
    # PyTorch 格式: [B, C, H, W]
    x = torch.randn(1, 3, 32, 32)
    z = torch.ones(1, 64)
    
    film = FilmConditioning(num_channels=3, conditioning_size=64)
    y = film(x, z)
    
    print(y.shape)  # torch.Size([1, 3, 32, 32])