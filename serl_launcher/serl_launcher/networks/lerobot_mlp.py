import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence, Callable, Optional, Union

# 辅助函数：对应 default_init()，PyTorch默认初始化通常够用，这里为了严谨可以使用正交初始化
def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)

class MLP(nn.Module):
    def __init__(
        self, 
        input_dim: int,  # PyTorch 必须显式传入输入维度
        hidden_dims: Sequence[int], 
        activation: nn.Module = nn.SiLU(), # swish 在 PyTorch 里是 SiLU
        activate_final: bool = False,
        use_layer_norm: bool = False,
        dropout_rate: Optional[float] = None
    ):
        super().__init__()
        layers = []
        current_dim = input_dim

        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(current_dim, hidden_dim))
            
            # 如果不是最后一层，或者允许最后一层激活
            if i + 1 < len(hidden_dims) or activate_final:
                if use_layer_norm:
                    layers.append(nn.LayerNorm(hidden_dim))
                layers.append(activation)
                if dropout_rate is not None and dropout_rate > 0:
                    layers.append(nn.Dropout(p=dropout_rate))
            
            current_dim = hidden_dim
            
        self.net = nn.Sequential(*layers)
        self.apply(weight_init) # 应用初始化

    def forward(self, x):
        return self.net(x)

class MLPResNetBlock(nn.Module):
    def __init__(
        self, 
        features: int, 
        activation: nn.Module = nn.SiLU(), 
        dropout_rate: float = None, 
        use_layer_norm: bool = False
    ):
        super().__init__()
        self.use_layer_norm = use_layer_norm
        self.dropout_rate = dropout_rate
        self.act = activation
        
        # 定义层
        self.ln = nn.LayerNorm(features) if use_layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout_rate) if (dropout_rate is not None and dropout_rate > 0) else nn.Identity()
        self.fc1 = nn.Linear(features, features * 4)
        self.fc2 = nn.Linear(features * 4, features)
        
        # 对应 flax 中 residual.shape != x.shape 的情况，但在 ResNetBlock 中通常输入输出维度一致
        # 如果维度变了，需要 projection layer，这里简化为维度不变
        
    def forward(self, x):
        residual = x
        out = self.dropout(x)
        out = self.ln(out)
        out = self.fc1(out)
        out = self.act(out)
        out = self.fc2(out)
        return residual + out

class MLPResNet(nn.Module):
    def __init__(
        self, 
        input_dim: int, 
        num_blocks: int, 
        out_dim: int, 
        dropout_rate: float = None, 
        use_layer_norm: bool = False, 
        hidden_dim: int = 256, 
        activation: nn.Module = nn.SiLU()
    ):
        super().__init__()
        # 先把输入映射到 hidden_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        self.blocks = nn.ModuleList([
            MLPResNetBlock(hidden_dim, activation, dropout_rate, use_layer_norm)
            for _ in range(num_blocks)
        ])
        
        self.act = activation
        self.output_proj = nn.Linear(hidden_dim, out_dim)
        self.apply(weight_init)

    def forward(self, x):
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        x = self.act(x)
        x = self.output_proj(x)
        return x

class Scalar(nn.Module):
    def __init__(self, init_value: float):
        super().__init__()
        # 对应 self.param
        self.value = nn.Parameter(torch.tensor(init_value))

    def forward(self):
        return self.value
