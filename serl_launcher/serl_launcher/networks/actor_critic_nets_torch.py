from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, TransformedDistribution, TanhTransform, AffineTransform

def default_init(scale=1.0):
    # PyTorch默认使用kaiming_normal初始化，这里保持简单实现
    return lambda tensor: nn.init.xavier_normal_(tensor, gain=scale)

class ValueCritic(nn.Module):
    def __init__(self, encoder: nn.Module, network: nn.Module, init_final: Optional[float] = None):
        super().__init__()
        self.encoder = encoder
        self.network = network
        self.init_final = init_final

        # 最后一层初始化
        self.final_layer = nn.Linear(network.output_dim if hasattr(network, 'output_dim') else network[-1].out_features, 1)
        if init_final is not None:
            nn.init.uniform_(self.final_layer.weight, -init_final, init_final)
            nn.init.uniform_(self.final_layer.bias, -init_final, init_final)
        else:
            default_init()(self.final_layer.weight)
            nn.init.zeros_(self.final_layer.bias)

    def forward(self, observations: torch.Tensor, train: bool = False) -> torch.Tensor:
        outputs = self.network(self.encoder(observations))
        value = self.final_layer(outputs)
        return value.squeeze(-1)

def multiple_action_q_function(forward):
    def wrapped(self, observations, actions, train=False):
        if actions.dim() == 3:  # (batch, num_actions, action_dim)
            # 使用PyTorch的批处理代替jax.vmap
            batch_size, num_actions = actions.shape[:2]
            observations = observations.unsqueeze(1).expand(-1, num_actions, -1)
            q_values = forward(
                self,
                observations.reshape(-1, observations.shape[-1]),
                actions.reshape(-1, actions.shape[-1]),
                train
            ).view(batch_size, num_actions)
        else:
            q_values = forward(self, observations, actions, train)
        return q_values
    return wrapped

class Critic(nn.Module):
    def __init__(self, encoder: Optional[nn.Module], network: nn.Module, init_final: Optional[float] = None):
        super().__init__()
        self.encoder = encoder
        self.network = network
        self.init_final = init_final

        # 最后一层初始化
        self.final_layer = nn.Linear(network.output_dim if hasattr(network, 'output_dim') else network[-1].out_features, 1)
        if init_final is not None:
            nn.init.uniform_(self.final_layer.weight, -init_final, init_final)
            nn.init.uniform_(self.final_layer.bias, -init_final, init_final)
        else:
            default_init()(self.final_layer.weight)
            nn.init.zeros_(self.final_layer.bias)

    @multiple_action_q_function
    def forward(self, observations: torch.Tensor, actions: torch.Tensor, train: bool = False) -> torch.Tensor:
        if self.encoder is None:
            obs_enc = observations
        else:
            obs_enc = self.encoder(observations)

        inputs = torch.cat([obs_enc, actions], -1)
        outputs = self.network(inputs)
        value = self.final_layer(outputs)
        return value.squeeze(-1)

class GraspCritic(nn.Module):
    def __init__(self, encoder: Optional[nn.Module], network: nn.Module, init_final: Optional[float] = None, output_dim: int = 3):
        super().__init__()
        self.encoder = encoder
        self.network = network
        self.init_final = init_final
        self.output_dim = output_dim

        # 最后一层初始化
        self.final_layer = nn.Linear(network.output_dim if hasattr(network, 'output_dim') else network[-1].out_features, output_dim)
        if init_final is not None:
            nn.init.uniform_(self.final_layer.weight, -init_final, init_final)
            nn.init.uniform_(self.final_layer.bias, -init_final, init_final)
        else:
            default_init()(self.final_layer.weight)
            nn.init.zeros_(self.final_layer.bias)

    def forward(self, observations: torch.Tensor, train: bool = False) -> torch.Tensor:
        if self.encoder is None:
            obs_enc = observations
        else:
            obs_enc = self.encoder(observations)

        outputs = self.network(obs_enc)
        value = self.final_layer(outputs)
        return value  # (batch_size, output_dim)

def ensemblize(cls, num_qs):
    class EnsembleModule(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.models = nn.ModuleList([cls(*args, **kwargs) for _ in range(num_qs)])

        def forward(self, *args, train=False, **kwargs):
            # 在PyTorch中手动实现ensemble
            outputs = [model(*args, **kwargs) for model in self.models]
            return torch.stack(outputs, dim=0)  # (num_qs, batch_size, ...)

    return EnsembleModule

class Policy(nn.Module):
    def __init__(
        self,
        encoder: Optional[nn.Module],
        network: nn.Module,
        action_dim: int,
        init_final: Optional[float] = None,
        std_parameterization: str = "exp",  # "exp", "softplus", "fixed", or "uniform"
        std_min: float = 1e-5,
        std_max: float = 10.0,
        tanh_squash_distribution: bool = False,
        fixed_std: Optional[torch.Tensor] = None
    ):
        super().__init__()
        self.encoder = encoder
        self.network = network
        self.action_dim = action_dim
        self.std_parameterization = std_parameterization
        self.std_min = std_min
        self.std_max = std_max
        self.tanh_squash_distribution = tanh_squash_distribution
        self.fixed_std = fixed_std

        # 均值网络
        self.mean_layer = nn.Linear(network.output_dim if hasattr(network, 'output_dim') else network[-1].out_features, action_dim)
        default_init()(self.mean_layer.weight)
        nn.init.zeros_(self.mean_layer.bias)

        # 标准差网络
        if fixed_std is None:
            if std_parameterization == "exp":
                self.log_std_layer = nn.Linear(network.output_dim if hasattr(network, 'output_dim') else network[-1].out_features, action_dim)
                default_init()(self.log_std_layer.weight)
                nn.init.zeros_(self.log_std_layer.bias)
            elif std_parameterization == "softplus":
                self.raw_std_layer = nn.Linear(network.output_dim if hasattr(network, 'output_dim') else network[-1].out_features, action_dim)
                default_init()(self.raw_std_layer.weight)
                nn.init.zeros_(self.raw_std_layer.bias)
            elif std_parameterization == "uniform":
                self.log_std = nn.Parameter(torch.zeros(action_dim))
            else:
                raise ValueError(f"Invalid std_parameterization: {std_parameterization}")

    def forward(
        self,
        observations: torch.Tensor,
        temperature: float = 1.0,
        train: bool = False,
        non_squash_distribution: bool = False
    ):
        if self.encoder is None:
            obs_enc = observations
        else:
            obs_enc = self.encoder(observations)
            if hasattr(self.encoder, 'stop_gradient'):
                obs_enc = obs_enc.detach()

        outputs = self.network(obs_enc)
        means = self.mean_layer(outputs)

        if self.fixed_std is None:
            if self.std_parameterization == "exp":
                log_stds = self.log_std_layer(outputs)
                stds = torch.exp(log_stds)
            elif self.std_parameterization == "softplus":
                raw_stds = self.raw_std_layer(outputs)
                stds = F.softplus(raw_stds)
            elif self.std_parameterization == "uniform":
                stds = torch.exp(self.log_std)
            else:
                raise ValueError(f"Invalid std_parameterization: {self.std_parameterization}")
        else:
            stds = self.fixed_std.to(means.device)

        # 裁剪标准差并考虑温度
        stds = torch.clamp(stds, self.std_min, self.std_max) * torch.sqrt(torch.tensor(temperature, device=stds.device))

        # 创建分布
        base_dist = Normal(means, stds)

        if self.tanh_squash_distribution and not non_squash_distribution:
            # 使用Tanh变换
            transforms = [TanhTransform()]
            distribution = TransformedDistribution(base_dist, transforms)
        else:
            distribution = base_dist

        return distribution

    def get_features(self, observations):
        return self.encoder(observations)
