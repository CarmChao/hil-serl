import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, TransformedDistribution
from torch.distributions.transforms import TanhTransform, AffineTransform
import math
from typing import Optional, Sequence, Callable, List

# 导入你的 MLP 模块
from pytorch_mlp import MLP, MLPResNet, Scalar, weight_init


class ValueCritic(nn.Module):
    """Value function V(s)"""
    def __init__(
        self, 
        encoder: nn.Module,
        network: nn.Module,
        network_output_dim: int,  # 显式传入 network 输出维度
        init_final: Optional[float] = None
    ):
        super().__init__()
        self.encoder = encoder
        self.network = network
        self.init_final = init_final
        
        # 直接初始化 value head
        self.value_head = nn.Linear(network_output_dim, 1)
        self._init_value_head()
        
    def _init_value_head(self):
        if self.init_final is not None:
            nn.init.uniform_(self.value_head.weight, -self.init_final, self.init_final)
            nn.init.uniform_(self.value_head.bias, -self.init_final, self.init_final)
        else:
            nn.init.orthogonal_(self.value_head.weight)
            nn.init.constant_(self.value_head.bias, 0.0)
        
    def forward(self, observations: torch.Tensor, train: bool = False) -> torch.Tensor:
        if train:
            self.train()
        else:
            self.eval()
            
        outputs = self.network(self.encoder(observations))
        value = self.value_head(outputs)
        return value.squeeze(-1)


class Critic(nn.Module):
    """Q function Q(s, a)"""
    def __init__(
        self,
        encoder: Optional[nn.Module],
        network: nn.Module,
        network_output_dim: int,  # 显式传入
        init_final: Optional[float] = None
    ):
        super().__init__()
        self.encoder = encoder
        self.network = network
        self.init_final = init_final
        
        self.value_head = nn.Linear(network_output_dim, 1)
        self._init_value_head()
        
    def _init_value_head(self):
        if self.init_final is not None:
            nn.init.uniform_(self.value_head.weight, -self.init_final, self.init_final)
            nn.init.uniform_(self.value_head.bias, -self.init_final, self.init_final)
        else:
            nn.init.orthogonal_(self.value_head.weight)
            nn.init.constant_(self.value_head.bias, 0.0)
        
    def forward(
        self, 
        observations: torch.Tensor, 
        actions: torch.Tensor, 
        train: bool = False
    ) -> torch.Tensor:
        if train:
            self.train()
        else:
            self.eval()
        
        # 处理多动作情况: actions shape 可能是 (batch, action_dim) 或 (batch, num_actions, action_dim)
        if actions.ndim == 3:
            batch_size, num_actions, action_dim = actions.shape
            q_values = []
            for i in range(num_actions):
                q = self._forward_single(observations, actions[:, i, :])
                q_values.append(q)
            return torch.stack(q_values, dim=-1)  # (batch, num_actions)
        else:
            return self._forward_single(observations, actions)
    
    def _forward_single(
        self, 
        observations: torch.Tensor, 
        actions: torch.Tensor
    ) -> torch.Tensor:
        if self.encoder is None:
            obs_enc = observations
        else:
            obs_enc = self.encoder(observations)
            
        inputs = torch.cat([obs_enc, actions], dim=-1)
        outputs = self.network(inputs)
        value = self.value_head(outputs)
        return value.squeeze(-1)


class GraspCritic(nn.Module):
    """用于抓取任务的 Critic，输出多维值"""
    def __init__(
        self,
        encoder: Optional[nn.Module],
        network: nn.Module,
        network_output_dim: int,
        init_final: Optional[float] = None,
        output_dim: int = 3
    ):
        super().__init__()
        self.encoder = encoder
        self.network = network
        self.init_final = init_final
        self.output_dim = output_dim
        
        self.value_head = nn.Linear(network_output_dim, output_dim)
        self._init_value_head()
        
    def _init_value_head(self):
        if self.init_final is not None:
            nn.init.uniform_(self.value_head.weight, -self.init_final, self.init_final)
            nn.init.uniform_(self.value_head.bias, -self.init_final, self.init_final)
        else:
            nn.init.orthogonal_(self.value_head.weight)
            nn.init.constant_(self.value_head.bias, 0.0)
        
    def forward(self, observations: torch.Tensor, train: bool = False) -> torch.Tensor:
        if train:
            self.train()
        else:
            self.eval()
            
        if self.encoder is None:
            obs_enc = observations
        else:
            obs_enc = self.encoder(observations)
            
        outputs = self.network(obs_enc)
        value = self.value_head(outputs)
        return value  # (batch_size, output_dim)


class EnsembleCritic(nn.Module):
    """
    Ensemble of Q functions，对应 JAX 的 ensemblize
    """
    def __init__(
        self,
        critics: nn.ModuleList  # 直接传入已创建的 critics
    ):
        super().__init__()
        self.critics = critics
        self.num_qs = len(critics)
        
    def forward(
        self, 
        observations: torch.Tensor, 
        actions: torch.Tensor, 
        train: bool = False
    ) -> torch.Tensor:
        """
        Returns: Q values of shape (num_qs, batch_size) or (num_qs, batch_size, num_actions)
        """
        q_values = [critic(observations, actions, train) for critic in self.critics]
        return torch.stack(q_values, dim=0)


# ==================== 分布类 ====================

class TanhNormal:
    """
    对应 distrax 的 TanhMultivariateNormalDiag
    """
    def __init__(
        self,
        loc: torch.Tensor,
        scale: torch.Tensor,
        low: Optional[torch.Tensor] = None,
        high: Optional[torch.Tensor] = None
    ):
        self.loc = loc
        self.scale = scale
        self.low = low
        self.high = high
        self.base_dist = Normal(loc, scale)
        
        transforms = [TanhTransform(cache_size=1)]
        if low is not None and high is not None:
            transforms.append(AffineTransform(
                loc=(high + low) / 2,
                scale=(high - low) / 2
            ))
        self._dist = TransformedDistribution(self.base_dist, transforms)
        
    def sample(self, sample_shape=torch.Size()) -> torch.Tensor:
        return self._dist.sample(sample_shape)
    
    def rsample(self, sample_shape=torch.Size()) -> torch.Tensor:
        """可重参数化采样"""
        return self._dist.rsample(sample_shape)
    
    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        log_prob = self._dist.log_prob(value)
        return log_prob.sum(dim=-1)
    
    def mode(self) -> torch.Tensor:
        mode = torch.tanh(self.loc)
        if self.low is not None and self.high is not None:
            mode = (mode + 1) / 2 * (self.high - self.low) + self.low
        return mode
    
    def entropy(self) -> torch.Tensor:
        return self.base_dist.entropy().sum(dim=-1)
    
    @property
    def mean(self) -> torch.Tensor:
        return self.mode()
    
    @property
    def stddev(self) -> torch.Tensor:
        return self.scale


class DiagGaussian:
    """对角高斯分布，不带 tanh 压缩"""
    def __init__(self, loc: torch.Tensor, scale: torch.Tensor):
        self.loc = loc
        self.scale = scale
        self._dist = Normal(loc, scale)
        
    def sample(self, sample_shape=torch.Size()) -> torch.Tensor:
        return self._dist.sample(sample_shape)
    
    def rsample(self, sample_shape=torch.Size()) -> torch.Tensor:
        return self._dist.rsample(sample_shape)
    
    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        return self._dist.log_prob(value).sum(dim=-1)
    
    def mode(self) -> torch.Tensor:
        return self.loc
    
    def entropy(self) -> torch.Tensor:
        return self._dist.entropy().sum(dim=-1)
    
    @property
    def mean(self) -> torch.Tensor:
        return self.loc
    
    @property
    def stddev(self) -> torch.Tensor:
        return self.scale


class Policy(nn.Module):
    """策略网络"""
    def __init__(
        self,
        encoder: Optional[nn.Module],
        network: nn.Module,
        action_dim: int,
        network_output_dim: int,  # 显式传入
        init_final: Optional[float] = None,
        std_parameterization: str = "exp",
        std_min: float = 1e-5,
        std_max: float = 10.0,
        tanh_squash_distribution: bool = False,
        fixed_std: Optional[torch.Tensor] = None
    ):
        super().__init__()
        self.encoder = encoder
        self.network = network
        self.action_dim = action_dim
        self.init_final = init_final
        self.std_parameterization = std_parameterization
        self.std_min = std_min
        self.std_max = std_max
        self.tanh_squash_distribution = tanh_squash_distribution
        
        if fixed_std is not None:
            self.register_buffer('fixed_std', fixed_std)
        else:
            self.fixed_std = None
            
        # uniform 参数化：log_std 是可学习参数
        if std_parameterization == "uniform":
            self.log_stds = nn.Parameter(torch.zeros(action_dim))
        else:
            self.log_stds = None
            
        # 输出层
        self.mean_head = nn.Linear(network_output_dim, action_dim)
        nn.init.orthogonal_(self.mean_head.weight)
        nn.init.constant_(self.mean_head.bias, 0.0)
        
        if std_parameterization in ["exp", "softplus"]:
            self.std_head = nn.Linear(network_output_dim, action_dim)
            nn.init.orthogonal_(self.std_head.weight)
            nn.init.constant_(self.std_head.bias, 0.0)
        else:
            self.std_head = None
            
    def forward(
        self,
        observations: torch.Tensor,
        temperature: float = 1.0,
        train: bool = False,
        non_squash_distribution: bool = False
    ):
        if train:
            self.train()
        else:
            self.eval()
            
        # Encoder
        if self.encoder is None:
            obs_enc = observations
        else:
            if train:
                obs_enc = self.encoder(observations)
            else:
                with torch.no_grad():
                    obs_enc = self.encoder(observations).detach()
                    
        # Network
        outputs = self.network(obs_enc)
        
        # 均值
        means = self.mean_head(outputs)
        
        # 标准差
        if self.fixed_std is not None:
            stds = self.fixed_std.expand_as(means)
        elif self.std_parameterization == "exp":
            log_stds = self.std_head(outputs)
            stds = torch.exp(log_stds)
        elif self.std_parameterization == "softplus":
            stds = F.softplus(self.std_head(outputs))
        elif self.std_parameterization == "uniform":
            stds = torch.exp(self.log_stds).expand_as(means)
        else:
            raise ValueError(f"Invalid std_parameterization: {self.std_parameterization}")
            
        # Clip stds
        stds = torch.clamp(stds, self.std_min, self.std_max) * math.sqrt(temperature)
        
        # 返回分布
        if self.tanh_squash_distribution and not non_squash_distribution:
            return TanhNormal(loc=means, scale=stds)
        else:
            return DiagGaussian(loc=means, scale=stds)
            
    def get_features(self, observations: torch.Tensor) -> torch.Tensor:
        if self.encoder is None:
            return observations
        with torch.no_grad():
            return self.encoder(observations)


# ==================== 工厂函数 ====================

def create_critic(
    obs_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int] = (256, 256),
    init_final: Optional[float] = None,
    use_layer_norm: bool = False,
    encoder: Optional[nn.Module] = None
) -> Critic:
    """创建单个 Critic"""
    input_dim = obs_dim + action_dim
    network_output_dim = hidden_dims[-1]
    
    network = MLP(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        use_layer_norm=use_layer_norm
    )
    
    return Critic(
        encoder=encoder,
        network=network,
        network_output_dim=network_output_dim,
        init_final=init_final
    )


def create_ensemble_critic(
    obs_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int] = (256, 256),
    num_qs: int = 2,
    init_final: Optional[float] = None,
    use_layer_norm: bool = False,
    encoder_cls: Optional[Callable[[], nn.Module]] = None
) -> EnsembleCritic:
    """创建 EnsembleCritic"""
    input_dim = obs_dim + action_dim
    network_output_dim = hidden_dims[-1]
    
    critics = nn.ModuleList([
        Critic(
            encoder=encoder_cls() if encoder_cls is not None else None,
            network=MLP(
                input_dim=input_dim,
                hidden_dims=hidden_dims,
                use_layer_norm=use_layer_norm
            ),
            network_output_dim=network_output_dim,
            init_final=init_final
        )
        for _ in range(num_qs)
    ])
    
    return EnsembleCritic(critics=critics)


def create_policy(
    obs_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int] = (256, 256),
    use_layer_norm: bool = False,
    tanh_squash_distribution: bool = True,
    std_parameterization: str = "exp",
    encoder: Optional[nn.Module] = None
) -> Policy:
    """创建 Policy"""
    network_output_dim = hidden_dims[-1]
    
    network = MLP(
        input_dim=obs_dim,
        hidden_dims=hidden_dims,
        use_layer_norm=use_layer_norm
    )
    
    return Policy(
        encoder=encoder,
        network=network,
        action_dim=action_dim,
        network_output_dim=network_output_dim,
        tanh_squash_distribution=tanh_squash_distribution,
        std_parameterization=std_parameterization
    )