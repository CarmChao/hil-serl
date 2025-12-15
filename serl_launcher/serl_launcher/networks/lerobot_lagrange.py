# pytorch_lagrange.py
"""
Lagrange Multiplier - PyTorch 版本
对应 serl_launcher.networks.lagrange
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Sequence, Tuple, Union
import numpy as np


class LagrangeMultiplier(nn.Module):
    """
    Lagrange 乘子，用于约束优化
    
    支持三种约束类型:
    - "eq": 等式约束 lhs = rhs
    - "geq": 大于等于约束 lhs >= rhs
    - "leq": 小于等于约束 lhs <= rhs
    
    支持三种参数化方式（用于不等式约束）:
    - "softplus": multiplier = softplus(param)，确保非负
    - "exp": multiplier = exp(param)，确保正值
    - "none": multiplier = param，无变换
    """
    
    def __init__(
        self,
        init_value: float = 1.0,
        constraint_shape: Union[Sequence[int], Tuple[()]] = (),
        constraint_type: str = "eq",  # "eq", "leq", "geq"
        parameterization: Optional[str] = None,  # "softplus", "exp", "none", or None
        **kwargs,  # 忽略额外参数如 name
    ):
        super().__init__()
        
        self.init_value = init_value
        self.constraint_shape = constraint_shape
        self.constraint_type = constraint_type
        self.parameterization = parameterization
        
        # 验证参数
        if constraint_type != "eq":
            assert init_value > 0, \
                "Inequality constraints must have non-negative initial multiplier values"
        else:
            assert parameterization is None, \
                "Equality constraints must have no parameterization"
        
        # 计算初始化值（根据参数化方式进行逆变换）
        param_init_value = init_value
        
        if constraint_type != "eq" and parameterization is not None:
            if parameterization == "softplus":
                param_init_value = np.log(np.exp(init_value) - 1)
            elif parameterization == "exp":
                param_init_value = np.log(init_value)
            elif parameterization == "none":
                pass
            else:
                raise ValueError(f"Invalid multiplier parameterization {parameterization}")
        
        # 创建参数
        if len(constraint_shape) == 0:
            self.lagrange = nn.Parameter(torch.tensor(param_init_value, dtype=torch.float32))
        else:
            self.lagrange = nn.Parameter(
                torch.full(constraint_shape, param_init_value, dtype=torch.float32)
            )
    
    def get_multiplier(self) -> torch.Tensor:
        """获取变换后的乘子值"""
        multiplier = self.lagrange
        
        if self.constraint_type != "eq" and self.parameterization is not None:
            if self.parameterization == "softplus":
                multiplier = F.softplus(multiplier)
            elif self.parameterization == "exp":
                multiplier = torch.exp(multiplier)
            elif self.parameterization == "none":
                pass
            else:
                raise ValueError(f"Invalid multiplier parameterization {self.parameterization}")
        
        return multiplier
    
    def forward(
        self,
        lhs: Optional[torch.Tensor] = None,
        rhs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            lhs: 约束左侧值。如果为 None，则返回原始乘子值
            rhs: 约束右侧值。如果为 None，则使用零
            
        Returns:
            如果 lhs 为 None: 返回乘子值
            否则: 返回 Lagrange penalty
        """
        multiplier = self.get_multiplier()
        
        if lhs is None:
            return multiplier
        
        if rhs is None:
            rhs = torch.zeros_like(lhs)
        
        diff = lhs - rhs
        
        if self.constraint_type == "eq":
            return multiplier * diff
        elif self.constraint_type == "geq":
            return multiplier * diff
        elif self.constraint_type == "leq":
            return -multiplier * diff
        else:
            raise ValueError(f"Invalid constraint type: {self.constraint_type}")
    
    def penalty_loss(
        self,
        lhs: torch.Tensor,
        rhs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        计算用于优化的 Lagrange penalty loss（dual gradient descent）
        """
        multiplier = self.get_multiplier()
        
        if rhs is None:
            rhs = torch.zeros_like(lhs)
        
        diff = lhs - rhs
        
        if self.constraint_type == "eq":
            constraint_violation = diff
        elif self.constraint_type == "geq":
            constraint_violation = diff
        elif self.constraint_type == "leq":
            constraint_violation = -diff
        else:
            raise ValueError(f"Invalid constraint type: {self.constraint_type}")
        
        penalty = (
            multiplier.detach() * constraint_violation + 
            multiplier * constraint_violation.detach()
        )
        
        return penalty.mean()


class GeqLagrangeMultiplier(LagrangeMultiplier):
    """大于等于约束: lhs >= rhs"""
    def __init__(
        self,
        init_value: float = 1.0,
        constraint_shape: Union[Sequence[int], Tuple[()]] = (),
        **kwargs,
    ):
        super().__init__(
            init_value=init_value,
            constraint_shape=constraint_shape,
            constraint_type="geq",
            parameterization="softplus",
            **kwargs,
        )


class LeqLagrangeMultiplier(LagrangeMultiplier):
    """小于等于约束: lhs <= rhs"""
    def __init__(
        self,
        init_value: float = 1.0,
        constraint_shape: Union[Sequence[int], Tuple[()]] = (),
        **kwargs,
    ):
        super().__init__(
            init_value=init_value,
            constraint_shape=constraint_shape,
            constraint_type="leq",
            parameterization="softplus",
            **kwargs,
        )


class BetterLeqLagrangeMultiplier(LagrangeMultiplier):
    """小于等于约束（无参数化）: lhs <= rhs"""
    def __init__(
        self,
        init_value: float = 1.0,
        constraint_shape: Union[Sequence[int], Tuple[()]] = (),
        **kwargs,
    ):
        super().__init__(
            init_value=init_value,
            constraint_shape=constraint_shape,
            constraint_type="leq",
            parameterization="none",
            **kwargs,
        )


class EqLagrangeMultiplier(LagrangeMultiplier):
    """等式约束: lhs = rhs"""
    def __init__(
        self,
        init_value: float = 1.0,
        constraint_shape: Union[Sequence[int], Tuple[()]] = (),
        **kwargs,
    ):
        super().__init__(
            init_value=init_value,
            constraint_shape=constraint_shape,
            constraint_type="eq",
            parameterization=None,
            **kwargs,
        )