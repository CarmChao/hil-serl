from functools import partial
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LagrangeMultiplier(nn.Module):
    def __init__(
        self,
        init_value: float = 1.0,
        constraint_shape: Sequence[int] = (),
        constraint_type: str = "eq",  # One of ("eq", "leq", "geq")
        parameterization: Optional[str] = None,  # One of ("softplus", "exp"), or None for equality constraints
    ):
        super().__init__()
        self.init_value = init_value
        self.constraint_shape = constraint_shape
        self.constraint_type = constraint_type
        self.parameterization = parameterization

        if self.constraint_type != "eq":
            assert (
                init_value > 0
            ), "Inequality constraints must have non-negative initial multiplier values"

            if self.parameterization == "softplus":
                self.init_value = torch.log(torch.exp(torch.tensor(init_value)) - 1)
            elif self.parameterization == "exp":
                self.init_value = torch.log(torch.tensor(init_value))
            elif self.parameterization == "none":
                pass
            else:
                raise ValueError(
                    f"Invalid multiplier parameterization {self.parameterization}"
                )
        else:
            assert (
                self.parameterization is None
            ), "Equality constraints must have no parameterization"

        # Register the multiplier as a parameter
        self.multiplier = nn.Parameter(
            torch.full(constraint_shape, self.init_value, dtype=torch.float32)
        )

    def forward(
        self, *, lhs: Optional[torch.Tensor] = None, rhs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        multiplier = self.multiplier

        if self.constraint_type != "eq":
            if self.parameterization == "softplus":
                multiplier = F.softplus(multiplier)
            elif self.parameterization == "exp":
                multiplier = torch.exp(multiplier)
            elif self.parameterization == "none":
                pass
            else:
                raise ValueError(
                    f"Invalid multiplier parameterization {self.parameterization}"
                )

        # Return the raw multiplier
        if lhs is None:
            return multiplier

        # Use the multiplier to compute the Lagrange penalty
        if rhs is None:
            rhs = torch.zeros_like(lhs)

        diff = lhs - rhs

        # Shape check
        assert diff.shape == multiplier.shape, f"Shape mismatch: {diff.shape} vs {multiplier.shape}"

        if self.constraint_type == "eq":
            return multiplier * diff
        elif self.constraint_type == "geq":
            return multiplier * diff
        elif self.constraint_type == "leq":
            return -multiplier * diff


GeqLagrangeMultiplier = partial(
    LagrangeMultiplier, constraint_type="geq", parameterization="softplus"
)

LeqLagrangeMultiplier = partial(
    LagrangeMultiplier, constraint_type="leq", parameterization="softplus"
)

BetterLeqLagrangeMultiplier = partial(
    LagrangeMultiplier, constraint_type="leq", parameterization="none"
)
