from typing import Callable, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(
        self,
        hidden_dims: Sequence[int],
        activations: Callable[[torch.Tensor], torch.Tensor] | str = F.silu,
        activate_final: bool = False,
        use_layer_norm: bool = False,
        dropout_rate: Optional[float] = None
    ):
        super().__init__()
        self.hidden_dims = hidden_dims
        self.activate_final = activate_final
        self.use_layer_norm = use_layer_norm
        self.dropout_rate = dropout_rate

        # Convert string activation to callable
        if isinstance(activations, str):
            self.activations = getattr(F, activations)
        else:
            self.activations = activations

        # Create layers
        self.layers = nn.ModuleList()
        for i in range(len(hidden_dims)):
            print(f"get_hidden_dim: {hidden_dims}")
            self.layers.append(nn.Linear(
                hidden_dims[i-1] if i > 0 else 576,  # Input dim will be set in forward
                hidden_dims[i]
            ))

            # Initialize weights (similar to default_init in Flax)
            if i > 0:
                nn.init.kaiming_normal_(self.layers[-1].weight)
                nn.init.zeros_(self.layers[-1].bias)

        self.layer_norm = nn.LayerNorm(hidden_dims[-1])


    def forward(self, x: torch.Tensor, train: bool = False) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            # Set input dimension for first layer if not specified
            if i == 0 and layer.in_features is None:
                layer.in_features = x.shape[-1]

            x = layer(x)

            # Apply activation, dropout and layer norm
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                if self.dropout_rate is not None and self.dropout_rate > 0 and train:
                    x = F.dropout(x, p=self.dropout_rate, training=train)
                if self.use_layer_norm:
                    x = self.layer_norm(x)
                x = self.activations(x)

        return x
