import torch
import torch.nn as nn
from einops import rearrange
from typing import Dict, Iterable, Union

class EncodingWrapper(nn.Module):
    """
    Encodes observations into a single flat encoding, adding additional
    functionality for adding proprioception and stopping the gradient.

    PyTorch Version.
    """

    def __init__(
        self,
        encoder: nn.ModuleDict,
        use_proprio: bool,
        proprio_latent_dim: int = 64,
        enable_stacking: bool = False,
        image_keys: Iterable[str] = ("image",),
    ):
        """
        Args:
            encoder: A torch.nn.ModuleDict containing the encoders for each image key.
            use_proprio: Whether to concatenate proprioception (after encoding).
            proprio_latent_dim: Dimension of the projected proprioception features.
            enable_stacking: Whether to stack temporal frames.
            image_keys: List of keys in observations to treat as images.
        """
        super().__init__()
        self.encoder = encoder
        self.use_proprio = use_proprio
        self.proprio_latent_dim = proprio_latent_dim
        self.enable_stacking = enable_stacking
        self.image_keys = image_keys

        if self.use_proprio:
            # 使用 LazyLinear 自动推断输入维度 (对应 JAX 的 nn.Dense 在 compact 模式下的行为)
            # 注意: 第一次 forward 之后权重才会被初始化
            self.proprio_proj = nn.Sequential(
                nn.LazyLinear(proprio_latent_dim),
                nn.LayerNorm(proprio_latent_dim),
                nn.Tanh()
            )

    def forward(
        self,
        observations: Dict[str, torch.Tensor],
        train: bool = False,
        stop_gradient: bool = False,
        is_encoded: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            observations: Dictionary containing input tensors.
            train: Training flag (passed to sub-encoders).
            stop_gradient: Whether to detach gradients from the visual encoder.
            is_encoded: Whether the inputs are already encoded embeddings.
        """
        encoded = []
        for image_key in self.image_keys:
            image = observations[image_key]
            
            if not is_encoded:
                if self.enable_stacking:
                    # PyTorch Convention: Channel First (C, H, W)
                    # Adjusting einops patterns to stack into the channel dimension (dim 1)
                    
                    # Unbatched case: (T, C, H, W) -> (T*C, H, W)
                    if image.ndim == 4:
                        image = rearrange(image, "T C H W -> (T C) H W")
                    # Batched case: (B, T, C, H, W) -> (B, T*C, H, W)
                    elif image.ndim == 5:
                        image = rearrange(image, "B T C H W -> B (T C) H W")
                
                # Call the specific encoder for this key
                # Assuming the sub-encoder supports 'train' and 'encode' kwargs like the JAX version
                image = self.encoder[image_key](image, train=train, encode=not is_encoded)

            if stop_gradient:
                image = image.detach()

            encoded.append(image)

        # Concatenate along the feature dimension (usually the last dimension)
        encoded = torch.cat(encoded, dim=-1)

        if self.use_proprio:
            state = observations["state"]
            if self.enable_stacking:
                # Combine stacking into a single dimension
                # Unbatched: (T, C) -> (T*C)
                if state.ndim == 2:
                    state = rearrange(state, "T C -> (T C)")
                    # Flatten encoded if state is unbatched to match dimensions for concat
                    encoded = encoded.reshape(-1)
                # Batched: (B, T, C) -> (B, T*C)
                elif state.ndim == 3:
                    state = rearrange(state, "B T C -> B (T C)")
            
            # Project state
            state = self.proprio_proj(state)
            
            # Concatenate visual encoding and state embedding
            encoded = torch.cat([encoded, state], dim=-1)

        return encoded