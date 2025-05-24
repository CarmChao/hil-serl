from typing import Dict, Iterable, Optional, Tuple
import torch
import torch.nn as nn
from einops import rearrange, repeat

class EncodingWrapper(nn.Module):
    """
    Encodes observations into a single flat encoding, adding additional
    functionality for adding proprioception and stopping the gradient.

    Args:
        encoder: The encoder network (PyTorch ModuleDict).
        use_proprio: Whether to concatenate proprioception (after encoding).
    """

    def __init__(
        self,
        encoder: nn.ModuleDict,
        use_proprio: bool,
        proprio_latent_dim: int = 64,
        enable_stacking: bool = False,
        image_keys: Iterable[str] = ("image",),
    ):
        super().__init__()
        self.encoder = encoder
        self.use_proprio = use_proprio
        self.proprio_latent_dim = proprio_latent_dim
        self.enable_stacking = enable_stacking
        self.image_keys = image_keys

        if self.use_proprio:
            self.proj = nn.Sequential(
                nn.Linear(13, proprio_latent_dim),  #TODO: dynamic set dim, Adjusted based on actual input dim
                nn.LayerNorm(proprio_latent_dim),
                nn.Tanh()
            )
            nn.init.xavier_uniform_(self.proj[0].weight)

    def forward(
        self,
        observations: Dict[str, torch.Tensor],
        train=False,
        stop_gradient=False,
        is_encoded=False,
    ) -> torch.Tensor:
        # encode images with encoder
        encoded = []
        for image_key in self.image_keys:
            image = observations[image_key]
            if not is_encoded:
                if self.enable_stacking:
                    # Combine stacking and channels into a single dimension
                    if len(image.shape) == 4:  # T H W C -> H W (T C)
                        image = rearrange(image, "t h w c -> h w (t c)")
                    if len(image.shape) == 5:  # B T H W C -> B H W (T C)
                        image = rearrange(image, "b t h w c -> b h w (t c)")
            print(f"forward img: {image.device}, encoder net: {next(self.encoder[image_key].parameters()).device}")
            image = self.encoder[image_key](image)

            if stop_gradient:
                image = image.detach()

            encoded.append(image)

        encoded = torch.cat(encoded, dim=-1)

        if self.use_proprio:
            # project state to embeddings as well
            state = observations["state"]
            if self.enable_stacking:
                # Combine stacking and channels into a single dimension
                if len(state.shape) == 2:  # T C -> (T C)
                    state = rearrange(state, "t c -> (t c)")
                    encoded = encoded.reshape(-1)
                if len(state.shape) == 3:  # B T C -> B (T C)
                    state = rearrange(state, "b t c -> b (t c)")
            print(f"state original: {state.shape}")
            state = self.proj(state)
            print(f"encoded shape {encoded.shape}, state: {state.shape}")
            encoded = torch.cat([encoded, state], dim=-1)

        return encoded
