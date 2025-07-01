import flax.linen as nn
import jax
import jax.numpy as jnp
from transformers import AutoImageProcessor, FlaxDinov2Model

class PretrainedDinoWrapper(nn.Module):
    def setup(self):
        # 初始化预处理器和模型（参数不更新）
        self.dino_model = FlaxDinov2Model.from_pretrained("facebook/dinov2-small", dtype=jnp.bfloat16)

    def __call__(self, observations, train):
        # 预处理（无梯度）
        # 模型推理（若DINO参数也需冻结，则同样加stop_gradient）
        if observations.ndim == 3:
            observations = jnp.expand_dims(observations, axis=0)
        x = self.dino_model(observations, train=False).last_hidden_state
        x = jax.lax.stop_gradient(x)  # 关键：阻止梯度回传
        x_patches = x[:, 1:, :].reshape(x.shape[0], 16, 16, x.shape[-1])
        return x_patches
