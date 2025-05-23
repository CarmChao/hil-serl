import gymnasium as gym
import gymnasium.spaces
from typing import Any
import torch


class RemapWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, new_structure: Any):
        """
        Remap a dictionary observation space to some other flat structure specified by keys.

        Params:
            env: Environment to wrap.
            new_structure: A tuple/dictionary/singleton where leaves are keys in the original observation space.
        """
        super().__init__(env)
        self.new_structure = new_structure

        if isinstance(new_structure, tuple):
            self.observation_space = gym.spaces.Tuple(
                [env.observation_space[v] for v in new_structure]
            )
        elif isinstance(new_structure, dict):
            self.observation_space = gym.spaces.Dict(
                {k: env.observation_space[v] for k, v in new_structure.items()}
            )
        elif isinstance(new_structure, str):
            self.observation_space = env.observation_space[new_structure]
        else:
            raise TypeError(f"Unsupported type {type(new_structure)}")

    def observation(self, observation):
        # 递归处理树形结构
        def _remap(struct, obs):
            if isinstance(struct, dict):
                return {k: _remap(v, obs) for k, v in struct.items()}
            elif isinstance(struct, tuple):
                return tuple(_remap(v, obs) for v in struct)
            elif isinstance(struct, str):
                # 确保返回的是torch张量
                value = obs[struct]
                return torch.as_tensor(value) if not isinstance(value, torch.Tensor) else value
            else:
                raise TypeError(f"Unsupported type {type(struct)}")

        return _remap(self.new_structure, observation)
