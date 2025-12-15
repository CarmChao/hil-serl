from typing import Any

import gymnasium as gym
import gymnasium.spaces
# 删除: import jax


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
        # 替换 jax.tree_map
        if isinstance(self.new_structure, tuple):
            return tuple(observation[x] for x in self.new_structure)
        elif isinstance(self.new_structure, dict):
            return {k: observation[v] for k, v in self.new_structure.items()}
        elif isinstance(self.new_structure, str):
            return observation[self.new_structure]
        else:
            raise TypeError(f"Unsupported type {type(self.new_structure)}")