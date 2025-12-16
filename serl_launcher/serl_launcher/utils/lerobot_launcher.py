# launcher.py 修改
import torch

# 移除 JAX 相关 import
# from jax import nn
# import jax.numpy as jnp

from agentlace.trainer import TrainerConfig
from lerobot.configs.train import TrainRLServerPipelineConfig

from serl_launcher.common.wandb import WandBLogger
from serl_launcher.agents.continuous.lerobot_sac_agent import SACAgent


def make_sac_pixel_agent(
        cfg: TrainRLServerPipelineConfig, features
):
    # create config
    agent = SACAgent.create_pixels(cfg, features)
    return agent

