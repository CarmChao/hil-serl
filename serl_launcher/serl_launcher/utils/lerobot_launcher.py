# launcher.py 修改
import torch

# 移除 JAX 相关 import
# from jax import nn
# import jax.numpy as jnp
from agentlace.trainer import TrainerConfig
from lerobot.configs.train import TrainRLServerPipelineConfig

from serl_launcher.agents.continuous.lerobot_sac_agent import SACAgent
from serl_launcher.common.wandb import WandBLogger


def make_sac_pixel_agent(cfg: TrainRLServerPipelineConfig):
    agent = SACAgent.create_pixels(cfg)
    return agent


def make_trainer_config(port_number: int = 5588, broadcast_port: int = 5589):
    return TrainerConfig(
        port_number=port_number,
        broadcast_port=broadcast_port,
        request_types=["send-stats"],
    )


def make_wandb_logger(
    project: str = "hil-serl",
    description: str = "serl_launcher",
    debug: bool = False,
):
    wandb_config = WandBLogger.get_default_config()
    wandb_config.update(
        {
            "project": project,
            "exp_descriptor": description,
            "tag": description,
        }
    )
    wandb_logger = WandBLogger(
        wandb_config=wandb_config,
        variant={},
        debug=debug,
    )
    return wandb_logger
