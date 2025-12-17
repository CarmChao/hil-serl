# launcher.py 修改
import torch

# 移除 JAX 相关 import
# from jax import nn
# import jax.numpy as jnp

from agentlace.trainer import TrainerConfig

from serl_launcher.common.wandb import WandBLogger
from serl_launcher.agents.continuous.lerobot_sac_agent_demo import SACAgent
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.agents.continuous.sac_hybrid_dual import SACAgentHybridDualArm


def make_sac_pixel_agent(
    seed,
    sample_obs,
    sample_action,
    image_keys=("image",),
    encoder_type="resnet-pretrained",
    reward_bias=0.0,
    target_entropy=None,
    discount=0.97,
    device="cuda",
):
    agent = SACAgent.create_pixels(
        seed=seed,
        sample_obs=sample_obs,
        sample_action=sample_action,
        encoder_type=encoder_type,
        use_proprio=True,
        image_keys=image_keys,
        policy_kwargs={
            "tanh_squash_distribution": True,
            "std_parameterization": "exp",
            "std_min": 1e-5,
            "std_max": 5,
        },
        critic_network_kwargs={
            "hidden_dims": [256, 256],
            "use_layer_norm": True,
        },
        policy_network_kwargs={
            "hidden_dims": [256, 256],
            "use_layer_norm": True,
        },
        temperature_init=1e-2,
        discount=discount,
        backup_entropy=False,
        critic_ensemble_size=2,
        critic_subsample_size=None,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        augmentation_function=None,  # PyTorch 版本需要单独实现数据增强
        device=device,
    )
    return agent


def make_sac_pixel_agent_hybrid_single_arm(
    seed,
    sample_obs,
    sample_action,
    image_keys=("image",),
    encoder_type="resnet-pretrained",
    reward_bias=0.0,
    target_entropy=None,
    discount=0.97,
    device="cuda",
):
    agent = SACAgentHybridSingleArm.create_pixels(
        seed=seed,
        sample_obs=sample_obs,
        sample_action=sample_action,
        encoder_type=encoder_type,
        use_proprio=True,
        image_keys=image_keys,
        policy_kwargs={
            "tanh_squash_distribution": True,
            "std_parameterization": "exp",
            "std_min": 1e-5,
            "std_max": 5,
        },
        critic_network_kwargs={
            "hidden_dims": [256, 256],
            "use_layer_norm": True,
        },
        grasp_critic_network_kwargs={
            "hidden_dims": [256, 256],
            "use_layer_norm": True,
        },
        policy_network_kwargs={
            "hidden_dims": [256, 256],
            "use_layer_norm": True,
        },
        temperature_init=1e-2,
        discount=discount,
        backup_entropy=False,
        critic_ensemble_size=2,
        critic_subsample_size=None,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        augmentation_function=None,
        device=device,
    )
    return agent


def make_sac_pixel_agent_hybrid_dual_arm(
    seed,
    sample_obs,
    sample_action,
    image_keys=("image",),
    encoder_type="resnet-pretrained",
    reward_bias=0.0,
    target_entropy=None,
    discount=0.97,
    device="cuda",
):
    agent = SACAgentHybridDualArm.create_pixels(
        seed=seed,
        sample_obs=sample_obs,
        sample_action=sample_action,
        encoder_type=encoder_type,
        use_proprio=True,
        image_keys=image_keys,
        policy_kwargs={
            "tanh_squash_distribution": True,
            "std_parameterization": "exp",
            "std_min": 1e-5,
            "std_max": 5,
        },
        critic_network_kwargs={
            "hidden_dims": [256, 256],
            "use_layer_norm": True,
        },
        grasp_critic_network_kwargs={
            "hidden_dims": [256, 256],
            "use_layer_norm": True,
        },
        policy_network_kwargs={
            "hidden_dims": [256, 256],
            "use_layer_norm": True,
        },
        temperature_init=1e-2,
        discount=discount,
        backup_entropy=False,
        critic_ensemble_size=2,
        critic_subsample_size=None,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        augmentation_function=None,
        device=device,
    )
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