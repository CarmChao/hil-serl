# pytorch_launcher.py
"""
Launcher 工具函数 - PyTorch 版本
对应 serl_launcher.utils.launcher
"""

import torch
import torch.nn as nn
from copy import deepcopy
from functools import partial
from typing import Iterable, Optional

from agentlace.trainer import TrainerConfig

from serl_launcher.common.wandb import WandBLogger

# PyTorch 版本的组件
from pytorch_sac_hybrid_single import SACAgentHybridSingleArm
from pytorch_mlp import MLP
from pytorch_actor_critic import Policy, Critic, GraspCritic, ensemblize
from pytorch_lagrange import GeqLagrangeMultiplier
from pytorch_resnet_v1 import ResNetEncoder, PreTrainedResNetEncoder, resnetv1_configs
from pytorch_encoding import EncodingWrapper
from pytorch_data_augmentations import make_batch_augmentation_func


def make_sac_pixel_agent_hybrid_single_arm(
    seed: int,
    sample_obs: dict,
    sample_action,
    image_keys: Iterable[str] = ("image",),
    encoder_type: str = "resnet-pretrained",
    reward_bias: float = 0.0,
    target_entropy: Optional[float] = None,
    discount: float = 0.97,
    device: str = "cuda",
):
    """
    创建 SACAgentHybridSingleArm - PyTorch 版本
    对应 JAX 版本的 make_sac_pixel_agent_hybrid_single_arm
    """
    torch.manual_seed(seed)
    
    # 网络参数 - 与 JAX 版本保持一致
    policy_kwargs = {
        "tanh_squash_distribution": True,
        "std_parameterization": "exp",
        "std_min": 1e-5,
        "std_max": 5,
    }
    critic_network_kwargs = {
        "hidden_dims": (256, 256),
        "activations": nn.Tanh,
        "use_layer_norm": True,
        "activate_final": True,
    }
    grasp_critic_network_kwargs = {
        "hidden_dims": (256, 256),
        "activations": nn.Tanh,
        "use_layer_norm": True,
        "activate_final": True,
    }
    policy_network_kwargs = {
        "hidden_dims": (256, 256),
        "activations": nn.Tanh,
        "use_layer_norm": True,
        "activate_final": True,
    }
    
    temperature_init = 1e-2
    critic_ensemble_size = 2
    
    # 创建 encoder
    image_keys = tuple(image_keys)
    use_proprio = True
    
    if encoder_type == "resnet":
        encoders = {
            image_key: ResNetEncoder(
                stage_sizes=(1, 1, 1, 1),
                block_cls="basic",
                pooling_method="spatial_learned_embeddings",
                num_spatial_blocks=8,
                bottleneck_dim=256,
                pre_pooling=False,
            )
            for image_key in image_keys
        }
    elif encoder_type == "resnet-pretrained":
        # 创建 frozen backbone
        pretrained_backbone = ResNetEncoder(
            stage_sizes=(1, 1, 1, 1),
            block_cls="basic",
            pre_pooling=True,
        )
        # 冻结 backbone
        for param in pretrained_backbone.parameters():
            param.requires_grad = False
        
        encoders = {
            image_key: PreTrainedResNetEncoder(
                pretrained_encoder=pretrained_backbone,
                pooling_method="spatial_learned_embeddings",
                num_spatial_blocks=8,
                bottleneck_dim=256,
            )
            for image_key in image_keys
        }
    else:
        raise NotImplementedError(f"Unknown encoder type: {encoder_type}")
    
    encoder_def = EncodingWrapper(
        encoder=nn.ModuleDict(encoders),
        use_proprio=use_proprio,
        proprio_latent_dim=64,
        enable_stacking=True,
        image_keys=image_keys,
    )
    
    # 动作维度
    if isinstance(sample_action, dict):
        action_dim = sample_action["action"].shape[-1]
    else:
        action_dim = sample_action.shape[-1]
    continuous_action_dim = action_dim - 1  # 去掉夹爪
    
    # 创建 Actor
    actor_def = Policy(
        encoder=deepcopy(encoder_def),
        network=MLP(**policy_network_kwargs),
        action_dim=continuous_action_dim,
        **policy_kwargs,
    )
    
    # 创建 Critic Ensemble
    critic_def = ensemblize(
        partial(
            Critic,
            encoder=deepcopy(encoder_def),
            network=MLP(**critic_network_kwargs),
        ),
        num_qs=critic_ensemble_size,
    )
    
    # 创建 Grasp Critic
    grasp_critic_def = GraspCritic(
        encoder=deepcopy(encoder_def),
        network=MLP(**grasp_critic_network_kwargs),
        output_dim=3,
    )
    
    # 创建 Temperature
    temperature_def = GeqLagrangeMultiplier(
        init_value=temperature_init,
        constraint_shape=(),
    )
    
    # 数据增强函数
    augmentation_function = make_batch_augmentation_func(image_keys)
    
    # 创建 Agent
    agent = SACAgentHybridSingleArm.create(
        observations=sample_obs,
        actions=torch.from_numpy(sample_action) if not isinstance(sample_action, torch.Tensor) else sample_action,
        actor_def=actor_def,
        critic_def=critic_def,
        grasp_critic_def=grasp_critic_def,
        temperature_def=temperature_def,
        actor_optimizer_kwargs={"lr": 3e-4},
        critic_optimizer_kwargs={"lr": 3e-4},
        grasp_critic_optimizer_kwargs={"lr": 3e-4},
        temperature_optimizer_kwargs={"lr": 3e-4},
        discount=discount,
        soft_target_update_rate=0.005,
        target_entropy=target_entropy,
        backup_entropy=False,
        critic_ensemble_size=critic_ensemble_size,
        critic_subsample_size=None,
        image_keys=image_keys,
        reward_bias=reward_bias,
        augmentation_function=augmentation_function,
        device=device,
    )
    
    return agent


def make_trainer_config(port_number: int = 5588, broadcast_port: int = 5589):
    """创建 TrainerConfig - 与 JAX 版本相同"""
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
    """创建 WandB Logger - 与 JAX 版本相同"""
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