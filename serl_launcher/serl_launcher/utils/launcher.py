# !/usr/bin/env python3

import jax
from jax import nn
import jax.numpy as jnp

from agentlace.trainer import TrainerConfig

from serl_launcher.common.typing import Batch, PRNGKey
from serl_launcher.common.wandb import WandBLogger
from serl_launcher.agents.continuous.bc import BCAgent
from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.agents.continuous.sac_hybrid_dual import SACAgentHybridDualArm
from serl_launcher.vision.data_augmentations import *

##############################################################################


def make_bc_agent(
    seed, 
    sample_obs, 
    sample_action, 
    image_keys=("image",), 
    encoder_type="resnet-pretrained"
):
    return BCAgent.create(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
        network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [512, 512, 512],
            "dropout_rate": 0.25,
        },
        policy_kwargs={
            "tanh_squash_distribution": False,
            "std_parameterization": "exp",
            "std_min": 1e-5,
            "std_max": 5,
        },
        use_proprio=True,
        encoder_type=encoder_type,
        image_keys=image_keys,
        augmentation_function=make_batch_augmentation_func(image_keys),
    )


def make_sac_pixel_agent(
    seed,
    sample_obs,
    sample_action,
    image_keys=("image",),
    encoder_type="resnet-pretrained",
    reward_bias=0.0,
    target_entropy=None,
    discount=0.97,
):
    agent = SACAgent.create_pixels(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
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
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        policy_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        temperature_init=1e-2,
        discount=discount,
        backup_entropy=False,
        critic_ensemble_size=2,
        critic_subsample_size=None,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        augmentation_function=make_batch_augmentation_func(image_keys),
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
):
    agent = SACAgentHybridSingleArm.create_pixels(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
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
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        grasp_critic_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        policy_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        temperature_init=1e-2,
        discount=discount,
        backup_entropy=False,
        critic_ensemble_size=2,
        critic_subsample_size=None,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        augmentation_function=make_batch_augmentation_func(image_keys),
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
):
    agent = SACAgentHybridDualArm.create_pixels(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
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
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        grasp_critic_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        policy_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        temperature_init=1e-2,
        discount=discount,
        backup_entropy=False,
        critic_ensemble_size=2,
        critic_subsample_size=None,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        augmentation_function=make_batch_augmentation_func(image_keys),
    )
    return agent


def linear_schedule(step):
    init_value = 10.0
    end_value = 50.0
    decay_steps = 15_000


    linear_step = jnp.minimum(step, decay_steps)
    decayed_value = init_value + (end_value - init_value) * (linear_step / decay_steps)
    return decayed_value
    
# def make_batch_augmentation_func(image_keys) -> callable:

#     def data_augmentation_fn(rng, observations):
#         for pixel_key in image_keys:
#             observations = observations.copy(
#                 add_or_replace={
#                     pixel_key: batched_random_crop(
#                         observations[pixel_key], rng, padding=4, num_batch_dims=2
#                     )
#                 }
#             )
#         return observations
    
#     def augment_batch(batch: Batch, rng: PRNGKey) -> Batch:
#         rng, obs_rng, next_obs_rng = jax.random.split(rng, 3)
#         obs = data_augmentation_fn(obs_rng, batch["observations"])
#         next_obs = data_augmentation_fn(next_obs_rng, batch["next_observations"])
#         batch = batch.copy(
#             add_or_replace={
#                 "observations": obs,
#                 "next_observations": next_obs,
#             }
#         )
#         return batch
    
#     return augment_batch

def make_batch_augmentation_func(
    image_keys, 
    # crop 参数
    crop_padding=4,
    # color transform 参数
    brightness=0.1, 
    contrast=0.1, 
    saturation=0.1, 
    hue=0.1,
    to_grayscale_prob=0.1,
    color_jitter_prob=0.8,
    color_apply_prob=0.8,
    color_shuffle=True,
    # gaussian blur 参数
    blur_divider=10.0,
    blur_sigma_min=0.1,
    blur_sigma_max=2.0,
    blur_apply_prob=0.5,
    # solarize 参数
    solarize_threshold=0.5,
    solarize_apply_prob=0.3,
    # 整体控制
    shuffle_order=True,
    enabled_augmentations=None  # ['crop', 'color', 'blur', 'solarize']
) -> callable:
    
    # 默认启用所有增强
    if enabled_augmentations is None:
        enabled_augmentations = ['crop', 'color', 'blur', 'solarize']
    
    def _apply_single_augmentation(img, rng, aug_type, aug_params):
        """应用单个数据增强"""
        if aug_type == 'crop':
            return batched_random_crop(img, rng, padding=aug_params['padding'], num_batch_dims=2)
        
        elif aug_type == 'color':
            return color_transform(
                img, rng,
                brightness=aug_params['brightness'],
                contrast=aug_params['contrast'],
                saturation=aug_params['saturation'],
                hue=aug_params['hue'],
                to_grayscale_prob=aug_params['prob'],  
                color_jitter_prob=aug_params['color_jitter_prob'],
                apply_prob=aug_params['apply_prob'],
                shuffle=aug_params['shuffle']
            )
        
        elif aug_type == 'blur':
            return gaussian_blur(
                img, rng,
                blur_divider=aug_params['blur_divider'],
                sigma_min=aug_params['sigma_min'],
                sigma_max=aug_params['sigma_max'],
                apply_prob=aug_params['apply_prob']
            )
        
        elif aug_type == 'solarize':
            return solarize(
                img, rng,
                threshold=aug_params['threshold'],
                apply_prob=aug_params['apply_prob']
            )
        
        else:
            return img  
    
    def _apply_augmentation_sequence(img, rng):
        # 分配随机数
        order_rng, *aug_rngs = jax.random.split(rng, len(enabled_augmentations) + 1)
        
        # 准备增强参数
        aug_params = {
            'crop': {'padding': crop_padding},
            'color': {
                'brightness': brightness,
                'contrast': contrast,
                'saturation': saturation,
                'hue': hue,
                'color_jitter_prob': color_jitter_prob,
                'apply_prob': color_apply_prob,
                'shuffle': color_shuffle
            },
            'gray': {'prob': to_grayscale_prob},
            'blur': {
                'blur_divider': blur_divider,
                'sigma_min': blur_sigma_min,
                'sigma_max': blur_sigma_max,
                'apply_prob': blur_apply_prob
            },
            'solarize': {
                'threshold': solarize_threshold,
                'apply_prob': solarize_apply_prob
            }
        }
        
        # 决定执行顺序
        if shuffle_order:
            # 创建随机顺序
            indices = jax.random.permutation(order_rng, jnp.arange(len(enabled_augmentations)))
            order = [enabled_augmentations[i] for i in indices]
        else:
            # 固定顺序
            order = enabled_augmentations
        
        # 按顺序执行增强
        current_imgb = img
        for i, aug_type in enumerate(order):
            current_imga = _apply_single_augmentation(
                current_imgb, 
                aug_rngs[i], 
                aug_type, 
                aug_params[aug_type]
            )
        assert current_imgb.shape == current_imga.shape, f"Shape mismatch in {aug_type}: {current_imgb.shape} → {current_imga.shape}"
        
        return current_imga
    
    def data_augmentation_fn(rng, observations):
        for pixel_key in image_keys:
            pixel_rng = jax.random.fold_in(rng, hash(pixel_key))
            observations = observations.copy(
                add_or_replace={
                    pixel_key: jax.vmap(_apply_augmentation_sequence)(
                        observations[pixel_key], 
                        jax.random.split(pixel_rng, observations[pixel_key].shape[0])
                    )
                }
            )
        return observations
        
    def augment_batch(batch: Batch, rng: PRNGKey) -> Batch:
        rng, obs_rng, next_obs_rng = jax.random.split(rng, 3)
        obs = data_augmentation_fn(obs_rng, batch["observations"])
        next_obs = data_augmentation_fn(next_obs_rng, batch["next_observations"])
        batch = batch.copy(
            add_or_replace={
                "observations": obs,
                "next_observations": next_obs,
            }
        )
        return batch
        
    return augment_batch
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
