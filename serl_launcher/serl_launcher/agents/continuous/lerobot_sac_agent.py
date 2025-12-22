import logging
import os
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from lerobot.configs.train import TrainRLServerPipelineConfig
from lerobot.configs.types import FeatureType
from lerobot.envs.utils import env_to_policy_features
from lerobot.policies.utils import validate_visual_features_consistency
from lerobot.utils.constants import (
    CHECKPOINTS_DIR,
    LAST_CHECKPOINT_LINK,
)
from lerobot.utils.train_utils import (
    load_training_state as utils_load_training_state,
)
from lerobot.utils.transition import move_state_dict_to_device
from serl_launcher.networks.sac_policy import SACPolicy
from serl_launcher.utils.train_utils import _unpack
from torch.optim.optimizer import Optimizer


def print_dict_shapes(d, prefix=""):
    """
    递归打印嵌套字典中每个叶子节点的 key 路径和 shape。

    Args:
        d (dict): 要遍历的字典
        prefix (str): 当前 key 的路径前缀（用于嵌套）
    """
    for k, v in d.items():
        key_path = f"{prefix}:{k}" if prefix else k

        if isinstance(v, dict):
            # 递归进入子字典
            print_dict_shapes(v, prefix=key_path)
        else:
            # 尝试获取 shape
            if hasattr(v, "shape"):
                shape = v.shape
            elif hasattr(v, "__len__") and not isinstance(v, (str, bytes)):
                # 对 list/tuple 等可迭代但无 shape 的对象，显示长度
                shape = f"len={len(v)}"
            else:
                shape = "no shape (scalar or unsupported)"

            print(f"{key_path}: {shape}")


class SACAgent:
    policy: SACPolicy
    optimizers: Dict[str, Optimizer]
    lr_schedulers: None

    def __init__(
        self,
        policy: SACPolicy,
        optimizers: Dict[str, Optimizer],
        env_feature_map: Dict[str, str] | None,
        lr_schedulers=None,
        grad_clip_norm: float = 1.0,
    ):
        self.policy = policy
        self.optimizers = optimizers
        self.lr_schedulers = lr_schedulers
        self.grad_clip_norm = grad_clip_norm
        self.env_feature_map = env_feature_map

    @classmethod
    def create_pixels(cls, cfg: TrainRLServerPipelineConfig):
        features = env_to_policy_features(cfg.env)
        policy_cls = SACPolicy
        policy_cfg = cfg.policy

        kwargs = {}
        if not cfg.resume:
            logging.warning(
                "You are instantiating a policy from scratch and its features are parsed from an environment "
                "rather than a dataset. Normalization modules inside the policy will have infinite values "
                "by default without stats from a dataset."
            )

        policy_cfg.output_features = {
            key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION
        }

        if not policy_cfg.input_features:
            policy_cfg.input_features = {
                key: ft
                for key, ft in features.items()
                if key not in policy_cfg.output_features
            }

        kwargs["config"] = policy_cfg
        if cfg.resume and policy_cfg.pretrained_path:
            kwargs["pretrained_name_or_path"] = policy_cfg.pretrained_path
            policy = policy_cls.from_pretrained(**kwargs)
        else:
            # Make a fresh policy.
            policy = policy_cls(**kwargs)

        policy.to(policy_cfg.device)
        assert isinstance(policy, torch.nn.Module)

        # policy = torch.compile(policy, mode="reduce-overhead")

        if not cfg.rename_map:
            validate_visual_features_consistency(policy_cfg, features)
            # TODO: (jadechoghari) - add a check_state(policy_cfg, features) and check_action(policy_cfg, features)

        optimizer_actor = torch.optim.Adam(
            params=[
                p
                for n, p in policy.actor.named_parameters()
                if not policy.config.shared_encoder or not n.startswith("encoder")
            ],
            lr=cfg.policy.actor_lr,
        )
        optimizer_critic = torch.optim.Adam(
            params=policy.critic_ensemble.parameters(), lr=cfg.policy.critic_lr
        )

        if cfg.policy.num_discrete_actions is not None:
            optimizer_discrete_critic = torch.optim.Adam(
                params=policy.discrete_critic.parameters(), lr=cfg.policy.critic_lr
            )
        optimizer_temperature = torch.optim.Adam(
            params=[policy.log_alpha], lr=cfg.policy.critic_lr
        )
        lr_scheduler = None
        optimizers = {
            "actor": optimizer_actor,
            "critic": optimizer_critic,
            "temperature": optimizer_temperature,
        }
        if cfg.policy.num_discrete_actions is not None:
            optimizers["discrete_critic"] = optimizer_discrete_critic

        start_step = 0
        if cfg.resume:
            checkpoint_dir = os.path.join(
                cfg.output_dir, CHECKPOINTS_DIR, LAST_CHECKPOINT_LINK
            )
            logging.info(f"Loading training state from {checkpoint_dir}")
            try:
                # Use the utility function from train_utils which loads the optimizer state
                start_step, optimizers, _ = utils_load_training_state(
                    Path(checkpoint_dir), optimizers, None
                )
                logging.info(f"Resuming from step {start_step}")

            except Exception as e:
                logging.error(f"Failed to load training state: {e}")
        return cls(
            policy=policy,
            optimizers=optimizers,
            env_feature_map=cfg.env.features_map,
            lr_schedulers=lr_scheduler,
        ), start_step

    def get_params(self) -> Dict[str, Any]:
        """获取参数用于网络传输"""
        params = {
            "actor": {
                k: v.cpu().clone() for k, v in self.policy.actor.state_dict().items()
            },
            "critic": {
                k: v.cpu().clone()
                for k, v in self.policy.critic_ensemble.state_dict().items()
            },
            "target_critic": {
                k: v.cpu().clone()
                for k, v in self.policy.target_critic_ensemble.state_dict().items()
            },
            "log_alpha": self.policy.log_alpha.detach().cpu().clone(),
        }
        if (
            hasattr(self.policy, "discrete_critic")
            and self.policy.discrete_critic is not None
        ):
            params["discrete_critic"] = {
                k: v.cpu().clone()
                for k, v in self.policy.discrete_critic.state_dict().items()
            }
        return params

    def replace_params(self, params: Dict[str, Any]):
        """设置参数"""
        if "actor" in params:
            actor_state_dict = move_state_dict_to_device(params["actor"], "cuda")
            self.policy.actor.load_state_dict(actor_state_dict)
        # TODO: Consider discrete param

    @torch.no_grad()
    def sample_actions(
        self,
        observations: Dict[str, Any],
        argmax: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """采样动作"""
        self.policy.eval()
        obs_tensor = self._prepare_observations(observations)
        # Default is random val for argmax = False, change TanhMultivariateNormalDiag
        actions = self.policy.select_action(batch=obs_tensor)

        if isinstance(actions, torch.Tensor):
            actions = actions.cpu().numpy()
        if actions.ndim > 1 and actions.shape[0] == 1:
            actions = actions.squeeze(0)

        q_values = None
        if (
            hasattr(self.policy, "discrete_critic")
            and self.policy.discrete_critic is not None
        ):
            q_values = self.policy.discrete_critic(obs_tensor)
            q_values = q_values.cpu().numpy()

        return actions, q_values

    def update(
        self,
        batch: Dict[str, Any],
        networks_to_update: FrozenSet[str] = frozenset(
            {"critic", "actor", "temperature"}
        ),
    ) -> Dict[str, float]:
        """更新网络，返回训练 info"""
        self.policy.train()
        batch = self._prepare_batch(batch)

        observation_features, next_observation_features = self.get_observation_features(
            observations=batch["observations"],
            next_observations=batch["next_observations"],
        )

        forward_batch = {
            "action": batch["actions"],
            "reward": batch["rewards"],
            "state": batch["observations"],
            "observation_feature": observation_features,
            "next_state": batch["next_observations"],
            "next_observation_feature": next_observation_features,
            "done": batch.get(
                "dones", 1.0 - batch.get("masks", torch.ones_like(batch["rewards"]))
            ),
        }

        if "grasp_penalty" in batch:
            forward_batch["grasp_penalty"] = batch["grasp_penalty"]
        if "acc_penalty" in batch:
            forward_batch["acc_penalty"] = batch["acc_penalty"]
        if "force_penalty" in batch:
            forward_batch["force_penalty"] = batch["force_penalty"]

        training_info = {}

        if "critic" in networks_to_update:
            critic_output = self.policy.forward(forward_batch, model="critic")
            loss_critic = critic_output["loss_critic"]
            self.optimizers["critic"].zero_grad()
            loss_critic.backward()
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.policy.critic_ensemble.parameters(), self.grad_clip_norm
            )
            self.optimizers["critic"].step()
            training_info["loss_critic"] = loss_critic.item()

        if "grasp_critic" in networks_to_update:
            if (
                hasattr(self.policy, "discrete_critic")
                and self.policy.discrete_critic is not None
            ):
                discrete_output = self.policy.forward(
                    forward_batch, model="discrete_critic"
                )
                loss_discrete = discrete_output["loss_discrete_critic"]
                self.optimizers["grasp_critic"].zero_grad()
                loss_discrete.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.policy.discrete_critic.parameters(), self.grad_clip_norm
                )
                self.optimizers["grasp_critic"].step()
                training_info["loss_grasp_critic"] = loss_discrete.item()

        if "actor" in networks_to_update:
            actor_output = self.policy.forward(forward_batch, model="actor")
            loss_actor = actor_output["loss_actor"]
            self.optimizers["actor"].zero_grad()
            loss_actor.backward()
            torch.nn.utils.clip_grad_norm_(
                self.policy.actor.parameters(), self.grad_clip_norm
            )
            self.optimizers["actor"].step()
            training_info["loss_actor"] = loss_actor.item()

        if "temperature" in networks_to_update:
            temp_output = self.policy.forward(forward_batch, model="temperature")
            loss_temperature = temp_output["loss_temperature"]
            self.optimizers["temperature"].zero_grad()
            loss_temperature.backward()
            torch.nn.utils.clip_grad_norm_([self.policy.log_alpha], self.grad_clip_norm)
            self.optimizers["temperature"].step()
            self.policy.update_temperature()
            training_info["loss_temperature"] = loss_temperature.item()
            training_info["temperature"] = self.policy.temperature

        return training_info

    def get_observation_features(
        self, observations: torch.Tensor, next_observations: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        Get observation features from the policy encoder. It act as cache for the observation features.
        when the encoder is frozen, the observation features are not updated.
        We can save compute by caching the observation features.

        Args:
            policy: The policy model
            observations: The current observations
            next_observations: The next observations

        Returns:
            tuple: observation_features, next_observation_features
        """

        if (
            self.policy.config.vision_encoder_name is None
            or not self.policy.config.freeze_vision_encoder
        ):
            return None, None

        with torch.no_grad():
            observation_features = self.policy.actor.encoder.get_cached_image_features(
                observations
            )
            next_observation_features = (
                self.policy.actor.encoder.get_cached_image_features(next_observations)
            )

        return observation_features, next_observation_features

    def update_target_networks(self):
        self.policy.update_target_networks()

    # Move data to tensor, similar to DeviceProcessor
    def _prepare_observations(
        self, observations: Dict[str, Any]
    ) -> Dict[str, torch.Tensor]:
        obs_tensor = {}
        for k, v in observations.items():
            if isinstance(v, np.ndarray):
                t = torch.from_numpy(v).float().to("cuda")
                if t.ndim == 1 or t.ndim == 3:
                    t = t.unsqueeze(0)
                obs_tensor[k] = t
            elif isinstance(v, torch.Tensor):
                obs_tensor[k] = v.to("cuda")
            else:
                obs_tensor[k] = v
        return obs_tensor

    def _prepare_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        def convert(v):
            if isinstance(v, dict):
                return {k: convert(vv) for k, vv in v.items()}
            elif isinstance(v, np.ndarray):
                v = np.squeeze(v)
                return torch.from_numpy(v).float().to("cuda")
            elif isinstance(v, torch.Tensor):
                v = v.squeeze()
                return v.to("cuda")
            elif hasattr(v, "unfreeze"):
                return convert(dict(v.unfreeze()))
            return v

        batch = _unpack(batch)
        for key, value in batch["observations"].items():
            batch["observations"][key] = value.squeeze()
        for key, value in batch["next_observations"].items():
            batch["next_observations"][key] = value.squeeze()
        return batch
