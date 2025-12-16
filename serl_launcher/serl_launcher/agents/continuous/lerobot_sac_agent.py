from typing import Dict, Any, Tuple, Optional, FrozenSet
import torch
import torch.nn as nn
import numpy as np

from serl_launcher.networks.sac_policy import SACPolicy
from lerobot.configs.train import TrainRLServerPipelineConfig
from torch.optim.optimizer import Optimizer

from lerobot.policies.utils import validate_visual_features_consistency


class SACAgent:
    policy: SACPolicy
    optimizers: Dict[str, Optimizer]
    lr_schedulers: None

    def __init__(
        self,
        policy: SACPolicy,
        optimizers: Dict[str, Optimizer],
        lr_schedulers=None,
        grad_clip_norm: float = 1.0,
    ):
        self.policy = policy
        self.optimizers = optimizers
        self.lr_schedulers = lr_schedulers
        self.grad_clip_norm = grad_clip_norm


    @classmethod
    def create_pixels(cls, cfg: TrainRLServerPipelineConfig, features, rename_map: bool) -> SACAgent:
        # policy_cls = get_policy_class(cfg.type)
        # features = env_to_policy_features(env_cfg) features from env or ds_meta
        policy_cls = SACPolicy
        policy_cfg = cfg.policy

        kwargs = {}
        if not cfg.pretrained_path:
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

        if policy_cfg.pretrained_path:
            kwargs["pretrained_name_or_path"] = policy_cfg.pretrained_path
            policy = policy_cls.from_pretrained(**kwargs)
        else:
            # Make a fresh policy.
            policy = policy_cls(**kwargs)

        policy.to(policy_cfg.device)
        assert isinstance(policy, torch.nn.Module)

        # policy = torch.compile(policy, mode="reduce-overhead")

        if not rename_map:
            validate_visual_features_consistency(policy_cfg, features)
            # TODO: (jadechoghari) - add a check_state(policy_cfg, features) and check_action(policy_cfg, features)

        optimizer_actor = torch.optim.adam(
            params=[
                p
                for n, p in policy.actor.named_parameters()
                if not policy.config.shared_encoder or not n.startswith("encoder")
            ],
            lr=cfg.policy.actor_lr,
        )
        optimizer_critic = torch.optim.adam(
            params=policy.critic_ensemble.parameters(), lr=cfg.policy.critic_lr
        )

        if cfg.policy.num_discrete_actions is not none:
            optimizer_discrete_critic = torch.optim.adam(
                params=policy.discrete_critic.parameters(), lr=cfg.policy.critic_lr
            )
        optimizer_temperature = torch.optim.adam(
            params=[policy.log_alpha], lr=cfg.policy.critic_lr
        )
        lr_scheduler = none
        optimizers = {
            "actor": optimizer_actor,
            "critic": optimizer_critic,
            "temperature": optimizer_temperature,
        }
        if cfg.policy.num_discrete_actions is not none:
            optimizers["discrete_critic"] = optimizer_discrete_critic

        return cls(policy=policy, optimizers=optimizers, lr_schedulers=lr_scheduler)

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
            self.policy.actor.load_state_dict(
                {k: v.to(self.device) for k, v in params["actor"].items()}
            )
        if "critic" in params:
            self.policy.critic_ensemble.load_state_dict(
                {k: v.to(self.device) for k, v in params["critic"].items()}
            )
        if "target_critic" in params:
            self.policy.target_critic_ensemble.load_state_dict(
                {k: v.to(self.device) for k, v in params["target_critic"].items()}
            )
        if "discrete_critic" in params and hasattr(self.policy, "discrete_critic"):
            self.policy.discrete_critic.load_state_dict(
                {k: v.to(self.device) for k, v in params["discrete_critic"].items()}
            )

    @torch.no_grad()
    def sample_actions(
        self,
        observations: Dict[str, Any],
        argmax: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """采样动作"""
        self.policy.eval()
        obs_tensor = self._prepare_observations(observations)

        actions = self.policy.select_action(batch=obs_tensor, noise=not argmax)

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

        forward_batch = {
            "action": batch["actions"],
            "reward": batch["rewards"],
            "state": batch["observations"],
            "next_state": batch["next_observations"],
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

    def _prepare_observations(
        self, observations: Dict[str, Any]
    ) -> Dict[str, torch.Tensor]:
        obs_tensor = {}
        for k, v in observations.items():
            if isinstance(v, np.ndarray):
                t = torch.from_numpy(v).float().to(self.device)
                if t.ndim == 1 or t.ndim == 3:
                    t = t.unsqueeze(0)
                obs_tensor[k] = t
            elif isinstance(v, torch.Tensor):
                obs_tensor[k] = v.to(self.device)
            else:
                obs_tensor[k] = v
        return obs_tensor

    def _prepare_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        def convert(v):
            if isinstance(v, dict):
                return {k: convert(vv) for k, vv in v.items()}
            elif isinstance(v, np.ndarray):
                return torch.from_numpy(v).float().to(self.device)
            elif isinstance(v, torch.Tensor):
                return v.to(self.device)
            elif hasattr(v, "unfreeze"):
                return convert(dict(v.unfreeze()))
            return v

        return convert(batch)
