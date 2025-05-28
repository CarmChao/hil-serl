import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Independent
from typing import Iterable, Optional, Tuple, FrozenSet, Dict, Any
import numpy as np
from functools import partial
from copy import deepcopy
from collections import OrderedDict

from serl_launcher.common.encoding_torch import EncodingWrapper
from serl_launcher.common.optimizers import make_optimizer
from serl_launcher.common.typing import Batch, Data, Params
from serl_launcher.networks.actor_critic_nets_torch import (
    Critic,
    Policy,
    GraspCritic,
    ensemblize,
)
from serl_launcher.networks.lagrange_torch import GeqLagrangeMultiplier
from serl_launcher.networks.mlp_torch import MLP
from serl_launcher.utils.train_utils import _unpack

class SACAgentHybridSingleArm:
    """
    PyTorch implementation of SACAgentHybridSingleArm with hybrid policy (continuous arm + discrete gripper)
    """

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        grasp_critic: nn.Module,
        temperature: nn.Module,
        actor_optimizer: torch.optim.Optimizer,
        critic_optimizer: torch.optim.Optimizer,
        grasp_critic_optimizer: torch.optim.Optimizer,
        temperature_optimizer: torch.optim.Optimizer,
        actions: torch.Tensor,
        # Algorithm config
        discount: float = 0.95,
        soft_target_update_rate: float = 0.005,
        target_entropy: Optional[float] = None,
        backup_entropy: bool = False,
        critic_ensemble_size: int = 2,
        critic_subsample_size: Optional[int] = None,
        image_keys: Iterable[str] = None,
        augmentation_function: Optional[callable] = None,
        reward_bias: float = 0.0,
        device: str = "cuda",
        **kwargs,
    ):
        self.device = device

        # Networks
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.grasp_critic = grasp_critic.to(device)
        self.temperature = temperature.to(device)

        # Target networks
        self.target_critic = deepcopy(critic).to(device)
        self.target_grasp_critic = deepcopy(grasp_critic).to(device)

        # Optimizers
        self.actor_optimizer = actor_optimizer
        self.critic_optimizer = critic_optimizer
        self.grasp_critic_optimizer = grasp_critic_optimizer
        self.temperature_optimizer = temperature_optimizer

        #TODO: Module Dict

        # Config
        self.config = {
            "discount": discount,
            "soft_target_update_rate": soft_target_update_rate,
            "target_entropy": target_entropy if target_entropy is not None else -actions.shape[-1] / 2,
            "backup_entropy": backup_entropy,
            "critic_ensemble_size": critic_ensemble_size,
            "critic_subsample_size": critic_subsample_size,
            "image_keys": image_keys,
            "augmentation_function": augmentation_function,
            "reward_bias": reward_bias,
            **kwargs
        }

    def state_dict(self):
        for name, _ in self.actor.named_parameters():  # 忽略第二个返回值（参数张量）
            print(name)  # 输出示例：'features.0.weight', 'classifier.1.bias'
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "grasp_critic": self.grasp_critic.state_dict(),
            "temperature": self.temperature.state_dict()
        }

    def load_state_dict(self, params):
        self.actor.load_state_dict(params["actor"])
        self.critic.load_state_dict(params["critic"])
        self.grasp_critic.load_state_dict(params["grasp_critic"])
        self.temperature.load_state_dict(params["temperature"])

    def forward_critic(
        self,
        observations: Data,
        actions: torch.Tensor,
        *,
        target: bool = False,
        train: bool = True,
    ) -> torch.Tensor:
        """Forward pass for critic network"""
        critic = self.target_critic if target else self.critic
        critic.train(train)
        return critic(observations, actions)

    def forward_grasp_critic(
        self,
        observations: Data,
        *,
        target: bool = False,
        train: bool = True,
    ) -> torch.Tensor:
        """Forward pass for grasp critic network"""
        grasp_critic = self.target_grasp_critic if target else self.grasp_critic
        grasp_critic.train(train)
        return grasp_critic(observations)

    def forward_policy(
        self,
        observations: Data,
        *,
        train: bool = True,
    ) -> torch.distributions.Distribution:
        """Forward pass for policy network"""
        self.actor.train(train)
        return self.actor(observations)

    def forward_temperature(self) -> torch.Tensor:
        """Forward pass for temperature"""
        return self.temperature()

    def temperature_lagrange_penalty(self, entropy: torch.Tensor) -> torch.Tensor:
        """Forward pass for Lagrange penalty for temperature"""
        return self.temperature(lhs=entropy, rhs=self.config["target_entropy"])

    def _compute_next_actions(self, batch):
        """Shared computation between loss functions"""
        next_action_distributions = self.forward_policy(batch["next_observations"])
        next_actions = next_action_distributions.rsample()
        next_actions_log_probs = next_action_distributions.log_prob(next_actions).sum(-1)
        return next_actions, next_actions_log_probs

    def critic_loss_fn(self, batch):
        """Critic loss function"""
        batch_size = batch["rewards"].shape[0]
        actions = batch["actions"][..., :-1]  # Extract continuous actions

        # Compute next actions and their log probs
        next_actions, next_actions_log_probs = self._compute_next_actions(batch)

        # Evaluate next Qs for all ensemble members
        target_next_qs = self.forward_critic(
            batch["next_observations"],
            next_actions,
            target=True
        )  # (critic_ensemble_size, batch_size)

        # Subsample if requested
        if self.config["critic_subsample_size"] is not None:
            subsample_idcs = torch.randint(
                0, self.config["critic_ensemble_size"],
                (self.config["critic_subsample_size"],),
                device=self.device
            )
            target_next_qs = target_next_qs[subsample_idcs]

        # Minimum Q across (subsampled) ensemble members
        target_next_min_q = target_next_qs.min(0)[0]

        # Compute target Q
        target_q = batch["rewards"] + self.config["discount"] * batch["masks"] * target_next_min_q

        if self.config["backup_entropy"]:
            temperature = self.forward_temperature()
            target_q = target_q - temperature * next_actions_log_probs

        # Current Q estimates
        predicted_qs = self.forward_critic(batch["observations"], actions)

        # MSE loss
        critic_loss = F.mse_loss(predicted_qs, target_q.expand_as(predicted_qs))

        info = {
            "critic_loss": critic_loss.item(),
            "predicted_qs": predicted_qs.mean().item(),
            "target_qs": target_q.mean().item(),
            "rewards": batch["rewards"].mean().item(),
        }

        return critic_loss, info

    def grasp_critic_loss_fn(self, batch):
        """Grasp critic loss function"""
        batch_size = batch["rewards"].shape[0]
        grasp_action = (batch["actions"][..., -1].long() + 1)  # Cast to {0,1,2}

        # Evaluate next grasp Qs
        target_next_grasp_qs = self.forward_grasp_critic(
            batch["next_observations"],
            target=True
        )

        # Select target next grasp Q based on online network's argmax
        next_grasp_qs = self.forward_grasp_critic(batch["next_observations"])
        best_next_grasp_action = next_grasp_qs.argmax(-1)
        target_next_grasp_q = target_next_grasp_qs.gather(1, best_next_grasp_action.unsqueeze(-1)).squeeze(-1)

        # Compute target Q-values
        grasp_rewards = batch["rewards"] + batch["grasp_penalty"]
        target_grasp_q = grasp_rewards + self.config["discount"] * batch["masks"] * target_next_grasp_q

        # Current Q estimates
        predicted_grasp_qs = self.forward_grasp_critic(batch["observations"])
        predicted_grasp_q = predicted_grasp_qs.gather(1, grasp_action.unsqueeze(-1)).squeeze(-1)

        # MSE loss
        grasp_critic_loss = F.mse_loss(predicted_grasp_q, target_grasp_q)

        info = {
            "grasp_critic_loss": grasp_critic_loss.item(),
            "predicted_grasp_qs": predicted_grasp_q.mean().item(),
            "target_grasp_qs": target_grasp_q.mean().item(),
            "grasp_rewards": grasp_rewards.mean().item(),
        }

        return grasp_critic_loss, info

    def policy_loss_fn(self, batch):
        """Policy loss function"""
        batch_size = batch["rewards"].shape[0]
        temperature = self.forward_temperature()

        # Sample actions from policy
        action_distributions = self.forward_policy(batch["observations"])
        actions = action_distributions.rsample()
        log_probs = action_distributions.log_prob(actions).sum(-1)

        # Q-values for sampled actions
        predicted_qs = self.forward_critic(batch["observations"], actions)
        predicted_q = predicted_qs.mean(0)

        # Policy objective
        actor_objective = predicted_q - temperature * log_probs
        actor_loss = -actor_objective.mean()

        info = {
            "actor_loss": actor_loss.item(),
            "temperature": temperature.item(),
            "entropy": -log_probs.mean().item(),
        }

        return actor_loss, info

    def temperature_loss_fn(self, batch):
        """Temperature loss function"""
        next_actions, next_actions_log_probs = self._compute_next_actions(batch)
        entropy = -next_actions_log_probs.mean()
        temperature_loss = self.temperature_lagrange_penalty(entropy)

        info = {
            "temperature_loss": temperature_loss.item()
        }

        return temperature_loss, info

    def update(
        self,
        batch: Dict[str, torch.Tensor],
        networks_to_update: FrozenSet[str] = frozenset({"actor", "critic", "grasp_critic", "temperature"}),
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Take one gradient step on all (or a subset) of the networks in the agent.

        Args:
            batch: Batch of data to use for the update
            networks_to_update: Names of networks to update (default: all networks)

        Returns:
            Tuple of (losses, info dict)
        """
        losses = {}
        info = {}

       #batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if self.config["image_keys"][0] not in batch["next_observations"]:
            batch = _unpack(batch)
        # Apply augmentation if specified
        if self.config["augmentation_function"] is not None:
            #TODO: use true random number
            batch = self.config["augmentation_function"](batch, 1)

        # Adjust rewards
        batch["rewards"] = batch["rewards"] + self.config["reward_bias"]

        # Compute losses
        # Critic update
        if "critic" in networks_to_update:
            self.critic_optimizer.zero_grad()
            critic_loss, critic_info = self.critic_loss_fn(batch)
            critic_loss.backward()
            self.critic_optimizer.step()
            losses["critic"] = critic_loss
            info.update(critic_info)

            # Update target critic
            self._update_target_network(self.critic, self.target_critic, self.config["soft_target_update_rate"])

        # Grasp critic update
        if "grasp_critic" in networks_to_update:
            self.grasp_critic_optimizer.zero_grad()
            grasp_critic_loss, grasp_critic_info = self.grasp_critic_loss_fn(batch)
            grasp_critic_loss.backward()
            self.grasp_critic_optimizer.step()
            losses["grasp_critic"] = grasp_critic_loss
            info.update(grasp_critic_info)

            # Update target grasp critic
            self._update_target_network(self.grasp_critic, self.target_grasp_critic, self.config["soft_target_update_rate"])

        # Actor update
        if "actor" in networks_to_update:
            self.actor_optimizer.zero_grad()
            actor_loss, actor_info = self.policy_loss_fn(batch)
            actor_loss.backward()
            self.actor_optimizer.step()
            losses["actor"] = actor_loss
            info.update(actor_info)

        # Temperature update
        if "temperature" in networks_to_update:
            self.temperature_optimizer.zero_grad()
            temperature_loss, temperature_info = self.temperature_loss_fn(batch)
            temperature_loss.backward()
            self.temperature_optimizer.step()
            losses["temperature"] = temperature_loss
            info.update(temperature_info)
        return info

    def sample_actions(
        self,
        observations: Data,
        *,
        argmax: bool = False,
    ) -> torch.Tensor:
        """
        Sample actions from the policy network.

        Args:
            observations: Input observations
            argmax: If True, use mode of policy distribution instead of sampling

        Returns:
            Actions tensor
        """
        with torch.no_grad():
            # Continuous arm actions
            dist = self.forward_policy(observations, train=False)
            ee_actions = dist.mean if argmax else dist.rsample()

            # Discrete gripper action
            grasp_q_values = self.forward_grasp_critic(observations, train=False)
            grasp_action = grasp_q_values.argmax(-1, keepdim=True) - 1  # Map to {-1, 0, 1}

            return torch.cat([ee_actions, grasp_action], dim=-1)

    def _update_target_network(self, online_net, target_net, tau):
        """Update target network with polyak averaging"""
        with torch.no_grad():
            for online_param, target_param in zip(online_net.parameters(), target_net.parameters()):
                target_param.data.copy_(tau * online_param.data + (1 - tau) * target_param.data)

    @classmethod
    def create_pixels(
        cls,
        observations: Data,
        actions: np.ndarray, #TODO: put gpu
        # Model architecture
        encoder_type: str = "resnet-pretrained",
        use_proprio: bool = False,
        critic_network_kwargs: dict = {
            "hidden_dims": [582, 256, 256],
        },
        grasp_critic_network_kwargs: dict = {
            "hidden_dims": [576, 128, 128],
        },
        policy_network_kwargs: dict = {
            "hidden_dims": [576, 256, 256],
        },
        policy_kwargs: dict = {
            "tanh_squash_distribution": True,
            "std_parameterization": "uniform",
        },
        critic_ensemble_size: int = 2,
        critic_subsample_size: Optional[int] = None,
        temperature_init: float = 1.0,
        image_keys: Iterable[str] = ("image",),
        augmentation_function: Optional[callable] = None,
        device: str = "cuda",
        **kwargs,
    ):
        """
        Create a new pixel-based agent with hybrid policy.
        """

        policy_network_kwargs["activate_final"] = True
        critic_network_kwargs["activate_final"] = True

        from serl_launcher.vision.resnet_v1_torch import PreTrainedResNetEncoder
        from serl_launcher.vision.resnet_v1_torch import resnetv1_configs

        pretrained_encoder = resnetv1_configs["resnetv1-10-frozen"](
            pre_pooling=True,
        )

        encoders = nn.ModuleDict({
            image_key: PreTrainedResNetEncoder(
                pooling_method="spatial_learned_embeddings",
                num_spatial_blocks=8,
                bottleneck_dim=256,
                pretrained_encoder=pretrained_encoder,
            )
            for image_key in image_keys
        })

        encoder_def = EncodingWrapper(
            encoder=encoders,
            use_proprio=use_proprio,
            enable_stacking=True,
            image_keys=image_keys,
        )

        # Create networks
        #critic_backbone = MLP(**critic_network_kwargs)
        #TODO: ensemblize 2
        critic_backbone = ensemblize(MLP, critic_ensemble_size)(**critic_network_kwargs)
        critic = Critic(
            encoder=encoder_def,
            network=critic_backbone,
        )

        grasp_critic_backbone = MLP(**grasp_critic_network_kwargs)
        grasp_critic = GraspCritic(
            encoder=encoder_def,
            network=grasp_critic_backbone,
        )

        policy = Policy(
            encoder=encoder_def,
            network=MLP(**policy_network_kwargs),
            action_dim=actions.shape[-1] - 1,
            **policy_kwargs,
        )

        temperature = GeqLagrangeMultiplier(
            init_value=temperature_init,
            constraint_shape=(),
            constraint_type="geq",
        )

        # Create optimizers
        actor_optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
        grasp_critic_optimizer = torch.optim.Adam(grasp_critic.parameters(), lr=3e-4)
        temperature_optimizer = torch.optim.Adam(temperature.parameters(), lr=3e-4)

        # Create agent
        agent = cls(
            actor=policy,
            critic=critic,
            grasp_critic=grasp_critic,
            temperature=temperature,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            grasp_critic_optimizer=grasp_critic_optimizer,
            temperature_optimizer=temperature_optimizer,
            actions=actions,
            critic_ensemble_size=critic_ensemble_size,
            critic_subsample_size=critic_subsample_size,
            image_keys=image_keys,
            augmentation_function=augmentation_function,
            device=device,
            **kwargs,
        )
        return agent
