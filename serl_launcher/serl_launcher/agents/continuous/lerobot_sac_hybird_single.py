# pytorch_sac_hybrid_single.py
"""
SAC Hybrid Single Arm Agent - PyTorch 版本
对应 serl_launcher.agents.continuous.sac_hybrid_single
混合动作空间：连续（末端执行器）+ 离散（夹爪）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from functools import partial
from typing import Optional, Dict, Tuple, Sequence, FrozenSet, Iterable, Any, Union
import numpy as np

# 导入 PyTorch 版本的网络组件
from pytorch_mlp import MLP
from pytorch_actor_critic import Policy, Critic, GraspCritic, ensemblize
from pytorch_lagrange import GeqLagrangeMultiplier
from pytorch_train_utils import _unpack


class SACAgentHybridSingleArm(nn.Module):
    """
    SAC Hybrid Single Arm Agent - PyTorch 版本
    
    混合动作空间：
    - 连续动作（末端执行器）：SAC
    - 离散动作（夹爪）：DQN
    
    支持多种算法配置：
    - SAC (default)
    - TD3 (policy_kwargs={"std_parameterization": "fixed", "fixed_std": 0.1})
    - REDQ (critic_ensemble_size=10, critic_subsample_size=2)
    - SAC-ensemble (critic_ensemble_size>>1)
    """
    
    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        grasp_critic: nn.Module,
        temperature: nn.Module,
        target_critic: nn.Module,
        target_grasp_critic: nn.Module,
        # Optimizers
        actor_optimizer: torch.optim.Optimizer,
        critic_optimizer: torch.optim.Optimizer,
        grasp_critic_optimizer: torch.optim.Optimizer,
        temperature_optimizer: torch.optim.Optimizer,
        # Config
        config: dict,
        device: str = "cuda",
    ):
        super().__init__()
        
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        # Networks
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.grasp_critic = grasp_critic.to(self.device)
        self.temperature = temperature.to(self.device)
        self.target_critic = target_critic.to(self.device)
        self.target_grasp_critic = target_grasp_critic.to(self.device)
        
        # Freeze target networks
        for param in self.target_critic.parameters():
            param.requires_grad = False
        for param in self.target_grasp_critic.parameters():
            param.requires_grad = False
            
        # Optimizers
        self.actor_optimizer = actor_optimizer
        self.critic_optimizer = critic_optimizer
        self.grasp_critic_optimizer = grasp_critic_optimizer
        self.temperature_optimizer = temperature_optimizer
        
        # Config
        self.config = config
        
    # ==================== Forward Functions ====================
    
    def forward_critic(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        train: bool = True,
    ) -> torch.Tensor:
        """Forward pass for critic network."""
        if train:
            self.critic.train()
        else:
            self.critic.eval()
        return self.critic(observations, actions, train=train)
    
    def forward_target_critic(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass for target critic network."""
        self.target_critic.eval()
        with torch.no_grad():
            return self.target_critic(observations, actions, train=False)
    
    def forward_grasp_critic(
        self,
        observations: torch.Tensor,
        train: bool = True,
    ) -> torch.Tensor:
        """Forward pass for grasp critic network."""
        if train:
            self.grasp_critic.train()
        else:
            self.grasp_critic.eval()
        return self.grasp_critic(observations, train=train)
    
    def forward_target_grasp_critic(
        self,
        observations: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass for target grasp critic network."""
        self.target_grasp_critic.eval()
        with torch.no_grad():
            return self.target_grasp_critic(observations, train=False)
    
    def forward_policy(
        self,
        observations: torch.Tensor,
        train: bool = True,
    ):
        """Forward pass for policy network. Returns a distribution."""
        if train:
            self.actor.train()
        else:
            self.actor.eval()
        return self.actor(observations, train=train)
    
    def forward_temperature(self) -> torch.Tensor:
        """Forward pass for temperature."""
        return self.temperature()
    
    def temperature_lagrange_penalty(
        self,
        entropy: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Lagrange penalty for temperature."""
        return self.temperature(
            lhs=entropy,
            rhs=torch.tensor(self.config["target_entropy"], device=self.device)
        )
    
    # ==================== Helper Functions ====================
    
    def _compute_next_actions(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Shared computation for next actions."""
        next_dist = self.forward_policy(batch["next_observations"], train=True)
        next_actions, next_log_probs = next_dist.sample_and_log_prob()
        return next_actions, next_log_probs
    
    # ==================== Loss Functions ====================
    
    def critic_loss_fn(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, dict]:
        """Compute critic loss for continuous actions."""
        batch_size = batch["rewards"].shape[0]
        
        # Extract continuous actions (exclude gripper)
        actions = batch["actions"][..., :-1]
        
        with torch.no_grad():
            # Compute next actions
            next_actions, next_log_probs = self._compute_next_actions(batch)
            
            # Target Q values
            target_next_qs = self.forward_target_critic(
                batch["next_observations"],
                next_actions,
            )  # (critic_ensemble_size, batch_size)
            
            # Subsample if requested
            if self.config["critic_subsample_size"] is not None:
                subsample_idcs = torch.randint(
                    0, self.config["critic_ensemble_size"],
                    (self.config["critic_subsample_size"],),
                    device=self.device
                )
                target_next_qs = target_next_qs[subsample_idcs]
            
            # Minimum Q across ensemble
            target_next_min_q = target_next_qs.min(dim=0)[0]
            
            # Compute target Q
            target_q = (
                batch["rewards"]
                + self.config["discount"] * batch["masks"] * target_next_min_q
                + batch["acc_penalty"]
                + batch["force_penalty"]
            )
            
            # Backup entropy
            if self.config["backup_entropy"]:
                temperature = self.forward_temperature()
                target_q = target_q - temperature * next_log_probs
        
        # Predicted Q values
        predicted_qs = self.forward_critic(
            batch["observations"],
            actions,
            train=True,
        )  # (critic_ensemble_size, batch_size)
        
        # Compute loss
        target_qs = target_q.unsqueeze(0).expand(self.config["critic_ensemble_size"], -1)
        critic_loss = F.mse_loss(predicted_qs, target_qs)
        
        info = {
            "critic_loss": critic_loss.item(),
            "predicted_qs": predicted_qs.mean().item(),
            "target_qs": target_qs.mean().item(),
            "rewards": batch["rewards"].mean().item(),
        }
        
        return critic_loss, info
    
    def grasp_critic_loss_fn(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, dict]:
        """Compute grasp critic loss (DQN style)."""
        batch_size = batch["rewards"].shape[0]
        
        # Extract grasp action: {-1, 0, 1} -> {0, 1, 2}
        grasp_action = (batch["actions"][..., -1] + 1).long()
        
        with torch.no_grad():
            # Double DQN: select action with online network, evaluate with target
            next_grasp_qs = self.forward_grasp_critic(
                batch["next_observations"],
                train=False,
            )
            best_next_action = next_grasp_qs.argmax(dim=-1)
            
            target_next_grasp_qs = self.forward_target_grasp_critic(
                batch["next_observations"],
            )
            target_next_grasp_q = target_next_grasp_qs.gather(
                1, best_next_action.unsqueeze(-1)
            ).squeeze(-1)
            
            # Compute target Q
            grasp_rewards = batch["rewards"] + batch["grasp_penalty"]
            target_grasp_q = (
                grasp_rewards
                + self.config["discount"] * batch["masks"] * target_next_grasp_q
            )
        
        # Predicted Q values
        predicted_grasp_qs = self.forward_grasp_critic(
            batch["observations"],
            train=True,
        )
        predicted_grasp_q = predicted_grasp_qs.gather(
            1, grasp_action.unsqueeze(-1)
        ).squeeze(-1)
        
        # Compute loss
        grasp_critic_loss = F.mse_loss(predicted_grasp_q, target_grasp_q)
        
        info = {
            "grasp_critic_loss": grasp_critic_loss.item(),
            "predicted_grasp_qs": predicted_grasp_q.mean().item(),
            "target_grasp_qs": target_grasp_q.mean().item(),
            "grasp_rewards": grasp_rewards.mean().item(),
        }
        
        return grasp_critic_loss, info
    
    def policy_loss_fn(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, dict]:
        """Compute policy loss."""
        temperature = self.forward_temperature()
        
        # Sample actions
        dist = self.forward_policy(batch["observations"], train=True)
        actions, log_probs = dist.sample_and_log_prob()
        
        # Q values
        with torch.no_grad():
            predicted_qs = self.forward_critic(
                batch["observations"],
                actions,
                train=False,
            )
        predicted_q = predicted_qs.mean(dim=0)
        
        # Actor loss
        actor_loss = (temperature.detach() * log_probs - predicted_q).mean()
        
        info = {
            "actor_loss": actor_loss.item(),
            "temperature": temperature.item(),
            "entropy": -log_probs.mean().item(),
        }
        
        return actor_loss, info
    
    def temperature_loss_fn(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, dict]:
        """Compute temperature loss."""
        with torch.no_grad():
            _, next_log_probs = self._compute_next_actions(batch)
            entropy = -next_log_probs.mean()
        
        temperature_loss = self.temperature_lagrange_penalty(entropy)
        
        return temperature_loss, {"temperature_loss": temperature_loss.item()}
    
    # ==================== Update Functions ====================
    
    def _soft_update(self, source: nn.Module, target: nn.Module):
        """Soft update target network."""
        tau = self.config["soft_target_update_rate"]
        for param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
    
    def update(
        self,
        batch: Dict[str, torch.Tensor],
        networks_to_update: FrozenSet[str] = frozenset(
            {"actor", "critic", "grasp_critic", "temperature"}
        ),
    ) -> Tuple["SACAgentHybridSingleArm", dict]:
        """
        Take one gradient step on specified networks.
        
        Parameters:
            batch: Dict with keys "observations", "actions", "next_observations",
                   "rewards", "masks", and optional penalty fields.
            networks_to_update: Which networks to update.
            
        Returns:
            Tuple of (self, info dict) - 保持与 JAX 版本接口一致
        """
        # 检查是否需要 unpack
        if self.config["image_keys"] is not None:
            first_image_key = self.config["image_keys"][0]
            if first_image_key not in batch["next_observations"]:
                batch = _unpack(batch)
        
        # 应用数据增强
        if self.config.get("augmentation_function") is not None:
            batch = self.config["augmentation_function"](batch)
        
        # Add reward bias
        batch["rewards"] = batch["rewards"] + self.config["reward_bias"]
        
        info = {}
        
        # Update Critic
        if "critic" in networks_to_update:
            self.critic_optimizer.zero_grad()
            critic_loss, critic_info = self.critic_loss_fn(batch)
            critic_loss.backward()
            self.critic_optimizer.step()
            info.update(critic_info)
            
            # Soft update target critic
            self._soft_update(self.critic, self.target_critic)
        
        # Update Grasp Critic
        if "grasp_critic" in networks_to_update:
            self.grasp_critic_optimizer.zero_grad()
            grasp_loss, grasp_info = self.grasp_critic_loss_fn(batch)
            grasp_loss.backward()
            self.grasp_critic_optimizer.step()
            info.update(grasp_info)
            
            # Soft update target grasp critic
            self._soft_update(self.grasp_critic, self.target_grasp_critic)
        
        # Update Actor
        if "actor" in networks_to_update:
            self.actor_optimizer.zero_grad()
            actor_loss, actor_info = self.policy_loss_fn(batch)
            actor_loss.backward()
            self.actor_optimizer.step()
            info.update(actor_info)
        
        # Update Temperature
        if "temperature" in networks_to_update:
            self.temperature_optimizer.zero_grad()
            temp_loss, temp_info = self.temperature_loss_fn(batch)
            temp_loss.backward()
            self.temperature_optimizer.step()
            info.update(temp_info)
        
        return self, info
    
    # ==================== Action Selection ====================
    
    @torch.no_grad()
    def sample_actions(
        self,
        observations: Union[torch.Tensor, np.ndarray, Dict],
        argmax: bool = False,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample actions from policy.
        
        Returns:
            Tuple of (actions [batch, 7], grasp_q_values [batch, 3])
        """
        # Handle different observation types
        if isinstance(observations, dict):
            obs_tensor = {k: torch.as_tensor(v, device=self.device, dtype=torch.float32)
                         for k, v in observations.items()}
        else:
            obs_tensor = torch.as_tensor(observations, device=self.device, dtype=torch.float32)
        
        if isinstance(obs_tensor, torch.Tensor) and obs_tensor.ndim == 1:
            obs_tensor = obs_tensor.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        
        # Continuous actions (end-effector)
        dist = self.forward_policy(obs_tensor, train=False)
        if argmax:
            ee_actions = dist.mode()
        else:
            ee_actions = dist.sample()
        
        # Discrete actions (gripper)
        grasp_q_values = self.forward_grasp_critic(obs_tensor, train=False)
        grasp_action = grasp_q_values.argmax(dim=-1) - 1  # {0,1,2} -> {-1,0,1}
        
        # Concatenate
        actions = torch.cat([ee_actions, grasp_action.unsqueeze(-1).float()], dim=-1)
        
        if squeeze:
            actions = actions.squeeze(0)
            grasp_q_values = grasp_q_values.squeeze(0)
        
        return actions.cpu().numpy(), grasp_q_values.cpu().numpy()
    
    # ==================== Save/Load ====================
    
    def save(self, path: str):
        """Save agent state."""
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "grasp_critic": self.grasp_critic.state_dict(),
            "temperature": self.temperature.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "target_grasp_critic": self.target_grasp_critic.state_dict(),
            "config": self.config,
        }, path)
    
    def load(self, path: str):
        """Load agent state."""
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.grasp_critic.load_state_dict(ckpt["grasp_critic"])
        self.temperature.load_state_dict(ckpt["temperature"])
        self.target_critic.load_state_dict(ckpt["target_critic"])
        self.target_grasp_critic.load_state_dict(ckpt["target_grasp_critic"])
    
    # ==================== Factory Methods ====================
    
    @classmethod
    def create(
        cls,
        observations: Union[torch.Tensor, Dict],
        actions: torch.Tensor,
        # Models
        actor_def: nn.Module,
        critic_def: nn.Module,
        grasp_critic_def: nn.Module,
        temperature_def: nn.Module,
        # Optimizer kwargs
        actor_optimizer_kwargs: dict = {"lr": 3e-4},
        critic_optimizer_kwargs: dict = {"lr": 3e-4},
        grasp_critic_optimizer_kwargs: dict = {"lr": 3e-4},
        temperature_optimizer_kwargs: dict = {"lr": 3e-4},
        # Algorithm config
        discount: float = 0.95,
        soft_target_update_rate: float = 0.005,
        target_entropy: Optional[float] = None,
        backup_entropy: bool = False,
        critic_ensemble_size: int = 2,
        critic_subsample_size: Optional[int] = None,
        image_keys: Optional[Iterable[str]] = None,
        augmentation_function: Optional[callable] = None,
        reward_bias: float = 0.0,
        device: str = "cuda",
        **kwargs,
    ) -> "SACAgentHybridSingleArm":
        """Create a new SACAgentHybridSingleArm."""
        
        # Create target networks
        target_critic = deepcopy(critic_def)
        target_grasp_critic = deepcopy(grasp_critic_def)
        
        # Create optimizers
        actor_optimizer = torch.optim.Adam(
            actor_def.parameters(), 
            **actor_optimizer_kwargs
        )
        critic_optimizer = torch.optim.Adam(
            critic_def.parameters(), 
            **critic_optimizer_kwargs
        )
        grasp_critic_optimizer = torch.optim.Adam(
            grasp_critic_def.parameters(), 
            **grasp_critic_optimizer_kwargs
        )
        temperature_optimizer = torch.optim.Adam(
            temperature_def.parameters(), 
            **temperature_optimizer_kwargs
        )
        
        # Default target entropy
        if target_entropy is None:
            action_dim = actions.shape[-1] if isinstance(actions, torch.Tensor) else actions
            target_entropy = -action_dim / 2
        
        # Config
        config = {
            "discount": discount,
            "soft_target_update_rate": soft_target_update_rate,
            "target_entropy": target_entropy,
            "backup_entropy": backup_entropy,
            "critic_ensemble_size": critic_ensemble_size,
            "critic_subsample_size": critic_subsample_size,
            "image_keys": image_keys,
            "augmentation_function": augmentation_function,
            "reward_bias": reward_bias,
            **kwargs,
        }
        
        return cls(
            actor=actor_def,
            critic=critic_def,
            grasp_critic=grasp_critic_def,
            temperature=temperature_def,
            target_critic=target_critic,
            target_grasp_critic=target_grasp_critic,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            grasp_critic_optimizer=grasp_critic_optimizer,
            temperature_optimizer=temperature_optimizer,
            config=config,
            device=device,
        )
    
    @classmethod
    def create_states(
        cls,
        obs_dim: int,
        action_dim: int,
        hidden_dims: Tuple[int, ...] = (256, 256),
        grasp_hidden_dims: Tuple[int, ...] = (128, 128),
        policy_kwargs: dict = {
            "tanh_squash_distribution": True,
            "std_parameterization": "uniform",
        },
        critic_ensemble_size: int = 2,
        temperature_init: float = 1.0,
        **kwargs,
    ) -> "SACAgentHybridSingleArm":
        """Create agent for state-based observations."""
        
        continuous_action_dim = action_dim - 1
        
        actor_def = Policy(
            encoder=None,
            network=MLP(hidden_dims=hidden_dims, activate_final=True),
            action_dim=continuous_action_dim,
            **policy_kwargs,
        )
        
        critic_def = ensemblize(
            partial(
                Critic,
                encoder=None,
                network=MLP(hidden_dims=hidden_dims, activate_final=True),
            ),
            num_qs=critic_ensemble_size,
        )
        
        grasp_critic_def = GraspCritic(
            encoder=None,
            network=MLP(hidden_dims=grasp_hidden_dims, activate_final=True),
            output_dim=3,
        )
        
        temperature_def = GeqLagrangeMultiplier(
            init_value=temperature_init,
            constraint_shape=(),
        )
        
        observations = torch.zeros(1, obs_dim)
        actions = torch.zeros(1, action_dim)
        
        return cls.create(
            observations=observations,
            actions=actions,
            actor_def=actor_def,
            critic_def=critic_def,
            grasp_critic_def=grasp_critic_def,
            temperature_def=temperature_def,
            critic_ensemble_size=critic_ensemble_size,
            **kwargs,
        )
    
    @classmethod
    def create_pixels(
        cls,
        observations: Dict[str, torch.Tensor],
        actions: torch.Tensor,
        encoder_type: str = "resnet-pretrained",
        use_proprio: bool = False,
        critic_network_kwargs: dict = {"hidden_dims": (256, 256)},
        grasp_critic_network_kwargs: dict = {"hidden_dims": (128, 128)},
        policy_network_kwargs: dict = {"hidden_dims": (256, 256)},
        policy_kwargs: dict = {
            "tanh_squash_distribution": True,
            "std_parameterization": "uniform",
        },
        critic_ensemble_size: int = 2,
        critic_subsample_size: Optional[int] = None,
        temperature_init: float = 1.0,
        image_keys: Iterable[str] = ("image",),
        augmentation_function: Optional[callable] = None,
        **kwargs,
    ) -> "SACAgentHybridSingleArm":
        """Create agent for pixel-based observations."""
        from pytorch_resnet_v1 import ResNetEncoder, PreTrainedResNetEncoder
        from pytorch_encoding import EncodingWrapper
        
        policy_network_kwargs = dict(policy_network_kwargs)
        critic_network_kwargs = dict(critic_network_kwargs)
        grasp_critic_network_kwargs = dict(grasp_critic_network_kwargs)
        policy_network_kwargs["activate_final"] = True
        critic_network_kwargs["activate_final"] = True
        grasp_critic_network_kwargs["activate_final"] = True
        
        image_keys = tuple(image_keys)
        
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
            pretrained_backbone = ResNetEncoder(
                stage_sizes=(1, 1, 1, 1),
                block_cls="basic",
                pre_pooling=True,
            )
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
        
        continuous_action_dim = actions.shape[-1] - 1
        
        actor_def = Policy(
            encoder=deepcopy(encoder_def),
            network=MLP(**policy_network_kwargs),
            action_dim=continuous_action_dim,
            **policy_kwargs,
        )
        
        critic_def = ensemblize(
            partial(
                Critic,
                encoder=deepcopy(encoder_def),
                network=MLP(**critic_network_kwargs),
            ),
            num_qs=critic_ensemble_size,
        )
        
        grasp_critic_def = GraspCritic(
            encoder=deepcopy(encoder_def),
            network=MLP(**grasp_critic_network_kwargs),
            output_dim=3,
        )
        
        temperature_def = GeqLagrangeMultiplier(
            init_value=temperature_init,
            constraint_shape=(),
        )
        
        return cls.create(
            observations=observations,
            actions=actions,
            actor_def=actor_def,
            critic_def=critic_def,
            grasp_critic_def=grasp_critic_def,
            temperature_def=temperature_def,
            critic_ensemble_size=critic_ensemble_size,
            critic_subsample_size=critic_subsample_size,
            image_keys=image_keys,
            augmentation_function=augmentation_function,
            **kwargs,
        )