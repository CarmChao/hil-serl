from typing import Dict, Any, Tuple, Optional, FrozenSet
import torch
import torch.nn as nn
import numpy as np

from serl_launcher.networks.sac_policy import SACPolicy
from torch.optim.optimizer import Optimizer


class SACAgent:
    """
    SAC Agent - PyTorch 版本
    参考 LeRobot 官方实现风格：
    1. Policy 和 Agent 分离
    2. Optimizer 在外部管理
    3. Forward 方法分模块
    """
    policy: SACPolicy
    optimizers: Dict[str, Optimizer]
    lr_schedulers: None

    def __init__(
        self,
        policy: SACPolicy,
        optimizers: Dict[str, Optimizer],
        lr_schedulers=None,
        grad_clip_norm: float = 1.0,
        device: str = "cuda",
    ):
        self.policy = policy
        self.optimizers = optimizers
        self.lr_schedulers = lr_schedulers
        self.grad_clip_norm = grad_clip_norm
        self.device = torch.device(device)
        
        self.policy.to(self.device)
    
    def get_params(self) -> Dict[str, Any]:
        """获取参数用于网络传输，参考 LeRobot push_actor_policy_to_queue"""
        params = {
            "actor": {k: v.cpu().clone() for k, v in self.policy.actor.state_dict().items()},
            "critic": {k: v.cpu().clone() for k, v in self.policy.critic_ensemble.state_dict().items()},
            "target_critic": {k: v.cpu().clone() for k, v in self.policy.target_critic_ensemble.state_dict().items()},
            "log_alpha": self.policy.log_alpha.detach().cpu().clone(),
        }
        if hasattr(self.policy, 'discrete_critic') and self.policy.discrete_critic is not None:
            params["discrete_critic"] = {
                k: v.cpu().clone() for k, v in self.policy.discrete_critic.state_dict().items()
            }
        return params
    
    def set_params(self, params: Dict[str, Any]):
        """设置参数，用于 Actor 端接收 Learner 的参数"""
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
        if "log_alpha" in params:
            self.policy.log_alpha.data = params["log_alpha"].to(self.device)
        if "discrete_critic" in params and hasattr(self.policy, 'discrete_critic'):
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
        
        info = {}
        if hasattr(self.policy, 'discrete_critic') and self.policy.discrete_critic is not None:
            q_values = self.policy.discrete_critic(obs_tensor)
            info["grasp_q_values"] = q_values.cpu().numpy()
        
        return actions, info
    
    def update(
        self,
        batch: Dict[str, Any],
        networks_to_update: FrozenSet[str] = frozenset({"critic", "actor", "temperature"}),
    ) -> Dict[str, float]:
        """
        更新网络，返回训练 info
        参考 LeRobot 的 add_actor_information_and_train
        使用 policy.forward(batch, model=...) 计算 loss
        """
        self.policy.train()
        batch = self._prepare_batch(batch)
        
        # 构建 forward_batch，参考 LeRobot 格式
        forward_batch = {
            "action": batch["actions"],
            "reward": batch["rewards"],
            "state": batch["observations"],
            "next_state": batch["next_observations"],
            "done": batch.get("dones", 1.0 - batch.get("masks", torch.ones_like(batch["rewards"]))),
        }
        
        # 添加额外的 penalty 信息
        if "grasp_penalty" in batch:
            forward_batch["grasp_penalty"] = batch["grasp_penalty"]
        if "acc_penalty" in batch:
            forward_batch["acc_penalty"] = batch["acc_penalty"]
        if "force_penalty" in batch:
            forward_batch["force_penalty"] = batch["force_penalty"]
        
        training_info = {}
        
        # ========== 更新 Critic ==========
        if "critic" in networks_to_update:
            critic_output = self.policy.forward(forward_batch, model="critic")
            loss_critic = critic_output["loss_critic"]
            
            self.optimizers["critic"].zero_grad()
            loss_critic.backward()
            torch.nn.utils.clip_grad_norm_(
                self.policy.critic_ensemble.parameters(), self.grad_clip_norm
            )
            self.optimizers["critic"].step()
            
            training_info["loss_critic"] = loss_critic.item()
        
        # ========== 更新 Grasp Critic ==========
        if "grasp_critic" in networks_to_update:
            if hasattr(self.policy, 'discrete_critic') and self.policy.discrete_critic is not None:
                discrete_output = self.policy.forward(forward_batch, model="discrete_critic")
                loss_discrete = discrete_output["loss_discrete_critic"]
                
                self.optimizers["grasp_critic"].zero_grad()
                loss_discrete.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.policy.discrete_critic.parameters(), self.grad_clip_norm
                )
                self.optimizers["grasp_critic"].step()
                
                training_info["loss_grasp_critic"] = loss_discrete.item()
        
        # ========== 更新 Actor ==========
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
        
        # ========== 更新 Temperature ==========
        if "temperature" in networks_to_update:
            temp_output = self.policy.forward(forward_batch, model="temperature")
            loss_temperature = temp_output["loss_temperature"]
            
            self.optimizers["temperature"].zero_grad()
            loss_temperature.backward()
            torch.nn.utils.clip_grad_norm_([self.policy.log_alpha], self.grad_clip_norm)
            self.optimizers["temperature"].step()
            
            # 更新 temperature 缓存
            self.policy.update_temperature()
            
            training_info["loss_temperature"] = loss_temperature.item()
            training_info["temperature"] = self.policy.temperature
        
        # ========== 更新 Target Networks ==========
        if "critic" in networks_to_update or "grasp_critic" in networks_to_update:
            self.policy.update_target_networks()
        
        return training_info
    
    def _prepare_observations(self, observations: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """将观测转换为 tensor"""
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
        """将 batch 转换为 tensor"""
        def convert(v):
            if isinstance(v, dict):
                return {k: convert(vv) for k, vv in v.items()}
            elif isinstance(v, np.ndarray):
                return torch.from_numpy(v).float().to(self.device)
            elif isinstance(v, torch.Tensor):
                return v.to(self.device)
            elif hasattr(v, 'unfreeze'):  # Flax frozen dict 兼容
                return convert(dict(v.unfreeze()))
            return v
        return convert(batch)


# ========== 工厂函数 ==========

def make_optimizers_and_scheduler(
    policy: SACPolicy,
    actor_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    temperature_lr: float = 3e-4,
) -> Tuple[Dict[str, Optimizer], None]:
    """
    创建优化器，参考 LeRobot 的 make_optimizers_and_scheduler
    """
    # Actor optimizer
    if hasattr(policy, 'config') and hasattr(policy.config, 'shared_encoder') and policy.config.shared_encoder:
        actor_params = [
            p for n, p in policy.actor.named_parameters()
            if not n.startswith("encoder")
        ]
    else:
        actor_params = policy.actor.parameters()
    
    optimizer_actor = torch.optim.Adam(params=actor_params, lr=actor_lr)
    optimizer_critic = torch.optim.Adam(params=policy.critic_ensemble.parameters(), lr=critic_lr)
    optimizer_temperature = torch.optim.Adam(params=[policy.log_alpha], lr=temperature_lr)
    
    optimizers = {
        "actor": optimizer_actor,
        "critic": optimizer_critic,
        "temperature": optimizer_temperature,
    }
    
    # Discrete critic optimizer（如果存在）
    if hasattr(policy, 'discrete_critic') and policy.discrete_critic is not None:
        optimizer_discrete_critic = torch.optim.Adam(
            params=policy.discrete_critic.parameters(),
            lr=critic_lr
        )
        optimizers["grasp_critic"] = optimizer_discrete_critic
    
    lr_scheduler = None
    return optimizers, lr_scheduler


def make_sac_agent(
    policy: SACPolicy,
    actor_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    temperature_lr: float = 3e-4,
    grad_clip_norm: float = 1.0,
    device: str = "cuda",
) -> SACAgent:
    """
    创建 SACAgent 的便捷函数
    """
    optimizers, lr_scheduler = make_optimizers_and_scheduler(
        policy=policy,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        temperature_lr=temperature_lr,
    )
    
    return SACAgent(
        policy=policy,
        optimizers=optimizers,
        lr_schedulers=lr_scheduler,
        grad_clip_norm=grad_clip_norm,
        device=device,
    )