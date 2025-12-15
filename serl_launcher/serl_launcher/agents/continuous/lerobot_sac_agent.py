from serl_launcher.networks.sac_policy import SACPolicy
from torch.optim.optimizer import Optimizer

class SACAgent:
    policy: SACPolicy
    optimizers: dict[str, Optimizer]
    lr_schedulers: None

    def __init__(self):
