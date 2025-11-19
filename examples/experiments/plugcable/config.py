import os
import gymnasium as gym
import jax
import jax.numpy as jnp

import numpy as np
from serl_launcher.wrappers.serl_obs_wrappers import (
    SERLObsWrapper,
    RemoveImageKeyWrapper,
)
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.networks.reward_classifier import load_classifier_func

from experiments.config import DefaultTrainingConfig
from ros_robot_env.robot_env import DefaultEnvConfig
from ros_robot_env.robot_env import RobotRosEnv
from experiments.wrapper import (
    GripperPenaltyWrapper,
    ExpertIntervWrapper,
    TimePenaltyWrapper,
    ForcePenaltyWrapper,
    JitterPenaltyWrapper,
)
from franka_env.envs.wrappers import (
    MultiCameraBinaryRewardClassifierWrapper,
    SpacemouseIntervention,
)
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.wrappers import Quat2EulerWrapper

USE_FORCE_PENALTY = True
USE_TIME_PENALTY = True
USE_JITTER_PENALTY = True


class RightEnvConfig(DefaultEnvConfig):
    TASK = "plugcable"
    ARM = "marvin_B"
    CAMERAS = {
        "wrist": "/wrist1/color/image_raw",  # "/camera_r/color/image_raw",
        "wrist2": "/wrist2/color/image_raw",  # "/camera_l/color/image_raw",
        # "side": "/wrist/color/image_raw",
    }
    DEPTH_CAMERAS = {
    }
    IMAGE_CROP = {
        "wrist": lambda img: img[110:470, 550:940],
        "wrist2": lambda img: img[180:590, 390:850],
        "cls": lambda img: img[98:528, 486:969],
    }
    # cls_keys = ["wrist2"]
    # CLS_CAMERAS = {
    #     "wrist2cls": "/2/camera/color/image_raw",
    # }
    RESET_POSE = np.array([0.3923, -0.175, 0.115, 0.00, 0, 0.5 * np.pi])
    #ABS_POSE_LIMIT_LOW = np.array([0.42, -0.23, 0.08, -0.1, -0.02, 0.5 * np.pi - 0.2])
    #ABS_POSE_LIMIT_HIGH = np.array([0.48, -0.16, 0.15, 0.1, 0.02, 0.5 * np.pi + 0.2])
    ABS_POSE_LIMIT_LOW = np.array([0.22, -0.33, 0.00, -0.2, -0.01, 0.5 * np.pi - 0.3])
    ABS_POSE_LIMIT_HIGH = np.array([0.48, -0.17, 0.250, 0.2, 0.01, 0.5 * np.pi + 0.3])
    gripper_open = 0.4
    gripper_close = 0

    RANDOM_RESET = True
    RANDOM_XZ_RANGE = 0.03
    RANDOM_RY_RANGE = 0.02
    ACTION_SCALE = (0.02, 0.05, 1)
    DISPLAY_IMAGE = True
    MAX_EPISODE_LENGTH = 200

    FORCE_PARAM = {
        "fc_mode": [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "fc_mass": [20, 20, 20, 200, 100, 200],
        "fc_damping": [600, 600, 600, 600, 600, 600],
        "fc_stiffness": [400, 400, 400, 400, 400, 400],
        "fc_speed": [200, 200, 200, 200, 200, 200],
        "gripper_force": 50,
    }
    GRIPPER_SLEEP = 1.0


class TrainConfig(DefaultTrainingConfig):
    RESET_POSE = np.array([0.61, -0.031, 0.245, -np.pi, 0.03, np.pi])
    image_keys = ["wrist", "wrist2"]
    classifier_keys = ["cls", "wrist2"]
    proprio_keys = [
        "tcp_pose",
        "tcp_vel",
        "tcp_force",
        "tcp_torque",
    ]
    buffer_period = 1000
    checkpoint_period = 1000
    steps_per_update = 50
    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-learned-gripper"
    batch_size = 256

    def get_environment(
        self, fake_env=False, save_video=False, classifier=True, sample=False
    ):
        env = RobotRosEnv(
            hz=10, config=RightEnvConfig(), fake_env=fake_env, save_video=save_video
        )
        if USE_JITTER_PENALTY:
            env = JitterPenaltyWrapper(env)
        if not fake_env:
            env = SpacemouseIntervention(env)
        # action is assumed to be (x, y, z, rx, ry, rz, gripper)
        # Transform action from end-effector frame to base frame
        env = RelativeFrame(env)

        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)
        classifier = True 
        if classifier and self.classifier_keys is not None:
            env = MultiCameraBinaryRewardClassifierWrapper(
                env=env,
                model_path="/home/amigos/ChaoW/yolov/runs/classify/train4/weights/best.pt",
                target_hz=10,
            )
        if not fake_env:
            env = ExpertIntervWrapper(env)
        # if not sample:
        #    env = RemoveImageKeyWrapper(env, keys_to_remove=self.classifier_keys[0])
        # env = GripperPenaltyWrapper(env, penalty=-0.02)
        env = GripperPenaltyWrapper(env, penalty=-0.02)
        if USE_FORCE_PENALTY:
            env = ForcePenaltyWrapper(env)
        if USE_TIME_PENALTY:
            env = TimePenaltyWrapper(env)
        return env
