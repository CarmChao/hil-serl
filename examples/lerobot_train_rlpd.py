#!/usr/bin/env python3
import os
import glob
import time
import torch
import numpy as np
import tqdm
from absl import app, flags
import sys
import signal
import copy
import pickle as pkl
import threading
from pynput import keyboard
from colorama import Fore, Style

from gymnasium.wrappers import RecordEpisodeStatistics
from natsort import natsorted
import gymnasium as gym
import cv2

from serl_launcher.agents.continuous.lerobot_sac_agent_demo import SACAgent
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.agents.continuous.sac_hybrid_dual import SACAgentHybridDualArm
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches
from ros_robot_env.ros_robot_interface import RobotRosInterface
from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from serl_launcher.utils.lerobot_launcher import (
    make_sac_pixel_agent,
    make_sac_pixel_agent_hybrid_single_arm,
    make_sac_pixel_agent_hybrid_dual_arm,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 40, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_integer("eval_checkpoint_step", 0, "Step to evaluate the checkpoint.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_boolean("save_video", False, "Save video.")
flags.DEFINE_boolean("remove_xy", False, "Remove X Y coordinate")
flags.DEFINE_boolean("debug", False, "Debug mode.")

# PyTorch 设备
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

gl_save_checkpoint = False


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def has_checkpoint_folder(directory):
    """检查目录中是否存在 checkpoint 文件夹"""
    if not os.path.exists(directory):
        return False
    items = os.listdir(directory)
    for item in items:
        item_path = os.path.join(directory, item)
        if os.path.exists(item_path) and item.startswith("checkpoint_"):
            return True
    return False


def remove_xy(observation):
    """移除观测中的 XY 坐标"""
    removed = observation["state"][0][2:]
    observation["state"] = removed[None, :]
    return observation


def convert_image_format(transition):
    """将图像从(C,H,W)格式转换为(H,W,C)格式，并调整尺寸"""
    image_keys = ["wrist", "wrist2", "wrist2_depth", "wrist_depth"]

    for key in ["observations", "next_observations"]:
        if key in transition:
            obs = transition[key]
            for img_key in image_keys:
                if img_key in obs:
                    img = obs[img_key]
                    if len(img.shape) == 4 and img.shape[1] == 3:
                        img = img[0]
                        img = np.transpose(img, (1, 2, 0))
                        img = cv2.resize(img, (128, 128))
                        obs[img_key] = img
                    elif len(img.shape) == 3 and img.shape[0] == 3:
                        img = np.transpose(img, (1, 2, 0))
                        img = cv2.resize(img, (128, 128))
                        obs[img_key] = img
    return transition


# ==================== PyTorch Checkpoint 函数 ====================

def save_checkpoint(checkpoint_path, params, step, keep=100):
    """
    保存 checkpoint
    
    Args:
        checkpoint_path: checkpoint 根目录
        params: agent.get_params() 返回的参数字典
        step: 当前训练步数
        keep: 保留的最大 checkpoint 数量
    """
    checkpoint_dir = os.path.join(checkpoint_path, f"checkpoint_{step}")
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint_file = os.path.join(checkpoint_dir, "params.pt")
    torch.save(params, checkpoint_file)
    print_green(f"Saved checkpoint at step {step}")
    
    # 清理旧的 checkpoints（按数字排序，避免字符串排序错误）
    all_ckpts = sorted(
        glob.glob(os.path.join(checkpoint_path, "checkpoint_*")),
        key=lambda x: int(os.path.basename(x).split("_")[1])
    )
    if len(all_ckpts) > keep:
        import shutil
        for old_ckpt in all_ckpts[:-keep]:
            shutil.rmtree(old_ckpt)


def restore_checkpoint(checkpoint_path, step=None):
    """
    恢复 checkpoint
    
    Args:
        checkpoint_path: checkpoint 根目录
        step: 指定的步数，None 则加载最新的
        
    Returns:
        params: 参数字典，用于 agent.set_params()
    """
    if step is not None:
        checkpoint_dir = os.path.join(checkpoint_path, f"checkpoint_{step}")
    else:
        # 找最新的 checkpoint（按数字排序）
        all_ckpts = sorted(
            glob.glob(os.path.join(checkpoint_path, "checkpoint_*")),
            key=lambda x: int(os.path.basename(x).split("_")[1])
        )
        if not all_ckpts:
            return None
        checkpoint_dir = all_ckpts[-1]
    
    checkpoint_file = os.path.join(checkpoint_dir, "params.pt")
    if os.path.exists(checkpoint_file):
        return torch.load(checkpoint_file, map_location=DEVICE)
    return None


def get_latest_checkpoint_step(checkpoint_path):
    """
    获取最新 checkpoint 的 step
    
    Returns:
        int or None: 最新的 step 数，如果没有 checkpoint 则返回 None
    """
    all_ckpts = sorted(
        glob.glob(os.path.join(checkpoint_path, "checkpoint_*")),
        key=lambda x: int(os.path.basename(x).split("_")[1])
    )
    if not all_ckpts:
        return None
    latest = all_ckpts[-1]
    return int(os.path.basename(latest).split("_")[1])


##############################################################################


def actor(agent, data_store, intvn_data_store, env):
    """
    Actor 循环，运行在 "--actor" 模式下
    
    核心任务：
    1. 从 Learner 拉取最新参数
    2. 使用 Agent 推理获取动作
    3. 执行环境并存储 Transition
    """
    K = [1500, 800, 800, 55, 70, 55, 20]
    D = [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1]
    env.robot.set_impendence_mode(K, D, arm='A')
    env.robot.set_impendence_mode(K, D, arm='B')
    
    global gl_stop_state
    
    # ==================== 评估模式 ====================
    if FLAGS.eval_checkpoint_step:
        success_counter = 0
        time_list = []

        ckpt = restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            step=FLAGS.eval_checkpoint_step,
        )
        if ckpt is not None:
            agent.set_params(ckpt)
        print_green(f"Eval ckpt {FLAGS.eval_checkpoint_step}")
        
        save_eval_transition = True
        episode_trans = []
        if save_eval_transition:
            from datetime import datetime
            format_str = "%Y%m%d_%H%M%S"
            current_timestamp = datetime.now().strftime(format_str)
            evaluation_data_path = os.path.join(
                FLAGS.checkpoint_path, f"evaluate_{current_timestamp}"
            )
            if not os.path.exists(evaluation_data_path):
                os.makedirs(evaluation_data_path)

        for episode in range(FLAGS.eval_n_trajs):
            obs, _ = env.reset()
            if FLAGS.remove_xy:
                obs = remove_xy(obs)
            done = False
            start_time = time.time()
            
            while not done:
                while gl_stop_state.value:
                    time.sleep(0.5)
                
                # PyTorch 推理：不需要传 seed
                actions, _ = agent.sample_actions(observations=obs, argmax=False)

                next_obs, reward, done, truncated, info = env.step(actions)
                if save_eval_transition:
                    transition = dict(
                        observations=obs,
                        actions=actions,
                        rewards=reward,
                        dones=done,
                    )
                    episode_trans.append(transition)

                if FLAGS.remove_xy:
                    next_obs = remove_xy(next_obs)
                obs = next_obs

                if done:
                    dt = time.time() - start_time
                    time_list.append(dt)
                    success_counter += int(reward > 0)
                    env.has_done = False
                    if save_eval_transition:
                        with open(
                            os.path.join(evaluation_data_path, f"transitions_{episode}.pkl"),
                            "wb",
                        ) as f:
                            pkl.dump(episode_trans, f)
                            episode_trans = []

                    print(reward)
                    print(f"{success_counter}/{episode + 1}")

        print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"average time: {np.mean(time_list) if time_list else 0}")
        return

    # ==================== 训练模式 ====================
    # 计算起始 step（加保护，避免文件不存在时报错）
    start_step = 0
    if FLAGS.checkpoint_path and has_checkpoint_folder(FLAGS.checkpoint_path):
        buffer_files = glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl"))
        if buffer_files:
            start_step = int(os.path.basename(natsorted(buffer_files)[-1])[12:-4]) + 1
    print(f"start step {start_step}")
    
    datastore_dict = {
        "actor_env": data_store,
        "actor_env_intvn": intvn_data_store,
    }

    client = TrainerClient(
        "actor_env",
        FLAGS.ip,
        make_trainer_config(),
        data_stores=datastore_dict,
        wait_for_server=True,
        timeout_ms=3000,
    )

    # 参数同步回调：PyTorch 是引用修改，不需要 nonlocal
    def update_params(params):
        agent.set_params(params)

    client.recv_network_callback(update_params)

    transitions = []
    demo_transitions = []

    obs, _ = env.reset()
    if FLAGS.remove_xy:
        obs = remove_xy(obs)
    done = False

    timer = Timer()
    running_return = 0.0
    already_intervened = False
    intervention_count = 0
    intervention_steps = 0

    pbar = tqdm.tqdm(
        range(start_step, config.max_steps), desc="Actor step", dynamic_ncols=True
    )
    
    for step in pbar:
        while gl_stop_state.value:
            time.sleep(0.5)
        
        timer.tick("total")
        
        with timer.context("sample_actions"):
            if step < config.random_steps:
                actions = env.action_space.sample()
                grasp_q_values = {}
            else:
                # PyTorch 推理：不需要 jax.device_put 和 seed
                actions, grasp_q_values = agent.sample_actions(observations=obs, argmax=False)

        with timer.context("step_env"):
            next_obs, reward, done, truncated, info = env.step(actions)
            
            if FLAGS.remove_xy:
                next_obs = remove_xy(next_obs)
            if "left" in info:
                info.pop("left")
            if "right" in info:
                info.pop("right")

            if "intervene_action" in info:
                actions = info.pop("intervene_action")
                intervention_steps += 1
                if not already_intervened:
                    intervention_count += 1
                already_intervened = True
            else:
                already_intervened = False
            
            running_return = (
                reward
                + info["grasp_penalty"]
                + info["acc_penalty"]
                + info["force_penalty"]
            )

            transition = dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=reward,
                masks=1.0 - done,
                dones=done,
            )
            if "grasp_penalty" in info:
                transition["grasp_penalty"] = info["grasp_penalty"]
            if "acc_penalty" in info:
                transition["acc_penalty"] = info["acc_penalty"]
            if "force_penalty" in info:
                transition["force_penalty"] = info["force_penalty"]
            if "act_penalty" in info:
                transition["act_penalty"] = info["act_penalty"]
            
            data_store.insert(transition)
            transitions.append(copy.deepcopy(transition))
            
            if already_intervened:
                intvn_data_store.insert(transition)
                demo_transitions.append(copy.deepcopy(transition))

            obs = next_obs
            
            if done or truncated:
                print_green(f"Reward: {reward}")
                info["episode"]["intervention_count"] = intervention_count
                info["episode"]["intervention_steps"] = intervention_steps
                stats = {"environment": info}
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                res = client.update()
                obs, _ = env.reset()
                if FLAGS.remove_xy:
                    obs = remove_xy(obs)

        if step > 0 and config.buffer_period > 0 and step % config.buffer_period == 0:
            buffer_path = os.path.join(FLAGS.checkpoint_path, "buffer")
            demo_buffer_path = os.path.join(FLAGS.checkpoint_path, "demo_buffer")
            if not os.path.exists(buffer_path):
                os.makedirs(buffer_path)
            if not os.path.exists(demo_buffer_path):
                os.makedirs(demo_buffer_path)
            with open(os.path.join(buffer_path, f"transitions_{step}.pkl"), "wb") as f:
                pkl.dump(transitions, f)
                transitions = []
            with open(os.path.join(demo_buffer_path, f"transitions_{step}.pkl"), "wb") as f:
                pkl.dump(demo_transitions, f)
                demo_transitions = []

        timer.tock("total")

        if step % config.log_period == 0:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)


##############################################################################


def learner(agent, replay_buffer, demo_buffer, wandb_logger=None):
    """
    Learner 循环，运行在 "--learner" 模式下
    
    核心任务：
    1. 从 Buffer 采样数据
    2. 梯度更新
    3. 发送参数给 Actor
    4. 保存 Checkpoint
    """
    # 计算起始 step（修复 None + 1 报错问题）
    start_step = 0
    if FLAGS.checkpoint_path and has_checkpoint_folder(FLAGS.checkpoint_path):
        latest_step = get_latest_checkpoint_step(os.path.abspath(FLAGS.checkpoint_path))
        if latest_step is not None:
            start_step = latest_step + 1
    
    step = start_step

    def stats_callback(type: str, payload: dict) -> dict:
        assert type == "send-stats", f"Invalid request type: {type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}

    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.start(threaded=True)

    # 等待 replay buffer 填充
    pbar = tqdm.tqdm(
        total=config.training_starts,
        initial=len(replay_buffer),
        desc="Filling up replay buffer",
        position=0,
        leave=True,
    )
    while len(replay_buffer) < config.training_starts:
        pbar.update(len(replay_buffer) - pbar.n)
        print("waiting for replay buffer")
        time.sleep(1)
    pbar.update(len(replay_buffer) - pbar.n)
    pbar.close()

    # 发送初始参数给 Actor
    server.publish_network(agent.get_params())
    print_green("sent initial network to actor")

    # 数据迭代器
    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size,
            "pack_obs_and_next_obs": True,
        },
        device=DEVICE,
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=DEVICE,
    )

    timer = Timer()

    # 根据 Agent 类型确定要更新的网络
    if isinstance(agent, SACAgent):
        train_critic_networks_to_update = frozenset({"critic"})
        train_networks_to_update = frozenset({"critic", "actor", "temperature"})
    else:
        train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
        train_networks_to_update = frozenset({"critic", "grasp_critic", "actor", "temperature"})
    
    print_green(f"buffer size before step {len(replay_buffer)}")
    
    global gl_stop_state
    learner_hz = 10
    
    for step in tqdm.tqdm(
        range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
    ):
        while gl_stop_state.value and gl_stop_learner:
            time.sleep(0.5)
        
        update_start_t = time.time()
        
        # Critic 更新 (n-1 次)
        for critic_step in range(config.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = next(replay_iterator)
                demo_batch = next(demo_iterator)
                batch = concat_batches(batch, demo_batch, axis=0)

            with timer.context("train_critics"):
                # PyTorch: update 是 in-place 的，只返回 info
                critics_info = agent.update(
                    batch,
                    networks_to_update=train_critic_networks_to_update,
                )

        # 完整更新 (Critic + Actor + Temperature)
        with timer.context("train"):
            batch = next(replay_iterator)
            demo_batch = next(demo_iterator)
            batch = concat_batches(batch, demo_batch, axis=0)
            update_info = agent.update(
                batch,
                networks_to_update=train_networks_to_update,
            )

        # 发布更新后的参数给 Actor
        if step > 0 and step % config.steps_per_update == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()  # 确保 GPU 计算完成
            server.publish_network(agent.get_params())

        # 日志记录
        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)
        
        # 保存 Checkpoint
        global gl_save_checkpoint
        if (gl_save_checkpoint or
            (step > 0 and config.checkpoint_period and step % config.checkpoint_period == 0)):
            save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), 
                agent.get_params(), 
                step=step, 
                keep=100
            )
            gl_save_checkpoint = False
        
        update_end_t = time.time()
        time.sleep(max(0.0, 1.0 / learner_hz - (update_end_t - update_start_t)))


##############################################################################

import posix_ipc
import mmap
import ctypes

SHM_NAME = "/shared_state"
SEM_NAME = "/pause_state"


def init_shared_state():
    """初始化共享内存和信号量（用于 Actor-Learner 进程间通信）"""
    shm = posix_ipc.SharedMemory(
        SHM_NAME, flags=posix_ipc.O_CREAT, size=ctypes.sizeof(ctypes.c_bool)
    )
    shared_data = mmap.mmap(shm.fd, shm.size)
    os.close(shm.fd)
    sem = posix_ipc.Semaphore(SEM_NAME, flags=posix_ipc.O_CREAT, initial_value=1)
    return shared_data, sem


def cleanup_shared_state(shared_data, sem):
    """清理共享资源"""
    try:
        shared_data.close()
        sem.close()
    finally:
        try:
            posix_ipc.unlink_shared_memory(SHM_NAME)
            posix_ipc.unlink_semaphore(SEM_NAME)
        except posix_ipc.ExistentialError:
            pass


gl_stop_state = None
gl_sem = None
gl_stop_learner = True
gl_listener_thread = None


def start_key_listen_thread():
    """启动键盘监听线程（空格键暂停/恢复，s 键保存 checkpoint）"""
    global gl_stop_state, gl_sem, gl_listener_thread, gl_save_checkpoint

    def on_press(key):
        global gl_stop_state, gl_sem, gl_save_checkpoint
        try:
            if key == keyboard.Key.space:
                gl_sem.acquire()
                if gl_stop_state.value:
                    print(Fore.GREEN + "Resume training" + Style.RESET_ALL)
                    gl_stop_state.value = False
                else:
                    print(Fore.RED + "Stop training" + Style.RESET_ALL)
                    gl_stop_state.value = True
                gl_sem.release()
            if hasattr(key, 'char') and key.char and key.char.lower() == 's':
                gl_save_checkpoint = True
        except AttributeError:
            pass

    def start_keyboard_listener():
        with keyboard.Listener(on_press=on_press) as listener:
            listener.join()

    gl_listener_thread = threading.Thread(target=start_keyboard_listener, daemon=True)
    gl_listener_thread.start()


def handler(sig, frame):
    """信号处理器（Ctrl+C 退出时清理资源）"""
    global gl_stop_state, gl_sem, shared_data
    gl_stop_state = False
    cleanup_shared_state(shared_data, gl_sem)
    sys.exit(0)


def main(_):
    # ==================== ROS1 模式（注释掉 ROS2 相关代码）====================
    # use_ros2 = False
    # if use_ros2:
    #     import rclpy
    #     rclpy.init()
    
    signal.signal(signal.SIGINT, handler)
    
    global gl_stop_state, gl_sem, shared_data
    shared_data, gl_sem = init_shared_state()
    gl_stop_state = ctypes.c_bool.from_buffer(shared_data)

    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()

    # ==================== PyTorch 随机种子设置 ====================
    torch.manual_seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(FLAGS.seed)

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=True,
    )
    env = RecordEpisodeStatistics(env)
    print(f"env observe space {env.observation_space}")
    print(f"env action space {env.action_space}")

    # ==================== 创建 Agent ====================
    if (
        config.setup_mode == "single-arm-fixed-gripper"
        or config.setup_mode == "dual-arm-fixed-gripper"
    ):
        agent: SACAgent = make_sac_pixel_agent(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
            device=DEVICE,
        )
        include_grasp_penalty = False
    elif config.setup_mode == "single-arm-learned-gripper":
        obs = env.observation_space.sample()
        if FLAGS.remove_xy:
            obs = remove_xy(obs)
        agent: SACAgentHybridSingleArm = make_sac_pixel_agent_hybrid_single_arm(
            seed=FLAGS.seed,
            sample_obs=obs,
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
            device=DEVICE,
        )
        include_grasp_penalty = True
    elif config.setup_mode == "dual-arm-learned-gripper":
        agent: SACAgentHybridDualArm = make_sac_pixel_agent_hybrid_dual_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
            device=DEVICE,
        )
        include_grasp_penalty = True
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")

    # ==================== 加载 Checkpoint（恢复训练）====================
    if FLAGS.checkpoint_path is not None and has_checkpoint_folder(FLAGS.checkpoint_path):
        input("Checkpoint path already exists. Press Enter to resume training.")
        ckpt = restore_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
        if ckpt is not None:
            agent.set_params(ckpt)
            ckpt_step = get_latest_checkpoint_step(os.path.abspath(FLAGS.checkpoint_path))
            print_green(f"Loaded previous checkpoint at step {ckpt_step}.")

    def create_replay_buffer_and_wandb_logger():
        obs_space = env.observation_space
        if FLAGS.remove_xy:
            new_space = copy.deepcopy(obs_space)
            new_shape = list(new_space["state"].shape)
            new_shape[-1] -= 2
            new_space["state"] = gym.spaces.Box(-np.inf, np.inf, new_shape)
            obs_space = new_space
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            obs_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
            include_acc_penalty=True,
            include_act_penalty=True,
            include_force_penalty=True,
        )
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=FLAGS.exp_name,
            debug=FLAGS.debug,
        )
        return replay_buffer, wandb_logger

    # ==================== Learner 模式 ====================
    if FLAGS.learner:
        obs_space = env.observation_space
        if FLAGS.remove_xy:
            new_space = copy.deepcopy(obs_space)
            new_shape = list(new_space["state"].shape)
            new_shape[-1] -= 2
            new_space["state"] = gym.spaces.Box(-np.inf, np.inf, new_shape)
            obs_space = new_space
        
        replay_buffer, wandb_logger = create_replay_buffer_and_wandb_logger()
        demo_buffer = MemoryEfficientReplayBufferDataStore(
            obs_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
            include_acc_penalty=True,
            include_act_penalty=True,
            include_force_penalty=True,
        )

        # 加载 demo 数据
        if FLAGS.demo_path is not None:
            for path in FLAGS.demo_path:
                with open(path, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        transition = convert_image_format(transition)
                        if "infos" in transition:
                            for key in ["grasp_penalty", "act_penalty", "acc_penalty", "force_penalty"]:
                                if key in transition["infos"]:
                                    transition[key] = transition["infos"][key]
                        demo_buffer.insert(transition)
        
        print_green(f"demo buffer size: {len(demo_buffer)}")
        print_green(f"online buffer size: {len(replay_buffer)}")

        # 加载之前的 buffer 数据
        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "buffer")
        ):
            for file in glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        replay_buffer.insert(transition)
            print_green(f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "demo_buffer")
        ):
            for file in glob.glob(os.path.join(FLAGS.checkpoint_path, "demo_buffer/*.pkl")):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        demo_buffer.insert(transition)
            print_green(f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}")

        print_green("starting learner loop")
        learner(
            agent,
            replay_buffer,
            demo_buffer=demo_buffer,
            wandb_logger=wandb_logger,
        )

    # ==================== Actor 模式 ====================
    elif FLAGS.actor:
        data_store = QueuedDataStore(50000)
        intvn_data_store = QueuedDataStore(50000)
        robot = RobotRosInterface(env.config)
        env.set_robot(robot)
        env.robot.reset_robot_force_config()
        
        print_green("starting actor loop")
        start_key_listen_thread()
        actor(
            agent,
            data_store,
            intvn_data_store,
            env,
        )

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)