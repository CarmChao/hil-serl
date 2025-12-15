# train_pytorch.py
"""
训练脚本 - PyTorch 版本
对应原 JAX 版本的 train.py
"""
# train_pytorch.py
"""
训练脚本 - PyTorch 版本
对应原 JAX 版本的 train.py
"""

import glob
import time
import torch
import numpy as np
import tqdm
from absl import app, flags
import os
import sys
import signal
import copy
import pickle as pkl
import threading
from pynput import keyboard
from colorama import Fore, Style

from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from natsort import natsorted
import gymnasium as gym
import cv2

# PyTorch 版本的 Agent
from pytorch_sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.utils.timer_utils import Timer
from ros_robot_env.ros_robot_interface import RobotRosInterface
from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from pytorch_launcher import (
    make_sac_pixel_agent_hybrid_single_arm,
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

# 设备设置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def has_checkpoint_folder(directory):
    if not os.path.exists(directory):
        return False
    items = os.listdir(directory)
    for item in items:
        item_path = os.path.join(directory, item)
        if os.path.isdir(item_path) and item.startswith("checkpoint_"):
            return True
    return False


def remove_xy(observation):
    removed = observation['state'][0][2:]
    observation['state'] = removed[None, :]
    return observation


def convert_image_format(transition):
    """将图像从(C,H,W)格式转换为(H,W,C)格式，并调整尺寸"""
    image_keys = ['wrist', 'wrist2', 'wrist2_depth', 'wrist_depth']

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


##############################################################################
# Checkpoint 函数
##############################################################################

def save_checkpoint(agent: SACAgentHybridSingleArm, path: str, step: int, keep: int = 100):
    """保存 checkpoint"""
    checkpoint_dir = os.path.join(path, f"checkpoint_{step}")
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 保存所有网络状态
    torch.save({
        'actor': agent.actor.state_dict(),
        'critic': agent.critic.state_dict(),
        'grasp_critic': agent.grasp_critic.state_dict(),
        'temperature': agent.temperature.state_dict(),
        'target_critic': agent.target_critic.state_dict(),
        'target_grasp_critic': agent.target_grasp_critic.state_dict(),
        'actor_optimizer': agent.actor_optimizer.state_dict(),
        'critic_optimizer': agent.critic_optimizer.state_dict(),
        'grasp_critic_optimizer': agent.grasp_critic_optimizer.state_dict(),
        'temperature_optimizer': agent.temperature_optimizer.state_dict(),
        'config': agent.config,
        'step': step,
    }, os.path.join(checkpoint_dir, "agent.pt"))
    
    print_green(f"Saved checkpoint at step {step}")
    
    # 清理旧的 checkpoints
    checkpoints = natsorted(glob.glob(os.path.join(path, "checkpoint_*")))
    if len(checkpoints) > keep:
        for ckpt in checkpoints[:-keep]:
            import shutil
            shutil.rmtree(ckpt)


def restore_checkpoint(agent: SACAgentHybridSingleArm, path: str, step: int = None):
    """恢复 checkpoint"""
    if step is not None:
        checkpoint_dir = os.path.join(path, f"checkpoint_{step}")
    else:
        checkpoints = natsorted(glob.glob(os.path.join(path, "checkpoint_*")))
        if not checkpoints:
            return agent, 0
        checkpoint_dir = checkpoints[-1]
    
    ckpt_path = os.path.join(checkpoint_dir, "agent.pt")
    if not os.path.exists(ckpt_path):
        return agent, 0
    
    ckpt = torch.load(ckpt_path, map_location=agent.device)
    
    agent.actor.load_state_dict(ckpt['actor'])
    agent.critic.load_state_dict(ckpt['critic'])
    agent.grasp_critic.load_state_dict(ckpt['grasp_critic'])
    agent.temperature.load_state_dict(ckpt['temperature'])
    agent.target_critic.load_state_dict(ckpt['target_critic'])
    agent.target_grasp_critic.load_state_dict(ckpt['target_grasp_critic'])
    agent.actor_optimizer.load_state_dict(ckpt['actor_optimizer'])
    agent.critic_optimizer.load_state_dict(ckpt['critic_optimizer'])
    agent.grasp_critic_optimizer.load_state_dict(ckpt['grasp_critic_optimizer'])
    agent.temperature_optimizer.load_state_dict(ckpt['temperature_optimizer'])
    
    step = ckpt.get('step', 0)
    print_green(f"Restored checkpoint from step {step}")
    
    return agent, step


def latest_checkpoint_step(path: str) -> int:
    """获取最新 checkpoint 的 step"""
    checkpoints = natsorted(glob.glob(os.path.join(path, "checkpoint_*")))
    if not checkpoints:
        return 0
    latest = checkpoints[-1]
    return int(os.path.basename(latest).split("_")[1])


##############################################################################
# 数据转换函数
##############################################################################

def obs_to_device(obs: dict, device: torch.device) -> dict:
    """将观测转移到设备"""
    result = {}
    for key, value in obs.items():
        if isinstance(value, np.ndarray):
            result[key] = torch.from_numpy(value).float().to(device)
        elif isinstance(value, torch.Tensor):
            result[key] = value.to(device)
        elif isinstance(value, dict):
            result[key] = obs_to_device(value, device)
        else:
            result[key] = value
    return result


def batch_to_device(batch: dict, device: torch.device) -> dict:
    """将 batch 转移到设备"""
    result = {}
    for key, value in batch.items():
        if isinstance(value, np.ndarray):
            result[key] = torch.from_numpy(value).float().to(device)
        elif isinstance(value, torch.Tensor):
            result[key] = value.to(device)
        elif isinstance(value, dict):
            result[key] = batch_to_device(value, device)
        else:
            result[key] = value
    return result


def get_params_for_publish(agent: SACAgentHybridSingleArm) -> dict:
    """获取用于发布的网络参数"""
    return {
        'actor': {k: v.cpu().numpy() for k, v in agent.actor.state_dict().items()},
        'critic': {k: v.cpu().numpy() for k, v in agent.critic.state_dict().items()},
        'grasp_critic': {k: v.cpu().numpy() for k, v in agent.grasp_critic.state_dict().items()},
        'temperature': {k: v.cpu().numpy() for k, v in agent.temperature.state_dict().items()},
    }


def load_params_from_received(agent: SACAgentHybridSingleArm, params: dict):
    """从接收到的参数加载到 agent"""
    def numpy_to_state_dict(numpy_dict, device):
        return {k: torch.from_numpy(v).to(device) for k, v in numpy_dict.items()}
    
    agent.actor.load_state_dict(numpy_to_state_dict(params['actor'], agent.device))
    agent.critic.load_state_dict(numpy_to_state_dict(params['critic'], agent.device))
    agent.grasp_critic.load_state_dict(numpy_to_state_dict(params['grasp_critic'], agent.device))
    agent.temperature.load_state_dict(numpy_to_state_dict(params['temperature'], agent.device))


##############################################################################
# Actor 循环
##############################################################################

def actor(agent, data_store, intvn_data_store, env, config):
    """
    Actor 循环，当 "--actor" 设置为 True 时运行
    """
    global gl_stop_state
    
    if FLAGS.eval_checkpoint_step:
        # 评估模式
        success_counter = 0
        time_list = []

        agent, _ = restore_checkpoint(
            agent,
            os.path.abspath(FLAGS.checkpoint_path),
            step=FLAGS.eval_checkpoint_step,
        )
        print_green(f"Eval ckpt {FLAGS.eval_checkpoint_step}")

        for episode in range(FLAGS.eval_n_trajs):
            while gl_stop_state.value:
                time.sleep(0.5)
            obs, _ = env.reset()
            if FLAGS.remove_xy:
                obs = remove_xy(obs)
            done = False
            start_time = time.time()
            
            while not done:
                actions, _ = agent.sample_actions(
                    observations=obs_to_device(obs, agent.device),
                    argmax=True,
                )
                actions = np.asarray(actions)

                next_obs, reward, done, truncated, info = env.step(actions)
                if FLAGS.remove_xy:
                    next_obs = remove_xy(next_obs)
                obs = next_obs

                if done:
                    if reward:
                        dt = time.time() - start_time
                        time_list.append(dt)
                        env.robot.move_z(-0.01)
                        time.sleep(1.5)
                        print(dt)

                    success_counter += int(reward > 0)
                    env.has_done = False
                    print(reward)
                    print(f"{success_counter}/{episode + 1}")

        print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"average time: {np.mean(time_list)}")
        return

    # 训练模式
    start_step = (
        int(
            os.path.basename(
                natsorted(
                    glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl"))
                )[-1]
            )[12:-4]
        )
        + 1
        if FLAGS.checkpoint_path and has_checkpoint_folder(FLAGS.checkpoint_path)
        else 0
    )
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

    # 参数更新回调
    def update_params(params):
        nonlocal agent
        load_params_from_received(agent, params)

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
            else:
                actions, grasp_q_values = agent.sample_actions(
                    observations=obs_to_device(obs, agent.device),
                    argmax=False,
                )
                actions = np.asarray(actions)
                print('grasp_q_values:', grasp_q_values)
        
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
            
            running_return += reward + info["grasp_penalty"] + info["acc_penalty"] + info["force_penalty"]
            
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
            else:
                print_green("no grasp_penalty")
            if "acc_penalty" in info:
                transition["acc_penalty"] = info["acc_penalty"]
            else:
                print_green("no acc_penalty")
            if "force_penalty" in info:
                transition["force_penalty"] = info["force_penalty"]
            else:
                print_green("no force_penalty")
            if "act_penalty" in info:
                transition["act_penalty"] = info["act_penalty"]
            else:
                print_green("no act_penalty")
            
            data_store.insert(transition)
            transitions.append(copy.deepcopy(transition))
            
            if already_intervened:
                intvn_data_store.insert(transition)
                demo_transitions.append(copy.deepcopy(transition))

            obs = next_obs
            
            if done or truncated:
                info["episode"]["intervention_count"] = intervention_count
                info["episode"]["intervention_steps"] = intervention_steps
                stats = {"environment": info}
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                print_green("update client")
                res = client.update()
                print_green(f"finish update client, res {res}")
                obs, _ = env.reset()
                if FLAGS.remove_xy:
                    obs = remove_xy(obs)
        
        flag_render = False
        if flag_render:
            env.render()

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
            with open(
                os.path.join(demo_buffer_path, f"transitions_{step}.pkl"), "wb"
            ) as f:
                pkl.dump(demo_transitions, f)
                demo_transitions = []

        timer.tock("total")

        if step % config.log_period == 0:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)


##############################################################################
# Learner 循环
##############################################################################

def learner(agent, replay_buffer, demo_buffer, config, wandb_logger=None):
    """
    Learner 循环，当 "--learner" 设置为 True 时运行
    """
    start_step = (
        latest_checkpoint_step(os.path.abspath(FLAGS.checkpoint_path)) + 1
        if FLAGS.checkpoint_path and has_checkpoint_folder(FLAGS.checkpoint_path)
        else 0
    )
    step = start_step
    print("run before callback")

    def stats_callback(type: str, payload: dict) -> dict:
        """服务器收到统计请求时的回调"""
        assert type == "send-stats", f"Invalid request type: {type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}

    # 创建服务器
    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.start(threaded=True)

    # 等待 replay_buffer 填充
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

    # 发送初始网络给 actor
    server.publish_network(get_params_for_publish(agent))
    print_green("sent initial network to actor")

    # 创建数据迭代器
    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size,
            "pack_obs_and_next_obs": True,
        },
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
    )

    timer = Timer()

    train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
    train_networks_to_update = frozenset(
        {"critic", "grasp_critic", "actor", "temperature"}
    )
    
    print_green(f"buffer size before step {len(replay_buffer)}")
    
    global gl_stop_state
    for step in tqdm.tqdm(
        range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
    ):
        while gl_stop_state.value and gl_stop_learner:
            time.sleep(0.5)
        
        # 运行 n-1 次 critic 更新和 1 次 critic + actor 更新
        for critic_step in range(config.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = next(replay_iterator)
                batch = batch_to_device(batch, agent.device)

            with timer.context("train_critics"):
                agent, critics_info = agent.update(
                    batch,
                    networks_to_update=train_critic_networks_to_update,
                )

        with timer.context("train"):
            batch = next(replay_iterator)
            batch = batch_to_device(batch, agent.device)
            agent, update_info = agent.update(
                batch,
                networks_to_update=train_networks_to_update,
            )
        
        # 发布更新后的网络
        if step > 0 and step % config.steps_per_update == 0:
            torch.cuda.synchronize()  # 等待 GPU 操作完成
            server.publish_network(get_params_for_publish(agent))

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        if (
            step > 0
            and config.checkpoint_period
            and step % config.checkpoint_period == 0
        ):
            save_checkpoint(
                agent,
                os.path.abspath(FLAGS.checkpoint_path),
                step=step,
                keep=100,
            )


##############################################################################
# 共享状态管理
##############################################################################

import posix_ipc
import mmap
import ctypes

SHM_NAME = "/shared_state"
SEM_NAME = "/pause_state"


def init_shared_state():
    """初始化共享内存和信号量"""
    shm = posix_ipc.SharedMemory(SHM_NAME, flags=posix_ipc.O_CREAT, size=ctypes.sizeof(ctypes.c_bool))
    shared_data = mmap.mmap(shm.fd, shm.size)
    os.close(shm.fd)
    sem = posix_ipc.Semaphore(SEM_NAME, flags=posix_ipc.O_CREAT, initial_value=1)
    return shared_data, sem


def cleanup_shared_state(shared_data, sem):
    """清理资源"""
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
    global gl_stop_state, gl_sem, gl_listener_thread

    def on_press(key):
        global gl_stop_state, gl_sem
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
        except AttributeError:
            pass

    def start_keyboard_listener():
        with keyboard.Listener(on_press=on_press) as listener:
            listener.join()

    gl_listener_thread = threading.Thread(
        target=start_keyboard_listener, daemon=True
    )
    gl_listener_thread.start()


def handler(sig, frame):
    global gl_stop_state, gl_sem, shared_data
    gl_stop_state = False
    cleanup_shared_state(shared_data, gl_sem)
    sys.exit(0)


##############################################################################
# 主函数
##############################################################################

def main(_):
    signal.signal(signal.SIGINT, handler)
    global gl_stop_state, gl_sem, shared_data
    shared_data, gl_sem = init_shared_state()
    gl_stop_state = ctypes.c_bool.from_buffer(shared_data)

    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()

    # 设置随机种子
    torch.manual_seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(FLAGS.seed)

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=True,
    )
    robot = RobotRosInterface(env.config)
    env.set_robot(robot)
    env.robot.reset_robot_force_config()
    env = RecordEpisodeStatistics(env)
    print(f"env observe space {env.observation_space}")
    print(f"env action space {env.action_space}")

    if (
        config.setup_mode == "single-arm-fixed-gripper"
        or config.setup_mode == "dual-arm-fixed-gripper"
    ):
        raise NotImplementedError("Only single-arm-learned-gripper is implemented in PyTorch version")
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
            device=str(DEVICE),
        )
        include_grasp_penalty = True
    elif config.setup_mode == "dual-arm-learned-gripper":
        raise NotImplementedError("dual-arm-learned-gripper is not implemented in PyTorch version yet")
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")

    # 加载 checkpoint
    if FLAGS.checkpoint_path is not None and has_checkpoint_folder(FLAGS.checkpoint_path):
        input("Checkpoint path already exists. Press Enter to resume training.")
        agent, ckpt_step = restore_checkpoint(
            agent,
            os.path.abspath(FLAGS.checkpoint_path),
        )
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

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "buffer")
        ):
            for file in glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        replay_buffer.insert(transition)
            print_green(
                f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}"
            )

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "demo_buffer")
        ):
            for file in glob.glob(
                os.path.join(FLAGS.checkpoint_path, "demo_buffer/*.pkl")
            ):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        demo_buffer.insert(transition)
            print_green(
                f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}"
            )

        print_green("starting learner loop")
        learner(
            agent,
            replay_buffer,
            demo_buffer=demo_buffer,
            config=config,
            wandb_logger=wandb_logger,
        )

    elif FLAGS.actor:
        data_store = QueuedDataStore(50000)
        intvn_data_store = QueuedDataStore(50000)

        print_green("starting actor loop")
        start_key_listen_thread()
        actor(
            agent,
            data_store,
            intvn_data_store,
            env,
            config,
        )

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)
import glob
import time
import torch
import numpy as np
import tqdm
from absl import app, flags
import os
import sys
import signal
import copy
import pickle as pkl
import threading
from pynput import keyboard
from colorama import Fore, Style

from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from natsort import natsorted
import gymnasium as gym
import cv2

# PyTorch 版本的 Agent
from pytorch_sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.utils.timer_utils import Timer
from ros_robot_env.ros_robot_interface import RobotRosInterface
from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from pytorch_launcher import (
    make_sac_pixel_agent_hybrid_single_arm,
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

# 设备设置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def has_checkpoint_folder(directory):
    if not os.path.exists(directory):
        return False
    items = os.listdir(directory)
    for item in items:
        item_path = os.path.join(directory, item)
        if os.path.isdir(item_path) and item.startswith("checkpoint_"):
            return True
    return False


def remove_xy(observation):
    removed = observation['state'][0][2:]
    observation['state'] = removed[None, :]
    return observation


def convert_image_format(transition):
    """将图像从(C,H,W)格式转换为(H,W,C)格式，并调整尺寸"""
    image_keys = ['wrist', 'wrist2', 'wrist2_depth', 'wrist_depth']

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


##############################################################################
# Checkpoint 函数
##############################################################################

def save_checkpoint(agent: SACAgentHybridSingleArm, path: str, step: int, keep: int = 100):
    """保存 checkpoint"""
    checkpoint_dir = os.path.join(path, f"checkpoint_{step}")
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 保存所有网络状态
    torch.save({
        'actor': agent.actor.state_dict(),
        'critic': agent.critic.state_dict(),
        'grasp_critic': agent.grasp_critic.state_dict(),
        'temperature': agent.temperature.state_dict(),
        'target_critic': agent.target_critic.state_dict(),
        'target_grasp_critic': agent.target_grasp_critic.state_dict(),
        'actor_optimizer': agent.actor_optimizer.state_dict(),
        'critic_optimizer': agent.critic_optimizer.state_dict(),
        'grasp_critic_optimizer': agent.grasp_critic_optimizer.state_dict(),
        'temperature_optimizer': agent.temperature_optimizer.state_dict(),
        'config': agent.config,
        'step': step,
    }, os.path.join(checkpoint_dir, "agent.pt"))
    
    print_green(f"Saved checkpoint at step {step}")
    
    # 清理旧的 checkpoints
    checkpoints = natsorted(glob.glob(os.path.join(path, "checkpoint_*")))
    if len(checkpoints) > keep:
        for ckpt in checkpoints[:-keep]:
            import shutil
            shutil.rmtree(ckpt)


def restore_checkpoint(agent: SACAgentHybridSingleArm, path: str, step: int = None):
    """恢复 checkpoint"""
    if step is not None:
        checkpoint_dir = os.path.join(path, f"checkpoint_{step}")
    else:
        checkpoints = natsorted(glob.glob(os.path.join(path, "checkpoint_*")))
        if not checkpoints:
            return agent, 0
        checkpoint_dir = checkpoints[-1]
    
    ckpt_path = os.path.join(checkpoint_dir, "agent.pt")
    if not os.path.exists(ckpt_path):
        return agent, 0
    
    ckpt = torch.load(ckpt_path, map_location=agent.device)
    
    agent.actor.load_state_dict(ckpt['actor'])
    agent.critic.load_state_dict(ckpt['critic'])
    agent.grasp_critic.load_state_dict(ckpt['grasp_critic'])
    agent.temperature.load_state_dict(ckpt['temperature'])
    agent.target_critic.load_state_dict(ckpt['target_critic'])
    agent.target_grasp_critic.load_state_dict(ckpt['target_grasp_critic'])
    agent.actor_optimizer.load_state_dict(ckpt['actor_optimizer'])
    agent.critic_optimizer.load_state_dict(ckpt['critic_optimizer'])
    agent.grasp_critic_optimizer.load_state_dict(ckpt['grasp_critic_optimizer'])
    agent.temperature_optimizer.load_state_dict(ckpt['temperature_optimizer'])
    
    step = ckpt.get('step', 0)
    print_green(f"Restored checkpoint from step {step}")
    
    return agent, step


def latest_checkpoint_step(path: str) -> int:
    """获取最新 checkpoint 的 step"""
    checkpoints = natsorted(glob.glob(os.path.join(path, "checkpoint_*")))
    if not checkpoints:
        return 0
    latest = checkpoints[-1]
    return int(os.path.basename(latest).split("_")[1])


##############################################################################
# 数据转换函数
##############################################################################

def obs_to_device(obs: dict, device: torch.device) -> dict:
    """将观测转移到设备"""
    result = {}
    for key, value in obs.items():
        if isinstance(value, np.ndarray):
            result[key] = torch.from_numpy(value).float().to(device)
        elif isinstance(value, torch.Tensor):
            result[key] = value.to(device)
        elif isinstance(value, dict):
            result[key] = obs_to_device(value, device)
        else:
            result[key] = value
    return result


def batch_to_device(batch: dict, device: torch.device) -> dict:
    """将 batch 转移到设备"""
    result = {}
    for key, value in batch.items():
        if isinstance(value, np.ndarray):
            result[key] = torch.from_numpy(value).float().to(device)
        elif isinstance(value, torch.Tensor):
            result[key] = value.to(device)
        elif isinstance(value, dict):
            result[key] = batch_to_device(value, device)
        else:
            result[key] = value
    return result


def get_params_for_publish(agent: SACAgentHybridSingleArm) -> dict:
    """获取用于发布的网络参数"""
    return {
        'actor': {k: v.cpu().numpy() for k, v in agent.actor.state_dict().items()},
        'critic': {k: v.cpu().numpy() for k, v in agent.critic.state_dict().items()},
        'grasp_critic': {k: v.cpu().numpy() for k, v in agent.grasp_critic.state_dict().items()},
        'temperature': {k: v.cpu().numpy() for k, v in agent.temperature.state_dict().items()},
    }


def load_params_from_received(agent: SACAgentHybridSingleArm, params: dict):
    """从接收到的参数加载到 agent"""
    def numpy_to_state_dict(numpy_dict, device):
        return {k: torch.from_numpy(v).to(device) for k, v in numpy_dict.items()}
    
    agent.actor.load_state_dict(numpy_to_state_dict(params['actor'], agent.device))
    agent.critic.load_state_dict(numpy_to_state_dict(params['critic'], agent.device))
    agent.grasp_critic.load_state_dict(numpy_to_state_dict(params['grasp_critic'], agent.device))
    agent.temperature.load_state_dict(numpy_to_state_dict(params['temperature'], agent.device))


##############################################################################
# Actor 循环
##############################################################################

def actor(agent, data_store, intvn_data_store, env, config):
    """
    Actor 循环，当 "--actor" 设置为 True 时运行
    """
    global gl_stop_state
    
    if FLAGS.eval_checkpoint_step:
        # 评估模式
        success_counter = 0
        time_list = []

        agent, _ = restore_checkpoint(
            agent,
            os.path.abspath(FLAGS.checkpoint_path),
            step=FLAGS.eval_checkpoint_step,
        )
        print_green(f"Eval ckpt {FLAGS.eval_checkpoint_step}")

        for episode in range(FLAGS.eval_n_trajs):
            while gl_stop_state.value:
                time.sleep(0.5)
            obs, _ = env.reset()
            if FLAGS.remove_xy:
                obs = remove_xy(obs)
            done = False
            start_time = time.time()
            
            while not done:
                actions, _ = agent.sample_actions(
                    observations=obs_to_device(obs, agent.device),
                    argmax=True,
                )
                actions = np.asarray(actions)

                next_obs, reward, done, truncated, info = env.step(actions)
                if FLAGS.remove_xy:
                    next_obs = remove_xy(next_obs)
                obs = next_obs

                if done:
                    if reward:
                        dt = time.time() - start_time
                        time_list.append(dt)
                        env.robot.move_z(-0.01)
                        time.sleep(1.5)
                        print(dt)

                    success_counter += int(reward > 0)
                    env.has_done = False
                    print(reward)
                    print(f"{success_counter}/{episode + 1}")

        print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"average time: {np.mean(time_list)}")
        return

    # 训练模式
    start_step = (
        int(
            os.path.basename(
                natsorted(
                    glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl"))
                )[-1]
            )[12:-4]
        )
        + 1
        if FLAGS.checkpoint_path and has_checkpoint_folder(FLAGS.checkpoint_path)
        else 0
    )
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

    # 参数更新回调
    def update_params(params):
        nonlocal agent
        load_params_from_received(agent, params)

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
            else:
                actions, grasp_q_values = agent.sample_actions(
                    observations=obs_to_device(obs, agent.device),
                    argmax=False,
                )
                actions = np.asarray(actions)
                print('grasp_q_values:', grasp_q_values)
        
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
            
            running_return += reward + info["grasp_penalty"] + info["acc_penalty"] + info["force_penalty"]
            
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
            else:
                print_green("no grasp_penalty")
            if "acc_penalty" in info:
                transition["acc_penalty"] = info["acc_penalty"]
            else:
                print_green("no acc_penalty")
            if "force_penalty" in info:
                transition["force_penalty"] = info["force_penalty"]
            else:
                print_green("no force_penalty")
            if "act_penalty" in info:
                transition["act_penalty"] = info["act_penalty"]
            else:
                print_green("no act_penalty")
            
            data_store.insert(transition)
            transitions.append(copy.deepcopy(transition))
            
            if already_intervened:
                intvn_data_store.insert(transition)
                demo_transitions.append(copy.deepcopy(transition))

            obs = next_obs
            
            if done or truncated:
                info["episode"]["intervention_count"] = intervention_count
                info["episode"]["intervention_steps"] = intervention_steps
                stats = {"environment": info}
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                print_green("update client")
                res = client.update()
                print_green(f"finish update client, res {res}")
                obs, _ = env.reset()
                if FLAGS.remove_xy:
                    obs = remove_xy(obs)
        
        flag_render = False
        if flag_render:
            env.render()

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
            with open(
                os.path.join(demo_buffer_path, f"transitions_{step}.pkl"), "wb"
            ) as f:
                pkl.dump(demo_transitions, f)
                demo_transitions = []

        timer.tock("total")

        if step % config.log_period == 0:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)


##############################################################################
# Learner 循环
##############################################################################

def learner(agent, replay_buffer, demo_buffer, config, wandb_logger=None):
    """
    Learner 循环，当 "--learner" 设置为 True 时运行
    """
    start_step = (
        latest_checkpoint_step(os.path.abspath(FLAGS.checkpoint_path)) + 1
        if FLAGS.checkpoint_path and has_checkpoint_folder(FLAGS.checkpoint_path)
        else 0
    )
    step = start_step
    print("run before callback")

    def stats_callback(type: str, payload: dict) -> dict:
        """服务器收到统计请求时的回调"""
        assert type == "send-stats", f"Invalid request type: {type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}

    # 创建服务器
    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.start(threaded=True)

    # 等待 replay_buffer 填充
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

    # 发送初始网络给 actor
    server.publish_network(get_params_for_publish(agent))
    print_green("sent initial network to actor")

    # 创建数据迭代器
    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size,
            "pack_obs_and_next_obs": True,
        },
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
    )

    timer = Timer()

    train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
    train_networks_to_update = frozenset(
        {"critic", "grasp_critic", "actor", "temperature"}
    )
    
    print_green(f"buffer size before step {len(replay_buffer)}")
    
    global gl_stop_state
    for step in tqdm.tqdm(
        range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
    ):
        while gl_stop_state.value and gl_stop_learner:
            time.sleep(0.5)
        
        # 运行 n-1 次 critic 更新和 1 次 critic + actor 更新
        for critic_step in range(config.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = next(replay_iterator)
                batch = batch_to_device(batch, agent.device)

            with timer.context("train_critics"):
                agent, critics_info = agent.update(
                    batch,
                    networks_to_update=train_critic_networks_to_update,
                )

        with timer.context("train"):
            batch = next(replay_iterator)
            batch = batch_to_device(batch, agent.device)
            agent, update_info = agent.update(
                batch,
                networks_to_update=train_networks_to_update,
            )
        
        # 发布更新后的网络
        if step > 0 and step % config.steps_per_update == 0:
            torch.cuda.synchronize()  # 等待 GPU 操作完成
            server.publish_network(get_params_for_publish(agent))

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        if (
            step > 0
            and config.checkpoint_period
            and step % config.checkpoint_period == 0
        ):
            save_checkpoint(
                agent,
                os.path.abspath(FLAGS.checkpoint_path),
                step=step,
                keep=100,
            )


##############################################################################
# 共享状态管理
##############################################################################

import posix_ipc
import mmap
import ctypes

SHM_NAME = "/shared_state"
SEM_NAME = "/pause_state"


def init_shared_state():
    """初始化共享内存和信号量"""
    shm = posix_ipc.SharedMemory(SHM_NAME, flags=posix_ipc.O_CREAT, size=ctypes.sizeof(ctypes.c_bool))
    shared_data = mmap.mmap(shm.fd, shm.size)
    os.close(shm.fd)
    sem = posix_ipc.Semaphore(SEM_NAME, flags=posix_ipc.O_CREAT, initial_value=1)
    return shared_data, sem


def cleanup_shared_state(shared_data, sem):
    """清理资源"""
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
    global gl_stop_state, gl_sem, gl_listener_thread

    def on_press(key):
        global gl_stop_state, gl_sem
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
        except AttributeError:
            pass

    def start_keyboard_listener():
        with keyboard.Listener(on_press=on_press) as listener:
            listener.join()

    gl_listener_thread = threading.Thread(
        target=start_keyboard_listener, daemon=True
    )
    gl_listener_thread.start()


def handler(sig, frame):
    global gl_stop_state, gl_sem, shared_data
    gl_stop_state = False
    cleanup_shared_state(shared_data, gl_sem)
    sys.exit(0)


##############################################################################
# 主函数
##############################################################################

def main(_):
    signal.signal(signal.SIGINT, handler)
    global gl_stop_state, gl_sem, shared_data
    shared_data, gl_sem = init_shared_state()
    gl_stop_state = ctypes.c_bool.from_buffer(shared_data)

    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()

    # 设置随机种子
    torch.manual_seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(FLAGS.seed)

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=True,
    )
    robot = RobotRosInterface(env.config)
    env.set_robot(robot)
    env.robot.reset_robot_force_config()
    env = RecordEpisodeStatistics(env)
    print(f"env observe space {env.observation_space}")
    print(f"env action space {env.action_space}")

    if (
        config.setup_mode == "single-arm-fixed-gripper"
        or config.setup_mode == "dual-arm-fixed-gripper"
    ):
        raise NotImplementedError("Only single-arm-learned-gripper is implemented in PyTorch version")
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
            device=str(DEVICE),
        )
        include_grasp_penalty = True
    elif config.setup_mode == "dual-arm-learned-gripper":
        raise NotImplementedError("dual-arm-learned-gripper is not implemented in PyTorch version yet")
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")

    # 加载 checkpoint
    if FLAGS.checkpoint_path is not None and has_checkpoint_folder(FLAGS.checkpoint_path):
        input("Checkpoint path already exists. Press Enter to resume training.")
        agent, ckpt_step = restore_checkpoint(
            agent,
            os.path.abspath(FLAGS.checkpoint_path),
        )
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

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "buffer")
        ):
            for file in glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        replay_buffer.insert(transition)
            print_green(
                f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}"
            )

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "demo_buffer")
        ):
            for file in glob.glob(
                os.path.join(FLAGS.checkpoint_path, "demo_buffer/*.pkl")
            ):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        demo_buffer.insert(transition)
            print_green(
                f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}"
            )

        print_green("starting learner loop")
        learner(
            agent,
            replay_buffer,
            demo_buffer=demo_buffer,
            config=config,
            wandb_logger=wandb_logger,
        )

    elif FLAGS.actor:
        data_store = QueuedDataStore(50000)
        intvn_data_store = QueuedDataStore(50000)

        print_green("starting actor loop")
        start_key_listen_thread()
        actor(
            agent,
            data_store,
            intvn_data_store,
            env,
            config,
        )

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)