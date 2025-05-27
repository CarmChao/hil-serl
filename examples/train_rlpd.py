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
from torch.distributions import Normal
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from natsort import natsorted

from serl_launcher.agents.continuous.sac_hybrid_single_torch import SACAgentHybridSingleArm
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from serl_launcher.utils.launcher import (
    make_sac_pixel_agent_hybrid_single_arm,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_integer("eval_checkpoint_step", 0, "Step to evaluate the checkpoint.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_boolean("save_video", False, "Save video.")
flags.DEFINE_boolean("debug", False, "Debug mode.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def to_device(data, device):
    if isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return [to_device(i, device) for i in data]
    elif torch.is_tensor(data):
        return data.to(device)
    else:
        return torch.from_numpy(data).to(device)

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

def actor(agent, data_store, intvn_data_store, env):
    """Actor loop implementation in PyTorch"""
    global gl_stop_state

    if FLAGS.eval_checkpoint_step:
        success_counter = 0
        time_list = []

        #TODO: fix param load.
        checkpoint = torch.load(os.path.join(FLAGS.checkpoint_path, f"checkpoint_{FLAGS.eval_checkpoint_step}.pt"))
        agent.load_state_dict(checkpoint['agent_state_dict'], checkpoint['optimizer_state_dict'])
        torch.set_rng_state(checkpoint['torch_rng_state'])
        torch.cuda.set_rng_state(checkpoint['cuda_rng_state'])
        np.random.set_state(checkpoint['numpy_rng_state'])
        random.setstate(checkpoint['python_rng_state'])
        print_green(f"Eval ckpt {FLAGS.eval_checkpoint_step}")

        for episode in range(FLAGS.eval_n_trajs):
            while gl_stop_state.value:
                time.sleep(0.5)
            obs, _ = env.reset()
            done = False
            start_time = time.time()
            while not done:
                actions = agent.sample_actions(to_device(obs, device), argmax=False)
                actions = np.asarray(actions.cpu())
                next_obs, reward, done, truncated, info = env.step(actions)
                obs = next_obs

                if done:
                    if reward:
                        dt = time.time() - start_time
                        time_list.append(dt)
                        print(dt)
                    success_counter += reward
                    env.has_done = False
                    print(reward)
                    print(f"{success_counter}/{episode + 1}")

        print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"average time: {np.mean(time_list)}")
        return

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

    def update_params(params):
        nonlocal agent
        agent.load_state_dict(params)

    client.recv_network_callback(update_params)

    transitions = []
    demo_transitions = []
    obs, _ = env.reset()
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
                actions = agent.sample_actions(observations=to_device(obs, device), argmax=False)
                actions = np.asarray(actions.cpu())

        with timer.context("step_env"):
            next_obs, reward, done, truncated, info = env.step(actions)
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

            running_return += reward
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

        if step > 0 and config.buffer_period > 0 and step % config.buffer_period == 0:
            buffer_path = os.path.join(FLAGS.checkpoint_path, "buffer")
            demo_buffer_path = os.path.join(FLAGS.checkpoint_path, "demo_buffer")
            os.makedirs(buffer_path, exist_ok=True)
            os.makedirs(demo_buffer_path, exist_ok=True)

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

def learner(agent, replay_buffer, demo_buffer, wandb_logger=None):
    """Learner loop implementation in PyTorch"""
    global gl_stop_state

    start_step = 0
    if FLAGS.checkpoint_path and has_checkpoint_folder(FLAGS.checkpoint_path):
        checkpoint_files = glob.glob(os.path.join(FLAGS.checkpoint_path, "checkpoint_*.pt"))
        if checkpoint_files:
            latest_checkpoint = natsorted(checkpoint_files)[-1]
            checkpoint = torch.load(latest_checkpoint)
            start_step = checkpoint['step'] + 1
            agent.load_state_dict(checkpoint['agent_state_dict'], checkpoint['optimizer_state_dict'])
            torch.set_rng_state(checkpoint['torch_rng_state'])
            torch.cuda.set_rng_state(checkpoint['cuda_rng_state'])
            np.random.set_state(checkpoint['numpy_rng_state'])
            random.setstate(checkpoint['python_rng_state'])

    print("run before callback")

    def stats_callback(type: str, payload: dict) -> dict:
        assert type == "send-stats", f"Invalid request type: {type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=start_step)
        return {}

    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.start(threaded=True)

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

    agent_net = agent.state_dict()
    server.publish_network(agent_net)
    print_green("sent initial network to actor")

    # 50/50 sampling from RLPD, half from demo and half from online experience
    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=device,
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=device,
    )

    timer = Timer()
    train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
    train_networks_to_update = frozenset(
        {"critic", "grasp_critic", "actor", "temperature"}
    )
    for step in tqdm.tqdm(
        range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
    ):
        while gl_stop_state.value and gl_stop_learner:
            time.sleep(0.5)

        for critic_step in range(config.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = next(replay_iterator)
                #demo_batch = next(demo_iterator)
                #batch = concat_batches(batch, demo_batch, axis=0)

            with timer.context("train_critics"):
                batch = to_device(batch, device)
                critics_info = agent.update(
                    batch,
                    networks_to_update=train_critic_networks_to_update,
                )
                #print("after update critic")

        with timer.context("train"):
            batch = next(replay_iterator)
            #demo_batch = next(demo_iterator)
            #batch = concat_batches(batch, demo_batch, axis=0)
            print(f"train actor batch, network {train_networks_to_update}")
            batch = to_device(batch, device)
            update_info = agent.update(
                batch=batch,
                networks_to_update=train_networks_to_update,
            )

        # 定期发布更新后的网络参数
        if step > 0 and step % config.steps_per_update == 0:
            server.publish_network(agent.state_dict())

        # 记录日志
        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        # 保存检查点
        if step > 0 and config.checkpoint_period and step % config.checkpoint_period == 0:
            checkpoint = {
                'step': step,
                'agent_state_dict': agent.state_dict(),
                'optimizer_state_dict': agent.actor_optimizer.state_dict(),
                'torch_rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state(),
                'numpy_rng_state': np.random.get_state(),
                'python_rng_state': random.getstate()
            }
            torch.save(checkpoint, os.path.join(FLAGS.checkpoint_path, f"checkpoint_{step}.pt"))

##############################################################################

import posix_ipc
import mmap
import ctypes

# 定义共享内存和信号量名称（需唯一）
SHM_NAME = "/shared_state"
SEM_NAME = "/pause_state"

def init_shared_state():
    """初始化共享内存和信号量"""
    # 创建共享内存（存储一个布尔值）
    shm = posix_ipc.SharedMemory(SHM_NAME, flags=posix_ipc.O_CREAT, size=ctypes.sizeof(ctypes.c_bool))
    # 映射共享内存
    shared_data = mmap.mmap(shm.fd, shm.size)
    os.close(shm.fd)  # 关闭文件描述符，mmap仍有效

    # 初始化信号量（初始值为1，表示未锁定）
    sem = posix_ipc.Semaphore(SEM_NAME, flags=posix_ipc.O_CREAT, initial_value=1)
    return shared_data, sem

def cleanup_shared_state(shared_data, sem):
    """清理资源"""
    try:
        # 尝试关闭资源
        shared_data.close()
        sem.close()
    finally:
        try:
            posix_ipc.unlink_shared_memory(SHM_NAME)
            posix_ipc.unlink_semaphore(SEM_NAME)
        except posix_ipc.ExistentialError:
            pass  # 忽略已释放的错误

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
                pass
                #gl_sem.acquire()
                #if gl_stop_state.value:
                #    print(Fore.GREEN + "Resume training" + Style.RESET_ALL)
                #    gl_stop_state.value = False
                #else:
                #    print(Fore.RED + "Stop training" + Style.RESET_ALL)
                #    gl_stop_state.value = True
                #gl_sem.release()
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


def main(_):
    signal.signal(signal.SIGINT, handler)
    global gl_stop_state, gl_sem, shared_data
    shared_data, gl_sem = init_shared_state()
    gl_stop_state = ctypes.c_bool.from_buffer(shared_data)

    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()

    torch.manual_seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=False,
    )
    env = RecordEpisodeStatistics(env)

    if config.setup_mode == "single-arm-learned-gripper":
        agent: SACAgentHybridSingleArm = make_sac_pixel_agent_hybrid_single_arm(
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")
        return

    if FLAGS.checkpoint_path is not None and has_checkpoint_folder(FLAGS.checkpoint_path):
        input("Checkpoint path already exists. Press Enter to resume training.")
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
        )
        agent = agent.replace(state=ckpt)
        ckpt_number = os.path.basename(
            checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
        )[11:]
        print_green(f"Loaded previous checkpoint at step {ckpt_number}.")

    #TODO: put model to gpu like flax?
    if FLAGS.learner:
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=getattr(config, 'image_keys', []),
            include_grasp_penalty=include_grasp_penalty,
        )
        demo_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=getattr(config, 'image_keys', []),
            include_grasp_penalty=include_grasp_penalty,
        )
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=FLAGS.exp_name,
            debug=FLAGS.debug,
        )

        if FLAGS.demo_path is not None:
            for path in FLAGS.demo_path:
                with open(path, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        if "infos" in transition and "grasp_penalty" in transition["infos"]:
                            transition["grasp_penalty"] = transition["infos"]["grasp_penalty"]
                        demo_buffer.insert(transition)

        print_green(f"demo buffer size: {len(demo_buffer)}")
        print_green(f"online buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(os.path.join(FLAGS.checkpoint_path, "buffer")):
            for file in glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        replay_buffer.insert(transition)

        print_green("starting learner loop")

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
        learner(agent, replay_buffer, demo_buffer=demo_buffer, wandb_logger=wandb_logger)


    elif FLAGS.actor:
        data_store = QueuedDataStore(50000)
        intvn_data_store = QueuedDataStore(50000)

        print_green("starting actor loop")
        start_key_listen_thread()
        actor(agent, data_store, intvn_data_store, env)

    else:
        raise NotImplementedError("Must be either a learner or an actor")

if __name__ == "__main__":
    app.run(main)
