#!/usr/bin/env python3
import os

os.environ["ORBAX_FORCE_SYNC"] = "1"

import glob
import time
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
import flax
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

from serl_launcher.agents.continuous.lerobot_sac_agent import SACAgent
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches
from ros_robot_env.ros_robot_interface import RobotRosInterface
from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore
from orbax.checkpoint import Checkpointer, PyTreeCheckpointHandler

from serl_launcher.utils.launcher import (
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.utils.lerobot_launcher import make_sac_pixel_agent
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from experiments.mappings import CONFIG_MAPPING

from lerobot.configs import parser

from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    load_training_state as utils_load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)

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

flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging

flax.config.update("flax_use_orbax_checkpointing", False)

gl_save_checkpoint = False


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def has_checkpoint_folder(directory):
    if not os.path.exists(directory):
        return False
    # 获取目录下的所有文件和文件夹
    items = os.listdir(directory)

    # 遍历所有项，检查是否存在以 "checkpoint_" 开头的文件夹
    for item in items:
        item_path = os.path.join(directory, item)
        if os.path.exists(item_path) and item.startswith("checkpoint_"):
            return True
    return False


def convert_image_format(transition):
    """将图像从(C,H,W)格式转换为(H,W,C)格式，并调整尺寸"""
    image_keys = ["wrist", "wrist2", "wrist2_depth", "wrist_depth"]

    for key in ["observations", "next_observations"]:
        if key in transition:
            obs = transition[key]
            for img_key in image_keys:
                if img_key in obs:
                    img = obs[img_key]
                    # 检查是否需要转换格式
                    if len(img.shape) == 4 and img.shape[1] == 3:  # (1, 3, H, W)
                        # 去掉batch维度并转换为channel-last
                        img = img[0]  # (3, H, W)
                        img = np.transpose(img, (1, 2, 0))  # (H, W, 3)
                        img = cv2.resize(img, (128, 128))  # 调整到期望尺寸
                        obs[img_key] = img
                    elif len(img.shape) == 3 and img.shape[0] == 3:  # (3, H, W)
                        # 转换为channel-last
                        img = np.transpose(img, (1, 2, 0))  # (H, W, 3)
                        img = cv2.resize(img, (128, 128))  # 调整到期望尺寸
                        obs[img_key] = img
    return transition


def save_training_checkpoint(
    cfg: TrainRLServerPipelineConfig,
    optimization_step: int,
    online_steps: int,
    interaction_message: dict | None,
    policy: nn.Module,
    optimizers: dict[str, Optimizer],
    replay_buffer: ReplayBuffer,
    offline_replay_buffer: ReplayBuffer | None = None,
    dataset_repo_id: str | None = None,
    fps: int = 30,
) -> None:
    """
    Save training checkpoint and associated data.

    This function performs the following steps:
    1. Creates a checkpoint directory with the current optimization step
    2. Saves the policy model, configuration, and optimizer states
    3. Saves the current interaction step for resuming training
    4. Updates the "last" checkpoint symlink to point to this checkpoint
    5. Saves the replay buffer as a dataset for later use
    6. If an offline replay buffer exists, saves it as a separate dataset

    Args:
        cfg: Training configuration
        optimization_step: Current optimization step
        online_steps: Total number of online steps
        interaction_message: Dictionary containing interaction information
        policy: Policy model to save
        optimizers: Dictionary of optimizers
        replay_buffer: Replay buffer to save as dataset
        offline_replay_buffer: Optional offline replay buffer to save
        dataset_repo_id: Repository ID for dataset
        fps: Frames per second for dataset
    """
    logging.info(f"Checkpoint policy after step {optimization_step}")
    _num_digits = max(6, len(str(online_steps)))
    interaction_step = interaction_message["Interaction step"] if interaction_message is not None else 0

    # Create checkpoint directory
    checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, online_steps, optimization_step)

    # Save checkpoint
    save_checkpoint(
        checkpoint_dir=checkpoint_dir,
        step=optimization_step,
        cfg=cfg,
        policy=policy,
        optimizer=optimizers,
        scheduler=None,
    )

    # Save interaction step manually
    training_state_dir = os.path.join(checkpoint_dir, TRAINING_STATE_DIR)
    os.makedirs(training_state_dir, exist_ok=True)
    training_state = {"step": optimization_step, "interaction_step": interaction_step}
    torch.save(training_state, os.path.join(training_state_dir, "training_state.pt"))

    # Update the "last" symlink
    update_last_checkpoint(checkpoint_dir)

    # TODO : temporary save replay buffer here, remove later when on the robot
    # We want to control this with the keyboard inputs
    dataset_dir = os.path.join(cfg.output_dir, "dataset")
    if os.path.exists(dataset_dir) and os.path.isdir(dataset_dir):
        shutil.rmtree(dataset_dir)

    # Save dataset
    # NOTE: Handle the case where the dataset repo id is not specified in the config
    # eg. RL training without demonstrations data
    repo_id_buffer_save = cfg.env.task if dataset_repo_id is None else dataset_repo_id
    replay_buffer.to_lerobot_dataset(repo_id=repo_id_buffer_save, fps=fps, root=dataset_dir)

    if offline_replay_buffer is not None:
        dataset_offline_dir = os.path.join(cfg.output_dir, "dataset_offline")
        if os.path.exists(dataset_offline_dir) and os.path.isdir(dataset_offline_dir):
            shutil.rmtree(dataset_offline_dir)

        offline_replay_buffer.to_lerobot_dataset(
            cfg.dataset.repo_id,
            fps=fps,
            root=dataset_offline_dir,
        )

    logging.info("Resume training")


##############################################################################


def actor(agent, data_store, intvn_data_store, env):
    """
    This is the actor loop, which runs when "--actor" is set to True.
    """
    #TODO move this to other place
    K = [1500, 800, 800, 55, 70, 55, 20]
    D = [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1]
    env.robot.set_impendence_mode(K, D, arm="A")
    env.robot.set_impendence_mode(K, D, arm="B")
    global gl_stop_state
    if FLAGS.eval_checkpoint_step:
        success_counter = 0
        time_list = []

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
            done = False
            while not done:
                while gl_stop_state.value:
                    time.sleep(0.5)
                actions, _ = agent.sample_actions(
                    observations=obs, argmax=False)
                actions = np.asarray(actions)

                next_obs, reward, done, truncated, info = env.step(actions)
                if save_eval_transition:
                    transition = dict(
                        observations=obs,
                        actions=actions,
                        rewards=reward,
                        dones=done,
                    )
                    episode_trans.append(transition)

                obs = next_obs

                if done:
                    if reward:
                        pass

                    success_counter += int(reward > 0)
                    env.has_done = False
                    if save_eval_transition:
                        with open(
                            os.path.join(
                                evaluation_data_path, f"transitions_{episode}.pkl"
                            ),
                            "wb",
                        ) as f:
                            pkl.dump(episode_trans, f)
                            episode_trans = []

                    print(reward)
                    print(f"{success_counter}/{episode + 1}")

        print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"average time: {np.mean(time_list)}")
        return  # after done eval, return and exit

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

    # Function to update the agent with new params
    def update_params(params):
        nonlocal agent
        agent.replace_params({'actor': params})

    client.recv_network_callback(update_params)

    transitions = []
    demo_transitions = []

    obs, _ = env.reset()
    done = False

    # training loop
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
                    observations=obs,
                    argmax=False,
                )
                actions = np.asarray(actions)
        # Step environment
        with timer.context("step_env"):
            next_obs, reward, done, truncated, info = env.step(actions)
            if "left" in info:
                info.pop("left")
            if "right" in info:
                info.pop("right")

            # override the action with the intervention action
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
                stats = {"environment": info}  # send stats to the learner to log
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                res = client.update()
                obs, _ = env.reset()
        flag_render = False
        if flag_render:
            env.render()

        # Save by learner
        #if step > 0 and config.buffer_period > 0 and step % config.buffer_period == 0:
        #    # dump to pickle file
        #    buffer_path = os.path.join(FLAGS.checkpoint_path, "buffer")
        #    demo_buffer_path = os.path.join(FLAGS.checkpoint_path, "demo_buffer")
        #    if not os.path.exists(buffer_path):
        #        os.makedirs(buffer_path)
        #    if not os.path.exists(demo_buffer_path):
        #        os.makedirs(demo_buffer_path)
        #    with open(os.path.join(buffer_path, f"transitions_{step}.pkl"), "wb") as f:
        #        pkl.dump(transitions, f)
        #        transitions = []
        #    with open(
        #        os.path.join(demo_buffer_path, f"transitions_{step}.pkl"), "wb"
        #    ) as f:
        #        pkl.dump(demo_transitions, f)
        #        demo_transitions = []

        timer.tock("total")

        if step % config.log_period == 0:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)


##############################################################################


def learner(agent, replay_buffer, demo_buffer, wandb_logger=None):
    """
    The learner loop, which runs when "--learner" is set to True.
    """
    #TODO get start step from agent
    start_step = 0
    step = start_step
    print("run before callback")

    def stats_callback(type: str, payload: dict) -> dict:
        """Callback for when server receives stats request."""
        assert type == "send-stats", f"Invalid request type: {type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}  # not expecting a response

    # Create server
    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.start(threaded=True)

    # Loop to wait until replay_buffer is filled
    pbar = tqdm.tqdm(
        total=config.training_starts,
        initial=len(replay_buffer),
        desc="Filling up replay buffer",
        position=0,
        leave=True,
    )
    while len(replay_buffer) < config.training_starts:
        pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
        print("waitting for replay buffer")
        time.sleep(1)
    pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
    pbar.close()

    # send the initial network to the actor
    send_actor_policy(agent.policy)
    print_green("sent initial network to actor")

    # 50/50 sampling from RLPD, half from demo and half from online experience
    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size,
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )

    # wait till the replay buffer is filled with enough data
    timer = Timer()

    if isinstance(agent, SACAgent):
        train_critic_networks_to_update = frozenset({"critic"})
        train_networks_to_update = frozenset({"critic", "actor", "temperature"})
    else:
        train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
        train_networks_to_update = frozenset(
            {"critic", "grasp_critic", "actor", "temperature"}
        )
    print_green(f"buffer size before step {len(replay_buffer)}")
    global gl_stop_state
    learner_hz = 10
    utd_ratio = cfg.policy.utd_ratio
    for step in tqdm.tqdm(
        range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
    ):
        # run n-1 critic updates and 1 critic + actor update.
        # This makes training on GPU faster by reducing the large batch transfer time from CPU to GPU
        while gl_stop_state.value and gl_stop_learner:
            time.sleep(0.5)
        update_start_t = time.time()
        for critic_step in range(utd_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = next(replay_iterator)
                demo_batch = next(demo_iterator)
                batch = concat_batches(batch, demo_batch, axis=0)

            with timer.context("train_critics"):
                # print("before update critic")
                agent, critics_info = agent.update(
                    batch,
                    networks_to_update=train_critic_networks_to_update,
                )
                # print("after update critic")

        with timer.context("train"):
            batch = next(replay_iterator)
            demo_batch = next(demo_iterator)
            batch = concat_batches(batch, demo_batch, axis=0)
            # print("before update actor")
            update_info = agent.update(
                batch,
                networks_to_update=train_networks_to_update,
            )
            # print("after update actor")
        # publish the updated network
        agent.update_target_networks()
        if step > 0 and step % (config.steps_per_update) == 0:
            push_actor_policy(agent.policy)
        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)
        global gl_save_checkpoint
        if gl_save_checkpoint == True or (
            step > 0
            and config.checkpoint_period
            and step % config.checkpoint_period == 0
        ):
            save_training_checkpoint(
                cfg=cfg,
                optimization_step=optimization_step,
                online_steps=online_steps,
                interaction_message=interaction_message,
                policy=policy,
                optimizers=optimizers,
                replay_buffer=replay_buffer,
                offline_replay_buffer=offline_replay_buffer,
                dataset_repo_id=dataset_repo_id,
                fps=fps,
            )
            gl_save_checkpoint = False
        update_end_t = time.time()
        time.sleep(max(0.0, 1.0 / learner_hz - (update_end_t - update_start_t)))

def send_actor_policy(policy):
    logging.debug("[LEARNER] Pushing actor policy to the queue")

    # Create a dictionary to hold all the state dicts
    state_dicts = {"policy": move_state_dict_to_device(policy.actor.state_dict(), device="cpu")}

    # Add discrete critic if it exists
    if hasattr(policy, "discrete_critic") and policy.discrete_critic is not None:
        state_dicts["discrete_critic"] = move_state_dict_to_device(
            policy.discrete_critic.state_dict(), device="cpu"
        )
        logging.debug("[LEARNER] Including discrete critic in state dict push")

    server.publish_network(state_dicts)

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
    shm = posix_ipc.SharedMemory(
        SHM_NAME, flags=posix_ipc.O_CREAT, size=ctypes.sizeof(ctypes.c_bool)
    )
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
    global gl_stop_state, gl_sem, gl_listener_thread, gl_save_checkpoint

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
            if key.char.lower() == "c":
                gl_save_checkpoint = True
        except AttributeError:
            pass

    def start_keyboard_listener():
        with keyboard.Listener(on_press=on_press) as listener:
            listener.join()

    gl_listener_thread = threading.Thread(target=start_keyboard_listener, daemon=True)
    gl_listener_thread.start()


def handler(sig, frame):
    global gl_stop_state, gl_sem, shared_data
    gl_stop_state = False
    cleanup_shared_state(shared_data, gl_sem)
    sys.exit(0)


def handle_resume_logic(cfg: TrainRLServerPipelineConfig) -> TrainRLServerPipelineConfig:
    """
    Handle the resume logic for training.

    If resume is True:
    - Verifies that a checkpoint exists
    - Loads the checkpoint configuration
    - Logs resumption details
    - Returns the checkpoint configuration

    If resume is False:
    - Checks if an output directory exists (to prevent accidental overwriting)
    - Returns the original configuration

    Args:
        cfg (TrainRLServerPipelineConfig): The training configuration

    Returns:
        TrainRLServerPipelineConfig: The updated configuration

    Raises:
        RuntimeError: If resume is True but no checkpoint found, or if resume is False but directory exists
    """
    out_dir = cfg.output_dir

    # Case 1: Not resuming, but need to check if directory exists to prevent overwrites
    if not cfg.resume:
        checkpoint_dir = os.path.join(out_dir, CHECKPOINTS_DIR, LAST_CHECKPOINT_LINK)
        if os.path.exists(checkpoint_dir):
            raise RuntimeError(
                f"Output directory {checkpoint_dir} already exists. Use `resume=true` to resume training."
            )
        return cfg

    # Case 2: Resuming training
    checkpoint_dir = os.path.join(out_dir, CHECKPOINTS_DIR, LAST_CHECKPOINT_LINK)
    if not os.path.exists(checkpoint_dir):
        raise RuntimeError(f"No model checkpoint found in {checkpoint_dir} for resume=True")

    # Log that we found a valid checkpoint and are resuming
    logging.info(
        colored(
            "Valid checkpoint found: resume=True detected, resuming previous run",
            color="yellow",
            attrs=["bold"],
        )
    )

    # Load config using Draccus
    checkpoint_cfg_path = os.path.join(checkpoint_dir, PRETRAINED_MODEL_DIR, "train_config.json")
    checkpoint_cfg = TrainRLServerPipelineConfig.from_pretrained(checkpoint_cfg_path)

    # Ensure resume flag is set in returned config
    checkpoint_cfg.resume = True
    return checkpoint_cfg



@parser.wrap()
def main(cfg: TrainRLServerPipelineConfig):
    use_ros2 = False
    if use_ros2:
        import rclpy

        rclpy.init()
    signal.signal(signal.SIGINT, handler)
    global gl_stop_state, gl_sem, shared_data
    shared_data, gl_sem = init_shared_state()
    gl_stop_state = ctypes.c_bool.from_buffer(shared_data)


    cfg = handle_resume_logic(cfg)
    set_seed(seed=cfg.seed)


    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()

    assert config.batch_size % num_devices == 0

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=True,
    )
    env = RecordEpisodeStatistics(env)
    print(f"env observe space {env.observation_space}")
    print(f"env action space {env.action_space}")

    # Build or resume state
    agent: SACAgent = make_sac_pixel_agent(
        cfg,
        sample_obs=env.observation_space.sample(),
        sample_action=env.action_space.sample(),
        is_learner = FLAGS.learner
    )

    def create_replay_buffer_and_wandb_logger():
        obs_space = env.observation_space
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
        # set up wandb and logging
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=FLAGS.exp_name,
            debug=FLAGS.debug,
        )
        return replay_buffer, wandb_logger

    if FLAGS.learner:
        obs_space = env.observation_space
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

        # assert FLAGS.demo_path is not None
        if FLAGS.demo_path is not None:
            for path in FLAGS.demo_path:
                with open(path, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        transition = convert_image_format(transition)
                        if "infos" in transition:
                            for key in [
                                "grasp_penalty",
                                "act_penalty",
                                "acc_penalty",
                                "force_penalty",
                            ]:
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

        # learner loop
        print_green("starting learner loop")
        learner(
            agent,
            replay_buffer,
            demo_buffer=demo_buffer,
            wandb_logger=wandb_logger,
        )

    elif FLAGS.actor:
        data_store = QueuedDataStore(50000)  # the queue size on the actor
        intvn_data_store = QueuedDataStore(50000)
        robot = RobotRosInterface(env.config)
        env.set_robot(robot)
        env.robot.reset_robot_force_config()
        # actor loop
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
