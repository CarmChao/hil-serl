

import gymnasium as gym
import numpy as np
import jax
import jax.numpy as jnp
import os
import time
import copy
import threading

from flax.training import checkpoints
from scipy.interpolate import interp1d
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Slerp
from scipy.spatial.transform import Rotation as R
from experiments.mappings import CONFIG_MAPPING
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.utils.launcher import make_sac_pixel_agent_hybrid_single_arm
from franka_env.utils.transformations import calculate_offset_toolcoordinate
import rospy

    #def interpolate_move(self, waypoints, move_reason="", max_diff=0.007, timeout=2.0,min_segment_time=0.1):
    #        """
    #        多关键点平滑插值运动（纯归一化时间轴 + 权重分配）
    #        :param waypoints: 关键帧列表 [[x,y,z,qx,qy,qz,qw], ...]
    #        :param timeout: 总运动时间 (秒)
    #        """
    #        print(f"move for reason: {move_reason}")
    #        waypoints = np.array(waypoints)
    #        waypoints = self.transto_same_hemisphere(waypoints)
    #        if waypoints.shape[1] != 7:
    #            raise ValueError("姿态必须是7维数组 [x,y,z,qx,qy,qz,qw]")
    #        timeout = self.cal_timeout(waypoints[0],waypoints[-1])
    #        # 1. 计算每段运动的平移距离和旋转角度
    #        segment_distances = []
    #        segment_angles = []
    #        for i in range(len(waypoints) - 1):
    #            # 平移距离 (米)
    #            delta_pos = np.linalg.norm(waypoints[i+1, :3] - waypoints[i, :3])
    #            segment_distances.append(delta_pos)

    #            # 旋转角度 (弧度)
    #            dot = np.dot(waypoints[i, 3:], waypoints[i+1, 3:])
    #            dot = np.clip(dot, -1.0, 1.0)
    #            theta = 2 * np.arccos(abs(dot))
    #            segment_angles.append(theta)

    #        # 2. 计算归一化的动态时间轴（基于position×10 + rotation×2）
    #        segment_time = [
    #            max((d * 15) + (a * 3), min_segment_time)
    #            for d, a in zip(segment_distances, segment_angles)]
    #        total_time= sum(segment_time)
    #        # 生成归一化的时间轴 [0, ..., 1]
    #        key_times = np.cumsum([0] + segment_time) / total_time
    #        # 3. 位置插值 (动态时间轴 + 三次样条)
    #        pos_interpolator = interp1d(
    #            key_times,
    #            waypoints[:, :3],
    #            kind="linear",
    #            axis=0
    #        )
    #        # 4. 姿态插值 (Slerp)
    #        Rs = R.from_quat(waypoints[:, 3:])
    #        slerp = Slerp(key_times, Rs)
    #        # 5. 生成插值点并发送指令
    #        steps = int(timeout*2)
    #        t_eval = np.linspace(0, 1, steps)  # 归一化的插值时间轴
    #        for t in t_eval:
    #            pos = pos_interpolator(t)    # 位置插值
    #            rot = slerp(t)
    #            # print("pos",pos)
    #            self.robot.movel(np.concatenate([pos, rot.as_quat()]))
    #            time.sleep(0.7)
    #        pos_diff = np.linalg.norm(self.robot.curr_ep-waypoints[-1])
    #        while pos_diff > max_diff:
    #            self.robot.movel(waypoints[-1])
    #            time.sleep(0.2)
    #            pos_diff = np.linalg.norm(self.robot.curr_ep[:3]-waypoints[-1][:3])
    #            print(f"pos_diff: {pos_diff}, curr {self.robot.curr_ep}, target {waypoints[-1]}")
    #        # self.robot.reset_robot_force_config()

def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


class  RLTask:
    def __init__(self, config):
        self.config = config
        # TODO: Use param
        self.name = config['task_name']
        self.rng = jax.random.PRNGKey(40)
        self.rl_config = CONFIG_MAPPING[self.config['task_name']]()
        self.env = self.rl_config.get_environment(
            fake_env=False,
            save_video=False,
            classifier= True,
        )
        self.robot = None
        self.build_agent(config)
        self.finish_task_pos = None
        self.finish_rule_based_movement = False
        self.target_random_x = 0.0
        self.target_random_z = 0.0

    def build_agent(self, config):
        agent: SACAgentHybridSingleArm = make_sac_pixel_agent_hybrid_single_arm(
            seed=40,
            sample_obs=self.env.observation_space.sample(),
            sample_action=self.env.action_space.sample(),
            image_keys=self.rl_config.image_keys,
            encoder_type=self.rl_config.encoder_type,
            discount=self.rl_config.discount,
        )
        # replicate agent across devices
        devices = jax.local_devices()
        sharding = jax.sharding.PositionalSharding(devices)
        self.agent = jax.device_put(jax.tree_map(jnp.array, agent), sharding.replicate())
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(self.config['checkpoint_path']),
            self.agent.state,
            step=self.config['checkpoint_step'],
        )
        print_green(f"Use ckpt {self.config['checkpoint_path']} + 'step' {self.config['checkpoint_step']}")
        self.agent = self.agent.replace(state=ckpt)

        # warm up agent
        obs = self.env.observation_space.sample()
        actions, _ = self.agent.sample_actions(
            observations=jax.device_put(obs), argmax=True, seed=self.rng
        )

    def run(self, robot, random_x, random_z):
        self.robot = robot
        self.robot.update_config(self.env.config)
        self.env.set_robot(robot)
        self.env.enable_movement(False)
        self.target_random_x = random_x
        self.target_random_z = random_z
        self.finish_rule_based_movement = False
        rl_thread = threading.Thread(target=self.finish_target_with_rl)
        rl_thread.start()
        self.rule_based_approach_target()
        #TODO: enable impendence mode
        K=[1500, 800, 800, 55, 70, 55, 20]
        D=[0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1]
        self.robot.set_impendence_mode(K, D)
        self.env.enable_movement(True)
        rl_thread.join()
        time.sleep(1)
        return True

    def rule_based_approach_target(self):
        # 1. Grab target object
        # 2. Move to target position
        #
        self.robot.send_gripper_command(1.0)
        waypoints = []
        curr_pos = self.robot.curr_ep
        move_config = self.config['rule_based_move_config']

        self.robot.set_position_mode()
        waypoints.append(move_config['point_above_object'])
        waypoints.append(move_config['point_object'])
        self.interpolate_move(waypoints, "move_contact_obj")
        #self.move_waypoints(waypoints)
        print("has reach point obj")
        #time.sleep(1.0)

        K=[2500, 2500, 2600, 55, 70, 55, 20]
        D=[0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1]
        self.robot.set_impendence_mode(K, D)
        self.robot.send_gripper_command(-1.0)
        time.sleep(0.2)
        self.robot.send_gripper_command(-1.0)
        time.sleep(0.5)

        waypoints.clear()
        high_above = move_config['point_above_object'].copy()
        high_above[1] += 0.02
        waypoints.append(high_above)
        #self.interpolate_move(waypoints, "grab_object", max_diff=0.015)

        #self.robot.set_position_mode()
        target_pos = move_config['point_above_target'].copy()
        target_pos[0] += self.target_random_x
        target_pos[2] += self.target_random_z
        print(f"target_pos: {target_pos}, rand_x {self.target_random_x}, rand_z {self.target_random_z}")
        waypoints.append(target_pos)
        self.interpolate_move(waypoints, "move above target pos", max_diff=0.015)
        print(f"reach above_target")
        self.finish_rule_based_movement = True

    def move_waypoints(self, waypoints):
        for waypoint in waypoints:
            pos_diff = np.linalg.norm(self.robot.curr_ep-waypoint)
            while pos_diff > 0.001:
                self.robot.movel(waypoint)
                time.sleep(0.8)
                pos_diff = np.linalg.norm(self.robot.curr_ep[:3]-waypoint[:3])
                print(f"pos_diff: {pos_diff}, curr {self.robot.curr_ep}, target {waypoint}")

    
    def calculate_interpolation_steps(self, start_pos, end_pos, max_linear_velocity=0.09, control_rate=10):
        """
        根据最大线速度计算需要的插值步数
        
        参数:
            max_linear_velocity: 最大线速度(m/s)
            control_rate: 控制频率(Hz)
        """
        distance = np.linalg.norm(end_pos - start_pos)
        
        # 计算需要的时间和控制步数
        time_needed = distance / max_linear_velocity
        num_steps = int(time_needed * control_rate)
        
        return max(num_steps, 5)  # 至少1步


    def linear_interpolate_pose(self, start_pose, end_pose):
        """
        线性插值位姿（位置线性插值，姿态球面线性插值）
        
        参数:
            start_pose: 起始位姿Pose消息
            end_pose: 目标位姿Pose消息  
            num_points: 总插值点数
            current_step: 当前步数
            
        返回:
            interpolated_pose: 插值后的位姿
        """
        start_pos = np.array(start_pose[:3])
        end_pos = np.array(end_pose[:3])
        control_rate = 15
        max_steps = self.calculate_interpolation_steps(start_pos, end_pos, control_rate=control_rate)
        rate = rospy.Rate(control_rate)

        # 姿态球面线性插值(SLERP)
        start_quat = start_pose[3:]
        end_quat = end_pose[3:]
        key_times = [0, 1]
        key_rots = R.from_quat([start_quat, end_quat])
        slerp = Slerp(key_times, key_rots)    
        
        for i in range(max_steps):
            # 位置线性插值
            t = i / float(max_steps - 1) if max_steps > 1 else 1.0
            interp_pos = start_pos + t * (end_pos - start_pos)
        
            # 使用球面线性插值
            interp_rot = slerp(t)
            interp_quat = interp_rot.as_quat()
            
            result_pose = np.concatenate((interp_pos, interp_quat))
            self.robot.movel(result_pose)
            rate.sleep()

    def interpolate_move(self, waypoints, move_reason="", max_diff=0.007, timeout=2.0,min_segment_time=0.1):
            print(f"move for reason: {move_reason}")
            for waypoint in waypoints:
                curr_pos = self.robot.curr_ep.copy()
                self.linear_interpolate_pose(curr_pos, waypoint)
            
            end_time = time.time()
            while True:
                pos_diff = np.linalg.norm(self.robot.curr_ep[:3]-waypoints[-1][:3])
                print(f"pos_diff: {pos_diff}, curr {self.robot.curr_ep}, target {waypoints[-1]}")
                if pos_diff < max_diff:
                    return
                if time.time() - end_time > 3.0:
                    print(f"out Time!")
                    return
                self.robot.movel(waypoints[-1])
                time.sleep(0.2)
            # self.robot.reset_robot_force_config()

    def transto_same_hemisphere(self, waypoints: np.ndarray) -> np.ndarray:
        """
        输入: waypoints (N,7)，每行为 [x,y,z,qx,qy,qz,qw]
        功能: 归一化四元数，并确保相邻四元数处于同一半球（相邻点点积 >= 0；若 <0 则将后者取反）
        输出: 处理后的新数组（不修改原数组）
        """
        wps = np.array(waypoints, dtype=float, copy=True)
        if wps.ndim != 2 or wps.shape[1] != 7:
            raise ValueError("waypoints 必须是形状 (N,7) 的数组 [x,y,z,qx,qy,qz,qw]")

        quats = wps[:, 3:]  # (N,4) -> (x,y,z,w)

        # 归一化
        norms = np.linalg.norm(quats, axis=1, keepdims=True)
        if np.any(norms < 1e-12):
            raise ValueError("检测到零长度四元数")
        quats /= norms

        # 同半球处理：让相邻点积 >= 0
        for i in range(1, len(quats)):
            if np.dot(quats[i-1], quats[i]) < 0.0:
                quats[i] = -quats[i]

        wps[:, 3:] = quats
        return wps

    def cal_timeout(self,curr, goal):
        # 提取四元数
        q_curr = np.array(curr[3:])
        q_goal = np.array(goal[3:])
        # 计算点积
        dot_original = np.dot(q_curr, q_goal)
        # 调整：如果点积为负，将q_goal取反
        if dot_original < 0:
            q_goal = -q_goal
            dot_adjusted = -dot_original
        else:
            dot_adjusted = dot_original

        goal[3:] = q_goal.tolist()
        # 计算角度差
        dot_adjusted = np.clip(dot_adjusted, -1.0, 1.0)   # 确保在[-1,1]内
        theta = 2 * np.arccos(dot_adjusted)
        delta=np.linalg.norm(curr[:3]-goal[:3])
        # print(f"theta: {theta}, delta: {delta}")
        timeout = theta*3+delta*15
        return np.max((timeout,2),axis=0)

    def finish_target_with_rl(self):
        #run_time = 5
        #while run_time > 0:
        #    rand_action = np.random.rand(7)*0.02
        #    self.env.step(rand_action)
        #    print("Simulate rl............")
        #    run_time -= 1
        #    time.sleep(0.7)
        #print("Finish RL part")
        #time.sleep(5)
        #return True
        obs, reward, done, truncated, info = self.env.step([0.0]*7)
        obs, _ = self.env.reset()
        self.rng, sampling_rng = jax.random.split(self.rng)
        reward = 0
        while reward <= 0.5:
            done=False
            while not done:
                sampling_rng, key = jax.random.split(sampling_rng)
                t1=time.time()
                actions, _ = self.agent.sample_actions(
                    observations=jax.device_put(obs), argmax=True, seed=key
                )
                t2=time.time()
                #print(f"sample time: {t2-t1}")
                actions = np.asarray(jax.device_get(actions))

                next_obs, rew, done, truncated, info = self.env.step(actions)
                t3=time.time()
                #print(f"step time: {t3-t1}")
                obs = next_obs
                if not self.finish_rule_based_movement:
                    rew = 0.0
                    done = False
            reward=rew
            if reward<=0.5:
                waypoints = []
                move_config = self.config['rule_based_move_config']
                target_pos = move_config['point_above_target'].copy()
                target_pos[0] += self.target_random_x
                target_pos[2] += self.target_random_z
                waypoints.append(target_pos)
                self.interpolate_move(waypoints, "move above target pos", max_diff=0.015)
                self.env.reset()


    def log_current_pos(self):
        self.finish_task_pos = self.robot.curr_ep

    def move_arm_to_safe_pos(self):
        self.robot.send_gripper_command(1.0)
        time.sleep(0.5)
        target_pos=calculate_offset_toolcoordinate(self.robot.curr_ep,x_offset=0,y_offset=0.03,z_offset=0.0)
        pos_diff = np.linalg.norm(self.robot.curr_ep[:3]-target_pos[:3])
        while pos_diff > 0.008:
            self.robot.movel(target_pos)
            time.sleep(0.2)
            pos_diff = np.linalg.norm(self.robot.curr_ep[:3]-target_pos[:3])
            print(f"pos_diff: {pos_diff}, curr {self.robot.curr_ep}, target {target_pos}")



    def reset_object(self):
        move_config = self.config['rule_based_move_config']
        waypoints = []
        curr_pos = self.robot.curr_ep
        ## if curr far from finish task pos
        ##waypoints.append(curr_pos)
        #pose_above_finish_target = copy.copy(self.finish_task_pos)
        #pose_above_finish_target[2] += 0.05
        #waypoints.append(pose_above_finish_target)
        #waypoints.append(self.finish_task_pos)
        ##self.interpolate_move(waypoints)
        #self.move_waypoints(waypoints)
        #time.sleep(1.0)
        #self.robot.send_gripper_command(-1.0)
        #time.sleep(0.5)

        #Unplug the object
        unplug_pos = self.robot.curr_ep.copy() #copy.copy(self.finish_task_pos)
        unplug_pos[0] += move_config['unplug_offset'][0]
        unplug_pos[1] += move_config['unplug_offset'][1]
        unplug_pos[2] += move_config['unplug_offset'][2]
        waypoints.append(unplug_pos)
        self.interpolate_move(waypoints, max_diff=0.015)

        #TODO: set position mode
        self.robot.set_position_mode()
        waypoints = []
        waypoints.append(move_config['point_above_object'])
        waypoints.append(move_config['point_contact_object'])
        self.interpolate_move(waypoints, max_diff=0.005)
        print("reach contact object")
        #time.sleep(1.0)

        #TODO: set impendence mode
        K=[1500, 800, 600, 55, 70, 55, 20]
        D=[0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1]
        self.robot.set_impendence_mode(K, D)
        curr_pos = self.robot.curr_ep
        waypoints.append(curr_pos)
        insert_point = copy.copy(move_config['point_object'])
        insert_point[1] -= 0.02
        while self.robot.curr_force[1] > -10.0:
            self.robot.movel(insert_point)
            print(f" curr y force: {self.robot.curr_force[1]}")
            time.sleep(0.2)

        #time.sleep(0.5)
        self.robot.set_position_mode()
        self.robot.send_gripper_command(1.0)
        self.move_arm_to_safe_pos()
