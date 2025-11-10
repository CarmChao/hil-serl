
from absl import app, flags
import yaml
import numpy as np
import time

from rl_task import RLTask
from ros_robot_env.ros_robot_interface import RobotRosInterface
from scipy.spatial.transform import Rotation as R


flags.DEFINE_string("tasks", "tasks.yaml", "all tasks config file path.")
flags.DEFINE_integer("seed", 40, "Random seed.")


class TaskScheduler:
    def __init__(self, tasks_file):
        self.tasks_file = tasks_file
        self.tasks = self.load_tasks()
        if len(self.tasks) == 0:
            raise ValueError("No tasks loaded")
        self.robot = RobotRosInterface(self.tasks[0].env.config)
        while True:
            curr_pos = self.robot.curr_left_end_pos.copy()
            if len(curr_pos) == 7 and np.abs(np.array(curr_pos)).sum() > 0.1:
                break
            time.sleep(0.2)
            print("waitting for recv robot status")

        self.left_start_pose = [0.0]*7

    def load_tasks(self):
        tasks = []
        with open(self.tasks_file, 'r') as f:
            config_data = yaml.safe_load(f)
            self.joint_init = config_data['initialize_joint']
            if config_data and 'tasks' in config_data:
                for task_cfg in config_data['tasks']:
                    # 转换YAML数据为ExperimentConfig对象
                    task = RLTask(task_cfg)
                    tasks.append(task)
            print(f"成功加载 {len(tasks)} 个实验配置")
        return tasks

    def schedule_tasks(self):
        self.move_to_start()
        # self.robot.reset_robot_force_config()
        all_task_completed = True
        self.left_start_pose = self.robot.curr_left_end_pos.copy()
        random_x = 0.0
        random_z = 0.0
        while True:
            for task in self.tasks:
                result = task.run(self.robot, random_x, -random_z)
                if result:
                    task.log_current_pos()
                    #task.move_arm_to_safe_pos()
                    print(f"task {task.name} completed successfully")
                else:
                    print(f"task {task.name} failed")
                    all_task_completed = False
                    break
            #self.move_to_start()

            if all_task_completed:
                for task in reversed(self.tasks):
                    task.reset_object()

            random_x, random_z = self.move_motherboard_random()
            time.sleep(2.0)

    def schedule_task(self, task):
        # Implement task scheduling logic here
        pass

    def move_to_start(self):
        self.robot.set_position_mode()
        while len(self.robot.curr_joint) < 7 or np.abs(np.array(self.robot.curr_joint)).sum() < 1.0:
            print(f"curr joint {self.robot.curr_joint}")
            time.sleep(0.2)
        while True:
            target_diff = np.abs(np.array(self.joint_init) - np.array(self.robot.curr_joint)).sum()
            if target_diff < 0.1:
                return

            self.robot.send_joint_command(self.joint_init)
            print(f"Init to joint {self.joint_init}, diff {target_diff}")
            time.sleep(0.1)

        #TODO left_arm press motherboard

    def move_motherboard_random(self):
        K=[2500, 800, 2000, 55, 70, 75, 20]
        D=[0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1]
        self.robot.set_impendence_mode(K, D, arm='A')
        reset_pose = self.left_start_pose.copy()
        reset_euler = R.from_quat(reset_pose[3:]).as_euler('xzy')
        if True:  # randomize reset position in xy plane
            rand_x = np.random.uniform(
                -0.01, 0.01
            )
            rand_x += np.sign(rand_x)*0.02
            reset_pose[0] += rand_x
            rand_z = np.random.uniform(
                -0.01, 0.01
            )
            rand_z += np.sign(rand_z)*0.02
            reset_pose[2] += rand_z
            rand_yaw = np.random.uniform(
                -0.02, 0.02
            )
            rand_yaw += np.sign(rand_yaw)*0.01
            reset_euler[2] += rand_yaw
            quat = R.from_euler("xzy", reset_euler).as_quat()
            reset_pose = np.concatenate([reset_pose[:3], quat])
            self.robot.movel(reset_pose, 'A')
            time.sleep(2)
            curr_pos = self.robot.curr_left_end_pos
            moved_x = curr_pos[0] - self.left_start_pose[0]
            moved_z = curr_pos[2] - self.left_start_pose[2]
            print(f"Random val: x: {rand_x}, z: {rand_z}, yaw: {rand_yaw}, movex,y {moved_x}, {moved_z}")
            return moved_x, moved_z


def main(_):
    scheduler = TaskScheduler(flags.FLAGS.tasks)
    scheduler.schedule_tasks()

if __name__ == "__main__":
    app.run(main)
