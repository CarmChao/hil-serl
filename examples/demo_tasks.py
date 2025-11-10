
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
        for task in self.tasks:
            result = task.run(self.robot)
            if result:
                task.env = None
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

        self.move_motherboard_random()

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
        K=[1500, 800, 600, 55, 70, 55, 20]
        D=[0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1]
        self.robot.set_impendence_mode(K, D, arm='A')
        current_pose = self.robot.curr_left_end_pos.copy()
        reset_pose = current_pose
        reset_euler = R.from_quat(reset_pose[3:]).as_euler('xzy')
        count = 5
        while count > 0:
            if True:  # randomize reset position in xy plane
                rand_x = np.random.uniform(
                    -0.02, 0.02
                )
                reset_pose[0] += rand_x
                rand_z = np.random.uniform(
                    -0.02, 0.02
                )
                reset_pose[2] += rand_z
                rand_yaw = np.random.uniform(
                    -0.02, 0.02
                )
                reset_euler[2] += rand_yaw
                print(f"Random val: x: {rand_x}, z: {rand_z}, yaw: {rand_yaw}")
                quat = R.from_euler("xzy", reset_euler).as_quat()
                reset_pose = np.concatenate([reset_pose[:3], quat])
                self.robot.movel(reset_pose, 'A')
                time.sleep(3)
                count -= 1


def main(_):
    scheduler = TaskScheduler(flags.FLAGS.tasks)
    scheduler.schedule_tasks()

if __name__ == "__main__":
    app.run(main)
