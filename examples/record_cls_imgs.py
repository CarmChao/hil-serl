import copy
import os
from tqdm import tqdm
import numpy as np
import datetime
import cv2
from absl import app, flags
from pynput import keyboard
from experiments.mappings import CONFIG_MAPPING
# 修改ROS接口导入
from ros_robot_env.ros_robot_interface import RobotRosInterface  # 需要相应的ROS1接口
import rospy  # 替换rclpy
import time

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer(
    "successes_needed", 400, "Number of successful transistions to collect."
)

success_key = False
failed_key = False
quit = False

# 定义保存路径
SUCCESS_DIR = "/Robotics/hil-serl/examples/experiments/plugcable/dataset/success"
FAIL_DIR = "/Robotics/hil-serl/examples/experiments/plugcable/dataset/fail"

def create_directories():
    """创建保存图像的目录"""
    os.makedirs(SUCCESS_DIR, exist_ok=True)
    os.makedirs(FAIL_DIR, exist_ok=True)

def save_image_from_transition(obs, save_dir, image_type, index):
    """从transition中提取并保存图像"""
    image_array = obs     
    if image_array.dtype != np.uint8:
        image_array = image_array.astype(np.uint8)
            
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"{image_type}_{index:06d}_{timestamp}.jpg"
    filepath = os.path.join(save_dir, filename)
            
    result = cv2.imwrite(filepath, image_array)
    return True

def on_press(key):
    global success_key
    global failed_key
    global quit
    try:
        if key.char == 's':
            success_key = True
            failed_key = False
        if key.char == 'f':
            success_key = False
            failed_key = True
        if key.char == 'q':
            quit = True
    except AttributeError:
        pass

def on_release(key):
    global failed_key
    try:
        if key.char == 'f':
            failed_key = False
    except AttributeError:
        pass

def main(_):
    global success_key
    global failed_key
    global quit
    
    create_directories()
    
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(fake_env=False, save_video=False, classifier=False, sample=True)
    
    # ROS1初始化 - 替换rclpy.init()[6,7](@ref)
    rospy.init_node('image_collection_node', anonymous=True)  # ROS1需要节点名称
    
    # 使用ROS1接口
    robot = RobotRosInterface(env.config)
    env.set_robot(robot)
    
    # ROS1中使用rospy.is_shutdown()检查而不是直接退出[6](@ref)
    while not rospy.is_shutdown() and np.sum(env.robot.curr_end_pos[:3]) == 0:
        time.sleep(0.1)
    
    obs, _ = env.reset()
    print("finished reset")
    
    success_needed = FLAGS.successes_needed
    success_count = 0
    failure_count = 0
    
    pbar = tqdm(total=success_needed)
    
    # 使用rospy.is_shutdown()作为退出条件[6](@ref)
    while success_count < success_needed and not rospy.is_shutdown():
        actions = np.zeros(env.action_space.sample().shape)
        # ROS1环境接口可能返回参数不同，可能需要调整
        next_obs, rew, terminate, done, info = env.step(actions)  # 可能没有truncated参数
        
        if "intervene_action" in info:
            actions = info["intervene_action"]
        
        cls_img = env.robot.wrist_img['wrist']
        cls_img2 = env.robot.wrist_img['wrist2']
        combined_img = cv2.hconcat([cls_img, cls_img2])
        
        if success_key:
            save_image_from_transition(combined_img, SUCCESS_DIR, "success", success_count)
            success_count += 1
            pbar.update(1)
            success_key = False
            
        elif failed_key:
            save_image_from_transition(combined_img, FAIL_DIR, "fail", failure_count)
            failure_count += 1
            print("add negative")
        
        if quit or rospy.is_shutdown():
            break
            
        # ROS1中通常使用rate控制循环频率[7](@ref)
        rospy.sleep(0.01)  # 添加小的延迟避免过度占用CPU
    
    print(f"\nImage saving summary:")
    print(f"  Success images saved: {success_count} -> {SUCCESS_DIR}")
    print(f"  Failure images saved: {failure_count} -> {FAIL_DIR}")
    
    # ROS1不需要显式关闭，但可以清理资源
    listener.stop()

if __name__ == "__main__":
    app.run(main)
