import copy
import os
import queue
import threading
import time
from collections import OrderedDict
from datetime import datetime
from functools import partial
from typing import Dict

import cv2
import gymnasium as gym
import numpy as np
import requests
import rospy
from colorama import Fore, Style
from franka_env.utils.rotations import euler_2_quat, quat_2_euler
from geometry_msgs.msg import Pose, Twist, Vector3, WrenchStamped
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64, Header, Int32

# from marvin_robot.srv import ConfigForceMode
# from marvin_robot.srv import ConfigForceModeRequest


# from marvin_robot.srv import ConfigForceMode
# from marvin_robot.srv import ConfigForceModeRequest


class ImageDisplayer(threading.Thread):
    def __init__(self, queue, name):
        threading.Thread.__init__(self)
        self.queue = queue
        self.daemon = True  # make this a daemon thread
        self.name = name

    def run(self):
        while True:
            img_array = self.queue.get()  # retrieve an image from the queue
            if img_array is None:  # None is our signal to exit
                time.sleep(0.01)
                continue

            frame = np.concatenate(
                [
                    cv2.resize(v, (128, 128))
                    for k, v in img_array.items()
                    if "full" not in k
                ],
                axis=1,
            )
            cv2.imshow(self.name, frame)
            cv2.waitKey(1)


##############################################################################


class DefaultEnvConfig:
    """Default configuration for FrankaEnv. Fill in the values below."""

    ARM = "left"
    CAMERAS: Dict = {
        "wrist": "127122270572",
    }
    DEPTH_CAMERAS: Dict = {}
    IMAGE_CROP: dict[str, callable] = {}
    TARGET_POSE: np.ndarray = np.zeros((6,))
    GRASP_POSE: np.ndarray = np.zeros((6,))
    REWARD_THRESHOLD: np.ndarray = np.zeros((6,))
    ACTION_SCALE = np.zeros((3,))
    RESET_POSE = np.zeros((6,))
    RANDOM_RESET = False
    RANDOM_XY_RANGE = (0.0,)
    RANDOM_RZ_RANGE = (0.0,)
    ABS_POSE_LIMIT_HIGH = np.zeros((6,))
    ABS_POSE_LIMIT_LOW = np.zeros((6,))
    COMPLIANCE_PARAM: Dict[str, float] = {}
    RESET_PARAM: Dict[str, float] = {}
    PRECISION_PARAM: Dict[str, float] = {}
    LOAD_PARAM: Dict[str, float] = {
        "mass": 0.0,
        "F_x_center_load": [0.0, 0.0, 0.0],
        "load_inertia": [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }
    DISPLAY_IMAGE: bool = True
    GRIPPER_SLEEP: float = 0.6
    MAX_EPISODE_LENGTH: int = 100
    JOINT_RESET_PERIOD: int = 0


##############################################################################


def imgmsg_to_cv2(img_msg):
    if img_msg.encoding == "bgr8":
        dtype, n_channels = np.uint8, 3
    elif img_msg.encoding == "rgb8":
        dtype, n_channels = np.uint8, 3
    elif img_msg.encoding == "mono8":
        dtype, n_channels = np.uint8, 1
    else:
        raise ValueError(f"Unsupported encoding: {img_msg.encoding}")

    # 将字节数据转为 numpy 数组
    im = np.frombuffer(img_msg.data, dtype=dtype)

    # reshape 成图像形状
    if n_channels == 1:
        im = im.reshape((img_msg.height, img_msg.width))
    else:
        im = im.reshape((img_msg.height, img_msg.width, n_channels))

    # 如果是 rgb8，转为 bgr8（OpenCV 默认 BGR）
    if img_msg.encoding == "rgb8":
        im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)

    return im


class RobotRosInterface:
    def __init__(self, config):
        self.update_config(config)
        self.grip_status = 0
        self.curr_joint = []
        self.curr_end_pos = np.full(7, 0.0, dtype=np.float32)
        self.curr_end_pos[6] = 1.0
        self.curr_vel = np.full(6, 0.0, dtype=np.float32)
        self.curr_force = [0.0] * 6
        self.curr_gripper_pos = [0.0]
        self.wrist_img = {}
        self.display_image = True

        # Left arm
        self.curr_left_joint = []
        self.curr_left_end_pos = np.full(7, 0.0, dtype=np.float32)
        self.curr_left_end_pos[6] = 1.0

        # self.classifier=config.cls_keys[0]
        self.img_queue = queue.Queue(maxsize=1)
        self.dis_images = {}
        if self.display_image:
            self.displayer = ImageDisplayer(self.img_queue, "visualizer")
            self.displayer.start()

        self.init_pub_sub_node()
        print("Initialized Agilex")

    def update_config(self, config):
        self.config = config
        self.gripper_sleep = config.GRIPPER_SLEEP
        self.gripper_open = config.gripper_open
        self.gripper_close = config.gripper_close
        self.topic_prefix = config.ARM
        self.rgb_cam_dict = config.CAMERAS
        self.depth_cam_dict = config.DEPTH_CAMERAS

    @property
    def curr_ep(self):
        return self.curr_end_pos

    def set_position_mode(self, arm="B"):
        return
        mode = 1
        drage_type = 0
        cart_k = [400, 1000, 400, 20, 20, 20, 10]
        cart_d = [0.7, 0.7, 0.7, 0.6, 0.6, 0.6, 1]
        gripper_force = 0.5
        res = self.send_config_request(arm, mode, cart_k, cart_d, gripper_force)

    def set_impendence_mode(self, cart_k, cart_d, arm="B"):
        return
        mode = 3
        drage_type = 0
        gripper_force = 0.5
        res = self.send_config_request(arm, mode, cart_k, cart_d, gripper_force)

    def set_force_mode(self, arm):
        return
        mode = 2
        drage_type = 0
        gripper_force = 0.5
        cart_k = [1500, 800, 600, 55, 70, 55, 20]
        cart_d = [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1]
        res = self.send_config_request(arm, mode, cart_k, cart_d, gripper_force)

    def send_config_request(
        self, arm, mode, cart_k, cart_d, gripper_force, drag_type=0
    ):
        return
        """
        发送力控配置请求
        """
        try:
            # 创建请求对象
            request = ConfigForceModeRequest()
            request.arm = arm
            request.mode = mode
            request.cart_k = cart_k
            request.cart_d = cart_d
            request.gripper_force = gripper_force
            request.drag_type = drag_type

            rospy.loginfo("发送力控配置请求...")

            # 调用服务
            response = self.config_force_mode(request)

            return response.res

        except rospy.ServiceException as e:
            rospy.logerr("服务调用失败: %s", e)
            return False

    def reset_robot_force_config(self):
        return
        # try:
        #    fc_mode = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        #    fc_mass = [500, 500, 500, 20, 10, 20]
        #    fc_damping = [600, 600, 600, 100, 100, 100]
        #    fc_stiffness = [400, 600, 400, 1, 1, 1]
        #    fc_speed = [200, 200, 200, 3, 3, 3]
        #    gripper_force = 50
        #    if hasattr(self.config, 'FORCE_PARAM'):
        #        fc_mode = self.config.FORCE_PARAM['fc_mode']
        #        fc_mass = self.config.FORCE_PARAM['fc_mass']
        #        fc_damping = self.config.FORCE_PARAM['fc_damping']
        #        fc_stiffness = self.config.FORCE_PARAM['fc_stiffness']
        #        fc_speed = self.config.FORCE_PARAM['fc_speed']
        #        gripper_force = self.config.FORCE_PARAM['gripper_force']
        #    config_force = rospy.ServiceProxy('/set_force_param', ConfigForce)
        #    resp = config_force(fc_mode=fc_mode, fc_mass=fc_mass, fc_damping=fc_damping, fc_stiffness=fc_stiffness, fc_speed=fc_speed, gripper_force=gripper_force)
        #    print("Service call:", resp.res)
        # except rospy.ServiceException as e:
        #    print("Service call failed:", e)

    def set_force_config(self):
        return
        # return
        # try:
        #    fc_mode = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        #    fc_mass = [500, 500, 500, 20, 10, 20]
        #    fc_damping = [600, 600, 600, 100, 100, 100]
        #    fc_stiffness = [400, 600, 400, 1, 1, 1]
        #    fc_speed = [200, 200, 200, 3, 3, 3]
        #    gripper_force = 50
        #    config_force = rospy.ServiceProxy('/set_force_param', ConfigForce)
        #    resp = config_force(fc_mode=fc_mode, fc_mass=fc_mass, fc_damping=fc_damping, fc_stiffness=fc_stiffness, fc_speed=fc_speed, gripper_force=gripper_force)
        #    print("Service call:", resp.res)
        # except rospy.ServiceException as e:
        #    print("Service call failed:", e)
        # time.sleep(2)

    def init_pub_sub_node(self):
        print("Init node")
        if rospy.get_node_uri():
            print("Node has been initialzed already")
        else:
            rospy.init_node(f"hilserl_robot_interface", anonymous=True)
        self.joint_sub = rospy.Subscriber(
            self.topic_prefix + "/joint_state", JointState, self.update_curr_joint
        )
        self.end_pose_euler_sub = rospy.Subscriber(
            self.topic_prefix + "/end_pose_quat", Pose, self.update_curr_end_pos
        )
        self.end_pose_vel_sub = rospy.Subscriber(
            self.topic_prefix + "/end_pose_vel", Twist, self.update_curr_end_vel
        )
        self.end_force_sub = rospy.Subscriber(
            self.topic_prefix + "/end_force", WrenchStamped, self.update_curr_end_force
        )
        self.gripper_state_sub = rospy.Subscriber(
            f"{self.topic_prefix}/gripper_angle", Float64, self.update_gripper_state
        )
        self.gripper_grip_status = rospy.Subscriber(
            f"{self.topic_prefix}/gripper_grip_status", Int32, self.update_grip_status
        )
        self.cameras_subscrib = {}
        for key, values in self.rgb_cam_dict.items():
            self.cameras_subscrib[key] = rospy.Subscriber(
                values,
                Image,
                partial(self.img_callback, key=key),
                queue_size=1,
                tcp_nodelay=True,
            )

        for key, values in self.depth_cam_dict.items():
            self.cameras_subscrib[key] = rospy.Subscriber(
                values,
                Image,
                partial(self.depth_img_callback, key=key),
                queue_size=1,
                tcp_nodelay=True,
            )
        self.end_pose_pub = rospy.Publisher(
            self.topic_prefix + "/control_pose", Pose, queue_size=1
        )
        self.movel_end_pose_pub = rospy.Publisher(
            self.topic_prefix + "/control_pose_movel", Pose, queue_size=1
        )
        self.gripper_pub = rospy.Publisher(
            f"{self.topic_prefix}/control_gripper", Float64, queue_size=1
        )
        self.joint_pub = rospy.Publisher(
            self.topic_prefix + "/control_joint", JointState, queue_size=1
        )

        # Left arm hack name
        self.left_end_pose_euler_sub = rospy.Subscriber(
            "marvin_A" + "/end_pose_quat", Pose, self.update_curr_left_end_pos
        )
        self.left_joint_sub = rospy.Subscriber(
            "marvin_A" + "/joint_state", JointState, self.update_curr_left_joint
        )
        self.left_joint_pub = rospy.Publisher(
            "marvin_A" + "/control_joint", JointState, queue_size=1
        )
        self.left_end_pose_pub = rospy.Publisher(
            "marvin_A" + "/control_pose", Pose, queue_size=1
        )
        self.left_gripper_pub = rospy.Publisher(
            "marvin_A" + "/control_gripper", Float64, queue_size=1
        )
        # Important for update first frame data
        time.sleep(0.5)

        # rospy.wait_for_service("set_arm_force_param")
        # try:
        #    # 创建服务代理
        #    self.config_force_mode = rospy.ServiceProxy('set_arm_force_param', ConfigForceMode)
        #    rospy.loginfo("力控配置服务连接成功")
        # except rospy.ServiceException as e:
        #    rospy.logerr("创建服务代理失败: %s", e)
        #    sys.exit(1)

    def move_z(self, dz):
        target_pose = copy.deepcopy(self.curr_end_pos)
        target_pose[2] += dz
        self.send_pos_command(target_pose)

    def update_curr_joint(self, joint_state):
        self.curr_joint = list(joint_state.position)
        # print(f"joint state: {self.curr_joint}")

    def update_curr_end_pos(self, pose_rot):
        end_pose = []
        end_pose.append(pose_rot.position.x)
        end_pose.append(pose_rot.position.y)
        end_pose.append(pose_rot.position.z)
        end_pose.append(pose_rot.orientation.x)
        end_pose.append(pose_rot.orientation.y)
        end_pose.append(pose_rot.orientation.z)
        end_pose.append(pose_rot.orientation.w)
        self.curr_end_pos = np.array(end_pose)
        # joint_angle = self.compute_ik(end_pose)
        # print(f"pos: {end_pose}\n")

    def update_curr_left_joint(self, joint_state):
        self.curr_left_joint = list(joint_state.position)
        # print(f"joint state: {self.curr_joint}")

    def update_curr_left_end_pos(self, pose_rot):
        end_pose = []
        end_pose.append(pose_rot.position.x)
        end_pose.append(pose_rot.position.y)
        end_pose.append(pose_rot.position.z)
        end_pose.append(pose_rot.orientation.x)
        end_pose.append(pose_rot.orientation.y)
        end_pose.append(pose_rot.orientation.z)
        end_pose.append(pose_rot.orientation.w)
        self.curr_left_end_pos = np.array(end_pose)

    def update_curr_end_vel(self, tcp_vel):
        self.curr_vel[:3] = tcp_vel.linear.x, tcp_vel.linear.y, tcp_vel.linear.z
        self.curr_vel[3:] = tcp_vel.angular.x, tcp_vel.angular.y, tcp_vel.angular.z

    def update_curr_end_force(self, tcp_force):
        self.curr_force = [
            tcp_force.wrench.force.x,
            tcp_force.wrench.force.y,
            tcp_force.wrench.force.z,
            tcp_force.wrench.torque.x,
            tcp_force.wrench.torque.y,
            tcp_force.wrench.torque.z,
        ]

    def update_gripper_state(self, gripper_state):
        # print(f"get gripper val {gripper_state}")
        factor = 0.01
        range = max(self.gripper_open - self.gripper_close, 1)
        self.curr_gripper_pos = [
            np.clip((gripper_state.data - self.gripper_close) / range, 0.0, 1.0)
        ]

    def update_grip_status(self, status):
        self.grip_status = status.data

    def img_callback(self, image, key):
        cv_image = imgmsg_to_cv2(image)
        if image.encoding == "rgb8":
            cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)
        cropped_rgb = (
            self.config.IMAGE_CROP[key](cv_image)
            if key in self.config.IMAGE_CROP
            else cv_image
        )

        resized = cv2.resize(cropped_rgb, (128, 128))
        self.wrist_img[key] = resized
        # TODO(jq): split to cls crop and obs crop
        # if key == self.classifier:
        #    key += "cls"
        # cv_image = self.cv_bridge.imgmsg_to_cv2(image, desired_encoding="bgr8")
        # cropped_rgb = (
        #     self.config.IMAGE_CROP[key](cv_image)
        #     if key in self.config.IMAGE_CROP
        #     else cv_image
        # )
        # resized = cv2.resize(cropped_rgb, (128, 128))
        # self.wrist_img[key] = resized
        # print("dict wrist_img now have 5 imgs")

    def depth_img_callback(self, image, key):
        # TODO consider depth format
        cv_image = imgmsg_to_cv2(image)
        cropped_rgb = (
            self.config.IMAGE_CROP[key](cv_image)
            if key in self.config.IMAGE_CROP
            else cv_image
        )
        resized = cv2.resize(cropped_rgb, (128, 128))
        scaled_depth = cv2.convertScaleAbs(resized, alpha=0.03)  # alpha控制对比度
        pseudo_rgb = cv2.applyColorMap(scaled_depth, cv2.COLORMAP_JET)  #
        # resized = cv2.cvtColor(pseudo_rgb, cv2.COLOR_GRAY2BGR)
        self.wrist_img[key] = pseudo_rgb

    def send_pos_command(self, pos: np.ndarray):
        """Internal function to send position command to the robot."""
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = pos[:3]
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ) = pos[3:]
        self.end_pose_pub.publish(pose)

    def movel(self, pos: np.ndarray, arm="B"):
        """Internal function to send position command to the robot."""
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = pos[:3]
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ) = pos[3:]
        # self.movel_end_pose_pub.publish(pose)
        if arm == "B":
            self.end_pose_pub.publish(pose)
        if arm == "A":
            self.left_end_pose_pub.publish(pose)

    def send_joint_command(self, joint: np.ndarray, arm="B"):
        joint_state_msg = JointState()
        joint_state_msg.header = Header()
        joint_state_msg.header.stamp = rospy.Time.now()
        joint_state_msg.name = [
            "joint0",
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
        ]
        joint_state_msg.position = joint
        if arm == "B":
            self.joint_pub.publish(joint_state_msg)
        else:
            self.left_joint_pub.publish(joint_state_msg)

    def send_gripper_command(self, pos: float, arm="B", mode="binary"):
        """Internal function to send gripper command to the robot."""
        if mode == "binary":
            if (
                pos <= -0.5
                # and (self.curr_gripper_pos[0] > 0.85)
                # and (time.time() - self.last_gripper_act > self.gripper_sleep)
            ):  # close gripper
                # specified for nong fu shan quan bottole
                if arm == "B":
                    self.gripper_pub.publish(self.gripper_close)
                else:
                    self.left_gripper_pub.publish(self.gripper_close)
                self.last_gripper_act = time.time()
            elif (
                pos >= 0.5
                # and (self.curr_gripper_pos[0] < 0.85)
            ):  # open gripper
                if arm == "B":
                    self.gripper_pub.publish(self.gripper_open)
                else:
                    self.gripper_pub.publish(self.gripper_open)
                self.last_gripper_act = time.time()
            else:
                return
        else:
            self.gripper_pub.publish(pos)

    def get_obs(self) -> dict:
        state_observation = {
            "tcp_pose": self.curr_end_pos,
            "tcp_vel": self.curr_vel,
            "gripper_pose": self.curr_gripper_pos,
            # "tcp_force": self.currforce,
            # "tcp_torque": self.currtorque,
            "tcp_force": self.curr_force[:3],
            "tcp_torque": self.curr_force[3:],
            "grip_status": self.grip_status,
        }
        if self.display_image:
            display_key = ["observation.images.wrist", "wrist2", "cls"]
            dis_images = {}
            for key in display_key:
                if key in self.wrist_img.keys():
                    dis_images[key] = self.wrist_img[key].copy()
            if not self.img_queue.empty():
                try:
                    self.img_queue.get_nowait()
                except queue.Empty:
                    pass
            self.img_queue.put(dis_images)

        for key in self.wrist_img.keys():
            self.wrist_img[key] = self.wrist_img[key].transpose(2, 0, 1)
        return copy.deepcopy(dict(images=self.wrist_img, state=state_observation))
