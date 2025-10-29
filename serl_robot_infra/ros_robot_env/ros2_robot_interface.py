import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose, Twist, WrenchStamped
from std_msgs.msg import Float64, Int32
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
import numpy as np
import cv2
import copy
import threading
import time
from functools import partial
import queue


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


class RobotRosInterface(Node):
    def __init__(self, config):
        super().__init__("robot_ros_interface")
        self.update_config(config)
        self.grip_status = 0
        self.curr_joint = []
        self.curr_end_pos = np.full(7, 0.0, dtype=np.float32)
        self.curr_end_pos[6] = 1.0
        self.curr_vel = np.full(6, 0.0, dtype=np.float32)
        self.curr_force = [0.0] * 6
        self.curr_gripper_pos = [0.0]
        self.wrist_img = {}
        self.cv_bridge = CvBridge()
        self.display_image = True

        # self.classifier=config.cls_keys[0]
        self.img_queue = queue.Queue(maxsize=1)
        self.dis_images = {}
        if self.display_image:
            self.displayer = ImageDisplayer(self.img_queue, "visualizer")
            self.displayer.start()

        self.init_pub_sub_node()
        self.get_logger().info("Initialized Robot Interface")

        # 创建一个线程来运行自定义的事件循环
        self.spin_thread = threading.Thread(target=self.spin)
        self.spin_thread.start()

    def update_config(self, config):
        self.config = config
        self.gripper_sleep = config.GRIPPER_SLEEP
        self.gripper_open = config.gripper_open
        self.gripper_close = config.gripper_close
        self.topic_prefix = config.ARM
        self.rgb_cam_dict = config.CAMERAS
        self.depth_cam_dict = config.DEPTH_CAMERAS

    def reset_robot_force_config(self):
        print(f"Not implemented for ros2")

    def init_pub_sub_node(self):
        self.get_logger().info("Init node")
        self.joint_sub = self.create_subscription(
            JointState,
            self.topic_prefix + "/joint_states",
            self.update_curr_joint,
            qos_profile_sensor_data,
        )
        self.end_pose_euler_sub = self.create_subscription(
            Pose,
            self.topic_prefix + "/end_pose_quat",
            self.update_curr_end_pos,
            qos_profile_sensor_data,
        )
        self.end_pose_vel_sub = self.create_subscription(
            Twist,
            self.topic_prefix + "/end_pose_vel",
            self.update_curr_end_vel,
            qos_profile_sensor_data,
        )
        self.end_force_sub = self.create_subscription(
            WrenchStamped,
            self.topic_prefix + "/end_force",
            self.update_curr_end_force,
            qos_profile_sensor_data,
        )
        self.gripper_state_sub = self.create_subscription(
            Float64,
            f"{self.topic_prefix}/gripper_angle",
            self.update_gripper_state,
            qos_profile_sensor_data,
        )
        self.gripper_grip_status = self.create_subscription(
            Int32,
            f"{self.topic_prefix}/gripper_grip_status",
            self.update_grip_status,
            qos_profile_sensor_data,
        )
        self.cameras_subscrib = {}
        for key, values in self.rgb_cam_dict.items():
            self.cameras_subscrib[key] = self.create_subscription(
                Image,
                values,
                partial(self.img_callback, key=key),
                10,
            )

        for key, values in self.depth_cam_dict.items():
            self.get_logger().info(f"sub cam {key}, {values}")
            self.cameras_subscrib[key] = self.create_subscription(
                Image,
                values,
                partial(self.depth_img_callback, key=key),
                10,
            )
        self.end_pose_pub = self.create_publisher(
            Pose, self.topic_prefix + "/control_pose", 10
        )
        self.gripper_pub = self.create_publisher(
            Float64, f"{self.topic_prefix}/control_gripper", 10
        )
        self.joint_pub = self.create_publisher(
            JointState, self.topic_prefix + "/control_joint", 10
        )

    def spin(self):
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)  # 处理一次事件循环
            # 在这里可以添加其他需要在事件循环中执行的代码
            # 例如，可以在这里调用一些方法来处理消息

    def update_curr_joint(self, joint_state):
        self.curr_joint = list(joint_state.position)
        # self.get_logger().info(f"joint state: {self.curr_joint}")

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
        # self.get_logger().info(f"end pose: {self.curr_end_pos}")

    def update_curr_end_vel(self, tcp_vel):
        self.curr_vel[:3] = tcp_vel.linear.x, tcp_vel.linear.y, tcp_vel.linear.z
        self.curr_vel[3:] = tcp_vel.angular.x, tcp_vel.angular.y, tcp_vel.angular.z
        # self.get_logger().info(f"end vel: {self.curr_vel}")

    def update_curr_end_force(self, tcp_force):
        self.curr_force = [
            tcp_force.wrench.force.x,
            tcp_force.wrench.force.y,
            tcp_force.wrench.force.z,
            tcp_force.wrench.torque.x,
            tcp_force.wrench.torque.y,
            tcp_force.wrench.torque.z,
        ]
        # self.get_logger().info(f"end force: {self.curr_force}")

    def update_gripper_state(self, gripper_state):
        factor = 0.01
        range = max(self.gripper_open - self.gripper_close, 1)
        self.curr_gripper_pos = [
            np.clip((gripper_state.data - self.gripper_close) / range, 0.0, 1.0)
        ]
        # self.get_logger().info(f"gripper state: {self.curr_gripper_pos}")

    def update_grip_status(self, status):
        self.grip_status = status.data

    def img_callback(self, image, key):
        cv_image = self.cv_bridge.imgmsg_to_cv2(image, desired_encoding="bgr8")
        cropped_rgb = (
            self.config.IMAGE_CROP[key](cv_image)
            if key in self.config.IMAGE_CROP
            else cv_image
        )
        resized = cv2.resize(cropped_rgb, (128, 128))
        self.wrist_img[key] = resized
        if key == "wrist" and "cls" in self.config.IMAGE_CROP:
            cls_crop = self.config.IMAGE_CROP["cls"](cv_image)
            cls_resized = cv2.resize(cls_crop, (128, 128))
            self.wrist_img["cls"] = cls_resized
        # self.get_logger().info(f"received image {key}")

    def depth_img_callback(self, image, key):
        cv_image = self.cv_bridge.imgmsg_to_cv2(image, desired_encoding="passthrough")
        cropped_rgb = (
            self.config.IMAGE_CROP[key](cv_image)
            if key in self.config.IMAGE_CROP
            else cv_image
        )
        resized = cv2.resize(cropped_rgb, (128, 128))
        scaled_depth = cv2.convertScaleAbs(resized, alpha=0.03)  # alpha控制对比度
        pseudo_rgb = cv2.applyColorMap(scaled_depth, cv2.COLORMAP_JET)
        self.wrist_img[key] = pseudo_rgb
        # self.get_logger().info(f"received depth image {key}")

    def send_pos_command(self, pos: np.ndarray):
        """Internal function to send position command to the robot."""
        pose = Pose()
        pos = pos.astype(float)
        pose.position.x, pose.position.y, pose.position.z = pos[:3]
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ) = pos[3:]
        self.end_pose_pub.publish(pose)

    def send_joint_command(self, joint_pos):
        msg = JointState()

        # 设置时间戳
        msg.header.stamp = self.get_clock().now().to_msg()
        # 设置坐标系ID（根据URDF定义，有时可为空）
        msg.header.frame_id = ""

        # 指定要控制的关节名称（必须与URDF文件中定义的名称完全一致）
        msg.name = [
            "joint_1",
            "joint_2",
            "joint_3",
            "joint_4",
            "joint_5",
            "joint_6",
            "joint_7",
        ]

        # 设置关节的位置（弧度）、速度（弧度/秒）和力矩（牛顿·米）
        # 数组顺序与msg.name中的关节顺序一一对应
        msg.position = joint_pos  # 位置值
        msg.velocity = [0.0, 0.1, 0.0]  # 速度值
        msg.effort = []  # 力矩值（可选）

        # 发布消息
        self.joint_pub.publish(msg)

    def send_joint_command(self, joint: np.ndarray):
        joint_state_msg = JointState()
        # joint_state_msg.header = Header()
        # joint_state_msg.header.stamp = self.get_clock().now().to_msg()
        joint_state_msg.name = [
            "joint0",
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
        ]
        joint_state_msg.position = joint
        self.joint_pub.publish(joint_state_msg)

    def send_gripper_command(self, pos: float, mode="binary"):
        """Internal function to send gripper command to the robot."""
        msg = Float64()
        if mode == "binary":
            if (
                pos <= -0.5
                # and (self.curr_gripper_pos[0] > 0.85)
                # and (time.time() - self.last_gripper_act > self.gripper_sleep)
            ):  # close gripper
                # specified for nong fu shan quan bottole
                msg.data = float(self.gripper_close)
                self.gripper_pub.publish(msg)
                self.last_gripper_act = time.time()
            elif (
                pos >= 0.5
                # and (self.curr_gripper_pos[0] < 0.85)
            ):  # open gripper
                msg.data = float(self.gripper_open)
                self.gripper_pub.publish(msg)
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
            display_key = ["wrist", "wrist2", "cls", "side"]
            dis_images = {}
            for key in display_key:
                if key in self.wrist_img.keys():
                    dis_images[key] = self.wrist_img[key]
            if not self.img_queue.empty():
                try:
                    self.img_queue.get_nowait()
                except queue.Empty:
                    pass
            self.img_queue.put(dis_images)

        return copy.deepcopy(dict(images=self.wrist_img, state=state_observation))


# 主函数
def main():
    rclpy.init()  # 初始化 ROS 2
    config = DefaultEnvConfig()  # 假设你有一个配置类
    robot_interface = RobotRosInterface(config)  # 创建实例

    try:
        # 在这里可以执行其他需要在主线程中运行的代码
        while rclpy.ok():
            time.sleep(1)  # 主线程可以执行其他任务
    except KeyboardInterrupt:
        pass
    finally:
        robot_interface.destroy_node()  # 销毁节点
        rclpy.shutdown()  # 关闭 ROS 2


if __name__ == "__main__":
    main()
