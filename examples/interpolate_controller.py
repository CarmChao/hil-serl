#!/usr/bin/env python3

import rospy
import numpy as np
import time
import sys
from geometry_msgs.msg import Pose, Point, Quaternion
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from tf.transformations import quaternion_matrix, quaternion_from_matrix
from threading import Thread, Lock
from marvin_robot.srv import ConfigForceMode
from marvin_robot.srv import ConfigForceModeRequest


from pynput import keyboard

class KeyboardListener:
    """
    使用pynput的键盘监听器 (独立线程版)
    """
    def __init__(self):
        self.listener = None
        self.is_listening = False
        self.save_requested = False
        self.lock = Lock()
        self.quit_requested = False
        
    def on_press(self, key):
        """
        按键按下回调函数
        """
        try:
            if hasattr(key, 'char') and key.char is not None:
                key_char = key.char.lower()
                if key_char == 's':
                    with self.lock:
                        self.save_requested = True
                    rospy.loginfo("检测到保存指令 (S键)")
                elif key_char == 'q':
                    with self.lock:
                        self.quit_requested = True
                    rospy.loginfo("检测到退出指令 (Q键)")
        except AttributeError:
            if key == keyboard.Key.esc:
                with self.lock:
                    self.quit_requested = True
                rospy.loginfo("检测到退出指令 (ESC键)")
    
    def start_listener(self):
        """
        在独立线程中启动键盘监听
        """
        def listener_thread():
            with keyboard.Listener(on_press=self.on_press) as listener:
                self.listener = listener
                self.is_listening = True
                rospy.loginfo("键盘监听线程已启动")
                listener.join()
        
        # 创建并启动监听线程
        self.thread = Thread(target=listener_thread, daemon=True)
        self.thread.start()
    
    def should_save(self):
        """
        检查是否有保存请求
        """
        with self.lock:
            if self.save_requested:
                self.save_requested = False
                return True
        return False
    
    def should_quit(self):
        """
        检查是否有退出请求
        """
        with self.lock:
            return self.quit_requested
    
    def stop_listener(self):
        """
        停止键盘监听
        """
        if self.listener and self.is_listening:
            self.listener.stop()
            self.is_listening = False

class LinearInterpolator:
    """
    机械臂末端线性插值器
    实现位置和姿态的平滑插值
    """
    
    def __init__(self):
        self.current_pose = None
        self.target_pose = None
        self.is_moving = False
        
    def set_current_pose(self, pose_msg):
        """设置当前位姿"""
        self.current_pose = pose_msg
        
    def set_target_pose(self, pose_msg):
        """设置目标位姿"""
        self.target_pose = pose_msg
        self.is_moving = True
        
    def pose_to_numpy(self, pose_msg):
        """将Pose消息转换为numpy数组 [x, y, z, qx, qy, qz, qw]"""
        position = [
            pose_msg.position.x,
            pose_msg.position.y, 
            pose_msg.position.z
        ]
        orientation = [
            pose_msg.orientation.x,
            pose_msg.orientation.y,
            pose_msg.orientation.z,
            pose_msg.orientation.w
        ]
        return np.array(position + orientation)
    
    def numpy_to_pose(self, np_array):
        """将numpy数组转换回Pose消息"""
        pose = Pose()
        pose.position.x = np_array[0]
        pose.position.y = np_array[1]
        pose.position.z = np_array[2]
        pose.orientation.x = np_array[3]
        pose.orientation.y = np_array[4]
        pose.orientation.z = np_array[5]
        pose.orientation.w = np_array[6]
        return pose
    
    def linear_interpolate_pose(self, start_pose, end_pose, num_points, current_step):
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
        if current_step >= num_points:
            return end_pose
            
        # 转换为numpy数组
        start_pos = np.array([start_pose.position.x, start_pose.position.y, start_pose.position.z])
        end_pos = np.array([end_pose.position.x, end_pose.position.y, end_pose.position.z])
        
        # 位置线性插值
        t = current_step / float(num_points - 1) if num_points > 1 else 1.0
        interp_pos = start_pos + t * (end_pos - start_pos)
        
        # 姿态球面线性插值(SLERP)
        start_quat = [
            start_pose.orientation.x,
            start_pose.orientation.y, 
            start_pose.orientation.z,
            start_pose.orientation.w
        ]
        
        end_quat = [
            end_pose.orientation.x,
            end_pose.orientation.y,
            end_pose.orientation.z, 
            end_pose.orientation.w
        ]
        
        key_times = [0, 1]
        key_rots = R.from_quat([start_quat, end_quat])
        slerp = Slerp(key_times, key_rots)
        
        # 使用球面线性插值
        interp_rot = slerp(t)
        interp_quat = interp_rot.as_quat()
        
        # 构建插值后的位姿
        result_pose = Pose()
        result_pose.position.x = interp_pos[0]
        result_pose.position.y = interp_pos[1] 
        result_pose.position.z = interp_pos[2]
        result_pose.orientation.x = interp_quat[0]
        result_pose.orientation.y = interp_quat[1]
        result_pose.orientation.z = interp_quat[2]
        result_pose.orientation.w = interp_quat[3]
        
        return result_pose
    
    def calculate_interpolation_steps(self, max_linear_velocity=0.1, control_rate=10):
        """
        根据最大线速度计算需要的插值步数
        
        参数:
            max_linear_velocity: 最大线速度(m/s)
            control_rate: 控制频率(Hz)
        """
        if self.current_pose is None or self.target_pose is None:
            return 0
            
        # 计算两点间距离
        start_pos = np.array([
            self.current_pose.position.x, 
            self.current_pose.position.y, 
            self.current_pose.position.z
        ])
        end_pos = np.array([
            self.target_pose.position.x,
            self.target_pose.position.y, 
            self.target_pose.position.z
        ])
        
        distance = np.linalg.norm(end_pos - start_pos)
        
        # 计算需要的时间和控制步数
        time_needed = distance / max_linear_velocity
        num_steps = int(time_needed * control_rate)
        
        return max(num_steps, 1)  # 至少1步

class MarvinArmController:
    """
    MARVIN机械臂末端线性插值控制器
    """
    
    def __init__(self):
        rospy.init_node('marvin_arm_interpolation_controller', anonymous=True)
        
        # 初始化插值器
        self.interpolator = LinearInterpolator()
        
        self.key_listener = KeyboardListener()
        self.key_listener.start_listener()  # 启动独立的监听线程
        
        # 运动控制参数
        self.control_rate = 10  # Hz
        self.max_linear_velocity = 0.1  # m/s
        self.is_moving = False
        self.current_step = 0
        self.total_steps = 0
        self.start_pose = None
        
        # 保存的位置列表
        self.saved_positions = []
        
        # ROS发布器和订阅器
        self.end_pose_sub = rospy.Subscriber(
            '/marvin_B/end_pose_quat', 
            Pose,
            self.end_pose_callback
        )
        
        self.control_pub = rospy.Publisher(
            '/marvin_B/control_pose', 
            Pose,
            queue_size=10
        )
        
        # 用于测试的目标位姿发布器
        self.target_pub = rospy.Publisher(
            '/marvin/test_target_pose',
            Pose, 
            queue_size=10
        )
        
        rospy.loginfo("MARVIN机械臂插值控制器初始化完成")
        rospy.loginfo("按 's' 键保存当前位置，按 'q' 键退出程序")

        rospy.loginfo("等待力控配置服务...")
        rospy.wait_for_service('set_arm_force_param')

        try:
            # 创建服务代理
            self.config_force_mode = rospy.ServiceProxy('set_arm_force_param', ConfigForceMode)
            rospy.loginfo("力控配置服务连接成功")
        except rospy.ServiceException as e:
            rospy.logerr("创建服务代理失败: %s", e)
            sys.exit(1)

        
    def __del__(self):
        """析构函数，清理键盘监听器"""
        if hasattr(self, 'key_listener'):
            self.key_listener.cleanup()
        
    def end_pose_callback(self, pose_msg):
        """
        当前末端位姿回调函数
        """
        self.interpolator.set_current_pose(pose_msg)
        self.check_keyboard_input()

    def send_config_request(self, arm, mode, cart_k, cart_d, gripper_force, drag_type=0):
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

        
    def set_target_pose(self, target_pose):
        """
        设置目标位姿并开始插值运动
        """
        if self.interpolator.current_pose is None:
            rospy.logwarn("尚未收到当前末端位姿，无法开始运动")
            return False
            
        self.interpolator.set_target_pose(target_pose)
        self.start_pose = self.interpolator.current_pose
        self.total_steps = self.interpolator.calculate_interpolation_steps(
            self.max_linear_velocity, self.control_rate
        )
        self.current_step = 0
        self.is_moving = True
        
        rospy.loginfo(f"开始向目标位姿运动，总步数: {self.total_steps}")
        return True
    
    def publish_control_pose(self, pose):
        """
        发布控制位姿
        """
        #print(f"pub pose: {pose}")
        self.control_pub.publish(pose)
        
    def save_current_position(self):
        """
        保存当前机械臂末端位置到文件
        """
        if self.interpolator.current_pose is None:
            rospy.logwarn("没有可用的当前位置数据")
            return False
            
        # 获取当前位姿
        current_pose = self.interpolator.pose_to_numpy(self.interpolator.current_pose)
        res_str = "["
        for pos in current_pose:
            res_str += f"{pos}, "
        print(f"current_pose: {res_str}")
            
    
    def check_keyboard_input(self):
        """
        检查键盘输入并处理
        """
        if self.key_listener.should_save():
            self.save_current_position()
    
    def create_test_pose(self, x, y, z, roll=0, pitch=0, yaw=0):
        """
        创建测试位姿
        """
        pose = Pose()
        pose.position.x = 0.455
        pose.position.y = -0.286 
        pose.position.z = 0.226
        
        # 将欧拉角转换为四元数
        pose.orientation.x = -0.02068
        pose.orientation.y = 0.7042
        pose.orientation.z = 0.093
        pose.orientation.w = 0.70357
        
        return pose
    
    def run_interpolation_test(self, test_target, max_diff=0.01):
        """
        运行插值测试
        """
        rate = rospy.Rate(self.control_rate)
        
        # 等待收到当前位姿
        rospy.loginfo("等待接收当前末端位姿...")
        while not rospy.is_shutdown() and self.interpolator.current_pose is None:
            rate.sleep()
        
        rospy.loginfo("已收到当前末端位姿，开始测试")
        
        # 发布测试目标位姿用于可视化
        test_target_stamped = Pose()
        test_target_stamped = test_target
        self.target_pub.publish(test_target_stamped)
        
        # 开始运动
        if not self.set_target_pose(test_target):
            return False
            
        # 主控制循环
        while not rospy.is_shutdown():
            # 检查键盘输入
            
            if self.is_moving:
                # 计算当前插值位姿
                interp_pose = self.interpolator.linear_interpolate_pose(
                    self.start_pose, 
                    test_target, 
                    self.total_steps,
                    self.current_step
                )
                
                # 发布控制位姿
                self.publish_control_pose(interp_pose)
                
                # 显示进度
                if self.current_step % 10 == 0:  # 每10步打印一次
                    progress = (self.current_step / self.total_steps) * 100
                    rospy.loginfo(f"运动进度: {progress:.1f}%")
                
                self.current_step += 1
                
                # 检查是否到达目标
                if self.current_step >= self.total_steps:
                    rospy.loginfo("运动完成！")
                    start_time = time.time()
                    while time.time() - start_time < 10.0:
                        all_pos_diff = np.abs(self.interpolator.pose_to_numpy(test_target) - self.interpolator.pose_to_numpy(self.interpolator.current_pose)).sum()
                        print(f"all_ps dif {all_pos_diff}")
                        if all_pos_diff > max_diff:
                            self.publish_control_pose(test_target)
                            time.sleep(0.1)
                        else:
                            break
                    self.is_moving = False
                    
                    # 发布最终位姿确保到达目标
                    self.publish_control_pose(test_target)
                    break
            
            rate.sleep()
        
        return True

def main():
    try:
        controller = MarvinArmController()
        
        # 运行单次
        grab_pos = [0.45942797517316997, -0.24267192570228685, 0.3245292141748562, 0.013204009878879127, 0.6807241786497249, 0.009736423650606455, 0.7323560942460108]
        contact_grab_pos = [0.45942797517316997, -0.22967192570228685, 0.3245292141748562, 0.013204009878879127, 0.6807241786497249, 0.009736423650606455, 0.7323560942460108]
        above_grab_pos = [0.45942797517316997, -0.21067192570228685, 0.3245292141748562, 0.013204009878879127, 0.6807241786497249, 0.009736423650606455, 0.7323560942460108]
        above_pos = [0.4923785337006833, -0.19335733105661507, 0.23068893457496925, 0.03093506285509274, 0.6863569653365857, 0.016093935434913505, 0.7264283331907706]
        contact_pos = [0.4923785337006833, -0.20335733105661507, 0.23068893457496925, 0.03093506285509274, 0.6863569653365857, 0.016093935434913505, 0.7264283331907706]
        insert_pos = [0.4923785337006833, -0.21335733105661507, 0.23068893457496925, 0.03093506285509274, 0.6863569653365857, 0.016093935434913505, 0.7264283331907706]
        #insert_pos = [
        while not rospy.is_shutdown():
            time.sleep(2.0)
            continue
            arm = 'B'
            mode = 1
            drage_type = 0
            cart_k = [400, 1000, 400, 20, 20, 20, 10]
            cart_d = [0.7, 0.7, 0.7, 0.6, 0.6, 0.6, 1]
            gripper_force = 0.5
            res = controller.send_config_request(arm, mode, cart_k, cart_d, gripper_force)
            print(f"config pos mode, res {res}")
            test_target = Pose()
            test_target = controller.interpolator.numpy_to_pose(above_grab_pos)        
            if not controller.run_interpolation_test(test_target, 0.01):
                break
                
            time.sleep(2.0)
            
            
            test_target = controller.interpolator.numpy_to_pose(above_pos)
            if not controller.run_interpolation_test(test_target):
                break
                
            time.sleep(2.0)

            test_target = controller.interpolator.numpy_to_pose(contact_pos)
            if not controller.run_interpolation_test(test_target):
                break
            arm = 'B'
            mode = 3
            drage_type = 0
            cart_k = [800, 2000, 800, 20, 20, 20, 10]
            cart_d = [0.7, 0.7, 0.7, 0.6, 0.6, 0.6, 1]
            gripper_force = 0.5
            res = controller.send_config_request(arm, mode, cart_k, cart_d, gripper_force)
            print(f"config force mode, res {res}")
            if not res:
                break
            test_target = controller.interpolator.numpy_to_pose(insert_pos)
            if not controller.run_interpolation_test(test_target, 0.01):
                break 
            time.sleep(2.0)

            plug_pos = insert_pos.copy()
            plug_pos[1] += 0.05
            test_target = controller.interpolator.numpy_to_pose(plug_pos)
            if not controller.run_interpolation_test(test_target, 0.01):
                break 
            time.sleep(2.0)

            arm = 'B'
            mode = 1
            drage_type = 0
            cart_k = [400, 1000, 400, 20, 20, 20, 10]
            cart_d = [0.7, 0.7, 0.7, 0.6, 0.6, 0.6, 1]
            gripper_force = 0.5
            res = controller.send_config_request(arm, mode, cart_k, cart_d, gripper_force)

            test_target = controller.interpolator.numpy_to_pose(above_grab_pos)        
            if not controller.run_interpolation_test(test_target):
                break
            time.sleep(1.0)       

            test_target = controller.interpolator.numpy_to_pose(contact_grab_pos)        
            if not controller.run_interpolation_test(test_target):
                break
            time.sleep(1.0)

            arm = 'B'
            mode = 3
            drage_type = 0
            cart_k = [800, 2000, 800, 20, 20, 20, 10]
            cart_d = [0.7, 0.7, 0.7, 0.6, 0.6, 0.6, 1]
            gripper_force = 0.5
            res = controller.send_config_request(arm, mode, cart_k, cart_d, gripper_force)
            print(f"config force mode, res {res}")
            if not res:
                break
            test_target = controller.interpolator.numpy_to_pose(grab_pos)
            if not controller.run_interpolation_test(test_target, 0.01):
                break 
            time.sleep(2.0)

    except rospy.ROSInterruptException:
        rospy.loginfo("节点被用户中断")
    except Exception as e:
        rospy.logerr(f"节点运行错误: {str(e)}")
    finally:
        # 确保清理键盘监听器
        if 'controller' in locals():
            controller.key_listener.cleanup()

if __name__ == '__main__':
    main()
