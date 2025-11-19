#!/usr/bin/env python
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
import cv2
import queue
import threading

class InteractiveImageSubscriber:
    def __init__(self, topic_name='/camera2/d435_2/color/image_raw'):
        rospy.init_node('interactive_image_subscriber', anonymous=True)
        
        self.bridge = CvBridge()
        # 创建一个线程安全的队列，用于从回调线程向主线程传递图像
        self.image_queue = queue.Queue(maxsize=2)  # 设置较小容量避免延迟
        self.shutdown_signal = False
        
        self.subscription = rospy.Subscriber(
            topic_name,
            Image,
            self.image_callback,
            queue_size=1,
            buff_size=2**24
        )
        
        # 鼠标交互变量
        self.drawing = False
        self.ix, self.iy = -1, -1
        self.jx, self.jy = -1, -1
        
        self.window_name = "ROS1_Image_Viewer"
        # 在主线程中创建窗口和设置鼠标回调
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
        rospy.loginfo(f"已订阅话题: {topic_name}")
        rospy.loginfo("使用说明: 鼠标拖拽框选区域，按'S'键保存坐标，按'Q'键退出")

    def image_callback(self, msg):
        """
        ROS图像回调函数。此函数在ROS自己的线程中调用。
        只做最核心的工作：转换图像并放入队列。务必快速执行，避免阻塞。
        """
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            # 非阻塞方式尝试放入队列。如果队列已满，则丢弃最旧的一帧，确保处理最新图像。
            if self.image_queue.full():
                try:
                    _ = self.image_queue.get_nowait()  # 丢弃最旧的一帧
                except queue.Empty:
                    pass
            self.image_queue.put_nowait(cv_image)
        except CvBridgeError as e:
            rospy.logerr(f"图像转换错误: {e}")
        except queue.Full:
            # 忽略队列已满的异常
            pass
        except Exception as e:
            rospy.logerr(f"图像回调中发生未知错误: {e}")

    def mouse_callback(self, event, x, y, flags, param):
        """鼠标回调函数（此函数在拥有OpenCV窗口的线程，即主线程中执行）"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.ix, self.iy = x, y
            self.jx, self.jy = x, y
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.jx, self.jy = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.jx, self.jy = x, y
            if self.ix > self.jx:
                self.ix, self.jx = self.jx, self.ix
            if self.iy > self.jy:
                self.iy, self.jy = self.jy, self.iy
            rospy.loginfo(f"框选区域: 左上({self.ix}, {self.iy}) - 右下({self.jx}, {self.jy})")

    def display_loop(self):
        """
        主显示循环。在主线程中运行，负责从队列取图、显示和处理交互。
        所有OpenCV的窗口操作（imshow, waitKey）都集中在这里。
        """
        while not self.shutdown_signal and not rospy.is_shutdown():
            try:
                # 等待获取一帧图像，设置超时以定期检查退出条件
                cv_image = self.image_queue.get(timeout=0.5)
            except queue.Empty:
                # 如果超时没有得到新图像，继续循环
                continue

            # 处理图像显示
            display_image = cv_image.copy()
            if self.drawing or (self.ix != -1 and self.iy != -1 and self.jx != -1 and self.jy != -1):
                overlay = display_image.copy()
                cv2.rectangle(overlay, (self.ix, self.iy), (self.jx, self.jy), (0, 255, 0), -1)
                cv2.addWeighted(overlay, 0.3, display_image, 0.7, 0, display_image)
                cv2.rectangle(display_image, (self.ix, self.iy), (self.jx, self.jy), (0, 255, 0), 2)
                coord_text = f"({self.ix}, {self.iy}) - ({self.jx}, {self.jy})"
                cv2.putText(display_image, coord_text, (self.ix, self.iy-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # 显示图像 - 这在主线程中是安全的
            cv2.imshow(self.window_name, display_image)
            
            # 处理键盘输入 - waitKey必须与imshow在同一线程
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s') or key == ord('S'):
                if self.ix != -1 and self.iy != -1 and self.jx != -1 and self.jy != -1:
                    self.save_coordinates()
            elif key == ord('q') or key == ord('Q'):
                rospy.loginfo("接收到退出信号，正在关闭...")
                self.shutdown_signal = True
                break

        # 循环结束，清理窗口
        cv2.destroyWindow(self.window_name)
        cv2.destroyAllWindows()
        rospy.signal_shutdown("用户退出")

    def save_coordinates(self):
        """保存坐标信息"""
        width = self.jx - self.ix
        height = self.jy - self.iy
        print("\n" + "="*50)
        print("区域框选坐标信息:")
        print(f"左上角坐标: ({self.ix}, {self.iy})")
        print(f"右下角坐标: ({self.jx}, {self.jy})")
        print(f"区域宽度: {width} 像素")
        print(f"区域高度: {height} 像素")
        print(f"区域面积: {width * height} 像素²")
        print("="*50)

    def run(self):
        """主运行循环"""
        # 启动显示循环（此函数在主线程中运行）
        self.display_loop()

def main():
    try:
        topic_name = '/wrist1/color/image_raw'  # 请根据实际情况修改
        node = InteractiveImageSubscriber(topic_name)
        node.run()
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"程序运行出错: {e}")
    finally:
        cv2.destroyAllWindows()
        print("程序已安全退出")

if __name__ == '__main__':
    main()
