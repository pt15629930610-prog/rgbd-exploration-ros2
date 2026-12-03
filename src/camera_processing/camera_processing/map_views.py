"""On-demand views controlled from the global OCC window."""
import subprocess
import sys

import cv2
import numpy as np
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .occ_mapping import OCCMapping


def depth_colors(msg, bridge):
    depth = bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough').astype(np.float32)
    if msg.encoding in ('16UC1', 'mono16'):
        depth *= .001
    valid = np.isfinite(depth) & (depth > 0)
    # Fixed 0..5 m scale so a colour keeps the same meaning between frames.
    levels = np.zeros(depth.shape, np.uint8)
    levels[valid] = np.clip(255 - 51*depth[valid], 0, 255)
    image = cv2.applyColorMap(levels, cv2.COLORMAP_JET)
    image[~valid] = 0
    return image


class MapViews:
    names = ('RGB', 'Depth', 'Local OCC', 'Cloud 3D')
    topics = {'RGB': '/rgbd_camera/image', 'Depth': '/rgbd_camera/depth_image'}
    height = 40

    def __init__(self, node):
        self.node = node
        self.bridge = CvBridge()
        self.width = 0
        self.local = self.cloud = None
        self.frames = {}
        self.subscriptions = {}
        self.windows = set()
        self.pending = []

    def click(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= y < self.height and 0 <= x < self.width:
            self.pending.append(self.names[x*len(self.names)//self.width])

    def hide(self, name):
        sub = self.subscriptions.pop(name, None)
        if sub is not None:
            self.node.destroy_subscription(sub)
        self.frames.pop(name, None)
        self.windows.discard(name)
        try:
            cv2.destroyWindow(name)
        except cv2.error:
            pass  # Already closed via the window manager.

    def toggle(self, name):
        if name == 'Cloud 3D':
            if self.cloud is None:
                # Keep Open3D and its event loop out of the mapping process.
                self.cloud = subprocess.Popen([sys.executable, '-m', 'camera_processing.open3d_viewer'])
            elif self.cloud.poll() is None:
                self.cloud.terminate()
            return
        if name in self.windows:
            self.hide(name)
            return
        if name in self.topics:
            def receive(msg):
                self.frames[name] = msg
            self.subscriptions[name] = self.node.create_subscription(
                Image, self.topics[name], receive, qos_profile_sensor_data)
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, 640, 480)
        self.windows.add(name)
        placeholder = np.zeros((360, 480, 3), np.uint8)
        cv2.putText(placeholder, 'Waiting for ' + name, (24, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (215, 215, 215), 1)
        cv2.imshow(name, placeholder)

    def refresh(self, name):
        if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
            self.hide(name)
            return
        if name == 'Local OCC':
            if self.local is None:
                return
            msg = self.local
            grid = np.asarray(msg.data, np.int8).reshape(msg.info.height, msg.info.width)
            image = OCCMapping.render_grid(grid.T[::-1, ::-1])
        else:
            msg = self.frames.pop(name, None)
            if msg is None:
                return
            image = (depth_colors(msg, self.bridge) if name == 'Depth'
                     else self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8'))
        cv2.imshow(name, image)

    def display(self, canvas):
        if self.cloud is not None and self.cloud.poll() is not None:
            if self.cloud.returncode > 0:
                self.node.get_logger().warning('Open3D viewer exited. Check the open3d installation.')
            self.cloud = None
        pending, self.pending = self.pending, []
        for name in pending:
            try:
                self.toggle(name)
            except (OSError, cv2.error, RuntimeError) as exc:
                self.node.get_logger().warning(f'{name}: {exc}')
                if name != 'Cloud 3D':
                    self.hide(name)
        for name in tuple(self.windows):
            try:
                self.refresh(name)
            except cv2.error:
                self.hide(name)
            except Exception as exc:
                self.node.get_logger().warning(f'{name}: {exc}')
                self.hide(name)
        self.width = canvas.shape[1]
        bar = np.full((self.height, self.width, 3), (32, 30, 26), np.uint8)
        for i, name in enumerate(self.names):
            left, right = i*self.width//4, (i+1)*self.width//4
            active = name in self.windows or (name == 'Cloud 3D' and self.cloud is not None)
            color = (88, 119, 26) if active else (76, 61, 49)
            cv2.rectangle(bar, (left+2, 3), (right-3, self.height-4), color, -1)
            size = min(.55, (right-left-12)/180)
            width = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0][0]
            cv2.putText(bar, name, ((left+right-width)//2, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        size, (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack((bar, canvas))

    def close(self):
        for name in tuple(self.windows):
            self.hide(name)
        if self.cloud is not None and self.cloud.poll() is None:
            self.cloud.terminate()
            try:
                self.cloud.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.cloud.kill()
                self.cloud.wait()
