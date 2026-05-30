#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2d_kcf_follow.py — KCF目标跟踪 + 2D地图RViz可视化

在 kcf_follow.py 基础上新增：
  - 订阅深度图像，通过相机内参将目标反投影到3D相机坐标系
  - 通过 TF 将相机坐标变换到 map 坐标系
  - 向 /tracking/marker  发布目标位置 Marker（圆柱体）
  - 向 /tracking/markers 发布 MarkerArray（圆柱体 + 标签 + 距离）
  - 向 /tracking/path    发布目标历史轨迹 Path
  - 无深度/TF 时退化：在 base_link 坐标系下发布方向箭头 Marker
  - 保留 /cmd_vel 速度控制（PD控制器）

订阅话题:
  /yolo/image                   (sensor_msgs/Image)           — YOLO标注帧
  /yolo/roi                     (sensor_msgs/RegionOfInterest) — YOLO检测框
  /camera/color/camera_info     (sensor_msgs/CameraInfo)       — 相机内参（可选）
  ~depth_topic (默认 /camera/depth/image_rect_raw)
                                (sensor_msgs/Image)            — 深度图

发布话题:
  /cmd_vel          (geometry_msgs/Twist)            — 速度指令
  /tracking/marker  (visualization_msgs/Marker)      — 目标圆柱标记
  /tracking/markers (visualization_msgs/MarkerArray) — 目标 + 标签 + 距离
  /tracking/path    (nav_msgs/Path)                  — 目标历史轨迹

状态机（同 kcf_follow.py）:
  IDLE → AUTO_TRACK   : 收到YOLO检测
  AUTO_TRACK → IDLE   : KCF丢失目标或超时5s无检测
  任意 → MANUAL_TRACK : 用户鼠标框选目标
  MANUAL_TRACK → IDLE : KCF丢失目标
"""

import math
import threading
import time

import cv2
import numpy as np
import rospy
import tf2_ros
import tf2_geometry_msgs  # noqa: F401 — 注册 PointStamped 变换支持

from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist, Vector3, PointStamped, PoseStamped
from nav_msgs.msg import Path
from sensor_msgs.msg import Image, RegionOfInterest, CameraInfo
from visualization_msgs.msg import Marker, MarkerArray

# ─── 状态常量 ────────────────────────────────────────────────────────────────
IDLE          = "IDLE"
AUTO_TRACK    = "AUTO_TRACK"
MANUAL_TRACK  = "MANUAL_TRACK"

NO_DET_TIMEOUT = 5.0   # 无YOLO检测超过此秒数 → 停止跟踪


# ─── 工具 ────────────────────────────────────────────────────────────────────
def _make_kcf():
    """兼容不同 OpenCV 版本创建 KCF 追踪器。"""
    try:
        return cv2.legacy.TrackerKCF_create()
    except AttributeError:
        return cv2.TrackerKCF_create()


# ─── 主类 ────────────────────────────────────────────────────────────────────
class Nav2DKcfFollower:

    def __init__(self):
        # ── PD控制参数 ───────────────────────────────────────────────────────
        self.ang_Kp       = rospy.get_param('~ang_Kp',          0.003)
        self.ang_Kd       = rospy.get_param('~ang_Kd',          0.001)
        self.ang_max      = rospy.get_param('~angular_maxSpeed', 0.5)
        self.lin_Kp       = rospy.get_param('~lin_Kp',          0.001)
        self.lin_Kd       = rospy.get_param('~lin_Kd',          0.0)
        self.lin_max      = rospy.get_param('~line_maxSpeed',    0.4)
        self.lin_setPoint = rospy.get_param('~lin_setPoint',     150.0)

        self._ang_last_err = 0.0
        self._lin_last_err = 0.0

        # ── 地图可视化参数 ───────────────────────────────────────────────────
        self.camera_frame    = rospy.get_param('~camera_frame',
                                               'camera_color_optical_frame')
        self.map_frame       = rospy.get_param('~map_frame',   'map')
        self.base_frame      = rospy.get_param('~base_frame',  'base_link')
        self.depth_topic     = rospy.get_param('~depth_topic',
                                               '/camera/depth/image_rect_raw')
        # 深度单位转换系数：16UC1格式(毫米) → 0.001；32FC1格式(米) → 1.0
        self.depth_scale     = rospy.get_param('~depth_scale',  0.001)
        self.max_path_length = rospy.get_param('~max_path_length', 100)

        # 相机内参备用值（优先从 /camera/color/camera_info 读取）
        self.fx   = rospy.get_param('~fx',  615.0)
        self.fy   = rospy.get_param('~fy',  615.0)
        self.cx0  = rospy.get_param('~cx',  320.0)
        self.cy0  = rospy.get_param('~cy',  240.0)
        self.orig_w = 640
        self.orig_h = 480
        self._cam_info_ready = False

        # ── KCF跟踪状态 ──────────────────────────────────────────────────────
        self.state   = IDLE
        self.tracker = None
        self.lock    = threading.Lock()

        self.pending_rois  = []
        self.last_det_time = 0.0
        self.last_bbox     = None

        # 鼠标框选
        self._sel_start = None
        self._sel_cur   = None
        self._sel_done  = None

        # ── 深度数据缓存 ─────────────────────────────────────────────────────
        self._depth_img  = None
        self._depth_w    = 0
        self._depth_h    = 0
        self._depth_lock = threading.Lock()

        # ── TF ───────────────────────────────────────────────────────────────
        self._tf_buffer   = tf2_ros.Buffer(rospy.Duration(5.0))
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer)

        # ── 轨迹 Path ────────────────────────────────────────────────────────
        self._path        = Path()
        self._path.header.frame_id = self.map_frame

        # ── CvBridge ─────────────────────────────────────────────────────────
        self.bridge = CvBridge()

        # ── OpenCV 窗口 ───────────────────────────────────────────────────────
        self.win = "Nav2D KCF Tracker"
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.win, self._on_mouse)

        # ── 发布者 ────────────────────────────────────────────────────────────
        self.cmd_pub     = rospy.Publisher('/cmd_vel',
                                           Twist,       queue_size=3)
        self.marker_pub  = rospy.Publisher('/tracking/marker',
                                           Marker,      queue_size=1)
        self.markers_pub = rospy.Publisher('/tracking/markers',
                                           MarkerArray, queue_size=1)
        self.path_pub    = rospy.Publisher('/tracking/path',
                                           Path,        queue_size=1)

        # ── 订阅者 ────────────────────────────────────────────────────────────
        rospy.Subscriber('/yolo/roi',   RegionOfInterest,
                         self._roi_cb,   queue_size=20)
        rospy.Subscriber('/camera/color/camera_info', CameraInfo,
                         self._cam_info_cb, queue_size=1)
        rospy.Subscriber(self.depth_topic, Image,
                         self._depth_cb, queue_size=1, buff_size=2**24)
        rospy.Subscriber('/yolo/image', Image,
                         self._image_cb, queue_size=1, buff_size=2**24)

        rospy.loginfo("[nav2d_kcf] 节点启动。depth_topic=%s  map_frame=%s",
                      self.depth_topic, self.map_frame)

    # ═════════════════════════════ 相机内参回调 ══════════════════════════════
    def _cam_info_cb(self, msg):
        if self._cam_info_ready:
            return
        K = msg.K
        self.fx     = K[0]
        self.fy     = K[4]
        self.cx0    = K[2]
        self.cy0    = K[5]
        self.orig_w = msg.width
        self.orig_h = msg.height
        self._cam_info_ready = True
        rospy.loginfo("[nav2d_kcf] 已读取相机内参: fx=%.1f fy=%.1f "
                      "cx=%.1f cy=%.1f 分辨率=%dx%d",
                      self.fx, self.fy, self.cx0, self.cy0,
                      self.orig_w, self.orig_h)

    # ═════════════════════════════ 深度图回调 ════════════════════════════════
    def _depth_cb(self, msg):
        try:
            with self._depth_lock:
                if msg.encoding in ('16UC1', 'mono16'):
                    raw = self.bridge.imgmsg_to_cv2(msg, 'passthrough')
                    self._depth_img = raw.astype(np.float32) * self.depth_scale
                elif msg.encoding == '32FC1':
                    self._depth_img = self.bridge.imgmsg_to_cv2(msg, '32FC1')
                else:
                    raw = self.bridge.imgmsg_to_cv2(msg, 'passthrough')
                    self._depth_img = raw.astype(np.float32) * self.depth_scale
                self._depth_w = msg.width
                self._depth_h = msg.height
        except CvBridgeError as e:
            rospy.logwarn_throttle(5.0, "[nav2d_kcf] 深度图解码失败: %s", e)

    # ═════════════════════════════ ROI 回调 ══════════════════════════════════
    def _roi_cb(self, msg):
        with self.lock:
            self.pending_rois.append(
                (msg.x_offset, msg.y_offset, msg.width, msg.height))
            self.last_det_time = time.time()

    # ═════════════════════════════ 鼠标回调 ══════════════════════════════════
    def _on_mouse(self, event, x, y, flags, param):
        with self.lock:
            if event == cv2.EVENT_LBUTTONDOWN:
                self._sel_start = (x, y)
                self._sel_cur   = None
                self._sel_done  = None
            elif event == cv2.EVENT_MOUSEMOVE and self._sel_start is not None:
                x1, y1 = self._sel_start
                self._sel_cur = (min(x1, x), min(y1, y),
                                 abs(x - x1), abs(y - y1))
            elif event == cv2.EVENT_LBUTTONUP and self._sel_start is not None:
                x1, y1 = self._sel_start
                w, h   = abs(x - x1), abs(y - y1)
                if w > 10 and h > 10:
                    self._sel_done = (min(x1, x), min(y1, y), w, h)
                    rospy.loginfo("手动框选: x=%d y=%d w=%d h=%d",
                                  *self._sel_done)
                else:
                    rospy.logwarn("框选区域过小，已忽略")
                self._sel_start = None
                self._sel_cur   = None

    # ═════════════════════════════ 工具方法 ══════════════════════════════════
    def _init_tracker(self, frame, roi):
        x, y, w, h = (int(v) for v in roi)
        H, W = frame.shape[:2]
        x, y = max(0, x), max(0, y)
        w, h = min(w, W - x), min(h, H - y)
        if w < 5 or h < 5:
            return False
        t = _make_kcf()
        t.init(frame, (x, y, w, h))
        self.tracker   = t
        self.last_bbox = (x, y, w, h)
        return True

    @staticmethod
    def _best_roi(rois):
        return max(rois, key=lambda r: r[2] * r[3])

    def _stop_robot(self):
        self.cmd_pub.publish(Twist())
        self._ang_last_err = 0.0
        self._lin_last_err = 0.0

    # ═════════════════════════════ 速度控制 ═══════════════════════════════════
    def _publish_velocity(self, cx, bbox_h, frame_w):
        img_cx  = frame_w / 2.0
        ang_err = img_cx - cx
        ang_spd = (self.ang_Kp * ang_err
                   + self.ang_Kd * (ang_err - self._ang_last_err))
        ang_spd = max(-self.ang_max, min(self.ang_max, ang_spd))
        self._ang_last_err = ang_err

        lin_err = bbox_h - self.lin_setPoint
        lin_spd = -(self.lin_Kp * lin_err
                    + self.lin_Kd * (lin_err - self._lin_last_err))
        lin_spd = max(-self.lin_max, min(self.lin_max, lin_spd))
        self._lin_last_err = lin_err

        vel = Twist()
        vel.linear  = Vector3(lin_spd, 0.0, 0.0)
        vel.angular = Vector3(0.0,     0.0, ang_spd)
        self.cmd_pub.publish(vel)

    # ═══════════════════════ 3D定位：像素 → map坐标 ═══════════════════════════
    def _estimate_map_pos(self, cx_px, cy_px, frame_w, frame_h):
        """
        利用深度图将图像像素坐标反投影到相机坐标系，再通过 TF 变换到 map 坐标系。
        成功返回 (x, y, z_depth)；失败返回 None。
        """
        with self._depth_lock:
            if self._depth_img is None:
                return None
            depth_img = self._depth_img.copy()
            dw, dh = self._depth_w, self._depth_h

        if dw == 0 or dh == 0:
            return None

        # 图像像素坐标 → 深度图坐标（处理分辨率不匹配）
        dx = int(cx_px * dw / frame_w)
        dy = int(cy_px * dh / frame_h)
        dx = max(0, min(dw - 1, dx))
        dy = max(0, min(dh - 1, dy))

        # 在 bbox 中心附近 5×5 区域取中值深度，排除零值和异常值
        r = 5
        x1, x2 = max(0, dx - r), min(dw, dx + r + 1)
        y1, y2 = max(0, dy - r), min(dh, dy + r + 1)
        region = depth_img[y1:y2, x1:x2]
        valid  = region[(region > 0.15) & (region < 15.0)]
        if len(valid) < 3:
            return None

        D = float(np.median(valid))

        # 将相机内参缩放到深度图分辨率
        sx   = dw / max(self.orig_w, 1)
        sy   = dh / max(self.orig_h, 1)
        fx_d = self.fx  * sx
        fy_d = self.fy  * sy
        cx_d = self.cx0 * sx
        cy_d = self.cy0 * sy

        # 反投影：像素 + 深度 → 相机坐标（光学坐标系：x右 y下 z前）
        X = (dx - cx_d) * D / fx_d
        Y = (dy - cy_d) * D / fy_d
        Z = D

        pt        = PointStamped()
        pt.header.stamp    = rospy.Time(0)   # 使用最新可用变换
        pt.header.frame_id = self.camera_frame
        pt.point.x = X
        pt.point.y = Y
        pt.point.z = Z

        try:
            pt_map = self._tf_buffer.transform(pt, self.map_frame,
                                               rospy.Duration(0.15))
            return (pt_map.point.x, pt_map.point.y, D)
        except Exception as e:
            rospy.logwarn_throttle(5.0,
                                   "[nav2d_kcf] TF变换失败 (%s→%s): %s",
                                   self.camera_frame, self.map_frame, e)
            return None

    # ══════════════════════════ RViz 标记发布 ════════════════════════════════
    def _publish_map_markers(self, map_pos, bbox, stamp, is_auto):
        """在 map 坐标系发布目标位置的圆柱体标记、标签和距离文字，同时更新 Path。"""
        mx, my, depth = map_pos
        r, g, b = (1.0, 0.35, 0.0) if is_auto else (0.1, 0.6, 1.0)
        label   = 'TARGET(AUTO)' if is_auto else 'TARGET(MANUAL)'

        def _header():
            from std_msgs.msg import Header
            h = Header()
            h.frame_id = self.map_frame
            h.stamp    = stamp
            return h

        # ① 圆柱体（目标在地图上的足迹）
        m1               = Marker()
        m1.header        = _header()
        m1.ns            = 'kcf_target'
        m1.id            = 0
        m1.type          = Marker.CYLINDER
        m1.action        = Marker.ADD
        m1.pose.position.x  = mx
        m1.pose.position.y  = my
        m1.pose.position.z  = 0.1
        m1.pose.orientation.w = 1.0
        m1.scale.x       = 0.35
        m1.scale.y       = 0.35
        m1.scale.z       = 0.20
        m1.color.r       = r
        m1.color.g       = g
        m1.color.b       = b
        m1.color.a       = 0.85
        m1.lifetime      = rospy.Duration(1.2)

        # ② 文字标签
        m2               = Marker()
        m2.header        = _header()
        m2.ns            = 'kcf_label'
        m2.id            = 1
        m2.type          = Marker.TEXT_VIEW_FACING
        m2.action        = Marker.ADD
        m2.pose.position.x  = mx
        m2.pose.position.y  = my
        m2.pose.position.z  = 0.55
        m2.pose.orientation.w = 1.0
        m2.scale.z       = 0.18
        m2.color.r = m2.color.g = m2.color.b = 1.0
        m2.color.a       = 1.0
        m2.text          = label
        m2.lifetime      = rospy.Duration(1.2)

        # ③ 距离文字
        m3               = Marker()
        m3.header        = _header()
        m3.ns            = 'kcf_dist'
        m3.id            = 2
        m3.type          = Marker.TEXT_VIEW_FACING
        m3.action        = Marker.ADD
        m3.pose.position.x  = mx + 0.28
        m3.pose.position.y  = my
        m3.pose.position.z  = 0.35
        m3.pose.orientation.w = 1.0
        m3.scale.z       = 0.14
        m3.color.r       = 1.0
        m3.color.g       = 1.0
        m3.color.b       = 0.0
        m3.color.a       = 1.0
        m3.text          = 'D={:.2f}m'.format(depth)
        m3.lifetime      = rospy.Duration(1.2)

        ma = MarkerArray()
        ma.markers = [m1, m2, m3]
        self.markers_pub.publish(ma)
        self.marker_pub.publish(m1)

        # ── Path 轨迹 ────────────────────────────────────────────────────────
        ps               = PoseStamped()
        ps.header        = _header()
        ps.pose.position.x = mx
        ps.pose.position.y = my
        ps.pose.position.z = 0.0
        ps.pose.orientation.w = 1.0

        self._path.header.stamp = stamp
        self._path.poses.append(ps)
        if len(self._path.poses) > self.max_path_length:
            self._path.poses.pop(0)
        self.path_pub.publish(self._path)

    def _publish_arrow_marker(self, cx_px, frame_w, stamp, is_auto):
        """
        无深度/TF 时的降级显示：在 base_link 坐标系发布方向箭头。
        根据目标在图像中的水平偏移估算方向，假设目标距离约 1.5 m。
        """
        norm_x = (cx_px - frame_w / 2.0) / (frame_w / 2.0)   # [-1, 1]
        est_y  = -norm_x * 1.0   # 横向偏移（右侧 = 负y）
        est_x  = 1.5              # 估计前方距离
        yaw    = math.atan2(est_y, est_x)

        m               = Marker()
        m.header.frame_id = self.base_frame
        m.header.stamp    = stamp
        m.ns            = 'kcf_arrow'
        m.id            = 0
        m.type          = Marker.ARROW
        m.action        = Marker.ADD
        m.pose.position.z  = 0.2
        m.pose.orientation.z = math.sin(yaw / 2.0)
        m.pose.orientation.w = math.cos(yaw / 2.0)
        m.scale.x       = 1.5   # 箭头长度
        m.scale.y       = 0.10
        m.scale.z       = 0.10
        m.color.r       = 1.0
        m.color.g       = 0.8
        m.color.b       = 0.0
        m.color.a       = 0.75
        m.lifetime      = rospy.Duration(1.2)
        self.marker_pub.publish(m)

    def _delete_markers(self, stamp):
        """进入 IDLE 时清除地图上的所有跟踪标记并清空轨迹。"""
        ma = MarkerArray()
        for ns, mid in [('kcf_target', 0), ('kcf_label', 1),
                         ('kcf_dist', 2), ('kcf_arrow', 0)]:
            m = Marker()
            m.header.frame_id = self.map_frame
            m.header.stamp    = stamp
            m.ns     = ns
            m.id     = mid
            m.action = Marker.DELETE
            ma.markers.append(m)
        self.markers_pub.publish(ma)

        empty_path = Path()
        empty_path.header.frame_id = self.map_frame
        empty_path.header.stamp    = stamp
        self.path_pub.publish(empty_path)
        self._path.poses.clear()

    # ═════════════════════════════ 图像主回调 ════════════════════════════════
    def _image_cb(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            rospy.logerr('[nav2d_kcf] CvBridge异常: %s', e)
            return

        display = frame.copy()
        now     = time.time()
        stamp   = msg.header.stamp
        H, W    = display.shape[:2]

        # 加锁：读取并清空跨线程共享数据
        with self.lock:
            rois           = list(self.pending_rois)
            self.pending_rois.clear()
            manual_roi     = self._sel_done
            if manual_roi is not None:
                self._sel_done = None
            sel_cur        = self._sel_cur
            last_det_time  = self.last_det_time

        # ── 优先级1：手动框选 ────────────────────────────────────────────────
        if manual_roi is not None:
            if self._init_tracker(frame, manual_roi):
                self.state = MANUAL_TRACK
                self._ang_last_err = 0.0
                self._lin_last_err = 0.0
                with self.lock:
                    self.last_det_time = now
                last_det_time = now
                rospy.loginfo('[nav2d_kcf] 切换为手动跟踪目标')
            else:
                rospy.logwarn('[nav2d_kcf] 手动框选ROI过小，已忽略')

        # ── 优先级2：YOLO自动检测（非手动模式） ─────────────────────────────
        if rois and self.state != MANUAL_TRACK:
            best = self._best_roi(rois)
            if self._init_tracker(frame, best):
                self.state = AUTO_TRACK

        # ── 优先级3：全局超时检查 ────────────────────────────────────────────
        if (last_det_time > 0
                and now - last_det_time > NO_DET_TIMEOUT
                and self.state != IDLE):
            rospy.loginfo('[nav2d_kcf] %.1fs 无检测，停止跟踪',
                          now - last_det_time)
            self.state   = IDLE
            self.tracker = None
            self._stop_robot()
            self._delete_markers(stamp)

        # ── KCF更新 ──────────────────────────────────────────────────────────
        if self.state in (AUTO_TRACK, MANUAL_TRACK) and self.tracker is not None:
            ok, bbox = self.tracker.update(frame)
            if ok:
                x, y, bw, bh = (int(v) for v in bbox)
                self.last_bbox = (x, y, bw, bh)
                cx, cy = x + bw // 2, y + bh // 2

                # ── 速度控制 ─────────────────────────────────────────────────
                self._publish_velocity(cx, bh, W)

                # ── 地图可视化 ───────────────────────────────────────────────
                map_pos = self._estimate_map_pos(cx, cy, W, H)
                if map_pos is not None:
                    self._publish_map_markers(map_pos,
                                              (x, y, bw, bh),
                                              stamp,
                                              self.state == AUTO_TRACK)
                else:
                    # 无深度/TF 时发布方向箭头
                    self._publish_arrow_marker(cx, W, stamp,
                                               self.state == AUTO_TRACK)

                # ── 图像叠加显示 ─────────────────────────────────────────────
                color = ((0, 255, 0) if self.state == AUTO_TRACK
                         else (0, 128, 255))
                cv2.rectangle(display, (x, y), (x + bw, y + bh), color, 2)
                cv2.circle(display, (cx, cy), 5, color, -1)
                mode_label = ('AUTO' if self.state == AUTO_TRACK
                               else 'MANUAL')
                cv2.putText(display, mode_label, (x, max(12, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                if map_pos is not None:
                    cv2.putText(display,
                                'D={:.2f}m'.format(map_pos[2]),
                                (x, y + bh + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            else:
                rospy.logwarn('[nav2d_kcf] KCF丢失目标（%s）', self.state)
                self.state   = IDLE
                self.tracker = None
                self._stop_robot()
                self._delete_markers(stamp)

        # ── 鼠标框选动画 ────────────────────────────────────────────────────
        if sel_cur is not None:
            sx, sy, sw, sh = (int(v) for v in sel_cur)
            cv2.rectangle(display, (sx, sy), (sx + sw, sy + sh),
                          (255, 0, 0), 2)
            cv2.putText(display, 'selecting...', (sx, max(12, sy - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        # ── 状态信息叠加 ─────────────────────────────────────────────────────
        elapsed = now - last_det_time if last_det_time > 0 else -1.0
        yolo_color = ((0, 255, 0) if 0 <= elapsed < NO_DET_TIMEOUT
                      else (0, 0, 255))
        state_color = {IDLE:         (180, 180, 180),
                       AUTO_TRACK:   (0, 255, 0),
                       MANUAL_TRACK: (0, 128, 255)}.get(self.state,
                                                        (255, 255, 255))

        with self._depth_lock:
            has_depth = self._depth_img is not None
            dw, dh    = self._depth_w, self._depth_h

        state_txt = 'State: {}'.format(self.state)
        yolo_txt  = ('YOLO: {:.1f}s ago'.format(elapsed)
                     if elapsed >= 0 else 'YOLO: no detection')
        depth_txt = ('Depth: {}x{}'.format(dw, dh)
                     if has_depth else 'Depth: N/A')
        map_txt   = 'Map: {}'.format(self.map_frame)
        hint_txt  = '[LMB] select  [R] reset'

        def _tw(s, fs=0.6, thick=1):
            (w_, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
            return w_

        cv2.putText(display, state_txt,
                    (W - _tw(state_txt, 0.7, 2) - 10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)
        cv2.putText(display, yolo_txt,
                    (W - _tw(yolo_txt, 0.6) - 10, 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, yolo_color, 1)
        cv2.putText(display, depth_txt,
                    (W - _tw(depth_txt, 0.55) - 10, 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (100, 255, 100) if has_depth else (80, 80, 200), 1)
        cv2.putText(display, map_txt,
                    (W - _tw(map_txt, 0.5) - 10, 96),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 100), 1)
        cv2.putText(display, hint_txt,
                    (W - _tw(hint_txt, 0.5) - 10, H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow(self.win, display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            with self.lock:
                self.state         = IDLE
                self.tracker       = None
                self.last_det_time = 0.0
                self._sel_done     = None
                self._sel_start    = None
                self._sel_cur      = None
            self._stop_robot()
            self._delete_markers(rospy.Time.now())
            rospy.loginfo('[nav2d_kcf] 手动重置 → IDLE')


# ══════════════════════════════════ main ════════════════════════════════════
if __name__ == '__main__':
    rospy.init_node('nav2d_kcf_follower')
    node = Nav2DKcfFollower()
    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        cv2.destroyAllWindows()
