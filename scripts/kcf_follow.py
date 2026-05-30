#!/usr/bin/env python3
"""
KCF目标跟踪 + 速度跟随节点

订阅话题:
  /yolo/image  (sensor_msgs/Image)           — YOLO标注帧，用于显示和KCF跟踪
  /yolo/roi    (sensor_msgs/RegionOfInterest) — YOLO检测框，用于自动初始化KCF

发布话题:
  /cmd_vel     (geometry_msgs/Twist)          — 速度指令

状态机
------
IDLE         → AUTO_TRACK   : 收到新YOLO检测
AUTO_TRACK   → AUTO_TRACK   : 每帧新YOLO检测都重新初始化KCF（跟紧目标）
AUTO_TRACK   → MANUAL_TRACK : 用户鼠标框选新目标（覆盖YOLO自动跟踪）
MANUAL_TRACK → IDLE         : KCF丢失目标
AUTO_TRACK   → IDLE         : KCF丢失目标，或超过5s无YOLO检测
IDLE         → AUTO_TRACK   : 空闲时YOLO重新检测到目标
任意状态     → IDLE         : 超过5s无任何YOLO检测（超时停止）
"""

import threading
import time

import cv2
import rospy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist, Vector3
from sensor_msgs.msg import Image, RegionOfInterest

# ─── 状态常量 ────────────────────────────────────────────────────────────────
IDLE          = "IDLE"
AUTO_TRACK    = "AUTO_TRACK"
MANUAL_TRACK  = "MANUAL_TRACK"

NO_DET_TIMEOUT = 5.0   # 无YOLO检测超过此秒数 → 停止跟踪


class KCFFollower:
    def __init__(self):
        # ── 速度PD控制参数 ──────────────────────────────────────────────────
        # 角速度：控制左右转向（目标偏离图像中心的像素误差）
        self.ang_Kp  = rospy.get_param('~ang_Kp',          0.003)
        self.ang_Kd  = rospy.get_param('~ang_Kd',          0.001)
        self.ang_max = rospy.get_param('~angular_maxSpeed', 0.5)

        # 线速度：以目标检测框高度作为距离代理（框越高=目标越近）
        self.lin_Kp       = rospy.get_param('~lin_Kp',          0.001)
        self.lin_Kd       = rospy.get_param('~lin_Kd',          0.0)
        self.lin_max      = rospy.get_param('~line_maxSpeed',    0.4)
        self.lin_setPoint = rospy.get_param('~lin_setPoint',     150.0)  # 期望框高(像素)

        self._ang_last_err = 0.0
        self._lin_last_err = 0.0

        self.bridge = CvBridge()

        # ── 线程锁（保护鼠标回调与ROS回调之间的共享数据） ────────────────
        self.lock = threading.Lock()

        # ── 跟踪状态 ───────────────────────────────────────────────────────
        self.state   = IDLE
        self.tracker = None   # cv2.Tracker 实例

        # ── YOLO检测数据 ────────────────────────────────────────────────────
        self.pending_rois  = []    # 当前帧收集到的ROI列表
        self.last_det_time = 0.0   # 最近一次收到YOLO检测的时间

        # ── 鼠标框选数据 ────────────────────────────────────────────────────
        self._sel_start = None     # 按下鼠标时的起点
        self._sel_cur   = None     # 拖拽中的矩形 (x,y,w,h)
        self._sel_done  = None     # 框选完成的矩形 (x,y,w,h)

        # ── OpenCV窗口 ──────────────────────────────────────────────────────
        self.win = "KCF Follower"
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.win, self._on_mouse)

        # ── ROS发布/订阅 ────────────────────────────────────────────────────
        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=3)
        rospy.Subscriber('/yolo/roi',   RegionOfInterest,
                         self._roi_cb,   queue_size=20)
        rospy.Subscriber('/yolo/image', Image,
                         self._image_cb, queue_size=1, buff_size=2**24)

        rospy.loginfo("KCFFollower 初始化完成，等待 /yolo/image …")

    # ═══════════════════════════════ 鼠标回调 ════════════════════════════════
    def _on_mouse(self, event, x, y, flags, param):
        """在独立线程（OpenCV事件）中执行，需持锁修改共享变量。"""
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
                    rospy.loginfo("手动框选完成: x=%d y=%d w=%d h=%d",
                                  *self._sel_done)
                else:
                    rospy.logwarn("框选区域过小，已忽略")
                self._sel_start = None
                self._sel_cur   = None

    # ═══════════════════════════════ ROI回调 ═════════════════════════════════
    def _roi_cb(self, msg):
        """接收YOLO每个检测框（每帧可能触发多次）。"""
        with self.lock:
            self.pending_rois.append(
                (msg.x_offset, msg.y_offset, msg.width, msg.height))
            self.last_det_time = time.time()

    # ═══════════════════════════════ 工具方法 ════════════════════════════════
    def _make_tracker(self):
        """兼容不同版本OpenCV创建KCF追踪器。"""
        try:
            return cv2.TrackerKCF_create()
        except AttributeError:
            return cv2.legacy.TrackerKCF_create()

    def _init_tracker(self, frame, roi):
        """
        用roi=(x,y,w,h)初始化KCF追踪器。
        成功返回True，roi过小返回False。
        """
        x, y, w, h = (int(v) for v in roi)
        H, W = frame.shape[:2]
        x, y = max(0, x), max(0, y)
        w = min(w, W - x)
        h = min(h, H - y)
        if w < 5 or h < 5:
            return False
        t = self._make_tracker()
        t.init(frame, (x, y, w, h))
        self.tracker = t
        return True

    @staticmethod
    def _best_roi(rois):
        """从多个ROI中选面积最大的（简单启发式，偏向显著目标）。"""
        return max(rois, key=lambda r: r[2] * r[3])

    def _stop_robot(self):
        self.cmd_pub.publish(Twist())

    def _publish_velocity(self, cx, bbox_h, frame_w):
        """
        根据跟踪框信息计算并发布速度指令。
        角速度：目标偏离图像水平中心的像素误差 → 转向目标
        线速度：目标框高度与期望框高度的误差 → 前进/后退（框高作为距离代理）
        """
        img_cx = frame_w / 2.0
        ang_err = img_cx - cx   # 正值：目标在左侧，左转
        ang_spd = (self.ang_Kp * ang_err
                   + self.ang_Kd * (ang_err - self._ang_last_err))
        ang_spd = max(-self.ang_max, min(self.ang_max, ang_spd))
        self._ang_last_err = ang_err

        # 框越高=越近；误差正值=过近，负值=过远
        lin_err = bbox_h - self.lin_setPoint
        lin_spd = -(self.lin_Kp * lin_err
                    + self.lin_Kd * (lin_err - self._lin_last_err))
        lin_spd = max(-self.lin_max, min(self.lin_max, lin_spd))
        self._lin_last_err = lin_err

        vel = Twist()
        vel.linear  = Vector3(lin_spd, 0.0, 0.0)
        vel.angular = Vector3(0.0,     0.0, ang_spd)
        self.cmd_pub.publish(vel)

    # ═══════════════════════════════ 图像主回调 ═══════════════════════════════
    def _image_cb(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            rospy.logerr("CvBridge异常: %s", e)
            return

        display = frame.copy()
        now = time.time()

        # ── 加锁：读取并清空跨线程共享数据 ─────────────────────────────────
        with self.lock:
            rois       = list(self.pending_rois)
            self.pending_rois.clear()
            manual_roi = self._sel_done
            if manual_roi is not None:
                self._sel_done = None
            sel_cur       = self._sel_cur        # 仅读取，不修改
            last_det_time = self.last_det_time   # 在锁内捕获，避免竞态

        H, W = display.shape[:2]

        # ════════════════════════════════════════════════════════════════════
        # 优先级1：处理手动框选（最高优先级，覆盖YOLO自动跟踪）
        # ════════════════════════════════════════════════════════════════════
        if manual_roi is not None:
            ok = self._init_tracker(frame, manual_roi)
            if ok:
                # 取消当前YOLO自动跟踪，切换为手动跟踪目标
                self.state = MANUAL_TRACK
                self._ang_last_err = 0.0
                self._lin_last_err = 0.0
                # 重置超时计时器：手动框选本身视为一次"检测"，
                # 避免因 YOLO 静默超时立即终止刚建立的手动跟踪
                with self.lock:
                    self.last_det_time = now
                last_det_time = now
                rospy.loginfo("已切换为手动跟踪目标")
            else:
                rospy.logwarn("手动框选ROI过小，忽略")

        # ════════════════════════════════════════════════════════════════════
        # 优先级2：YOLO检测 → 自动初始化/重新初始化KCF（仅非手动模式）
        # ════════════════════════════════════════════════════════════════════
        if rois and self.state != MANUAL_TRACK:
            best = self._best_roi(rois)
            ok = self._init_tracker(frame, best)
            if ok:
                self.state = AUTO_TRACK

        # ════════════════════════════════════════════════════════════════════
        # 优先级3：全局超时检查 — 超过5s无YOLO检测 → 停止跟踪
        # ════════════════════════════════════════════════════════════════════
        if (last_det_time > 0
                and now - last_det_time > NO_DET_TIMEOUT
                and self.state != IDLE):
            rospy.loginfo("超过 %.1fs 未检测到目标，停止跟踪",
                          now - last_det_time)
            self.state   = IDLE
            self.tracker = None
            self._stop_robot()

        # ════════════════════════════════════════════════════════════════════
        # 运行KCF跟踪更新
        # ════════════════════════════════════════════════════════════════════
        if self.state in (AUTO_TRACK, MANUAL_TRACK) and self.tracker is not None:
            ok, bbox = self.tracker.update(frame)
            if ok:
                x, y, w, h = (int(v) for v in bbox)
                cx, cy = x + w // 2, y + h // 2
                # 颜色：自动=绿色，手动=橙色
                color = (0, 255, 0) if self.state == AUTO_TRACK else (0, 128, 255)
                cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
                cv2.circle(display, (cx, cy), 5, color, -1)
                label = "AUTO" if self.state == AUTO_TRACK else "MANUAL"
                cv2.putText(display, label, (x, max(12, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(display, f"h={h} sp={int(self.lin_setPoint)}",
                            (x, y + h + 16), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, color, 1)
                self._publish_velocity(cx, h, W)
            else:
                # KCF丢失目标
                rospy.logwarn("KCF丢失目标（状态: %s）", self.state)
                self.state   = IDLE
                self.tracker = None
                self._stop_robot()

        # ════════════════════════════════════════════════════════════════════
        # 绘制鼠标框选动画
        # ════════════════════════════════════════════════════════════════════
        if sel_cur is not None:
            sx, sy, sw, sh = (int(v) for v in sel_cur)
            cv2.rectangle(display, (sx, sy), (sx + sw, sy + sh),
                          (255, 0, 0), 2)
            cv2.putText(display, "selecting...", (sx, max(12, sy - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        # ════════════════════════════════════════════════════════════════════
        # 状态信息叠加显示
        # ════════════════════════════════════════════════════════════════════
        elapsed = now - last_det_time if last_det_time > 0 else -1.0
        yolo_color = ((0, 255, 0) if 0 <= elapsed < NO_DET_TIMEOUT
                      else (0, 0, 255))

        state_color = {IDLE: (180, 180, 180),
                       AUTO_TRACK:   (0, 255, 0),
                       MANUAL_TRACK: (0, 128, 255)}.get(self.state, (255, 255, 255))

        state_text = f"State: {self.state}"
        yolo_text  = (f"YOLO: {elapsed:.1f}s ago" if elapsed >= 0
                      else "YOLO: no detection")
        hint_text  = "[LMB] select  [R] reset"

        (sw, _), _ = cv2.getTextSize(state_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        (yw, _), _ = cv2.getTextSize(yolo_text,  cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        (hw, _), _ = cv2.getTextSize(hint_text,  cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

        cv2.putText(display, state_text,
                    (W - sw - 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)
        cv2.putText(display, yolo_text,
                    (W - yw - 10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.65, yolo_color, 2)
        cv2.putText(display, hint_text,
                    (W - hw - 10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (180, 180, 180), 1)

        cv2.imshow(self.win, display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            with self.lock:
                self.state         = IDLE
                self.tracker       = None
                self.last_det_time = 0.0   # 重置超时计时器
                self._sel_done     = None
                self._sel_start    = None
                self._sel_cur      = None
            self._stop_robot()
            rospy.loginfo("手动重置：回到 IDLE，等待 YOLO 检测")


# ═══════════════════════════════════ main ════════════════════════════════════
if __name__ == '__main__':
    rospy.init_node('kcf_follower')
    node = KCFFollower()
    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        cv2.destroyAllWindows()
