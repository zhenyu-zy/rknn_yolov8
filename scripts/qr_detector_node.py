#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QR Code Detector Node
=====================
订阅 /yolo/image（sensor_msgs/Image, bgr8, 1280×720）
  → pyzbar 解码所有二维码（不依赖 OpenCV QUIRC 编译选项）
  → 发布识别结果到以下话题：

  /qr_detector/results  (qr_detector/QRCodeResult)
      完整结构化结果：count、data[]、corners[]

  /qr_detector/data     (std_msgs/String)
      每个识别到的二维码文本（去重，方便直接订阅使用）

  /qr_detector/image    (sensor_msgs/Image)
      标注了检测框和内容的调试图像

检测策略：
  1. 原图直接检测
  2. 若未检测到，灰度化 + 自适应二值化后再检测（增强弱光/模糊场景）
  3. 去重：同一内容在 dedup_window 秒内不重复发布到 /qr_detector/data

依赖：
  sudo apt-get install -y libzbar0
  pip3 install pyzbar
"""

import rospy
import cv2
import numpy as np
import time

from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
from std_msgs.msg import String, Header

from rknn_yolov8.msg import QRCodeResult

try:
    from pyzbar import pyzbar
    _PYZBAR_OK = True
except ImportError:
    _PYZBAR_OK = False


class QRDetectorNode:

    def __init__(self):
        rospy.init_node('qr_detector', anonymous=False)

        if not _PYZBAR_OK:
            rospy.logfatal(
                "[QR Detector] pyzbar 未安装！请执行：\n"
                "  sudo apt-get install -y libzbar0\n"
                "  pip3 install pyzbar")
            raise SystemExit(1)

        # ── 参数 ──────────────────────────────────────────────────────────────
        self.input_topic  = rospy.get_param('~input_topic',  '/yolo/image')
        self.enhance      = rospy.get_param('~enhance',      True)
        self.dedup_window = rospy.get_param('~dedup_window', 1.0)
        self.pub_debug    = rospy.get_param('~pub_debug',    True)

        # ── 内部状态 ──────────────────────────────────────────────────────────
        self.bridge       = CvBridge()
        self._dedup_cache: dict = {}   # {data_str: last_publish_time}

        # ── 发布者 ────────────────────────────────────────────────────────────
        self.pub_result = rospy.Publisher(
            '/qr_detector/results', QRCodeResult, queue_size=10)
        self.pub_data   = rospy.Publisher(
            '/qr_detector/data',    String,        queue_size=10)
        self.pub_image  = rospy.Publisher(
            '/qr_detector/image',   Image,         queue_size=1)

        # ── 订阅者 ────────────────────────────────────────────────────────────
        rospy.Subscriber(self.input_topic, Image,
                         self._image_cb, queue_size=1, buff_size=2**24)

        rospy.loginfo("[QR Detector] 节点启动 | 解码器: pyzbar")
        rospy.loginfo("[QR Detector] 订阅: %s", self.input_topic)
        rospy.loginfo("[QR Detector] 发布: /qr_detector/results  /qr_detector/data  /qr_detector/image")
        rospy.loginfo("[QR Detector] 增强检测: %s | 去重窗口: %.1fs",
                      self.enhance, self.dedup_window)

        rospy.spin()

    # ══════════════════════════════════════════════════════════════════════════
    #  主回调
    # ══════════════════════════════════════════════════════════════════════════

    def _image_cb(self, msg: Image):
        # 1. 解码 ROS 图像
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except CvBridgeError as e:
            rospy.logerr("[QR Detector] 图像解码失败: %s", e)
            return

        stamp = msg.header.stamp if msg.header.stamp.to_sec() > 0 else rospy.Time.now()

        # 2. 检测 & 解码
        qr_list = self._detect(frame)

        # 3. 发布结构化结果（count=0 时也发，方便下游判断"无码"）
        self._publish_result(qr_list, stamp)

        # 4. 发布每个二维码文本（带去重）
        for data, _ in qr_list:
            if self._should_publish(data):
                self.pub_data.publish(String(data=data))
                rospy.loginfo("[QR Detector] 识别到二维码: %s", data)

        # 5. 发布调试图像
        if self.pub_debug:
            debug = self._draw(frame, qr_list)
            try:
                self.pub_image.publish(self.bridge.cv2_to_imgmsg(debug, 'bgr8'))
            except CvBridgeError:
                pass

    # ══════════════════════════════════════════════════════════════════════════
    #  检测逻辑（pyzbar）
    # ══════════════════════════════════════════════════════════════════════════

    def _detect(self, frame: np.ndarray) -> list:
        """
        返回 [(data_str, corners_4x2_ndarray), ...]
        corners shape (4,2)，每行 [x, y]，顺序：左上→右上→右下→左下
        """
        results = self._decode_pyzbar(frame)

        # 增强模式：原图未识别到时，用预处理图再试一次
        if not results and self.enhance:
            results = self._decode_pyzbar(self._preprocess(frame))

        return results

    @staticmethod
    def _decode_pyzbar(frame: np.ndarray) -> list:
        """
        调用 pyzbar.decode()，只保留 QRCODE 类型。
        pyzbar 接受 numpy array (BGR 或灰度均可)。
        """
        results = []
        # pyzbar 在灰度图上性能略好
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        decoded = pyzbar.decode(gray, symbols=[pyzbar.ZBarSymbol.QRCODE])

        for obj in decoded:
            try:
                data = obj.data.decode('utf-8')
            except UnicodeDecodeError:
                data = obj.data.decode('latin-1')

            # pyzbar polygon：List[Point(x,y)]，通常 4 个点
            poly = obj.polygon
            if len(poly) == 4:
                corners = np.array([[p.x, p.y] for p in poly],
                                   dtype=np.float32)
            else:
                # 退化为矩形（左上→右上→右下→左下）
                r = obj.rect
                corners = np.array([
                    [r.left,          r.top],
                    [r.left + r.width, r.top],
                    [r.left + r.width, r.top + r.height],
                    [r.left,          r.top + r.height],
                ], dtype=np.float32)

            results.append((data, corners))

        return results

    @staticmethod
    def _preprocess(frame: np.ndarray) -> np.ndarray:
        """
        自适应二值化预处理，提升弱光/低对比度场景识别率。
        返回 BGR 三通道图（供 _decode_pyzbar 内部灰度转换）。
        """
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        binary  = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11, C=2
        )
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    # ══════════════════════════════════════════════════════════════════════════
    #  发布逻辑
    # ══════════════════════════════════════════════════════════════════════════

    def _publish_result(self, qr_list: list, stamp):
        msg        = QRCodeResult()
        msg.header = Header(stamp=stamp, frame_id='camera')
        msg.count  = len(qr_list)

        corners_flat = []
        for data, corners in qr_list:
            msg.data.append(data)
            # corners (4,2) → [x0,y0, x1,y1, x2,y2, x3,y3]
            corners_flat.extend(corners.flatten().tolist())

        msg.corners = [float(v) for v in corners_flat]
        self.pub_result.publish(msg)

    def _should_publish(self, data: str) -> bool:
        """同一字符串在 dedup_window 内只返回 True 一次"""
        now  = time.monotonic()
        last = self._dedup_cache.get(data, 0.0)
        if now - last >= self.dedup_window:
            self._dedup_cache[data] = now
            # 清理过期条目
            self._dedup_cache = {
                k: v for k, v in self._dedup_cache.items()
                if now - v < self.dedup_window * 10
            }
            return True
        return False

    # ══════════════════════════════════════════════════════════════════════════
    #  调试绘图
    # ══════════════════════════════════════════════════════════════════════════

    def _draw(self, frame: np.ndarray, qr_list: list) -> np.ndarray:
        debug = frame.copy()
        fw = debug.shape[1]

        if not qr_list:
            cv2.putText(debug, "No QR Code",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (100, 100, 255), 2)
            return debug

        palette = [
            (0, 255,   0),
            (0, 200, 255),
            (255, 100,  0),
            (200,   0, 255),
        ]

        for idx, (data, corners) in enumerate(qr_list):
            color = palette[idx % len(palette)]
            pts   = corners.astype(np.int32)

            # 四边形轮廓
            cv2.polylines(debug, [pts], isClosed=True, color=color, thickness=2)

            # 角点编号
            for j, (px, py) in enumerate(pts):
                cv2.circle(debug, (int(px), int(py)), 5, color, -1)
                cv2.putText(debug, str(j),
                            (int(px) + 6, int(py) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            # 内容标签（超长截断）
            display = data if len(data) <= 40 else data[:37] + "..."
            x_min = int(pts[:, 0].min())
            y_min = int(pts[:, 1].min())
            label = f"[{idx}] {display}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            ty = max(y_min - 8, th + 4)
            cv2.rectangle(debug,
                          (x_min - 2,      ty - th - 4),
                          (x_min + tw + 2, ty + 2),
                          color, -1)
            cv2.putText(debug, label,
                        (x_min, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 0), 1, cv2.LINE_AA)

        cv2.putText(debug, f"QR count: {len(qr_list)}",
                    (fw - 200, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return debug


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    try:
        QRDetectorNode()
    except rospy.ROSInterruptException:
        pass
