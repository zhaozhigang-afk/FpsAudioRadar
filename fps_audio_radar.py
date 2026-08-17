#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=====================================================================
 FPS 听障辅助音频雷达  (FPS Audio Radar for Hearing Impaired)
 透明背景版 — 只显示雷达线条和光点，无黑色背景
=====================================================================
 功能：捕获系统输出音频（WASAPI 回环），实时分析左右声道方向，
       以透明悬浮雷达 + 大号文字 显示声音来源方向和类型。
 依赖：pip install numpy pyaudiowpatch PyQt5
 运行：python fps_audio_radar.py
 操作：左键拖动窗口  |  右键退出  |  滚轮调节整体透明度
=====================================================================
"""

import sys
import math
import time
import threading
import platform
import numpy as np
import pyaudiowpatch as pyaudio
from collections import deque

from PyQt5.QtWidgets import (QApplication, QWidget, QSystemTrayIcon,
                             QMenu, QAction, QStyle, QDialog, QFormLayout,
                             QDoubleSpinBox, QPushButton, QVBoxLayout, QLabel,
                             QComboBox, QHBoxLayout)
from PyQt5.QtCore    import Qt, QTimer, QPointF, QRectF
from PyQt5.QtGui     import (QPainter, QColor, QPen, QBrush, QFont,
                             QRadialGradient, QLinearGradient, QIcon)

# ============================ 点击穿透 (Windows) ============================
IS_WINDOWS = platform.system() == "Windows"
if IS_WINDOWS:
    import ctypes
    from ctypes import wintypes
    _GWL_EXSTYLE       = -20
    _WS_EX_LAYERED     = 0x00080000
    _WS_EX_TRANSPARENT = 0x00000020
    _user32            = ctypes.windll.user32

def set_click_through(hwnd, enable):
    """让窗口鼠标事件穿透到下层窗口（enable=True）或恢复正常（False）"""
    if not IS_WINDOWS or not hwnd:
        return
    styles = _user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
    if enable:
        styles |= _WS_EX_LAYERED | _WS_EX_TRANSPARENT
    else:
        styles &= ~_WS_EX_TRANSPARENT
    _user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, styles)

# ============================ 全局配置 ============================
SAMPLE_RATE    = 48000
BLOCK_SIZE     = 2048
RADAR_DIAMETER = 340
MARGIN         = 16
MAX_EVENTS     = 30
EVENT_LIFETIME = 1.4
NOISE_GATE     = 0.008     # 噪声门下限（自适应底噪不会低于此值的30%）
DIRECTION_GAIN = 1.0       # 方向感放大系数（1.0=线性，中心最准；越大左右越敏感）
SENSITIVITY    = 1.3       # 整体灵敏度（0.5~2.5，越大越容易捕捉微弱声音）
SNR_THRESHOLD  = 1.8       # 信噪比阈值：信号/底噪 > 此值才触发（灵敏度会除以它）

# ===== 运行时可配置参数（托盘设置对话框修改，实时生效）=====
CONFIG = {
    "sensitivity":      SENSITIVITY,
    "snr_threshold":    SNR_THRESHOLD,
    "direction_gain":   DIRECTION_GAIN,
    "noise_gate":       NOISE_GATE,
    "event_lifetime":   EVENT_LIFETIME,
    "shape":            "semicircle",  # circle / semicircle / hbar
    "center_dot_size":  1,   # 中心点半径（像素）
}

# 低/中/高 一键预设（只改四个核心参数）
PRESETS = {
    "低": {"sensitivity": 0.8,  "snr_threshold": 2.5, "direction_gain": 1.2, "noise_gate": 0.015},
    "中": {"sensitivity": 1.3,  "snr_threshold": 1.8, "direction_gain": 1.0, "noise_gate": 0.008},
    "高": {"sensitivity": 2.0,  "snr_threshold": 1.2, "direction_gain": 1.5, "noise_gate": 0.003},
}

SHAPE_NAMES = {"circle": "圆形雷达", "semicircle": "半圆形雷达", "hbar": "水平方向条"}

# 声音类型
SOUND_TYPES = [
    {"key": "explosion", "name": "爆炸", "color": "#FF6D00", "freq": (20, 120),  "transient": False},
    {"key": "footstep",  "name": "脚步", "color": "#40C4FF", "freq": (70, 300),  "transient": False},
    {"key": "gunshot",   "name": "枪响", "color": "#FF1744", "freq": (150, 5000),"transient": True},
    {"key": "door",      "name": "开门", "color": "#E040FB", "freq": (280, 2600),"transient": False},
    {"key": "unknown",   "name": "其他", "color": "#B0BEC5", "freq": (0, 20000), "transient": False},
]

def type_info(key):
    for s in SOUND_TYPES:
        if s["key"] == key:
            return s
    return SOUND_TYPES[-1]

# 窗口尺寸（正方形，雷达圆心即窗口圆心）
WIN_W = RADAR_DIAMETER + MARGIN * 2
WIN_H = WIN_W


# ============================ 音频分析 ============================
class AudioAnalyzer:
    def __init__(self, on_event):
        self.on_event    = on_event
        self.p           = None
        self.stream      = None
        self.running     = False
        self.rms_hist    = deque(maxlen=60)
        self.noise_floor = CONFIG["noise_gate"]
        self.noise_alpha = 0.96
        self.sample_rate = SAMPLE_RATE
        self.channels    = 2

    def _callback(self, in_data, frame_count, time_info, status):
        """pyaudiowpatch 回调：in_data 是原始字节"""
        audio = np.frombuffer(in_data, dtype=np.int16).astype(np.float64) / 32768.0
        if self.channels > 1:
            audio = audio.reshape(-1, self.channels)
        else:
            audio = audio.reshape(-1, 1)
        result = self._analyze(audio)
        if result is not None:
            self.on_event(result)
        return (None, pyaudio.paContinue)

    def _analyze(self, block):
        if block.ndim < 2 or block.shape[1] < 2:
            return None
        left  = block[:, 0]
        right = block[:, 1]

        rms_l = float(np.sqrt(np.mean(left ** 2)))
        rms_r = float(np.sqrt(np.mean(right ** 2)))
        rms   = (rms_l + rms_r) / 2.0

        # ---- 自适应噪声底噪 ----
        if rms < self.noise_floor * 4.0:
            self.noise_floor = (self.noise_floor * self.noise_alpha
                                + rms * (1.0 - self.noise_alpha))
        self.noise_floor = max(self.noise_floor, CONFIG["noise_gate"] * 0.3)

        # ---- 信噪比触发 ----
        threshold = self.noise_floor * CONFIG["snr_threshold"] / CONFIG["sensitivity"]
        if rms < threshold:
            return None

        # 方向
        denom = rms_l + rms_r + 1e-9
        direction = float(np.clip((rms_r - rms_l) / denom * CONFIG["direction_gain"], -1.0, 1.0))

        # 瞬态检测
        self.rms_hist.append(rms)
        transient_ratio = 1.0
        if len(self.rms_hist) >= 12:
            avg = float(np.mean(list(self.rms_hist)[:-6]))
            if avg > 1e-6:
                transient_ratio = rms / avg

        # 频谱 + 类型分类
        mono    = (left + right) / 2.0
        n       = len(mono)
        fft_mag = np.abs(np.fft.rfft(mono * np.hanning(n)))
        freqs   = np.fft.rfftfreq(n, 1.0 / self.sample_rate)
        total_e = float(np.sum(fft_mag)) + 1e-9

        def band_energy(lo, hi):
            m = (freqs >= lo) & (freqs <= hi)
            return float(np.sum(fft_mag[m])) if np.any(m) else 0.0

        best_key, best_score = "unknown", 0.0
        for st in SOUND_TYPES[:-1]:
            ratio = band_energy(*st["freq"]) / total_e
            score = ratio * (1.6 if st["transient"] and transient_ratio > 2.2 else 1.0)
            if score > best_score:
                best_score, best_key = score, st["key"]

        snr = rms / (self.noise_floor + 1e-9)
        intensity = float(np.clip((snr - CONFIG["snr_threshold"]) / 6.0, 0.0, 1.0))

        return {"direction": direction, "intensity": intensity,
                "type": best_key, "time": time.time()}

    def _open_stream(self, dev_idx, channels, rate, label):
        """通用打开流方法"""
        self.channels = max(2, channels)
        self.sample_rate = int(rate)
        self.stream = self.p.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.sample_rate,
            frames_per_buffer=BLOCK_SIZE,
            input=True,
            input_device_index=dev_idx,
            stream_callback=self._callback,
        )
        self.stream.start_stream()
        self.running = True
        print(f"[音频] 系统音频捕获已启动 ({label})")
        print(f"[音频] 采样率: {self.sample_rate}, 通道: {self.channels}")
        return True

    def start(self):
        try:
            self.p = pyaudio.PyAudio()
        except Exception as e:
            print(f"[音频] pyaudiowpatch 初始化失败: {e}")
            return False

        # ---- 策略1: as_loopback 参数（新版 pyaudiowpatch）----
        try:
            wasapi_info = self.p.get_host_api_info_by_type(pyaudio.paWASAPI)
            dev_idx = wasapi_info["defaultOutputDevice"]
            dev_info = self.p.get_device_info_by_index(dev_idx)
            ch = max(2, dev_info.get("maxOutputChannels", 2))
            rate = int(dev_info["defaultSampleRate"])
            print(f"[音频] 尝试 as_loopback: {dev_info['name']}")
            self.stream = self.p.open(
                format=pyaudio.paInt16,
                channels=ch,
                rate=rate,
                frames_per_buffer=BLOCK_SIZE,
                input=True,
                input_device_index=dev_idx,
                as_loopback=True,
                stream_callback=self._callback,
            )
            self.stream.start_stream()
            self.running = True
            self.channels = ch
            self.sample_rate = rate
            print(f"[音频] 系统音频捕获已启动 (as_loopback: {dev_info['name']})")
            return True
        except Exception as e:
            print(f"[音频] as_loopback 失败: {e}")

        # ---- 策略2: get_loopback_device_info_generator() ----
        try:
            if hasattr(self.p, "get_loopback_device_info_generator"):
                for lb in self.p.get_loopback_device_info_generator():
                    print(f"[音频] 找到回环设备: {lb['name']}")
                    return self._open_stream(
                        lb["index"],
                        max(2, lb.get("maxInputChannels", 2)),
                        int(lb["defaultSampleRate"]),
                        f"loopback枚举: {lb['name']}",
                    )
        except Exception as e:
            print(f"[音频] loopback枚举失败: {e}")

        # ---- 策略3: 遍历设备列表找 loopback ----
        try:
            for i in range(self.p.get_device_count()):
                dev = self.p.get_device_info_by_index(i)
                name = dev["name"].lower()
                if "loopback" in name and dev.get("maxInputChannels", 0) >= 2:
                    print(f"[音频] 列表找到回环: {dev['name']}")
                    return self._open_stream(
                        i, dev["maxInputChannels"],
                        int(dev["defaultSampleRate"]),
                        f"列表loopback: {dev['name']}",
                    )
        except Exception as e:
            print(f"[音频] 列表搜索失败: {e}")

        # ---- 策略4: 默认输入设备（降级，可能是麦克风）----
        try:
            self.stream = self.p.open(
                format=pyaudio.paInt16,
                channels=2,
                rate=SAMPLE_RATE,
                frames_per_buffer=BLOCK_SIZE,
                input=True,
                stream_callback=self._callback,
            )
            self.stream.start_stream()
            self.running = True
            self.channels = 2
            self.sample_rate = SAMPLE_RATE
            print("[音频] 已降级到默认输入设备（可能是麦克风，录不到游戏声）")
            return True
        except Exception as e:
            print(f"[音频] 启动失败: {e}")
            return False

    def stop(self):
        self.running = False
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        if self.p:
            try:
                self.p.terminate()
            except Exception:
                pass
            self.p = None


# ============================ 雷达窗口 ============================
class RadarWidget(QWidget):
    def __init__(self):
        super().__init__()
        # 无边框 + 总在最前 + 工具窗口（不在任务栏）+ 透明背景
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(WIN_W, WIN_H)

        # 物理屏幕正中央（含任务栏区域，确保圆心对准屏幕中心）
        screen = QApplication.primaryScreen().geometry()
        self.move((screen.width() - WIN_W) // 2,
                  (screen.height() - WIN_H) // 2)

        self.events        = []
        self.lock          = threading.Lock()
        self.opacity       = 0.95
        self.click_through = True   # 默认点击穿透，不挡游戏
        self.setWindowOpacity(self.opacity)
        self.status_msg    = ""

        # 音频
        self.analyzer = AudioAnalyzer(self._on_audio_event)
        if not self.analyzer.start():
            self.status_msg = "音频捕获失败"

        # 刷新定时器 (~33fps)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(30)

        self.drag_pos = None

    # ---------- 音频事件 ----------
    def _on_audio_event(self, event):
        with self.lock:
            merged = False
            for ev in self.events:
                if (ev["type"] == event["type"] and
                        abs(ev["direction"] - event["direction"]) < 0.25 and
                        time.time() - ev["time"] < 0.25):
                    if event["intensity"] > ev["intensity"]:
                        ev["intensity"] = event["intensity"]
                    ev["time"] = event["time"]
                    merged = True
                    break
            if not merged:
                self.events.append(event)
            if len(self.events) > MAX_EVENTS:
                self.events = self.events[-MAX_EVENTS:]

    def _tick(self):
        now = time.time()
        with self.lock:
            self.events = [e for e in self.events if now - e["time"] < CONFIG["event_lifetime"]]
        self.update()

    # ---------- 交互 ----------
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.drag_pos = e.globalPos() - self.frameGeometry().topLeft()
            e.accept()
        elif e.button() == Qt.RightButton:
            self.close()

    def mouseMoveEvent(self, e):
        if e.buttons() == Qt.LeftButton and self.drag_pos is not None:
            self.move(e.globalPos() - self.drag_pos)
            e.accept()

    def mouseReleaseEvent(self, e):
        self.drag_pos = None

    def wheelEvent(self, e):
        delta = 0.05 if e.angleDelta().y() > 0 else -0.05
        self.opacity = max(0.2, min(1.0, self.opacity + delta))
        self.setWindowOpacity(self.opacity)

    def showEvent(self, e):
        """窗口显示后应用点击穿透（需要等句柄创建）"""
        super().showEvent(e)
        self._apply_click_through()

    def _apply_click_through(self):
        hwnd = int(self.winId())
        set_click_through(hwnd, self.click_through)

    def toggle_click_through(self):
        self.click_through = not self.click_through
        self._apply_click_through()
        return self.click_through

    def closeEvent(self, e):
        self.analyzer.stop()
        super().closeEvent(e)

    # ---------- 绘制 ----------
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)

        cx = WIN_W / 2
        cy = WIN_H / 2
        r  = RADAR_DIAMETER / 2
        shape = CONFIG.get("shape", "circle")

        self._draw_frame(p, cx, cy, r, shape)
        self._draw_events(p, cx, cy, r, shape)

    # ---------- 框架绘制（三种形状）----------
    def _draw_frame(self, p, cx, cy, r, shape):
        if shape == "circle":
            self._draw_circle_frame(p, cx, cy, r)
        elif shape == "semicircle":
            self._draw_semicircle_frame(p, cx, cy, r)
        elif shape == "hbar":
            self._draw_hbar_frame(p, cx, cy, r)

    def _draw_circle_frame(self, p, cx, cy, r):
        pen = QPen(QColor(27, 94, 32, 220), 2)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(cx, cy), r, r)

        pen = QPen(QColor(27, 94, 32, 140), 1)
        p.setPen(pen)
        for i in range(1, 5):
            ri = r * i / 5
            p.drawEllipse(QPointF(cx, cy), ri, ri)

        pen = QPen(QColor(27, 94, 32, 120), 1)
        p.setPen(pen)
        p.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy))
        p.drawLine(QPointF(cx, cy - r), QPointF(cx, cy + r))
        for ang in (45, 135):
            rad = math.radians(ang)
            p.drawLine(QPointF(cx, cy),
                       QPointF(cx + r * math.cos(rad), cy - r * math.sin(rad)))
            p.drawLine(QPointF(cx, cy),
                       QPointF(cx - r * math.cos(rad), cy + r * math.sin(rad)))

        p.setBrush(QColor(102, 187, 106, 230))
        p.setPen(Qt.NoPen)
        d = CONFIG.get("center_dot_size", 4)
        p.drawEllipse(QPointF(cx, cy), d, d)

    def _draw_semicircle_frame(self, p, cx, cy, r):
        """上半圆雷达：立体声只能检测前方左右，半圆更符合物理实际"""
        rect = QRectF(cx - r, cy - r, 2 * r, 2 * r)

        # 外半圆（0°=右，逆时针180°=上半圆）
        pen = QPen(QColor(27, 94, 32, 220), 2)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawArc(rect, 0, 180 * 16)

        # 网格半圆弧
        pen = QPen(QColor(27, 94, 32, 140), 1)
        p.setPen(pen)
        for i in range(1, 5):
            ri = r * i / 5
            sub = QRectF(cx - ri, cy - ri, 2 * ri, 2 * ri)
            p.drawArc(sub, 0, 180 * 16)

        # 直径线 + 中心垂线
        pen = QPen(QColor(27, 94, 32, 120), 1)
        p.setPen(pen)
        p.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy))
        p.drawLine(QPointF(cx, cy), QPointF(cx, cy - r))
        # 45° 辅助线
        for ang in (45, 135):
            rad = math.radians(ang)
            p.drawLine(QPointF(cx, cy),
                       QPointF(cx + r * math.cos(rad), cy - r * math.sin(rad)))

        # 中心点（直径中点 = 玩家位置）
        p.setBrush(QColor(102, 187, 106, 230))
        p.setPen(Qt.NoPen)
        d = CONFIG.get("center_dot_size", 4)
        p.drawEllipse(QPointF(cx, cy), d, d)

    def _draw_hbar_frame(self, p, cx, cy, r):
        """水平方向条：左← 中 →右，最简洁"""
        bar_h = 20
        # 外框圆角矩形
        pen = QPen(QColor(27, 94, 32, 220), 2)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(QRectF(cx - r, cy - bar_h / 2, 2 * r, bar_h), 6, 6)

        # 中心竖线（正前）
        pen = QPen(QColor(102, 187, 106, 200), 2)
        p.setPen(pen)
        p.drawLine(QPointF(cx, cy - bar_h / 2 - 4), QPointF(cx, cy + bar_h / 2 + 4))

        # 刻度线
        pen = QPen(QColor(27, 94, 32, 120), 1)
        p.setPen(pen)
        for frac in (-0.75, -0.5, -0.25, 0.25, 0.5, 0.75):
            x = cx + r * frac
            p.drawLine(QPointF(x, cy - bar_h / 2), QPointF(x, cy - bar_h / 2 + 5))
            p.drawLine(QPointF(x, cy + bar_h / 2 - 5), QPointF(x, cy + bar_h / 2))

        # 中心点
        p.setBrush(QColor(102, 187, 106, 230))
        p.setPen(Qt.NoPen)
        d = CONFIG.get("center_dot_size", 3)
        p.drawEllipse(QPointF(cx, cy), d, d)

    # ---------- 事件光点绘制 ----------
    def _draw_events(self, p, cx, cy, r, shape):
        now = time.time()
        p.setPen(Qt.NoPen)
        for e in self.events:
            age  = now - e["time"]
            fade = max(0.0, 1.0 - age / CONFIG["event_lifetime"])
            self._draw_point(p, e, cx, cy, r, shape, fade)

    def _draw_point(self, p, e, cx, cy, r, shape, fade):
        st   = type_info(e["type"])
        base = QColor(st["color"])
        size = 2 + e["intensity"] * 5

        if shape == "hbar":
            # 水平条：光点在中心线上左右移动
            px = cx + e["direction"] * (r * 0.92)
            py = cy
        else:
            # 圆形/半圆形：direction -1..1 → 左180° 前90° 右0°
            math_ang = 90 - e["direction"] * 90
            rad      = math.radians(math_ang)
            dist     = r * (1.0 - e["intensity"] * 0.75)
            dist     = max(r * 0.12, dist)
            px       = cx + dist * math.cos(rad)
            py       = cy - dist * math.sin(rad)

        # 径向渐变光晕
        glow_size = size * 2.0
        grad = QRadialGradient(QPointF(px, py), glow_size)
        c1 = QColor(base)
        c1.setAlphaF(0.55 * fade)
        c2 = QColor(base)
        c2.setAlphaF(0.0)
        grad.setColorAt(0.0, c1)
        grad.setColorAt(1.0, c2)
        p.setBrush(QBrush(grad))
        p.drawEllipse(QPointF(px, py), glow_size, glow_size)

        # 实心主体
        body = QColor(base)
        body.setAlphaF(0.9 * fade)
        p.setBrush(body)
        p.drawEllipse(QPointF(px, py), size, size)

        # 白色核心
        core = QColor(255, 255, 255, int(220 * fade))
        p.setBrush(core)
        p.drawEllipse(QPointF(px, py), size * 0.35, size * 0.35)


# ============================ 设置对话框 ============================
class SettingsDialog(QDialog):
    """托盘设置：纯数值框，无拉条 + 形状切换 + 低中高预设"""

    FIELDS = [
        ("sensitivity",    "灵敏度",        0.5, 2.5, 0.1, 2),
        ("snr_threshold",  "信噪比阈值",    1.0, 5.0, 0.1, 2),
        ("direction_gain", "方向增益",      1.0, 3.0, 0.1, 2),
        ("noise_gate",     "噪声门下限",    0.001, 0.05, 0.001, 4),
        ("event_lifetime", "光点存活(秒)",  0.5, 3.0, 0.1, 2),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("雷达设置")
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        self.setMinimumWidth(300)

        layout = QVBoxLayout()
        form = QFormLayout()
        self.spins = {}

        # 形状选择
        self.shape_combo = QComboBox()
        for key, name in SHAPE_NAMES.items():
            self.shape_combo.addItem(name, key)
        idx = self.shape_combo.findData(CONFIG.get("shape", "circle"))
        if idx >= 0:
            self.shape_combo.setCurrentIndex(idx)
        form.addRow("雷达形状:", self.shape_combo)

        # 预设按钮（低/中/高）
        preset_row = QHBoxLayout()
        for level in ("低", "中", "高"):
            btn = QPushButton(f"预设:{level}")
            btn.clicked.connect(lambda checked, lv=level: self._apply_preset(lv))
            preset_row.addWidget(btn)
        form.addRow("一键预设:", preset_row)

        # 三档说明（分行展示）
        preset_hint = QLabel(
            "低  →  安静环境，防误触发\n"
            "中  →  通用平衡，默认推荐\n"
            "高  →  嘈杂环境，捕捉远声"
        )
        preset_hint.setStyleSheet(
            "color:#7cb342; font-size:15px; line-height:1.6; "
            "padding:4px 14px; background:rgba(27,94,32,0.15); "
            "border-radius:4px;"
        )
        form.addRow("", preset_hint)

        form.addRow(QLabel(""))  # 分隔

        # 数值框
        for key, label, lo, hi, step, decimals in self.FIELDS:
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setDecimals(decimals)
            sp.setValue(CONFIG[key])
            self.spins[key] = sp
            form.addRow(label + ":", sp)

        layout.addLayout(form)

        hint = QLabel("修改后点应用，实时生效")
        hint.setStyleSheet("color:#888; font-size:11px;")
        layout.addWidget(hint)

        btn_layout = QFormLayout()
        btn_apply = QPushButton("应用")
        btn_apply.clicked.connect(self._apply)
        btn_ok = QPushButton("确定")
        btn_ok.clicked.connect(self._apply_and_close)
        btn_layout.addRow(btn_apply, btn_ok)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

    def _apply_preset(self, level):
        preset = PRESETS.get(level, {})
        for key, val in preset.items():
            if key in self.spins:
                self.spins[key].setValue(val)

    def _apply(self):
        CONFIG["shape"] = self.shape_combo.currentData()
        for key, *_ in self.FIELDS:
            CONFIG[key] = self.spins[key].value()

    def _apply_and_close(self):
        self._apply()
        self.accept()


# ============================ 入口 ============================
def main():
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)   # 关窗口不退出，托盘保留

    radar = RadarWidget()
    radar.show()

    # ---------- 系统托盘 ----------
    tray = QSystemTrayIcon()
    tray.setIcon(app.style().standardIcon(QStyle.SP_ComputerIcon))
    tray.setToolTip("FPS 音频雷达")

    menu = QMenu()

    act_toggle = QAction("切换点击穿透 (当前: 开)", menu)
    def _on_toggle():
        on = radar.toggle_click_through()
        act_toggle.setText(f"切换点击穿透 (当前: {'开' if on else '关'})")
    act_toggle.triggered.connect(_on_toggle)
    menu.addAction(act_toggle)

    act_hide = QAction("显示/隐藏雷达", menu)
    act_hide.triggered.connect(lambda: radar.setVisible(not radar.isVisible()))
    menu.addAction(act_hide)

    # 雷达形状子菜单
    shape_menu = menu.addMenu("雷达形状")
    shape_actions = {}
    def _make_shape_switch(key):
        def _switch():
            CONFIG["shape"] = key
            radar.update()
            for k, act in shape_actions.items():
                act.setChecked(k == key)
        return _switch
    for key, name in SHAPE_NAMES.items():
        act = QAction(name, shape_menu, checkable=True)
        act.setChecked(CONFIG.get("shape", "circle") == key)
        act.triggered.connect(_make_shape_switch(key))
        shape_actions[key] = act
        shape_menu.addAction(act)

    # 方向增益（准星）子菜单
    gain_menu = menu.addMenu("方向增益(准星)")
    gain_actions = {}
    GAIN_VALUES = [0.8, 1.0, 1.2, 1.5, 1.8, 2.0]
    def _make_gain_switch(val):
        def _switch():
            CONFIG["direction_gain"] = val
            for v, act in gain_actions.items():
                act.setChecked(abs(v - val) < 0.01)
        return _switch
    for val in GAIN_VALUES:
        act = QAction(f"{val:.1f}", gain_menu, checkable=True)
        act.setChecked(abs(CONFIG.get("direction_gain", 1.0) - val) < 0.01)
        act.triggered.connect(_make_gain_switch(val))
        gain_actions[val] = act
        gain_menu.addAction(act)

    # 中心点大小调整
    center_menu = menu.addMenu("中心点大小")
    center_actions = {}
    DOT_SIZES = [1, 2, 3, 4, 5, 6, 8]
    def _make_dot_switch(val):
        def _switch():
            CONFIG["center_dot_size"] = val
            radar.update()
            for v, act in center_actions.items():
                act.setChecked(v == val)
        return _switch
    for val in DOT_SIZES:
        act = QAction(f"{val} px", center_menu, checkable=True)
        act.setChecked(CONFIG.get("center_dot_size", 4) == val)
        act.triggered.connect(_make_dot_switch(val))
        center_actions[val] = act
        center_menu.addAction(act)

    act_settings = QAction("设置...", menu)
    def _open_settings():
        dlg = SettingsDialog()
        dlg.exec_()
    act_settings.triggered.connect(_open_settings)
    menu.addAction(act_settings)

    menu.addSeparator()

    act_quit = QAction("退出", menu)
    act_quit.triggered.connect(app.quit)
    menu.addAction(act_quit)

    tray.setContextMenu(menu)
    tray.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
