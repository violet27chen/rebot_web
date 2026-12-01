#!/usr/bin/env python3
"""
LingBot-VLA 2.0 具身大模型 · 本地 RTX 5090 真机 Eye-to-Hand 超高频闭环控制评估入口
==================================================================================

【定位与机制】
本脚本作为 Web 端「策略评估」在检测到模型为 LingBot-VLA 2.0（7B 具身大模型）时的执行入口：
1. 独占调用本机 NVIDIA GeForce RTX 5090 GPU（BF16 混合精度，显存占用约 13GB）；
2. 通过本地相机服务持续拉取 3 路实时视频流（顶部深度相机、左腕相机、右腕相机）；
3. 驱动真实双臂硬件（Seeed B601-DM 双从臂，/dev/ttyACM0 与 /dev/ttyACM1）；
4. 采用 Eye-to-Hand 闭环：相机固定于工作台（eye-to-hand），机械臂运动全程持续回传
   顶视与腕部画面 + 14 维实测关节角，使 VLA 每个推理周期都能「看到机械臂在干嘛」。

【评估模式】
旧实现是「一次 server.infer → 盲执行整块 50 步动作」，机械臂在这 1~2 秒内完全脱离视觉与
状态反馈。本实现默认采用异步重叠闭环，也可选同步分块模式：推理期间保持当前位置，推理
完成后执行动作块，动作块耗尽后才请求下一块。

  ┌─ 控制环（主线程, control_hz 高频） ───────────────────────────────────────┐
  │ 每 tick 读取 14 维实测关节角 → 从 ActionBuffer 取当前 tick 的规划目标      │
  │ → limit_action 按实测反馈做斜率限幅/软限位/领先量约束 → send_action        │
  │ （无规划可用时冻结上一命令，凭实测力矩平稳悬停，绝不掉臂）                 │
  └──────────────────────────────────────────────────────────────────────────┘
  ┌─ 视觉环（后台线程, camera_hz） ──────────────────────────────────────────┐
  │ 持续抓取三路相机最新画面并打上时间戳，控制环只读取快照，绝不阻塞控制时钟   │
  └──────────────────────────────────────────────────────────────────────────┘
  ┌─ 推理环（后台线程） ─────────────────────────────────────────────────────┐
  │ 用「最新观测」（最新画面 + 最新 14 维实测状态）推理动作块；异步模式与执行 │
  │ 重叠，同步模式则等整块动作执行完再请求下一块，期间控制环保持当前位置       │
  └──────────────────────────────────────────────────────────────────────────┘

【安全机制】
- 相机新鲜度校验：任一画面超过 camera_max_age_s 立即停止提交推理，绝不用旧画面盲开；
- 动作块时序防过期：ActionBuffer 丢弃观测时间超过 max_age 的滞后块；
- 斜率限幅 + 物理软限位 + 跟随领先量约束：limit_action 在执行器电机角空间严格限幅；
- 跟随停滞熔断：FeedbackProgressWatchdog 检测机械臂被卡死/无响应并触发安全停机。
"""
import argparse
import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

# 配置模块搜索路径
REBOT_WEB_ROOT = Path(__file__).resolve().parent.parent
LINGBOT_DEPS = Path("/media/legion/Data/rebot_models/lingbot_eval_deps")
LINGBOT_ROOT = Path("/media/legion/Data/lingbot-vla-v2")
VENDOR_ROBOT_DIR = REBOT_WEB_ROOT / "data_collector" / "vendor" / "lerobot_robot_seeed_b601"

for p in [str(VENDOR_ROBOT_DIR), str(REBOT_WEB_ROOT), str(LINGBOT_ROOT), str(LINGBOT_DEPS)]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["QWEN3VL_PATH"] = "/media/legion/Data/rebot_models/qwen3_vl_base"

import cv2
import numpy as np
import requests

from backend.async_action_buffer import (
    AsyncActionError, FeedbackProgressWatchdog, FullActionChunkBuffer, limit_action,
)
from backend.async_act_runtime import physical_limits

ACTION_NAMES = [
    "left_shoulder_pan.pos",
    "left_shoulder_lift.pos",
    "left_elbow_flex.pos",
    "left_wrist_flex.pos",
    "left_wrist_yaw.pos",
    "left_wrist_roll.pos",
    "left_gripper.pos",
    "right_shoulder_pan.pos",
    "right_shoulder_lift.pos",
    "right_elbow_flex.pos",
    "right_wrist_flex.pos",
    "right_wrist_yaw.pos",
    "right_wrist_roll.pos",
    "right_gripper.pos",
]
NUM_JOINTS = len(ACTION_NAMES)

# 从臂电机与主臂动作空间的关节方向/传动比例映射
# 电机物理角 = 主臂动作角 * DIRECTION_MAP[joint]
DIRECTION_MAP = {
    "left_shoulder_pan.pos": -1.0,
    "left_shoulder_lift.pos": -1.0,
    "left_elbow_flex.pos": 1.0,
    "left_wrist_flex.pos": 1.0,
    "left_wrist_yaw.pos": 1.0,
    "left_wrist_roll.pos": -1.0,
    "left_gripper.pos": -6.0,
    "right_shoulder_pan.pos": -1.0,
    "right_shoulder_lift.pos": -1.0,
    "right_elbow_flex.pos": 1.0,
    "right_wrist_flex.pos": 1.0,
    "right_wrist_yaw.pos": 1.0,
    "right_wrist_roll.pos": -1.0,
    "right_gripper.pos": -6.0,
}
DIRECTIONS = np.array([DIRECTION_MAP[name] for name in ACTION_NAMES], dtype=np.float32)

# 动作空间防撞软限位（动作空间，非电机空间）；缺省关节不限幅
SAFE_ACTION_LIMITS = {
    "left_shoulder_pan.pos": (-90.0, 90.0),
    "left_shoulder_lift.pos": (0.0, 170.0),
    "left_elbow_flex.pos": (-200.0, 0.0),
    "left_wrist_flex.pos": (-30.0, 90.0),
    "left_wrist_roll.pos": (-75.0, 125.0),
    "left_gripper.pos": (0.0, 45.0),
    "right_shoulder_pan.pos": (-90.0, 90.0),
    "right_shoulder_lift.pos": (0.0, 170.0),
    "right_elbow_flex.pos": (-200.0, 0.0),
    "right_wrist_flex.pos": (-30.0, 90.0),
    "right_wrist_roll.pos": (-75.0, 125.0),
    "right_gripper.pos": (0.0, 45.0),
}


def _safe_bounds():
    low, high = [], []
    for name in ACTION_NAMES:
        bound = SAFE_ACTION_LIMITS.get(name)
        low.append(bound[0] if bound else -1e6)
        high.append(bound[1] if bound else 1e6)
    return np.array(low, dtype=np.float32), np.array(high, dtype=np.float32)


SAFE_LOW, SAFE_HIGH = _safe_bounds()


def coherent_prefetch_lead(chunk_size, ratio, inference_s, fps):
    """Start prefetch late enough that the complete next chunk stays fresh."""
    chunk_size = max(1, int(chunk_size))
    ratio_steps = max(1, math.ceil(chunk_size * float(ratio)))
    observed = math.ceil(max(0.0, float(inference_s)) * float(fps)) + 2
    if inference_s > 0:
        ratio_steps = min(ratio_steps, observed)
    return min(chunk_size, max(2, ratio_steps))


def _should_prefetch_async(
    buffer,
    tick,
    lead,
    *,
    measured=None,
    pan_span_limit=12.0,
    lift_span_limit=22.0,
    physical_pan_gap_limit=14.0,
    physical_lift_gap_limit=16.0,
) -> bool:
    """Prefetch before chunk expiry, but defer while a push/plunge sweep or physical lag is still large."""
    if not buffer.needs_prediction(tick, lead):
        return False
    if buffer.remaining(tick) > 0:
        if buffer.remaining_tail_span(tick, (0, 7)) > pan_span_limit:
            return False
        if buffer.remaining_tail_span(tick, (1, 8)) > lift_span_limit:
            return False
        if measured is not None:
            end_act = buffer.active_end_target()
            if end_act is not None:
                end_clipped = np.clip(end_act, SAFE_LOW, SAFE_HIGH)
                pan_gap = max(
                    abs(float(end_clipped[0]) - float(measured[0])),
                    abs(float(end_clipped[7]) - float(measured[7])),
                )
                if pan_gap > physical_pan_gap_limit:
                    return False
                lift_gap = max(
                    abs(float(end_clipped[1]) - float(measured[1])),
                    abs(float(end_clipped[8]) - float(measured[8])),
                )
                if lift_gap > physical_lift_gap_limit:
                    return False
    return True


def _needs_push_settle(last_action, measured, *, pan_gap_limit=8.0, lift_gap_limit=14.0) -> bool:
    """Return True when physical pan or lift joints still lag significantly behind a chunk's final target."""
    if last_action is None or measured is None:
        return False
    end_clipped = np.clip(np.asarray(last_action, dtype=np.float32), SAFE_LOW, SAFE_HIGH)
    pan_gap = max(
        abs(float(end_clipped[0]) - float(measured[0])),
        abs(float(end_clipped[7]) - float(measured[7])),
    )
    lift_gap = max(
        abs(float(end_clipped[1]) - float(measured[1])),
        abs(float(end_clipped[8]) - float(measured[8])),
    )
    return pan_gap > pan_gap_limit or lift_gap > lift_gap_limit


def _stabilize_left_push_tail(actions: np.ndarray) -> tuple[bool, int, float]:
    """Suppress low-altitude rightward whipback after a deep leftward push peak."""
    if actions is None or len(actions) < 10:
        return (False, -1, 0.0)
    l_pan = actions[:, 0]
    l_lift = actions[:, 1]
    peak_idx = int(np.argmin(l_pan))
    min_pan = float(l_pan[peak_idx])
    if peak_idx >= len(actions) - 2 or min_pan > -25.0 or float(l_lift[peak_idx]) < 85.0:
        return (False, -1, 0.0)
    tail_pan = l_pan[peak_idx + 1 :]
    tail_lift = l_lift[peak_idx + 1 :]
    if not np.any((tail_pan >= min_pan + 15.0) & (tail_lift >= 80.0)):
        return (False, -1, 0.0)
    # Hold ONLY the left arm (indices 0..6) at its deepest push pose so the physical arm completes the push.
    actions[peak_idx + 1 :, :7] = actions[peak_idx, :7]
    return (True, peak_idx, min_pan)


def _apply_center_collision_interlock(target: np.ndarray, measured: np.ndarray) -> bool:
    """Prevent low-altitude center collision without stalling left arm once right arm lifts overhead."""
    if float(measured[7]) < -30.0:
        if float(measured[8]) > 96.0:
            target[0] = min(float(target[0]), 5.0)
            target[1] = min(float(target[1]), 75.0)
            return True
        target[0] = min(float(target[0]), 28.0)
        return True
    elif float(measured[0]) > 15.0:
        target[7] = max(float(target[7]), -25.0)
        return True
    return False


def _apply_left_retract_interlock(target: np.ndarray, measured: np.ndarray) -> bool:
    """Only lift left arm before sweeping right if it is currently low in the deep-left zone."""
    if float(target[0]) > float(measured[0]) + 10.0 and float(measured[0]) < 0.0 and float(measured[1]) > 82.0:
        target[1] = min(float(target[1]), 68.0)
        target[0] = min(float(target[0]), float(measured[0]) + 2.0)
        return True
    return False


def _apply_right_retract_interlock(target: np.ndarray, measured: np.ndarray) -> bool:
    """Force right arm to lift briefly clear off the box top before sweeping rightward out of the push zone."""
    if float(target[7]) > float(measured[7]) + 6.0 and float(measured[7]) < 5.0 and float(measured[8]) > 102.0:
        target[8] = min(float(target[8]), 68.0)
        target[7] = min(float(target[7]), float(measured[7]) + 3.0)
        return True
    return False


def _is_transient_serial_timeout(exc: BaseException) -> bool:
    """Identify transient USB-serial write timeouts that are safe to retry or skip briefly."""
    msg = str(exc).lower()
    return "dm-serial" in msg and ("timed out" in msg or "timeout" in msg)


def _write_standby_state(path: Path | None, state: str, **extra) -> None:
    if path is None:
        return
    try:
        payload = {"state": state, "ts": round(time.time(), 3), **extra}
        tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _read_trigger(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _move_to_pre_pose(robot, goal: np.ndarray, motor_limits, *, label: str = "悬停待机位") -> None:
    """Smoothly move followers in action space to `goal` using a cosine ramp and settle."""
    obs_cur = robot.get_observation()
    start = np.array([float(obs_cur.get(k, 0.0)) for k in ACTION_NAMES], dtype=np.float64) / DIRECTIONS
    max_delta = float(np.max(np.abs(goal - start)))
    hz = 30.0
    dt = 1.0 / hz
    prev_cmd = start.copy()
    if max_delta >= 1.0:
        duration_s = max(2.0, min(5.0, max_delta / 28.0))
        steps = max(1, int(round(duration_s * hz)))
        print(f"[LingBot-VLA] 平滑移动到{label}（最大位移 {max_delta:.1f}°，约 {duration_s:.1f}s）…", flush=True)
        for i in range(1, steps + 1):
            if not RUNNING:
                break
            t0 = time.monotonic()
            alpha = 0.5 * (1.0 - math.cos(math.pi * i / steps))
            interp = start + (goal - start) * alpha
            cur = np.array([float(robot.get_observation().get(k, 0.0)) for k in ACTION_NAMES], dtype=np.float64) / DIRECTIONS
            cmd = limit_action(interp, cur, prev_cmd, DIRECTIONS, max_step=4.0, max_jump=30.0,
                               joint_names=ACTION_NAMES, motor_limits=motor_limits, max_lead=26.0)
            robot.send_action({name: float(cmd[j]) for j, name in enumerate(ACTION_NAMES)})
            prev_cmd = cmd
            rem = dt - (time.monotonic() - t0)
            if rem > 0:
                time.sleep(rem)
    settle_deadline = time.monotonic() + 3.0
    final_err = 0.0 if max_delta < 1.0 else 999.0
    while RUNNING and time.monotonic() < settle_deadline:
        t0 = time.monotonic()
        cur = np.array([float(robot.get_observation().get(k, 0.0)) for k in ACTION_NAMES], dtype=np.float64) / DIRECTIONS
        final_err = float(np.max(np.abs(goal - cur)))
        cmd = limit_action(goal, cur, prev_cmd, DIRECTIONS, max_step=4.0, max_jump=30.0,
                           joint_names=ACTION_NAMES, motor_limits=motor_limits, max_lead=26.0)
        robot.send_action({name: float(cmd[j]) for j, name in enumerate(ACTION_NAMES)})
        prev_cmd = cmd
        if final_err <= 3.0:
            break
        rem = dt - (time.monotonic() - t0)
        if rem > 0:
            time.sleep(rem)
    for _ in range(10):
        if not RUNNING:
            break
        robot.send_action({name: float(prev_cmd[j]) for j, name in enumerate(ACTION_NAMES)})
        time.sleep(dt)
    print(f"[LingBot-VLA] 已到达{label}并稳定（最大残差 {final_err:.1f}°）。", flush=True)


# 全局运行标记
RUNNING = True


def _handle_exit(sig, frame):
    global RUNNING
    RUNNING = False
    print("\n[LingBot-VLA] 接收到终止/急停信号，正在安全平稳停机...")


signal.signal(signal.SIGINT, _handle_exit)
signal.signal(signal.SIGTERM, _handle_exit)


def load_config() -> dict:
    cfg_file = REBOT_WEB_ROOT / "backend" / "config.json"
    if cfg_file.is_file():
        try:
            return json.loads(cfg_file.read_text("utf-8"))
        except Exception:
            pass
    return {}


def fetch_camera_frame(session: requests.Session, name: str, cam_map: dict = None) -> np.ndarray:
    if cam_map and name in cam_map:
        url = f"http://127.0.0.1:8000/api/camera/snapshot?index={cam_map[name]}"
    else:
        url = f"http://127.0.0.1:8000/api/camera/snapshot?name={requests.utils.quote(name)}"
    resp = session.get(url, timeout=1.5)
    if resp.status_code != 200:
        raise RuntimeError(f"获取相机 [{name}] 画面失败 (HTTP {resp.status_code})")
    arr = np.frombuffer(resp.content, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"解码相机 [{name}] 图像失败")
    # 严格转换至 RGB 色彩空间（OpenCV 默认为 BGR，Qwen3-VL 多模态大模型需要 RGB）
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # 尺寸归一化至 640x360 以匹配训练集
    if frame.shape[0] != 360 or frame.shape[1] != 640:
        frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    return frame


def resolve_model_dir(policy_path: str) -> str:
    """Resolve only the explicitly selected checkpoint; never substitute by step number."""
    if not policy_path:
        raise ValueError("必须指定 LingBot-VLA 检查点路径")

    requested = Path(policy_path).expanduser()
    if not requested.is_absolute():
        requested = REBOT_WEB_ROOT / requested

    for candidate in (requested, requested / "hf_ckpt"):
        has_indexed_weights = (candidate / "model.safetensors.index.json").is_file()
        has_single_weights = (candidate / "model.safetensors").is_file()
        if candidate.is_dir() and (has_indexed_weights or has_single_weights):
            return str(candidate.resolve())

    raise FileNotFoundError(
        f"指定的 LingBot-VLA 检查点不存在或缺少 safetensors 权重: {requested}"
    )


class CameraPump:
    """后台视觉环：按固定频率抓取三路相机画面并打时间戳，控制环只读取快照、绝不阻塞时钟。

    Eye-to-Hand 闭环要求 VLA 每次推理都拿到「当前」画面，因此本线程持续保持最新帧，
    并在快照时校验新鲜度；任一画面超过 max_age 直接判定过期，拒绝用它继续推理。
    """

    def __init__(self, session, cam_map, names, period, max_age):
        self.session = session
        self.cam_map = cam_map
        self.names = list(names)
        self.period = period
        self.max_age = max_age
        self.lock = threading.Lock()
        self.frames = {}
        self.stamps = {}
        self.error = None
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._loop, name="lingbot-camera", daemon=True)
        self._thread.start()

    def _loop(self):
        while RUNNING:
            started = time.time()
            for name in self.names:
                try:
                    frame = fetch_camera_frame(self.session, name, self.cam_map)
                except Exception as exc:
                    with self.lock:
                        self.error = f"[{name}] {exc}"
                    break
                with self.lock:
                    self.frames[name] = frame
                    self.stamps[name] = time.time()
                    self.error = None
            time.sleep(max(0.0, self.period - (time.time() - started)))

    def snapshot(self):
        """返回最新画面及采集时间；若相机未就绪或画面过期则返回原因。"""
        now = time.time()
        with self.lock:
            if len(self.frames) != len(self.names):
                return None, None, self.error or "相机画面尚未就绪"
            for name in self.names:
                if now - self.stamps.get(name, 0.0) > self.max_age:
                    return None, None, f"相机 [{name}] 画面已过期"
            frames = {name: self.frames[name] for name in self.names}
            stamps = {name: self.stamps[name] for name in self.names}
            return frames, stamps, None


class DynamicTaskRouter:
    """运行期动态技能指令路由器（System 2 -> System 1 接口）。

    默认执行启动时的 default_task；运行中只要外部（视觉决策器/Web API/脚本）向 task_file
    写入新的中文技能指令，下一次推理块就会无缝热切换，无需重启或重载 6B 模型。
    """

    def __init__(self, default_task: str, task_file: str = "/tmp/lingbot_current_task.txt"):
        self.current_task = str(default_task).strip() or "快递分拣"
        self.task_file = Path(task_file) if task_file else None
        self._last_mtime = 0.0
        if self.task_file is not None:
            try:
                self.task_file.write_text(self.current_task + "\n", encoding="utf-8")
                self._last_mtime = self.task_file.stat().st_mtime
            except Exception:
                pass

    def set_task(self, new_task: str):
        text = str(new_task or "").strip()
        if text and text != self.current_task:
            old = self.current_task
            self.current_task = text
            print(f"[LingBot-SKILL] 动态切换技能指令: {old!r} -> {text!r}", flush=True)

    def get_task(self) -> str:
        if self.task_file is not None and self.task_file.is_file():
            try:
                mtime = self.task_file.stat().st_mtime
                if mtime > self._last_mtime:
                    self._last_mtime = mtime
                    text = self.task_file.read_text(encoding="utf-8").strip()
                    if text and text != self.current_task:
                        old = self.current_task
                        self.current_task = text
                        print(f"[LingBot-SKILL] 动态切换技能指令: {old!r} -> {text!r}", flush=True)
            except Exception:
                pass
        return self.current_task


class LingBotDiagnostics:
    """保存每次模型输入画面及推理、控制摘要，诊断数据仅写入本地忽略目录。"""

    CAMERA_INPUTS = (
        ("深度相机", "observation.images.left_depth", "top-depth"),
        ("左", "observation.images.left_left", "left-wrist"),
        ("右", "observation.images.left_right", "right-wrist"),
    )

    def __init__(self, root, *, task, model_dir, cam_map, model_image_size, image_resizer, settings):
        run_id = time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
        self.run_dir = Path(root) / run_id
        self.images_dir = self.run_dir / "inputs"
        self.images_dir.mkdir(parents=True, exist_ok=False)
        self.frames_dir = self.run_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.frames_index_path = self.frames_dir / "index.jsonl"
        self._frame_seq = 0
        self._last_dense_save = 0.0
        self.inference_path = self.run_dir / "inference.jsonl"
        self.control_path = self.run_dir / "control.jsonl"
        self.model_image_size = int(model_image_size)
        self.image_resizer = image_resizer
        self.enabled = True

        manifest = {
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "task": task,
            "model_dir": str(model_dir),
            "camera_sources": {name: str(cam_map.get(name, name)) for name, _, _ in self.CAMERA_INPUTS},
            "action_names": ACTION_NAMES,
            "action_directions": {name: float(DIRECTION_MAP[name]) for name in ACTION_NAMES},
            "action_units": "degrees in policy/action space",
            "action_output_transform": (
                "unnormalized with LingBot FeatureTransform.unapply; arm-relative predictions "
                "are restored to absolute joint targets, gripper targets remain absolute"
            ),
            "image_format": (
                "source RGB frames and a second view after LingBot's image resize, "
                "before the Qwen image processor"
            ),
            "model_image_size": self.model_image_size,
            **settings,
        }
        (self.run_dir / "run.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    def disable(self, reason):
        if self.enabled:
            self.enabled = False
            print(f"[LingBot-DIAG] 诊断文件写入失败，停止后续落盘但继续控制: {reason}")

    def maybe_save_dense_frame(self, now, elapsed_s, top_rgb, state_14, interval_s=0.5):
        """每隔 0.5s 抓拍一张顶视图 RGB + 16-bit 毫米深度图（异步无阻塞，不影响控制）。"""
        if not self.enabled or top_rgb is None:
            return
        if now - self._last_dense_save < interval_s:
            return
        self._last_dense_save = now
        self._frame_seq += 1
        seq = self._frame_seq
        frame_copy = top_rgb.copy()
        state_list = [round(float(v), 2) for v in state_14]

        def _write():
            try:
                bgr = cv2.cvtColor(frame_copy, cv2.COLOR_RGB2BGR)
                fname = f"frame_{seq:05d}.jpg"
                cv2.imwrite(str(self.frames_dir / fname), bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
                depth_fname = None
                try:
                    resp = requests.get("http://127.0.0.1:8000/api/depth/snapshot?raw=true", timeout=0.35)
                    if resp.status_code == 200 and resp.content:
                        depth_fname = f"depth_{seq:05d}.png"
                        (self.frames_dir / depth_fname).write_bytes(resp.content)
                except Exception:
                    depth_fname = None
                rec = {
                    "seq": seq,
                    "elapsed_s": round(float(elapsed_s), 3),
                    "file": fname,
                    "depth_file": depth_fname,
                    "state_deg": state_list,
                }
                with open(self.frames_index_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                pass

        threading.Thread(target=_write, daemon=True).start()

    def expected_image_paths(self, request_id):
        if not self.enabled:
            return {}
        return {
            "source": str(self.images_dir / f"request_{request_id:05d}_source.jpg"),
            "model_resize": str(self.images_dir / f"request_{request_id:05d}_model_resize.jpg"),
        }

    def save_input(self, request_id, observation, metadata):
        if not self.enabled:
            return {}

        frames = [
            (name, alias, observation[key])
            for name, key, alias in self.CAMERA_INPUTS
        ]
        camera_stamps = metadata.get("camera_stamps", {})
        camera_sources = metadata.get("camera_sources", {})
        now = time.time()

        def write_contact_sheet(items, path, view_name):
            tile_height = max(frame.shape[0] for _, _, frame in items)
            tile_width = max(frame.shape[1] for _, _, frame in items)
            header_height = 36
            sheet = np.zeros((tile_height + header_height, tile_width * len(items), 3), dtype=np.uint8)
            for index, (name, alias, frame) in enumerate(items):
                x = index * tile_width
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                height, width = frame_bgr.shape[:2]
                sheet[header_height:header_height + height, x:x + width] = frame_bgr
                stamp = float(camera_stamps.get(name, 0.0))
                age_ms = max(0.0, (now - stamp) * 1000.0) if stamp else -1.0
                source = str(camera_sources.get(name, name))
                title = f"{index + 1} {alias} source={source} age={age_ms:.0f}ms {view_name}"
                cv2.putText(sheet, title, (x + 8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 1, cv2.LINE_AA)

            if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise OSError(f"无法写入模型输入图像: {path}")

        source_path = self.images_dir / f"request_{request_id:05d}_source.jpg"
        write_contact_sheet(frames, source_path, "source 640x360")

        # 顺手异步保存该推理时刻的 16-bit 毫米深度图，供物理裁判精确计算盒顶真实高度(cm)
        depth_path = self.images_dir / f"request_{request_id:05d}_depth.png"
        def _save_req_depth(p=depth_path):
            try:
                resp = requests.get("http://127.0.0.1:8000/api/depth/snapshot?raw=true", timeout=0.35)
                if resp.status_code == 200 and resp.content:
                    p.write_bytes(resp.content)
            except Exception:
                pass
        threading.Thread(target=_save_req_depth, daemon=True).start()

        resized_observation = {
            key: observation[key].copy()
            for _, key, _ in self.CAMERA_INPUTS
        }
        self.image_resizer(resized_observation)
        model_frames = []
        for name, key, alias in self.CAMERA_INPUTS:
            resized = resized_observation[key]
            if hasattr(resized, "detach"):
                resized = resized.detach().to("cpu").numpy()
            resized = np.asarray(resized)
            if resized.ndim == 3 and resized.shape[0] == 3:
                resized = np.transpose(resized, (1, 2, 0))
            model_frames.append((name, alias, np.rint(np.clip(resized, 0, 255)).astype(np.uint8)))

        model_view_path = self.images_dir / f"request_{request_id:05d}_model_resize.jpg"
        write_contact_sheet(model_frames, model_view_path, f"model resize {self.model_image_size}x{self.model_image_size}")
        return {
            "source": str(source_path),
            "model_resize": str(model_view_path),
        }

    def _append_jsonl(self, path, record):
        if not self.enabled:
            return
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def log_inference(self, result, *, accepted, age_s, stale_chunks):
        actions = np.asarray(result["actions"], dtype=np.float32)
        metadata = result["diagnostics"]
        record = {
            "request_id": result["request_id"],
            "task": metadata["task"],
            "input_images": metadata.get("image_paths", {}),
            "camera_sources": metadata["camera_sources"],
            "camera_captured_at": metadata["camera_stamps"],
            "camera_age_ms_at_submit": metadata["camera_age_ms"],
            "state_action_deg": dict(zip(ACTION_NAMES, metadata["state_action_deg"])),
            "chunk_steps": int(actions.shape[0]),
            "model_inference_ms": result["model_inference_s"] * 1000.0,
            "end_to_end_ms": result["inference_s"] * 1000.0,
            "action_age_ms_at_receive": age_s * 1000.0,
            "accepted_by_buffer": bool(accepted),
            "stale_chunks": int(stale_chunks),
            "action_names": ACTION_NAMES,
            "actions_action_deg": actions.tolist(),
        }
        self._append_jsonl(self.inference_path, record)

    def log_control(self, record):
        self._append_jsonl(self.control_path, record)


class InferenceWorker:
    """后台推理线程：用观测中的最新画面和实测状态预测动作块。

    异步模式下，推理与动作执行重叠；同步分块模式下，主环在推理期间保持当前位置，
    收到整块动作后才开始执行。结果由主环通过 ActionBuffer 做时序对齐。
    """

    def __init__(self, server, diagnostics=None, leads=None):
        self.server = server
        self.diagnostics = diagnostics
        self.leads = np.asarray(leads, dtype=np.int64) if leads is not None else np.zeros(NUM_JOINTS, dtype=np.int64)
        self.requests = queue.Queue(maxsize=1)
        self.lock = threading.Lock()
        self.result = None
        self.error = None
        self.request_id = 0
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._loop, name="lingbot-infer", daemon=True)
        self._thread.start()

    def _infer(self, observation):
        result = self.server.infer(observation)
        raw = result.get("action") if isinstance(result, dict) else result
        if raw is None:
            raise RuntimeError("大模型未返回有效动作块")
        if hasattr(raw, "detach"):
            raw = raw.detach().to("cpu").numpy()
        actions = np.asarray(raw, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != NUM_JOINTS or not np.isfinite(actions).all():
            raise RuntimeError(f"大模型返回了无效的动作块 shape={actions.shape}")
        if self.leads.any():
            steps = actions.shape[0]
            index = np.minimum(np.arange(steps)[:, None] + self.leads[None, :], steps - 1)
            actions = np.take_along_axis(actions, index, axis=0)
        return actions

    def _loop(self):
        while True:
            try:
                request = self.requests.get(timeout=0.2)
            except queue.Empty:
                continue
            if request is None:
                break
            try:
                if self.diagnostics is not None and self.diagnostics.enabled:
                    request["diagnostics"]["image_paths"] = self.diagnostics.expected_image_paths(
                        request["request_id"]
                    )
                inference_started = time.monotonic()
                actions = self._infer(request["observation"])
                model_inference_s = time.monotonic() - inference_started
            except Exception as exc:
                with self.lock:
                    self.error = f"大模型推理失败 request={request['request_id']}: {exc}"
                continue
            with self.lock:
                self.result = {
                    "generation": request["generation"],
                    "request_id": request["request_id"],
                    "start_tick": request["start_tick"],
                    "obs_exec_step": request.get("obs_exec_step"),
                    "observed_at": request["observed_at"],
                    "actions": actions,
                    "inference_s": time.monotonic() - request["submitted_at"],
                    "model_inference_s": model_inference_s,
                    "diagnostics": request["diagnostics"],
                }
                self.error = None
            if self.diagnostics is not None:
                try:
                    self.diagnostics.save_input(
                        request["request_id"],
                        request["observation"],
                        request["diagnostics"],
                    )
                except (OSError, cv2.error, RuntimeError, ValueError, AssertionError) as exc:
                    self.diagnostics.disable(exc)

    def submit(self, observation, generation, start_tick, diagnostic_metadata, obs_exec_step=None):
        """非阻塞提交一次推理请求；已有请求在途时返回 None（避免堆积过时观测）。"""
        if self.requests.full():
            return None
        request_id = self.request_id + 1
        diagnostics = {
            **diagnostic_metadata,
            "task": observation["task"],
            "state_action_deg": np.asarray(observation["observation.state"], dtype=np.float32).tolist(),
            "camera_age_ms": {
                name: max(0.0, (time.time() - stamp) * 1000.0)
                for name, stamp in diagnostic_metadata["camera_stamps"].items()
            },
        }
        message = {
            "observation": observation,
            "generation": generation,
            "request_id": request_id,
            "start_tick": start_tick,
            "obs_exec_step": obs_exec_step,
            "observed_at": time.monotonic(),
            "submitted_at": time.monotonic(),
            "diagnostics": diagnostics,
        }
        try:
            self.requests.put_nowait(message)
        except queue.Full:
            return None
        self.request_id = request_id
        return message

    def poll(self):
        """取出并清空最近一次推理结果（若有）。"""
        with self.lock:
            result, error = self.result, self.error
            self.result = self.error = None
            return result, error

    def stop(self):
        try:
            self.requests.put_nowait(None)
        except queue.Full:
            pass


def main():
    global RUNNING
    os.chdir(str(LINGBOT_ROOT))
    parser = argparse.ArgumentParser(description="LingBot-VLA 2.0 Eye-to-Hand Closed-loop Runner")
    parser.add_argument("--policy_path", type=str, default="", help="模型检查点路径")
    parser.add_argument("--task", type=str, default="快递分拣", help="默认语言任务指令")
    parser.add_argument(
        "--dynamic_task_file",
        type=str,
        default="/tmp/lingbot_current_task.txt",
        help="运行期动态技能指令文件路径（写入新指令即可实时热切换技能）",
    )
    parser.add_argument("--num_episodes", type=int, default=1, help="评估剧集轮数")
    parser.add_argument("--episode_time_s", type=int, default=30, help="单轮最大执行时长(秒)")
    parser.add_argument("--action_steps", type=int, default=50, help="Action Chunk 预测步长")
    parser.add_argument("--control_hz", type=float, default=30.0, help="控制环频率(Hz)，默认对齐训练帧率")
    parser.add_argument("--camera_hz", type=float, default=10.0, help="相机抓帧频率(Hz)")
    parser.add_argument("--prefetch_ratio", type=float, default=0.6, help="提前触发下一块推理的剩余比例")
    parser.add_argument("--max_step_deg", type=float, default=2.0, help="单帧最大关节角位移(电机度)")
    parser.add_argument("--max_lead_deg", type=float, default=26.0, help="命令允许领先实测的最大角度(电机度)")
    parser.add_argument("--camera_max_age_s", type=float, default=1.5, help="相机画面最大允许过期时间(秒)")
    parser.add_argument(
        "--synchronous_inference",
        action="store_true",
        help="按块同步推理：推理期间保持当前位置，不与动作执行重叠",
    )
    parser.add_argument("--lead-arm-steps", type=int, default=6, help="肩/肘关节前移步数，补偿电机滞后")
    parser.add_argument("--lead-wrist-steps", type=int, default=6, help="腕部关节前移步数")
    parser.add_argument("--lead-gripper-steps", type=int, default=6, help="夹爪前移步数")
    parser.add_argument(
        "--pre-pose",
        default="",
        help="推理前平滑移动到的悬停待机姿态：留空/none 不移动，或14个逗号分隔动作空间角度",
    )
    parser.add_argument(
        "--continuous_sort",
        action="store_true",
        help="持续分拣模式：不按 30s 截断，连续分拣直到满最长时长或静止自动停机",
    )
    parser.add_argument(
        "--idle_stop_s",
        type=float,
        default=0.0,
        help="持续分拣模式下机械臂连续静止满多少秒自动停机（0 表示不因静止自动停）",
    )
    parser.add_argument(
        "--voice-standby",
        action="store_true",
        help="语音零等待热备模式：常驻模型与真机连接并悬停待命，收到触发文件后立即执行一轮并回到悬停",
    )
    parser.add_argument(
        "--trigger-file",
        default="/tmp/lingbot_voice_trigger.json",
        help="语音热备触发文件路径",
    )
    parser.add_argument(
        "--state-file",
        default="/tmp/lingbot_voice_state.json",
        help="语音热备状态反馈文件路径",
    )
    args = parser.parse_args()

    print("=" * 68)
    print("  LingBot-VLA 2.0 · Eye-to-Hand 超高频闭环真机控制评估 (RTX 5090)")
    print("=" * 68)
    print(f"[LingBot-VLA] 任务提示词 : {args.task}")
    print(f"[LingBot-VLA] 规划步长   : {args.action_steps} 步 (Chunk Size)")
    print(f"[LingBot-VLA] 控制频率   : {args.control_hz:.0f} Hz 闭环，相机 {args.camera_hz:.0f} Hz，"
          f"提前补充阈值 {args.prefetch_ratio:.0%}")
    print(f"[LingBot-VLA] 评估轮数   : {args.num_episodes} 轮，单轮时长: {args.episode_time_s} 秒")
    inference_mode = "同步分块推理" if args.synchronous_inference else "异步重叠推理"
    print(f"[LingBot-VLA] 推理模式   : {inference_mode}")

    # 1. 初始化大模型
    state_file = Path(args.state_file) if args.voice_standby else None
    trigger_file = Path(args.trigger_file) if args.voice_standby else None
    if args.voice_standby:
        _write_standby_state(state_file, "loading", pid=os.getpid(), round_count=0, episode_time_s=args.episode_time_s, task=args.task)
    model_dir = resolve_model_dir(args.policy_path)
    print(f"[LingBot-VLA] 正在加载大模型检查点: {model_dir}")
    print("[LingBot-VLA] 正在分配 NVIDIA RTX 5090 显存 (BF16 模式)...")

    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server, set_seed_everywhere
    from data_collector.vendor.lerobot_robot_seeed_b601.bi_seeed_b601_dm_follower import (
        BiSeeedB601DMFollower, BiSeeedB601DMFollowerConfig,
    )
    from data_collector.vendor.lerobot_robot_seeed_b601.config_seeed_b601_dm_follower import (
        SeeedB601DMFollowerConfig,
    )

    robot_name = "seeed_zzx" if (Path(model_dir) / "seeed_zzx.yaml").is_file() else "seeed"
    if (Path(model_dir) / "seeed_zzx89.json").is_file():
        robot_norm_path = "assets/norm_stats/seeed_zzx89.json"
    elif robot_name == "seeed_zzx":
        robot_norm_path = "assets/norm_stats/seeed_zzx.json"
    else:
        robot_norm_path = None
    t0 = time.time()
    server = LingbotVLAv2Server(
        path_to_pi_model=model_dir,
        use_length=args.action_steps,
        chunk_ret=True,
        use_bf16=True,
        use_compile=False,
        robot_norm_path=robot_norm_path,
    )
    server.reset(robot_name)
    print(f"[LingBot-VLA] 7B 具身大模型初始化就绪（robot_config={robot_name}, norm_stats={robot_norm_path}），耗时 {time.time() - t0:.1f} 秒")
    # 预热一次前向推理，消除首帧 CUDA/kernel 编译耗时(>1.5s 触发过期丢弃导致模型内部状态错位)
    if args.voice_standby:
        _write_standby_state(state_file, "warming", pid=os.getpid(), round_count=0, episode_time_s=args.episode_time_s, task=args.task)
    t_warm = time.time()
    dummy_img = np.zeros((360, 640, 3), dtype=np.uint8)
    dummy_obs = {
        "observation.images.left_depth": dummy_img,
        "observation.images.left_left": dummy_img,
        "observation.images.left_right": dummy_img,
        "observation.images.left_深度相机": dummy_img,
        "observation.images.left_左": dummy_img,
        "observation.images.left_右": dummy_img,
        "observation.state": np.zeros(NUM_JOINTS, dtype=np.float32),
        "task": args.task,
    }
    try:
        server.infer(dummy_obs)
        server.reset(robot_name)
        set_seed_everywhere(42)
        print(f"[LingBot-VLA] CUDA 推理预热完成（耗时 {time.time() - t_warm:.2f}s），RNG 已复位，首帧延迟已消除。")
    except Exception as exc:
        print(f"[LingBot-VLA] 警告：推理预热跳过（{exc}）")
        server.reset(robot_name)
        set_seed_everywhere(42)

    # 2. 读取配置并连接真实双从臂
    cfg = load_config()
    cam_map = {c.get("name"): c.get("index_or_path") for c in cfg.get("cameras", []) if c.get("name")}
    for alias, canonical in (("深度相机", "depth"), ("左", "left"), ("右", "right")):
        if alias not in cam_map and canonical in cam_map:
            cam_map[alias] = cam_map[canonical]
    print(f"[LingBot-VLA] 多相机通道映射: {cam_map}")
    diagnostic_writer = LingBotDiagnostics(
        REBOT_WEB_ROOT / "logs" / "lingbot_eval",
        task=args.task,
        model_dir=model_dir,
        cam_map=cam_map,
        model_image_size=getattr(getattr(server, "data_config", None), "img_size", 256),
        image_resizer=server.resize_image,
        settings={
            "action_steps": args.action_steps,
            "control_hz": args.control_hz,
            "camera_hz": args.camera_hz,
            "prefetch_ratio": args.prefetch_ratio,
            "max_step_deg": args.max_step_deg,
            "max_lead_deg": args.max_lead_deg,
            "camera_max_age_s": args.camera_max_age_s,
            "async_inference": not args.synchronous_inference,
        },
    )
    print(f"[LingBot-DIAG] 诊断目录: {diagnostic_writer.run_dir}")
    ports = cfg.get("dual_arm", {}).get("ports") or {
        "left_follower": "/dev/ttyACM0",
        "right_follower": "/dev/ttyACM1",
    }
    left_port = ports.get("left_follower", "/dev/ttyACM0")
    right_port = ports.get("right_follower", "/dev/ttyACM1")

    # 确保串口未被后台 telemetry 探针占用
    for p in [left_port, right_port]:
        try:
            subprocess.run(["fuser", "-k", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
    time.sleep(0.5)

    print(f"[LingBot-VLA] 正在连接双从臂硬件: 左臂={left_port}, 右臂={right_port}")
    robot_cfg = BiSeeedB601DMFollowerConfig(
        left_arm=SeeedB601DMFollowerConfig(
            port=left_port,
            id="left_follower",
            can_adapter="damiao",
            force_pos_torque_ration=0.12,
        ),
        right_arm=SeeedB601DMFollowerConfig(
            port=right_port,
            id="right_follower",
            can_adapter="damiao",
            force_pos_torque_ration=0.12,
        ),
        cameras={},
    )
    robot = BiSeeedB601DMFollower(robot_cfg)
    try:
        robot.connect(calibrate=False)
        print("[LingBot-VLA] 真实双从臂通信握手成功，电机力矩已激活！")
    except Exception as e:
        print(f"[LingBot-VLA] 连接机械臂串口失败: {e}")
        return 1

    # 3. 拉起后台视觉环与推理环（控制环独占硬件总线，其他线程绝不直接访问机械臂）
    session = requests.Session()
    cameras = CameraPump(
        session, cam_map, ("深度相机", "左", "右"),
        period=1.0 / max(args.camera_hz, 1.0), max_age=args.camera_max_age_s,
    )
    if args.synchronous_inference:
        per_arm = [max(0, args.lead_arm_steps)] * 3 + [max(0, args.lead_wrist_steps)] * 3 + [max(0, args.lead_gripper_steps)]
        leads = np.asarray(per_arm * 2, dtype=np.int64)
        print(f"[LingBot-VLA] 动作前移补偿: arm={args.lead_arm_steps} wrist={args.lead_wrist_steps} gripper={args.lead_gripper_steps}")
    else:
        leads = np.zeros(NUM_JOINTS, dtype=np.int64)
        print("[LingBot-VLA] 异步重叠推理模式：启用精确执行步对齐与平滑重叠切换（禁用静态前移叠加）")
    worker = InferenceWorker(server, diagnostic_writer, leads=leads)
    task_router = DynamicTaskRouter(args.task, task_file=args.dynamic_task_file)
    cameras.start()
    worker.start()

    motor_limits = physical_limits(robot, ACTION_NAMES)
    control_hz = max(args.control_hz, 1.0)
    step_dt = 1.0 / control_hz
    # Each LingBot chunk contains one learned approach/contact/push trajectory.
    # Let every active chunk complete before activating the motion-aware prefetched chunk.
    buffer = FullActionChunkBuffer(
        NUM_JOINTS,
        control_hz,
        args.camera_max_age_s,
        align_obs_tick=not args.synchronous_inference,
        blend_steps=4 if not args.synchronous_inference else 0,
        overlap_handoff=False,
    )

    try:
        obs_init = robot.get_observation()
        measured_init = np.array([float(obs_init.get(k, 0.0)) for k in ACTION_NAMES], dtype=np.float32) / DIRECTIONS
        print(
            f"[LingBot-VLA] 初始位姿标定完成。当前位姿(动作空间): 左肩俯仰={measured_init[1]:.1f}°, "
            f"右肩俯仰={measured_init[8]:.1f}°"
        )
        hover_goal = measured_init.astype(np.float64)
        pre_pose_spec = str(getattr(args, "pre_pose", "") or "").strip()
        if pre_pose_spec and pre_pose_spec.lower() not in ("none", "hover"):
            parts = [float(p.strip()) for p in pre_pose_spec.split(",") if p.strip()]
            if len(parts) == NUM_JOINTS and np.isfinite(parts).all():
                hover_goal = np.asarray(parts, dtype=np.float64)
                if args.voice_standby:
                    _write_standby_state(state_file, "moving_hover", pid=os.getpid(), round_count=0, episode_time_s=args.episode_time_s, task=args.task)
                _move_to_pre_pose(robot, hover_goal, motor_limits, label="悬停待机位")

        round_count = 0
        last_trigger_id = int(_read_trigger(trigger_file).get("id") or 0) if args.voice_standby else 0
        ep = 0

        while RUNNING:
            if args.voice_standby:
                # 热备待命循环：以 20Hz 温和保位悬停，等待语音/按钮触发
                _write_standby_state(
                    state_file,
                    "standby",
                    pid=os.getpid(),
                    round_count=round_count,
                    episode_time_s=args.episode_time_s,
                    task=task_router.get_task(),
                )
                print("[LingBot-VLA] 🎙️ 热备待命已就绪（模型常驻 RTX 5090，等待语音「开始推快递」…）", flush=True)
                standby_prev = np.array(
                    [float(robot.get_observation().get(k, 0.0)) for k in ACTION_NAMES],
                    dtype=np.float64,
                ) / DIRECTIONS
                triggered_push = False
                standby_io_timeouts = 0
                while RUNNING:
                    t_sb = time.monotonic()
                    try:
                        cur_sb = np.array(
                            [float(robot.get_observation().get(k, 0.0)) for k in ACTION_NAMES],
                            dtype=np.float64,
                        ) / DIRECTIONS
                        cmd_sb = limit_action(
                            hover_goal, cur_sb, standby_prev, DIRECTIONS,
                            max_step=3.0, max_jump=30.0,
                            joint_names=ACTION_NAMES, motor_limits=motor_limits, max_lead=26.0,
                        )
                        robot.send_action({name: float(cmd_sb[j]) for j, name in enumerate(ACTION_NAMES)})
                        standby_prev = cmd_sb
                        standby_io_timeouts = 0
                    except Exception as exc:
                        if _is_transient_serial_timeout(exc) and standby_io_timeouts < 2:
                            standby_io_timeouts += 1
                            print(f"[LingBot-VLA] 热备串口短暂超时（第 {standby_io_timeouts} 次），继续保持悬停", flush=True)
                            time.sleep(0.01)
                            continue
                        raise
                    trig = _read_trigger(trigger_file)
                    trig_id = int(trig.get("id") or 0)
                    if trig_id > last_trigger_id:
                        last_trigger_id = trig_id
                        action = str(trig.get("action") or "").strip()
                        if action == "shutdown":
                            print("[LingBot-VLA] 语音热备收到收工结束指令，开始安全归零退出。", flush=True)
                            RUNNING = False
                            break
                        if action == "push":
                            trig_task = str(trig.get("task") or "").strip()
                            if trig_task and Path(args.dynamic_task_file).parent.is_dir():
                                try:
                                    Path(args.dynamic_task_file).write_text(trig_task, encoding="utf-8")
                                except OSError:
                                    pass
                            round_count += 1
                            ep = round_count
                            triggered_push = True
                            print(f"[LingBot-VLA] 🎙️ 收到语音/即时推指令（第 {round_count} 次），零等待立即执行！", flush=True)
                            break
                    rem_sb = 0.05 - (time.monotonic() - t_sb)
                    if rem_sb > 0:
                        time.sleep(rem_sb)
                if not RUNNING or not triggered_push:
                    break
                _write_standby_state(
                    state_file,
                    "running",
                    pid=os.getpid(),
                    round_count=round_count,
                    episode_time_s=args.episode_time_s,
                    task=task_router.get_task(),
                )
            else:
                ep += 1
                if ep > args.num_episodes:
                    break

            print(f"\n>>> 开始执行第 {ep}/{args.num_episodes if not args.voice_standby else '∞'} 轮 Eye-to-Hand 闭环分拣 <<<")
            ep_start = time.time()
            # 递增 generation，使上一轮在途的推理结果自动作废，避免跨轮串扰
            buffer.reset()
            server.reset(robot_name)
            set_seed_everywhere(42)
            epoch = time.monotonic()
            tick = -1
            previous = None
            pending = False
            last_infer_s = 0.0
            watchdog = FeedbackProgressWatchdog(lead_deg=args.max_lead_deg)
            limit_diagnostics = {}
            last_log = 0.0
            last_cam_warn = 0.0
            idle_anchor = None
            idle_since = now if "now" in locals() else time.monotonic()
            has_moved = False
            consecutive_io_timeouts = 0
            settle_chunk_id = -1
            settle_started_at = 0.0
            settle_done_chunk_id = -1
            if args.continuous_sort:
                idle_desc = f"静止 {args.idle_stop_s:.0f}s 自动停" if args.idle_stop_s > 0 else "不因静止自动停（需手动停止）"
                print(f"[LingBot-VLA] 持续分拣模式已开启：最长 {args.episode_time_s}s，{idle_desc}")
            if motor_limits is None:
                print("[LingBot-VLA] 警告：未取到关节物理软限位，仅依赖动作空间软限幅")

            while RUNNING and (time.time() - ep_start) < args.episode_time_s:
                if args.voice_standby:
                    trig = _read_trigger(trigger_file)
                    trig_id = int(trig.get("id") or 0)
                    if trig_id > last_trigger_id:
                        last_trigger_id = trig_id
                        action = str(trig.get("action") or "").strip()
                        if action == "shutdown":
                            print("[LingBot-VLA] 语音指令：立即结束热备演示并安全归零。", flush=True)
                            RUNNING = False
                            break
                        if action == "abort_round":
                            print("[LingBot-VLA] 语音指令：中止本轮推箱，平稳返回悬停待命位。", flush=True)
                            break
                t_step = time.time()
                now = time.monotonic()
                tick = max(tick + 1, math.floor((now - epoch) * control_hz))

                # A. 采集 14 维实测关节状态（控制环独占串口总线）
                try:
                    obs_raw = robot.get_observation()
                except Exception as exc:
                    if _is_transient_serial_timeout(exc) and consecutive_io_timeouts < 2:
                        consecutive_io_timeouts += 1
                        print(f"[LingBot-VLA] 警告：串口读取短暂超时（第 {consecutive_io_timeouts} 次），跳过本帧继续闭环", flush=True)
                        time.sleep(0.01)
                        continue
                    raise
                state_14 = np.array([float(obs_raw.get(k, 0.0)) for k in ACTION_NAMES], dtype=np.float32)
                measured = state_14 / DIRECTIONS
                if previous is None:
                    previous = measured.copy()

                # B. 接收后台推理结果并做 tick 对齐（丢弃滞后块）
                result, infer_error = worker.poll()
                if infer_error is not None:
                    # 推理异常时清除在途标记，避免永久停止预取（否则闭环将卡死在悬停）
                    pending = False
                    if now - last_log >= 2:
                        print(f"[LingBot-VLA] {infer_error}")
                if result is not None:
                    pending = False
                    age_s = now - result["observed_at"]
                    held, peak_idx, min_pan = _stabilize_left_push_tail(result["actions"])
                    if held:
                        print(f"[LingBot-VLA] 左臂左推尾段保推：峰位 t={peak_idx} L_pan={min_pan:.1f}°，抑制低空回弹以推到位")
                    accepted = (
                        buffer.put_synchronous(result, now, tick)
                        if args.synchronous_inference
                        else buffer.put(result, now, tick)
                    )
                    if accepted:
                        last_infer_s = max(result["inference_s"], now - result["observed_at"])
                    elif buffer.activated_chunks == 0:
                        server.reset(robot_name)
                    try:
                        diagnostic_writer.log_inference(
                            result,
                            accepted=accepted,
                            age_s=age_s,
                            stale_chunks=buffer.stale_chunks,
                        )
                    except OSError as exc:
                        diagnostic_writer.disable(exc)
                    action0 = {
                        name: round(float(result["actions"][0, i]), 2)
                        for i, name in enumerate(ACTION_NAMES)
                    }
                    image_paths = result["diagnostics"].get("image_paths", {})
                    strategy_name = "full_chunk_prefetch" if args.synchronous_inference else "async_motion_aware_prefetch"
                    print(
                        f"[LingBot-DIAG] 推理完成 request={result['request_id']}"
                        f" model={result['model_inference_s'] * 1000:.0f}ms"
                        f" latency={result['inference_s'] * 1000:.0f}ms"
                        f" age={age_s * 1000:.0f}ms"
                        f" chunk={len(result['actions'])} accepted={accepted}"
                        f" skip={getattr(buffer, 'last_skip_steps', 0)}"
                        f" strategy={strategy_name}"
                        f" source={image_paths.get('source', '未保存')}"
                        f" model_resize={image_paths.get('model_resize', '未保存')}"
                        f" action0={json.dumps(action0, ensure_ascii=False)}"
                    )

                # B2. 推箱终点到位保持检查（仅异步模式）：若动作块走完但实测肩角仍显著落后终点目标，
                # 最多额外保持 0.75s 让电机实际推到位后再触发下一轮抓帧重规划
                settling_push = False
                if (
                    not args.synchronous_inference
                    and buffer.activated_chunks > 0
                    and buffer.remaining(tick) == 0
                    and buffer.last_action is not None
                    and settle_done_chunk_id != buffer.activated_chunks
                ):
                    if _needs_push_settle(buffer.last_action, measured, pan_gap_limit=8.0):
                        if settle_chunk_id != buffer.activated_chunks:
                            settle_chunk_id = buffer.activated_chunks
                            settle_started_at = now
                        if (now - settle_started_at) < 0.75:
                            settling_push = True
                        else:
                            settle_done_chunk_id = buffer.activated_chunks
                    else:
                        settle_done_chunk_id = buffer.activated_chunks

                # C. Prefetch one complete next chunk. Never combine its suffix
                # with the active chunk. Sync mode requests after expiry.
                if not pending:
                    if settling_push:
                        should_submit = False
                    elif args.synchronous_inference:
                        should_submit = buffer.needs_prediction(tick, 0)
                    else:
                        lead = coherent_prefetch_lead(
                            args.action_steps, args.prefetch_ratio,
                            last_infer_s, control_hz,
                        )
                        should_submit = _should_prefetch_async(buffer, tick, lead, measured=measured)
                    if should_submit:
                        frames, frame_stamps, reason = cameras.snapshot()
                        if frames is None:
                            if now - last_cam_warn >= 2:
                                last_cam_warn = now
                                print(f"[LingBot-VLA] 暂停推理（{reason}），凭实测反馈保持悬停")
                        else:
                            current_task = task_router.get_task()
                            observation = {
                                "observation.images.left_depth": frames["深度相机"],
                                "observation.images.left_left": frames["左"],
                                "observation.images.left_right": frames["右"],
                                "observation.images.left_深度相机": frames["深度相机"],
                                "observation.images.left_左": frames["左"],
                                "observation.images.left_右": frames["右"],
                                "observation.state": state_14,
                                "task": current_task,
                            }
                            diagnostic_metadata = {
                                "camera_stamps": frame_stamps,
                                "camera_sources": {
                                    name: str(cam_map.get(name, name))
                                    for name in ("深度相机", "左", "右")
                                },
                            }
                            request = worker.submit(
                                observation, buffer.generation, tick, diagnostic_metadata,
                                obs_exec_step=buffer.executed_steps,
                            )
                            if request is not None:
                                pending = True
                                frame_ages = ", ".join(
                                    f"{name}={age_ms:.0f}ms"
                                    for name, age_ms in request["diagnostics"]["camera_age_ms"].items()
                                )
                                print(
                                    f"[LingBot-DIAG] 推理请求 request={request['request_id']}"
                                    f" task={current_task!r} frames=[{frame_ages}]"
                                )

                # D. 取当前 tick 的规划动作；推箱到位保持期间继续追随尾步目标，无预测时冻结悬停
                if settling_push:
                    predicted = buffer.last_action.copy()
                else:
                    predicted = buffer.take(tick, now=now)
                requested_target = predicted.copy() if predicted is not None else previous.copy()
                target = np.clip(requested_target, SAFE_LOW, SAFE_HIGH)

                # D3. 双臂中央防撞互锁（动作空间：右臂左探 pan<0，左臂右探 pan>0）：
                # 右臂在低位压箱占据交接区时限制左臂高位等待；一旦右臂已抬高撤离(R_lift <= 82°)，
                # 立即放行左臂提前入场中线接力，避免把左臂拖晚。
                _apply_center_collision_interlock(target, measured)

                # D4. 左臂深左区低空右移过顶互锁（动作空间：L_pan 增大=向右移，L_lift 增大=下压）：
                # 仅当左臂在左侧深推区(L_pan < 0°)且处于低位压箱(L_lift > 82°)准备大步右撤时，
                # 强制先抬离箱顶再右移；中线接力区(L_pan >= 0°)及正常落爪完全放行下压。
                _apply_left_retract_interlock(target, measured)

                # D5. 右臂右撤先抬离盒顶互锁（动作空间：R_pan 增大=向右回撤，R_lift 增大=下压）：
                # 防止右臂完成左推交接后未抬高就向右横扫把快递拖回右侧，导致左臂推空。
                _apply_right_retract_interlock(target, measured)

                # E. 实测反馈安全限幅：斜率限幅 + 物理软限位 + 领先量约束 + 跟随停滞熔断
                try:
                    command = limit_action(
                        target, measured, previous, DIRECTIONS,
                        max_step=args.max_step_deg,
                        joint_names=ACTION_NAMES,
                        motor_limits=motor_limits,
                        max_lead=args.max_lead_deg,
                        diagnostics=limit_diagnostics,
                    )
                    watchdog.update(command, measured, DIRECTIONS, ACTION_NAMES, now)
                except AsyncActionError as exc:
                    print(f"[LingBot-VLA] 触发安全停机: {exc}")
                    RUNNING = False
                    break

                # F. 下发到硬件（send_action 内部按 joint_directions 换算为电机命令）
                try:
                    robot.send_action({name: float(command[i]) for i, name in enumerate(ACTION_NAMES)})
                    consecutive_io_timeouts = 0
                except Exception as exc:
                    if _is_transient_serial_timeout(exc) and consecutive_io_timeouts < 2:
                        consecutive_io_timeouts += 1
                        print(f"[LingBot-VLA] 警告：串口下发短暂超时（第 {consecutive_io_timeouts} 次），本帧保持后继续", flush=True)
                        time.sleep(0.01)
                        continue
                    raise
                previous = command

                # F1. 每 0.5s 抓拍一张顶视图连续帧（后台线程写盘，零阻塞控制环）
                if diagnostic_writer is not None:
                    snap_frames, _, _ = cameras.snapshot()
                    if snap_frames is not None and "深度相机" in snap_frames:
                        diagnostic_writer.maybe_save_dense_frame(
                            now, now - ep_start, snap_frames["深度相机"], state_14, interval_s=0.5
                        )

                # F2. 持续分拣模式下静止自动停机检测
                if args.continuous_sort and args.idle_stop_s > 0:
                    measured_motor = state_14
                    if idle_anchor is None:
                        idle_anchor = measured_motor.copy()
                        idle_since = now
                    elif float(np.max(np.abs(measured_motor - idle_anchor))) > 2.5:
                        idle_anchor = measured_motor.copy()
                        idle_since = now
                        has_moved = True
                    else:
                        elapsed_ep = time.time() - ep_start
                        warmup_ok = (has_moved and elapsed_ep >= 6.0) or (elapsed_ep >= max(10.0, args.idle_stop_s + 2.0))
                        if warmup_ok and (now - idle_since) >= args.idle_stop_s:
                            print(f"[LingBot-VLA] 持续分拣：双臂连续静止已满 {args.idle_stop_s:.1f}s，自动结束本轮分拣。")
                            break

                # G. 周期性状态日志
                if now - last_log >= 2:
                    last_log = now
                    holding = predicted is None
                    following_errors = np.abs((command - measured) * DIRECTIONS)
                    joints = [
                        {
                            "name": name,
                            "measured_action_deg": float(measured[i]),
                            "buffer_target_action_deg": (
                                float(requested_target[i]) if predicted is not None else None
                            ),
                            "clipped_target_action_deg": float(target[i]),
                            "command_action_deg": float(command[i]),
                            "measured_motor_deg": float(measured[i] * DIRECTIONS[i]),
                            "command_motor_deg": float(command[i] * DIRECTIONS[i]),
                            "following_error_motor_deg": float(following_errors[i]),
                        }
                        for i, name in enumerate(ACTION_NAMES)
                    ]
                    try:
                        diagnostic_writer.log_control({
                            "episode": ep,
                            "elapsed_s": time.time() - ep_start,
                            "tick": tick,
                            "action_source": "hold" if holding else "policy",
                            "prediction_latency_ms": last_infer_s * 1000.0,
                            "buffer_remaining": buffer.remaining(tick + 1),
                            "stale_chunks": buffer.stale_chunks,
                            "buffer_strategy": "full_chunk_prefetch" if args.synchronous_inference else "async_motion_aware_prefetch",
                            "activated_chunks": buffer.activated_chunks,
                            "lead_limited": bool(limit_diagnostics.get("lead_limited", False)),
                            "projected_targets": limit_diagnostics.get("projected_targets", []),
                            "following_error_max_motor_deg": float(np.max(following_errors)),
                            "joints": joints,
                        })
                    except (OSError, cv2.error) as exc:
                        diagnostic_writer.disable(exc)
                    worst = np.argsort(following_errors)[-3:][::-1]
                    joint_summary = ", ".join(
                        f"{ACTION_NAMES[i]} measured={measured[i]:.1f}°"
                        f" command={command[i]:.1f}°"
                        f" error_motor={following_errors[i]:.1f}°"
                        for i in worst
                    )
                    print(
                        f"[LingBot-VLA] {'悬停等待规划' if holding else '闭环跟踪'}"
                        f" · 预测延迟 {last_infer_s * 1000:.0f} ms"
                        f" · 缓冲 {buffer.remaining(tick + 1)} 步"
                        f" · 过期块 {buffer.stale_chunks}"
                        f" · 跟随差 {limit_diagnostics.get('following_error_deg', 0.0):.2f}°"
                        f" · 最大误差关节 [{joint_summary}]"
                        f" · 已运行 {time.time() - ep_start:.1f}s"
                    )

                # 维持控制时钟
                time.sleep(max(0.0005, step_dt - (time.time() - t_step)))

            print(f"[LingBot-VLA] 第 {ep} 轮闭环评估结束")
            if args.voice_standby and RUNNING:
                buffer.reset()
                _write_standby_state(
                    state_file,
                    "returning_hover",
                    pid=os.getpid(),
                    round_count=round_count,
                    episode_time_s=args.episode_time_s,
                    task=task_router.get_task(),
                )
                _move_to_pre_pose(robot, hover_goal, motor_limits, label="热备悬停待命位")

    except KeyboardInterrupt:
        print("\n[LingBot-VLA] 用户手动中断")
    except Exception as e:
        print(f"\n[LingBot-VLA] 运行异常: {e}")
        import traceback
        traceback.print_exc()
    finally:
        RUNNING = False
        if args.voice_standby:
            _write_standby_state(state_file, "exiting", pid=os.getpid())
        worker.stop()
        print("[LingBot-VLA] 正在断开机械臂连接并进入保持悬停状态...")
        try:
            robot.disconnect()
        except Exception:
            pass
        if args.voice_standby:
            _write_standby_state(state_file, "stopped")
        print("[LingBot-VLA] 真机闭环评估任务已安全平稳退出。")

    return 0


if __name__ == "__main__":
    sys.exit(main())
