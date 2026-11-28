#!/usr/bin/env python3
"""Wall-X B601 real-robot evaluation.

Without ``--execute`` this only loads the model and runs one synthetic
inference. With ``--execute`` it reads three local cameras, reads both follower
arms, and sends limited action chunks. It never creates an evaluation dataset.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WALLX_ROOT = Path("/home/legion/wall-x")
VENDOR_ROOT = ROOT / "data_collector" / "vendor" / "lerobot_robot_seeed_b601"
for path in (ROOT, WALLX_ROOT, VENDOR_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("WALLX_VISION_ATTN_IMPLEMENTATION", "flash_attention_2")
os.environ.setdefault("WALLX_SMOOTH_ACTION", "false")
os.environ.setdefault("WALLX_SMOOTH_GRIPPER", "false")

# Training-time prompts for this model use the raw camera keys in the
# ``Observation:`` block (the training config has ``camera_name_mapping: null``,
# so keys stay ``face_view`` / ``left_wrist_view`` / ``right_wrist_view``).
# The vendored inference adapter instead rewrites them to English display labels
# ("front view" / "left wrist view" / "right wrist view"). That train/inference
# prompt mismatch measurably shifts the generated action chunk. Force raw keys.
try:
    import wall_x._vendor.harrix.adapters.qwen_vlact as _qwen_vlact_adapter

    _qwen_vlact_adapter._camera_label = lambda cam_name: cam_name
except Exception:  # pragma: no cover - adapter optional until the policy loads
    pass

import cv2
import numpy as np
import torch

from backend.async_action_buffer import (
    AsyncActionError,
    FeedbackProgressWatchdog,
    FullActionChunkBuffer,
    limit_action,
)
from backend.async_act_runtime import physical_limits
from backend.wallx_vision_trace import CAMERA_NAMES, VisionTrace
from backend.lingbot_eval_entry import (
    ACTION_NAMES,
    DIRECTIONS,
    SAFE_HIGH,
    SAFE_LOW,
)

REAL_DIM = 14
MODEL_DIM = 26
EXECUTION_STEPS = 56
GRIPPER_INDICES = [i for i, name in enumerate(ACTION_NAMES) if name.endswith("_gripper.pos")]
ENSEMBLE_SAMPLES = 2
HOVER_READY_POSE = np.asarray(
    [3.2, 49.0, -72.8, 61.3, 1.9, 2.1, 0.0, -5.1, 42.2, -72.4, 56.2, 4.7, 1.3, 0.1],
    dtype=np.float32,
)
RUNNING = True
def action_signs(spec):
    """Build deployment signs from 1-based action dimensions."""
    signs = np.ones(REAL_DIM, dtype=np.float32)
    tokens = spec if isinstance(spec, (list, tuple)) else str(spec or "").replace(";", ",").split(",")
    dimensions = []
    for token in tokens:
        value = str(token).strip()
        if not value:
            continue
        try:
            dimension = int(value)
        except ValueError as error:
            raise ValueError(f"无效的动作维度：{value}") from error
        if not 1 <= dimension <= REAL_DIM:
            raise ValueError(f"动作维度必须在 1–{REAL_DIM}：{dimension}")
        if dimension in dimensions:
            raise ValueError(f"动作维度重复：{dimension}")
        dimensions.append(dimension)
        signs[dimension - 1] = -1.0
    return signs, dimensions


def stop_handler(signum, frame):
    global RUNNING
    RUNNING = False
    print("\n[Wall-X] 收到停止信号，将保持当前位置并安全断开。", flush=True)


def camera_source(value):
    """Use numeric V4L2 indexes as integers; keep device paths unchanged."""
    if isinstance(value, int):
        return value
    text = str(value).strip()
    return int(text) if text.isdecimal() else text


signal.signal(signal.SIGINT, stop_handler)
signal.signal(signal.SIGTERM, stop_handler)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", default="把最靠近机械臂的快递向左推")
    parser.add_argument("--left-port", default="/dev/ttyACM0")
    parser.add_argument("--right-port", default="/dev/ttyACM1")
    parser.add_argument("--front-camera", type=camera_source, default="/dev/video0")
    parser.add_argument("--left-camera", type=camera_source, default="/dev/video4")
    parser.add_argument("--right-camera", type=camera_source, default="/dev/video6")
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--episode-time-s", type=float, default=20.0)
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--camera-hz", type=float, default=10.0)
    parser.add_argument("--camera-max-age-s", type=float, default=1.0)
    parser.add_argument("--max-step-deg", type=float, default=3.0)
    parser.add_argument("--max-lead-deg", type=float, default=26.0)
    parser.add_argument("--max-jump-deg", type=float, default=30.0)
    parser.add_argument("--execution-steps", type=int, default=EXECUTION_STEPS,
                        help="每个动作块实际执行的步数；越小越频繁用新画面重规划")
    parser.add_argument("--lead-arm-steps", type=int, default=0,
                        help="肩/肘三个大关节的动作前移步数，补偿电机滞后（半速回放实测约 6）")
    parser.add_argument("--lead-wrist-steps", type=int, default=0, help="腕部三个关节的动作前移步数")
    parser.add_argument("--lead-gripper-steps", type=int, default=0, help="夹爪动作前移步数")
    parser.add_argument(
        "--invert-action-dims",
        default="",
        help="额外需要反转符号的动作维度，1-based，逗号分隔；默认不反转",
    )
    parser.add_argument(
        "--log-all-ticks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="按控制频率记录所有关节的模型目标、实测值和最终命令（默认开启）",
    )
    parser.add_argument("--result-dir", type=Path, default=ROOT / "logs" / "wallx_real_eval")
    parser.add_argument("--no-vision-trace", action="store_true", help="不保存每个动作块的输入画面与诊断日志")
    parser.add_argument("--sync", action="store_true", help="同步块模式：当前块执行完后再用最新画面推理，避免旧画面倒带")
    parser.add_argument(
        "--pre-pose",
        default="",
        help="推理前平滑移动到的待机姿态：留空/none 不移动，hover 使用45集悬空中位，或14个逗号分隔角度",
    )
    parser.add_argument("--execute", action="store_true", help="Compatibility gate for real motion")
    args = parser.parse_args(argv)
    if not 1 <= args.num_episodes <= 20:
        parser.error("--num-episodes 必须在 1–20")
    if not 1 <= args.episode_time_s <= 300:
        parser.error("--episode-time-s 必须在 1–300 秒")
    if not 10 <= args.control_hz <= 100:
        parser.error("--control-hz 必须在 10–100")
    if not 1 <= args.camera_hz <= 30:
        parser.error("--camera-hz 必须在 1–30")
    if not 0.1 <= args.camera_max_age_s <= 3:
        parser.error("--camera-max-age-s 必须在 0.1–3 秒")
    for name in ("execution_steps", "lead_arm_steps", "lead_wrist_steps", "lead_gripper_steps"):
        if not 0 <= getattr(args, name) <= 64 or (name == "execution_steps" and getattr(args, name) < 1):
            parser.error(f"--{name.replace('_', '-')} 超出范围 0–64（执行步数至少 1）")
    if not 0.1 <= args.max_step_deg <= 8:
        parser.error("--max-step-deg 必须在 0.1–8°")
    if not 0.1 < args.max_lead_deg < args.max_jump_deg <= 30:
        parser.error("要求 0.1 < max-lead-deg < max-jump-deg <= 30")
    try:
        args.action_signs, args.inverted_action_dims = action_signs(args.invert_action_dims)
    except ValueError as error:
        parser.error(str(error))
    return args


class WallXPolicy:
    def __init__(self, checkpoint: Path, task: str, deploy_signs=None):
        import wall_x._vendor.harrix.adapters  # noqa: F401
        from wall_x._vendor.harrix.adapters.registry import build_adapter
        from wall_x._vendor.harrix.eval_config import EvalConfig, autofill_from_checkpoint

        config = EvalConfig()
        config.model.checkpoint_path = str(checkpoint)
        config.model.norm_key = "seeed_all"
        config.model.cam_names = list(CAMERA_NAMES)
        config.model.architecture = "qwen2_5"
        config.model.action_mode = "flow"
        config = autofill_from_checkpoint(config)
        started = time.time()
        self.adapter = build_adapter(config)
        self.action_horizon = self.adapter.chunk_horizon
        if self.action_horizon < 1:
            raise ValueError("检查点的动作预测步数必须为正数")
        self.prefix, self.postfix = self.adapter._get_flow_prompt(task)
        self.load_seconds = time.time() - started
        self.lock = threading.Lock()
        self.last_inference_s = 0.0
        self.trace_vision = False
        self.last_visual_input = None
        self.deploy_signs = (
            np.asarray(deploy_signs, dtype=np.float32)
            if deploy_signs is not None
            else np.ones(REAL_DIM, dtype=np.float32)
        )
        if self.deploy_signs.shape != (REAL_DIM,) or not np.isfinite(self.deploy_signs).all():
            raise ValueError("部署动作符号必须是14维有限数组")

    def predict(self, observation):
        state = np.asarray(observation["state"], dtype=np.float32).reshape(REAL_DIM)
        if not np.isfinite(state).all():
            raise ValueError("关节状态包含 NaN/Inf")
        proprio = np.zeros((1, 1, MODEL_DIM), dtype=np.float32)
        proprio[0, 0, :REAL_DIM] = state
        position_mask = np.zeros((1, 1, MODEL_DIM), dtype=np.float32)
        position_mask[0, 0, :REAL_DIM] = 1.0
        dof_mask = np.ones((1, self.action_horizon, MODEL_DIM), dtype=np.float32)
        dof_mask[..., REAL_DIM:] = 0.0
        model_observation = {
            "proprioception": proprio,
            "agent_pos_mask": position_mask,
            "dof_mask": dof_mask,
            "face_view": observation["face_view"],
            "left_wrist_view": observation["left_wrist_view"],
            "right_wrist_view": observation["right_wrist_view"],
        }
        with self.lock:
            batch_inputs = self.adapter._construct_model_input(
                [model_observation], [self.prefix], [self.postfix]
            )
            if self.trace_vision:
                grid = batch_inputs.get("image_grid_thw")
                pixels = batch_inputs.get("pixel_values")
                self.last_visual_input = {
                    "camera_order": list(CAMERA_NAMES),
                    "image_grid_thw": grid.detach().cpu().tolist() if grid is not None else None,
                    "pixel_values_shape": list(pixels.shape) if pixels is not None else None,
                }
            # Training pads the 14->26 proprioception tail with zeros, and the
            # agent_pos_mask marks those tail DOFs as 0. The vendored
            # normalizer, however, maps the zero raw tail through min/delta and
            # yields -1 in the masked slots. Zero the tail so deployment matches
            # the training-time proprioception exactly (otherwise the -1 leaks
            # through the mask-concatenated projection and shifts the action).
            if batch_inputs.get("agent_pos_mask") is not None and batch_inputs.get("proprioception") is not None:
                batch_inputs["proprioception"] = (
                    batch_inputs["proprioception"] * batch_inputs["agent_pos_mask"]
                )
            padding = torch.zeros((1, 1, MODEL_DIM), dtype=torch.float32)
            padding_action = self.adapter._normalizer_action.normalize_data(
                padding, batch_inputs["dataset_names"]
            ).to(batch_inputs["input_ids"].device)
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                # KV-cache path (prefix KV computed once, action tokens
                # recomputed every denoising step) is now fixed:
                # step_with_kvcache re-slices the cache back to the frozen
                # prefix each step, so action KV no longer accumulates across
                # timesteps. Verified bit-identical to the no-cache path
                # (max_abs_diff = 0.0 over consecutive observations) and
                # ~2.7x faster per sample.
                # Ensemble: average multiple flow samples for the same
                # observation to damp single-sample sampling jitter that makes
                # the pan/push direction wobble in closed loop.
                predict_chunks = []
                for _ in range(ENSEMBLE_SAMPLES):
                    sample = self.adapter._model.generate_flow_action(
                        action_horizon=self.action_horizon,
                        action_dim=MODEL_DIM,
                        num_inference_timesteps=10,
                        **batch_inputs,
                    )
                    predict_chunks.append(sample["predict_action"])
                output = {
                    "predict_action": torch.stack(predict_chunks, dim=0).mean(dim=0)
                }
            torch.cuda.synchronize()
            self.last_inference_s = time.perf_counter() - started
        actions = output["predict_action"]
        if torch.is_tensor(actions):
            actions = actions.detach().float().cpu().numpy()
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 3 or actions.shape[0] != 1 or actions.shape[1] < 1:
            raise ValueError(f"模型动作形状错误：{actions.shape}")
        actions = actions[0, :, :REAL_DIM]
        if actions.shape[1] != REAL_DIM or not np.isfinite(actions).all():
            raise ValueError("模型返回了无效的14维动作")
        return actions * self.deploy_signs


class InferenceWorker:
    def __init__(self, policy: WallXPolicy):
        self.policy = policy
        self.requests = queue.Queue(maxsize=1)
        self.results = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.request_id = 0
        self.thread = threading.Thread(target=self._run, name="wallx-inference", daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            request = self.requests.get()
            if request is None:
                break
            try:
                actions = self.policy.predict(request["observation"])
                result = {
                    **request,
                    "actions": actions,
                    "inference_s": self.policy.last_inference_s,
                    "visual_model_input": self.policy.last_visual_input,
                }
                while not self.stop_event.is_set():
                    try:
                        self.results.put_nowait(result)
                        break
                    except queue.Full:
                        time.sleep(0.005)
            except Exception as error:
                while not self.stop_event.is_set():
                    try:
                        self.results.put_nowait({"error": str(error)})
                        break
                    except queue.Full:
                        time.sleep(0.005)

    def submit(self, observation, generation, tick, episode):
        if self.requests.full():
            return None
        self.request_id += 1
        request = {
            "observation": observation,
            "generation": generation,
            "request_id": self.request_id,
            "episode": episode,
            "start_tick": tick,
            "observed_at": time.monotonic(),
        }
        self.requests.put_nowait(request)
        return request

    def poll(self):
        try:
            return self.results.get_nowait(), None
        except queue.Empty:
            return None, None

    def stop(self):
        self.stop_event.set()
        try:
            self.requests.put_nowait(None)
        except queue.Full:
            pass


class CameraPump:
    NAMES = {
        "face_view": "front",
        "left_wrist_view": "left",
        "right_wrist_view": "right",
    }

    def __init__(self, sources, period, max_age, preview_dir=None):
        self.sources = sources
        self.period = period
        self.max_age = max_age
        self.captures = {}
        self.frames = {}
        self.stamps = {}
        self.lock = threading.Lock()
        self.error = None
        self.stop_event = threading.Event()
        self.preview_dir = preview_dir

    def open(self):
        for name, raw_source in self.sources.items():
            source = camera_source(raw_source)
            capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
            if not capture.isOpened() and str(source).rsplit("/", 1)[-1].startswith("video"):
                capture.release()
                capture = cv2.VideoCapture(int(str(source).rsplit("video", 1)[-1]), cv2.CAP_V4L2)
            if not capture.isOpened():
                self.close()
                raise RuntimeError(f"无法打开相机 {name}: {source}")
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            capture.set(cv2.CAP_PROP_FPS, 30)
            self.captures[name] = capture
        self.thread = threading.Thread(target=self._run, name="wallx-cameras", daemon=True)
        self.thread.start()

    def _run(self):
        captures = tuple(self.captures.items())
        while not self.stop_event.is_set():
            started = time.monotonic()
            for name, capture in captures:
                if self.stop_event.is_set():
                    return
                ok, frame = capture.read()
                if not ok or frame is None:
                    with self.lock:
                        self.error = f"相机 {name} 读取失败"
                    continue
                if frame.shape[:2] != (360, 640):
                    frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
                with self.lock:
                    self.frames[name] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    self.stamps[name] = time.monotonic()
                    self.error = None
                if self.preview_dir is not None:
                    try:
                        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if ok:
                            path = self.preview_dir / f"{name}.jpg"
                            staging = path.with_suffix(".tmp")
                            staging.write_bytes(jpeg.tobytes())
                            staging.replace(path)
                    except (OSError, cv2.error) as exc:
                        print(f"[Wall-X] 网页相机预览写入失败：{exc}", flush=True)
                        self.preview_dir = None
            time.sleep(max(0.0, self.period - (time.monotonic() - started)))

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            if set(self.frames) != set(self.sources):
                return None, self.error or "相机画面尚未就绪"
            for name in self.sources:
                if now - self.stamps[name] > self.max_age:
                    return None, f"相机 {name} 画面已过期"
            return {name: frame.copy() for name, frame in self.frames.items()}, None

    def close(self):
        self.stop_event.set()
        if hasattr(self, "thread"):
            self.thread.join(timeout=0.5)
        for capture in self.captures.values():
            capture.release()
        self.captures.clear()


def parse_pre_pose(spec):
    text = str(spec or "").strip()
    if not text or text.lower() == "none":
        return None
    if text.lower() == "hover":
        return HOVER_READY_POSE.copy()
    parts = [float(p.strip()) for p in text.split(",") if p.strip()]
    if len(parts) != REAL_DIM or not np.isfinite(parts).all():
        raise ValueError(f"--pre-pose 需要 hover 或 {REAL_DIM} 个有限数字")
    return np.asarray(parts, dtype=np.float32)


def move_to_pre_pose(robot, goal_pose, target_low, target_high, motor_limits):
    """Smoothly move both arms to the starting ready pose before VLA takes control."""
    goal = np.clip(np.asarray(goal_pose, dtype=np.float64), target_low, target_high)
    state_raw = np.asarray(
        [float(robot.get_observation().get(name, 0.0)) for name in ACTION_NAMES],
        dtype=np.float64,
    )
    start = state_raw / DIRECTIONS
    max_delta = float(np.max(np.abs(goal - start)))
    if max_delta < 1.0:
        print("[Wall-X] 机械臂已在待机位附近，跳过预定位。", flush=True)
        return
    hz = 30.0
    duration_s = max(2.5, min(5.0, max_delta / 28.0))
    steps = max(1, int(round(duration_s * hz)))
    print(f"[Wall-X] 推理前平滑移动到悬空待机位（最大位移 {max_delta:.1f}°，约 {duration_s:.1f}s）…", flush=True)
    previous = start.copy()
    dt = 1.0 / hz
    for i in range(1, steps + 1):
        if not RUNNING:
            return
        t0 = time.monotonic()
        alpha = 0.5 * (1.0 - math.cos(math.pi * i / steps))
        interp = start + (goal - start) * alpha
        cur_raw = np.asarray(
            [float(robot.get_observation().get(name, 0.0)) for name in ACTION_NAMES],
            dtype=np.float64,
        )
        measured = cur_raw / DIRECTIONS
        command = limit_action(
            interp, measured, previous, DIRECTIONS,
            max_step=4.0, max_jump=30.0,
            joint_names=ACTION_NAMES, motor_limits=motor_limits, max_lead=26.0,
        )
        robot.send_action({name: float(command[j]) for j, name in enumerate(ACTION_NAMES)})
        previous = command
        rem = dt - (time.monotonic() - t0)
        if rem > 0:
            time.sleep(rem)
    # Closed-loop settle until arms actually reach goal_pose (within 3 deg) before VLA takes over
    settle_deadline = time.monotonic() + 3.0
    final_err = 999.0
    while RUNNING and time.monotonic() < settle_deadline:
        t0 = time.monotonic()
        cur_raw = np.asarray(
            [float(robot.get_observation().get(name, 0.0)) for name in ACTION_NAMES],
            dtype=np.float64,
        )
        measured = cur_raw / DIRECTIONS
        final_err = float(np.max(np.abs(goal - measured)))
        command = limit_action(
            goal, measured, previous, DIRECTIONS,
            max_step=4.0, max_jump=30.0,
            joint_names=ACTION_NAMES, motor_limits=motor_limits, max_lead=26.0,
        )
        robot.send_action({name: float(command[j]) for j, name in enumerate(ACTION_NAMES)})
        previous = command
        if final_err <= 3.0:
            break
        rem = dt - (time.monotonic() - t0)
        if rem > 0:
            time.sleep(rem)
    for _ in range(10):
        if not RUNNING:
            return
        robot.send_action({name: float(previous[j]) for j, name in enumerate(ACTION_NAMES)})
        time.sleep(dt)
    print(f"[Wall-X] 已到位并稳定（最大残差 {final_err:.1f}°），交由模型接管。", flush=True)


def joint_leads(args):
    """每个关节的动作前移步数：每臂 [pan, lift, elbow, wrist_flex, wrist_yaw, wrist_roll, gripper]。"""
    per_arm = [args.lead_arm_steps] * 3 + [args.lead_wrist_steps] * 3 + [args.lead_gripper_steps]
    return np.asarray(per_arm * 2, dtype=np.int64)


def apply_joint_lead(actions, leads):
    """第 i 步取原动作块第 i+lead 步（按关节），末尾重复最后一步。"""
    values = np.asarray(actions)
    if not leads.any():
        return values
    steps = values.shape[0]
    index = np.minimum(np.arange(steps)[:, None] + leads[None, :], steps - 1)
    return np.take_along_axis(values, index, axis=0)


def prefetch_lead(chunk_size, inference_s, hz):
    observed = math.ceil(max(0.0, inference_s) * hz) + 2
    return min(chunk_size, max(2, observed))


def wallx_soft_bounds(motor_limits):
    """Keep the arm envelope and use the configured motor travel for grippers."""
    if motor_limits is None:
        raise RuntimeError("无法读取机械臂物理限位，Wall-X 未开始执行策略")
    bounds = np.asarray(motor_limits, dtype=np.float64)
    if (
        bounds.shape != (REAL_DIM, 2)
        or not np.isfinite(bounds).all()
        or np.any(bounds[:, 0] >= bounds[:, 1])
    ):
        raise RuntimeError("机械臂物理限位无效，Wall-X 未开始执行策略")
    low, high = SAFE_LOW.copy(), SAFE_HIGH.copy()
    gripper_limits = np.sort(bounds[GRIPPER_INDICES] / DIRECTIONS[GRIPPER_INDICES, None], axis=1)
    low[GRIPPER_INDICES], high[GRIPPER_INDICES] = gripper_limits.T
    return low, high


def synthetic_observation():
    return {
        "state": np.zeros(REAL_DIM, dtype=np.float32),
        "face_view": np.full((360, 640, 3), 128, dtype=np.uint8),
        "left_wrist_view": np.full((360, 640, 3), 128, dtype=np.uint8),
        "right_wrist_view": np.full((360, 640, 3), 128, dtype=np.uint8),
    }


def warm_policy(checkpoint, args):
    print(f"[Wall-X] 模型: {checkpoint}", flush=True)
    print(f"[Wall-X] 任务: {args.task!r}", flush=True)
    policy = WallXPolicy(checkpoint, args.task, args.action_signs)
    warm = policy.predict(synthetic_observation())
    print(
        f"[Wall-X] 模型就绪 {policy.load_seconds:.1f}s；"
        f"预推理 {policy.last_inference_s:.3f}s，动作范围 "
        f"[{warm.min():.1f}, {warm.max():.1f}]°；"
        f"反转动作维度 {args.inverted_action_dims}",
        flush=True,
    )
    return policy


def main(argv=None):
    global RUNNING
    args = parse_args(argv)
    checkpoint = args.checkpoint.expanduser().resolve()
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(checkpoint / "model.safetensors")
    if not args.execute:
        warm_policy(checkpoint, args)
        print("[Wall-X] 安全模式：未打开相机/串口，未发送任何硬件命令。", flush=True)
        return 0

    result_dir = args.result_dir.expanduser().resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d_%H%M%S")
    log_name = (
        f"wallx_real_eval_all_joints_{run_id}.jsonl"
        if args.log_all_ticks
        else f"wallx_real_eval_{run_id}.jsonl"
    )
    log_path = result_dir / log_name
    sources = {
        "face_view": args.front_camera,
        "left_wrist_view": args.left_camera,
        "right_wrist_view": args.right_camera,
    }
    print("[Wall-X] 相机映射:", json.dumps(sources, ensure_ascii=False), flush=True)
    print(
        f"[Wall-X] 从臂: left={args.left_port}, right={args.right_port}",
        flush=True,
    )
    preview = os.environ.get("REBOT_WALLX_PREVIEW_DIR")
    cameras = CameraPump(sources, 1.0 / args.camera_hz, args.camera_max_age_s,
                         preview_dir=Path(preview) if preview else None)
    robot = None
    worker = None
    vision_trace = None
    try:
        cameras.open()
        policy = warm_policy(checkpoint, args)
        if not RUNNING:
            return 130
        if not args.no_vision_trace:
            try:
                vision_trace = VisionTrace(result_dir / f"{log_path.stem}_vision")
            except OSError as error:
                print(f"[Wall-X] 无法开启视觉诊断日志：{error}", flush=True)
            else:
                policy.trace_vision = True
                print(f"[Wall-X] 视觉诊断日志：{vision_trace.path}", flush=True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            frames, error = cameras.snapshot()
            if frames is not None:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f"三路相机未在 5 秒内就绪：{error}")

        from data_collector.vendor.lerobot_robot_seeed_b601.bi_seeed_b601_dm_follower import (
            BiSeeedB601DMFollower,
            BiSeeedB601DMFollowerConfig,
        )
        from data_collector.vendor.lerobot_robot_seeed_b601.config_seeed_b601_dm_follower import (
            SeeedB601DMFollowerConfig,
        )

        robot = BiSeeedB601DMFollower(BiSeeedB601DMFollowerConfig(
            left_arm=SeeedB601DMFollowerConfig(
                port=args.left_port, id="left_follower", can_adapter="damiao",
                force_pos_torque_ration=0.12,
            ),
            right_arm=SeeedB601DMFollowerConfig(
                port=args.right_port, id="right_follower", can_adapter="damiao",
                force_pos_torque_ration=0.12,
            ),
            cameras={},
        ))
        robot.connect(calibrate=False)
        print("[Wall-X] 双从臂连接成功，开始真机离线策略评估。", flush=True)

        worker = InferenceWorker(policy)
        motor_limits = physical_limits(robot, ACTION_NAMES)
        target_low, target_high = wallx_soft_bounds(motor_limits)
        gripper_bounds = np.column_stack((target_low[GRIPPER_INDICES], target_high[GRIPPER_INDICES]))
        print(f"[Wall-X] 夹爪物理动作范围（左、右）：{gripper_bounds.tolist()}°", flush=True)
        buffer_max_age = max(args.camera_max_age_s, 3.0) if args.sync else args.camera_max_age_s
        buffer = FullActionChunkBuffer(REAL_DIM, args.control_hz, buffer_max_age)
        execution_steps = min(args.execution_steps, policy.action_horizon)
        leads = joint_leads(args)
        mode_desc = "同步块（执行完后再观察推理）" if args.sync else "异步预取"
        print(f"[Wall-X] 模式：{mode_desc}；每块预测 {policy.action_horizon} 步，执行前 {execution_steps} 步。", flush=True)
        if leads.any():
            print(f"[Wall-X] 关节动作前移步数（左右臂各 7 维）：{leads[:7].tolist()}", flush=True)
        step_dt = 1.0 / args.control_hz
        with log_path.open("w", encoding="utf-8") as log_file:
            log_file.write(
                json.dumps(
                    {
                        "type": "metadata",
                        "checkpoint": str(checkpoint),
                        "task": args.task,
                        "action_names": ACTION_NAMES,
                        "camera_sources": sources,
                        "vision_trace": str(vision_trace.path.relative_to(result_dir)) if vision_trace else None,
                        "directions": DIRECTIONS.tolist(),
                        "control_hz": args.control_hz,
                        "prediction_horizon": policy.action_horizon,
                        "execution_steps": execution_steps,
                        "sync": bool(args.sync),
                        "lead_steps": leads.tolist(),
                        "gripper_action_limits_deg": gripper_bounds.tolist(),
                        "camera_hz": args.camera_hz,
                        "max_step_deg": args.max_step_deg,
                        "max_lead_deg": args.max_lead_deg,
                        "max_jump_deg": args.max_jump_deg,
                        "inverted_action_dims": args.inverted_action_dims,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            log_file.flush()
            for episode in range(1, args.num_episodes + 1):
                if not RUNNING:
                    break
                buffer.reset()
                episode_start = time.monotonic()
                tick = -1
                previous = None
                pending = False
                last_status = 0.0
                watchdog = FeedbackProgressWatchdog(lead_deg=args.max_lead_deg)
                print(f"\n>>> Wall-X 第 {episode}/{args.num_episodes} 轮 <<<", flush=True)
                pre_pose = parse_pre_pose(args.pre_pose)
                if pre_pose is not None:
                    move_to_pre_pose(robot, pre_pose, target_low, target_high, motor_limits)
                    if not RUNNING:
                        break
                    episode_start = time.monotonic()
                while RUNNING and time.monotonic() - episode_start < args.episode_time_s:
                    cycle_start = time.monotonic()
                    tick += 1
                    state_raw = np.asarray(
                        [float(robot.get_observation().get(name, 0.0)) for name in ACTION_NAMES],
                        dtype=np.float32,
                    )
                    measured = state_raw / DIRECTIONS
                    if previous is None:
                        previous = measured.copy()

                    result, worker_error = worker.poll()
                    if worker_error is not None:
                        raise RuntimeError(worker_error)
                    if result is not None:
                        pending = False
                        if result.get("error"):
                            raise RuntimeError(result["error"])
                        received_at = time.monotonic()
                        shifted = apply_joint_lead(result["actions"], leads)
                        execution_result = {**result, "actions": shifted[:execution_steps]}
                        accepted = (
                            buffer.put_synchronous(execution_result, received_at, tick)
                            if args.sync
                            else buffer.put(execution_result, received_at, tick)
                        )
                        if vision_trace and not vision_trace.submit(
                            result, episode, tick, received_at - result["observed_at"], accepted,
                        ):
                            print(f"[Wall-X 视觉] 日志队列已满，跳过请求 {result['request_id']}", flush=True)

                    need_lead = 0 if args.sync else prefetch_lead(execution_steps, policy.last_inference_s, args.control_hz)
                    if not pending and buffer.needs_prediction(tick, need_lead):
                        frames, camera_error = cameras.snapshot()
                        if frames is None:
                            if time.monotonic() - last_status >= 2:
                                print(f"[Wall-X] 暂停推理并悬停：{camera_error}", flush=True)
                        else:
                            observation = {"state": state_raw, **frames}
                            request = worker.submit(observation, buffer.generation, tick, episode)
                            pending = request is not None

                    predicted = buffer.take(tick)
                    active = buffer.active if predicted is not None else None
                    request_id = active["request_id"] if active else None
                    action_index = tick - active["start_tick"] if active else None
                    requested_target = predicted if predicted is not None else previous
                    target = np.clip(
                        requested_target, target_low, target_high,
                    )
                    diagnostics = {}
                    command = limit_action(
                        target,
                        measured,
                        previous,
                        DIRECTIONS,
                        max_step=args.max_step_deg,
                        max_jump=args.max_jump_deg,
                        joint_names=ACTION_NAMES,
                        motor_limits=motor_limits,
                        max_lead=args.max_lead_deg,
                        diagnostics=diagnostics,
                    )
                    watchdog.update(command, measured, DIRECTIONS, ACTION_NAMES, time.monotonic())
                    robot.send_action({name: float(command[i]) for i, name in enumerate(ACTION_NAMES)})
                    previous = command

                    now = time.monotonic()
                    if args.log_all_ticks:
                        tick_record = {
                            "type": "tick",
                            "episode": episode,
                            "elapsed_s": now - episode_start,
                            "tick": tick,
                            "action_source": "policy" if predicted is not None else "hold",
                            "request_id": request_id,
                            "action_index": action_index,
                            "inference_s": policy.last_inference_s,
                            "buffer_remaining": buffer.remaining(tick + 1),
                            "following_error_deg": diagnostics.get("following_error_deg", 0.0),
                            "lead_limited": diagnostics.get("lead_limited", False),
                            "joints": {
                                name: {
                                    "requested_target_deg": float(requested_target[i]),
                                    "model_target_deg": float(target[i]),
                                    "measured_deg": float(measured[i]),
                                    "command_deg": float(command[i]),
                                }
                                for i, name in enumerate(ACTION_NAMES)
                            },
                        }
                        log_file.write(json.dumps(tick_record, ensure_ascii=False) + "\n")
                        log_file.flush()
                    if now - last_status >= 2.0:
                        last_status = now
                        record = {
                            "type": "status",
                            "episode": episode,
                            "elapsed_s": now - episode_start,
                            "tick": tick,
                            "action_source": "policy" if predicted is not None else "hold",
                            "request_id": request_id,
                            "action_index": action_index,
                            "inference_s": policy.last_inference_s,
                            "buffer_remaining": buffer.remaining(tick + 1),
                            "following_error_deg": diagnostics.get("following_error_deg", 0.0),
                            "lead_limited": diagnostics.get("lead_limited", False),
                            # 同时记录模型原始目标、实测反馈和最终限幅命令。
                            # 只靠 command 无法区分模型预测错误与安全限幅拖慢。
                            "model_target": target.tolist(),
                            "measured": measured.tolist(),
                            "command": command.tolist(),
                        }
                        log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                        log_file.flush()
                        print(
                            f"[Wall-X] {record['action_source']} · "
                            f"延迟 {policy.last_inference_s:.3f}s · "
                            f"剩余 {record['buffer_remaining']} 步 · "
                            f"跟随差 {record['following_error_deg']:.1f}° · "
                            f"{record['elapsed_s']:.1f}s",
                            flush=True,
                        )
                    time.sleep(max(0.0005, step_dt - (time.monotonic() - cycle_start)))
                print(f"[Wall-X] 第 {episode} 轮结束", flush=True)
    except (AsyncActionError, RuntimeError, OSError, ValueError) as error:
        print(f"[Wall-X] 安全停止：{error}", flush=True)
        return 1
    finally:
        RUNNING = False
        if worker is not None:
            worker.stop()
        if robot is not None and robot.is_connected:
            try:
                observation = robot.get_observation()
                measured = np.asarray(
                    [float(observation.get(name, 0.0)) for name in ACTION_NAMES],
                    dtype=np.float32,
                ) / DIRECTIONS
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    robot.send_action({name: float(measured[i]) for i, name in enumerate(ACTION_NAMES)})
                    time.sleep(0.03)
            except Exception as error:
                print(f"[Wall-X] 最终悬停失败：{error}", flush=True)
            try:
                robot.disconnect()
            except Exception as error:
                print(f"[Wall-X] 断开机械臂失败：{error}", flush=True)
        cameras.close()
        if vision_trace:
            vision_trace.close()
        print(f"[Wall-X] 评估日志：{log_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
