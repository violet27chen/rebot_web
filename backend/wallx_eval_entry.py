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
from backend.lingbot_eval_entry import (
    ACTION_NAMES,
    DIRECTIONS,
    SAFE_HIGH,
    SAFE_LOW,
)

REAL_DIM = 14
MODEL_DIM = 26
HORIZON = 32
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
    parser.add_argument("--max-step-deg", type=float, default=1.0)
    parser.add_argument("--max-lead-deg", type=float, default=6.0)
    parser.add_argument("--max-jump-deg", type=float, default=20.0)
    parser.add_argument(
        "--invert-action-dims",
        default="",
        help="额外需要反转符号的动作维度，1-based，逗号分隔；默认不反转",
    )
    parser.add_argument(
        "--log-all-ticks",
        action="store_true",
        help="按控制频率记录所有关节的模型目标、实测值和最终命令",
    )
    parser.add_argument("--result-dir", type=Path, default=ROOT / "logs" / "wallx_real_eval")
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
    if not 0.1 <= args.max_step_deg <= 3:
        parser.error("--max-step-deg 必须在 0.1–3°")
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
        config.model.cam_names = ["face_view", "left_wrist_view", "right_wrist_view"]
        config.model.architecture = "qwen2_5"
        config.model.action_mode = "flow"
        config = autofill_from_checkpoint(config)
        started = time.time()
        self.adapter = build_adapter(config)
        self.prefix, self.postfix = self.adapter._get_flow_prompt(task)
        self.load_seconds = time.time() - started
        self.lock = threading.Lock()
        self.last_inference_s = 0.0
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
        dof_mask = np.ones((1, HORIZON, MODEL_DIM), dtype=np.float32)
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
                # The KV-cache path currently builds Flash-Attention row indices
                # relative to the action suffix without the prefix-cache offset.
                # That makes the generated action blind to the prompt/image
                # prefix. Use the full-sequence path for deployment; it is
                # already verified against training-forward errors.
                output = self.adapter._model.generate_flow_action_no_cache(
                    action_horizon=HORIZON,
                    action_dim=MODEL_DIM,
                    num_inference_timesteps=10,
                    **batch_inputs,
                )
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

    def submit(self, observation, generation, tick):
        if self.requests.full():
            return None
        self.request_id += 1
        request = {
            "observation": observation,
            "generation": generation,
            "request_id": self.request_id,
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

    def __init__(self, sources, period, max_age):
        self.sources = sources
        self.period = period
        self.max_age = max_age
        self.captures = {}
        self.frames = {}
        self.stamps = {}
        self.lock = threading.Lock()
        self.error = None
        self.stop_event = threading.Event()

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
        while not self.stop_event.is_set() and RUNNING:
            started = time.monotonic()
            for name, capture in self.captures.items():
                ok, frame = capture.read()
                if not ok or frame is None:
                    with self.lock:
                        self.error = f"相机 {name} 读取失败"
                    continue
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if frame.shape[:2] != (360, 640):
                    frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
                with self.lock:
                    self.frames[name] = np.ascontiguousarray(frame)
                    self.stamps[name] = time.monotonic()
                    self.error = None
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
        for capture in self.captures.values():
            capture.release()
        self.captures.clear()


def prefetch_lead(chunk_size, inference_s, hz):
    observed = math.ceil(max(0.0, inference_s) * hz) + 2
    return min(chunk_size, max(2, observed))


def synthetic_observation():
    return {
        "state": np.zeros(REAL_DIM, dtype=np.float32),
        "face_view": np.full((360, 640, 3), 128, dtype=np.uint8),
        "left_wrist_view": np.full((360, 640, 3), 128, dtype=np.uint8),
        "right_wrist_view": np.full((360, 640, 3), 128, dtype=np.uint8),
    }


def main(argv=None):
    global RUNNING
    args = parse_args(argv)
    checkpoint = args.checkpoint.expanduser().resolve()
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(checkpoint / "model.safetensors")
    result_dir = args.result_dir.expanduser().resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d_%H%M%S")
    log_name = (
        f"wallx_real_eval_all_joints_{run_id}.jsonl"
        if args.log_all_ticks
        else f"wallx_real_eval_{run_id}.jsonl"
    )
    log_path = result_dir / log_name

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
    if not args.execute:
        print("[Wall-X] 安全模式：未打开相机/串口，未发送任何硬件命令。", flush=True)
        return 0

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
    cameras = CameraPump(sources, 1.0 / args.camera_hz, args.camera_max_age_s)
    robot = None
    worker = None
    try:
        cameras.open()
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
        buffer = FullActionChunkBuffer(REAL_DIM, args.control_hz, args.camera_max_age_s)
        step_dt = 1.0 / args.control_hz
        with log_path.open("w", encoding="utf-8") as log_file:
            log_file.write(
                json.dumps(
                    {
                        "type": "metadata",
                        "checkpoint": str(checkpoint),
                        "task": args.task,
                        "action_names": ACTION_NAMES,
                        "directions": DIRECTIONS.tolist(),
                        "control_hz": args.control_hz,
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
                        buffer.put(result, time.monotonic(), tick)

                    if not pending and buffer.needs_prediction(
                        tick, prefetch_lead(HORIZON, policy.last_inference_s, args.control_hz)
                    ):
                        frames, camera_error = cameras.snapshot()
                        if frames is None:
                            if time.monotonic() - last_status >= 2:
                                print(f"[Wall-X] 暂停推理并悬停：{camera_error}", flush=True)
                        else:
                            observation = {"state": state_raw, **frames}
                            request = worker.submit(observation, buffer.generation, tick)
                            pending = request is not None

                    predicted = buffer.take(tick)
                    target = np.clip(
                        predicted.copy() if predicted is not None else previous.copy(),
                        SAFE_LOW,
                        SAFE_HIGH,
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
                            "inference_s": policy.last_inference_s,
                            "buffer_remaining": buffer.remaining(tick + 1),
                            "following_error_deg": diagnostics.get("following_error_deg", 0.0),
                            "lead_limited": diagnostics.get("lead_limited", False),
                            "joints": {
                                name: {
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
        cameras.close()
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
        print(f"[Wall-X] 评估日志：{log_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
