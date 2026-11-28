"""Move B601-DM followers between recording episodes using a marked pose."""
import functools
from itertools import zip_longest
import json
import math
import os
import time

from backend.homing_profile import (
    HOME_COMMAND_SPEED_RAD_S, HOME_FOLLOWING_ERROR_RAD, HOME_FOLLOWING_ERROR_SAMPLES, trajectory,
)

MOVE_HZ = 30
RETURN_SPEED_RAD_S = 0.85
RETURN_ACCEL_RAD_S2 = 1.4
RETURN_CATCHUP_S = 0.5
RETURN_GRIPPER_SPEED_RAD_S = 3.2
RETURN_GRIPPER_ACCEL_RAD_S2 = 6.0
ARM_COMMAND_SPEED_RAD_S = 2.0
GRIPPER_COMMAND_SPEED_RAD_S = 5.0
HOVER_FOLLOWING_ERROR_RAD = 0.40  # ~22.9 deg，适配加快后的悬停移动跟随余量


def _smooth_trajectory(start, target, *, speed, acceleration, hz=MOVE_HZ, min_duration=0.0):
    """Minimum-Jerk (quintic) trajectory for hover move/return with per-group speed limits."""
    start = tuple(float(v) for v in start)
    target = tuple(float(v) for v in target)
    delta = max((abs(b - a) for a, b in zip(start, target, strict=True)), default=0.0)
    if delta < 1e-6:
        yield 1.0 / hz, target
        return
    duration = max(
        float(min_duration),
        1.875 * delta / speed,
        math.sqrt((10.0 / math.sqrt(3.0)) * delta / acceleration),
    )
    steps = max(1, math.ceil(duration * hz))
    interval = duration / steps
    for i in range(1, steps + 1):
        s = i / steps
        blend = s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
        yield interval, tuple(a + (b - a) * blend for a, b in zip(start, target, strict=True))

ENV_NAME = "REBOT_RECORD_HOVER"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper")


def valid_pose(values):
    return isinstance(values, list) and len(values) == len(JOINTS) and all(
        type(value) in (int, float) and math.isfinite(value) for value in values
    )


class HoverMotion:
    def __init__(self, robot, marker, events):
        self.robot = robot
        self.events = events
        arms = marker["arms"]
        dual = len(arms) == 2
        self.channels = []
        self.limits = {}
        followers = []
        for item in arms:
            side = item["side"]
            follower = getattr(robot, f"{side}_arm") if dual else robot
            followers.append(follower)
            cfg = follower.config
            if os.path.realpath(cfg.port) != item["port"] or not valid_pose(item["positions"]):
                raise RuntimeError("悬停位与已连接的从臂不匹配，请重新标记")
            for name, target in zip(JOINTS, item["positions"], strict=True):
                direction = float(cfg.joint_directions[name])
                low, high = map(math.radians, cfg.joint_limits[name])
                if not math.isfinite(direction) or direction == 0 or not low - 0.018 <= target <= high + 0.018:
                    raise RuntimeError(f"{side} {name} 的悬停位超出关节限位，请重新标记")
                key = f"{side}_{name}.pos" if dual else f"{name}.pos"
                self.limits[key] = (low, high)
                self.channels.append((key, follower.motors[name], direction, min(high, max(low, target))))
            if getattr(follower, "motor_type", None) != "dm" or cfg.can_adapter != "damiao":
                raise RuntimeError("悬停移动仅支持 B601-DM 达妙从臂")
        self.gripper_torque = {}
        for item, follower in zip(arms, followers, strict=True):
            ratio = float(follower.config.force_pos_torque_ration)
            if not math.isfinite(ratio) or not 0 < ratio <= 1:
                raise RuntimeError("从臂夹爪力矩配置无效")
            key = f"{item['side']}_gripper.pos" if dual else "gripper.pos"
            self.gripper_torque[key] = ratio
        self.followers = followers
        self.target = tuple(channel[3] for channel in self.channels)

    def read(self):
        for follower in self.followers:
            for motor in follower.motors.values():
                motor.request_feedback()
        time.sleep(0.015)
        for follower in self.followers:
            follower.bus.poll_feedback_once()
        result = []
        for key, motor, _, _ in self.channels:
            state = motor.get_state()
            if (state is None or not math.isfinite(state.pos) or not math.isfinite(state.vel)
                    or state.status_code != 1 or not all(math.isfinite(t) and t < 80
                        for t in (state.t_mos, state.t_rotor))):
                raise RuntimeError(f"{key} 反馈缺失或电机状态异常，停止悬停动作")
            result.append(state)
        return result

    def send(self, positions):
        # Positions here are measured motor radians. Give the motor velocity
        # limit generous headroom above the trajectory peak to avoid lag.
        for (key, motor, _, _), pos in zip(self.channels, positions, strict=True):
            if key in self.gripper_torque:
                motor.send_force_pos(pos, GRIPPER_COMMAND_SPEED_RAD_S, self.gripper_torque[key])
            else:
                motor.send_pos_vel(pos, ARM_COMMAND_SPEED_RAD_S)

    def settled(self, states):
        return all(abs(state.pos - target) <= 0.035 and abs(state.vel) <= 0.08
                   for state, target in zip(states, self.target, strict=True))

    def motion_targets(self, start, returning, *, recovery=False):
        groups = (
            [i for i, (key, *_) in enumerate(self.channels) if key not in self.gripper_torque],
            [i for i, (key, *_) in enumerate(self.channels) if key in self.gripper_torque],
        )
        profiles = []
        if not returning:
            params = ((0.80, 1.3, 1.2), (RETURN_GRIPPER_SPEED_RAD_S, RETURN_GRIPPER_ACCEL_RAD_S2, 0.0))
        elif recovery:
            params = ((0.60, 1.0, 0.0), (1.8, 3.5, 0.0))
        else:
            params = ((RETURN_SPEED_RAD_S, RETURN_ACCEL_RAD_S2, 0.0),
                      (RETURN_GRIPPER_SPEED_RAD_S, RETURN_GRIPPER_ACCEL_RAD_S2, 0.0))
        for indices, (speed, accel, min_dur) in zip(groups, params, strict=True):
            profiles.append(_smooth_trajectory(
                [start[i] for i in indices], [self.target[i] for i in indices],
                speed=speed, acceleration=accel, hz=MOVE_HZ, min_duration=min_dur,
            ))
        point = list(start)
        for samples in zip_longest(*profiles):
            for indices, sample in zip(groups, samples, strict=True):
                if sample is not None:
                    for index, value in zip(indices, sample[1], strict=True):
                        point[index] = value
            yield 1 / MOVE_HZ, tuple(point)

    def following_errors(self, states, previous, threshold=HOVER_FOLLOWING_ERROR_RAD):
        return [
            (key, math.degrees(state.pos - goal))
            for (key, _, _, _), state, goal in zip(self.channels, states, previous, strict=True)
            if abs(state.pos - goal) > threshold
        ]

    def abort_following(self, states, errors):
        self.send(tuple(state.pos for state in states))
        detail = ", ".join(f"{key} 偏差 {error:+.1f}°" for key, error in errors[:3])
        raise RuntimeError(f"从臂未能跟随悬停轨迹（{detail}），采集已中止")

    def can_replan_grippers(self, states, previous, errors):
        if any(key not in self.gripper_torque for key, _ in errors):
            return False
        affected = {key for key, _ in errors}
        for (key, _, _, target), state, command in zip(self.channels, states, previous, strict=True):
            low, high = self.limits[key]
            if not low - 0.018 <= state.pos <= high + 0.018:
                return False
            if key in affected and abs(state.pos - target) >= abs(command - target):
                return False
        return True

    def move(self, *, returning=False, _recovery=False):
        stage = "正在返回标记位" if returning else "正在移动至标记位"
        print(f"[采集悬停] {stage}", flush=True)
        states = self.read()
        if self.settled(states):
            if not self.events["stop_recording"]:
                self.send(self.target)
            return
        start = tuple(state.pos for state in states)
        previous = start
        errors = 0
        fast_cadence = returning and not _recovery
        targets = (self.motion_targets(start, returning, recovery=True) if _recovery
                   else self.motion_targets(start, returning))
        for interval, positions in targets:
            started = time.monotonic()
            if self.events["stop_recording"]:
                return
            states = self.read()
            bad = self.following_errors(states, previous)
            if returning and bad:
                if fast_cadence:
                    print("[采集悬停] 返回跟随落后，暂停推进；追上后以较慢节奏继续", flush=True)
                fast_cadence = False
                deadline = time.monotonic() + RETURN_CATCHUP_S
                while bad:
                    if self.events["stop_recording"]:
                        return
                    if time.monotonic() >= deadline:
                        if not _recovery and self.can_replan_grippers(states, previous, bad):
                            print("[采集悬停] 夹爪已越过当前轨迹点，按实测姿态重新规划一次", flush=True)
                            return self.move(returning=True, _recovery=True)
                        self.abort_following(states, bad)
                    self.send(previous)
                    time.sleep(interval)
                    states = self.read()
                    bad = self.following_errors(states, previous, HOME_FOLLOWING_ERROR_RAD / 2)
            else:
                errors = errors + 1 if bad else 0
                if errors >= HOME_FOLLOWING_ERROR_SAMPLES:
                    self.abort_following(states, bad)
            if self.events["stop_recording"]:
                return
            self.send(positions)
            previous = positions
            delay = max(0, interval - (time.monotonic() - started)) if fast_cadence else interval
            time.sleep(delay)
        deadline = time.monotonic() + 8
        stable = 0
        while not self.events["stop_recording"]:
            states = self.read()
            stable = stable + 1 if self.settled(states) else 0
            if stable >= 3:
                return
            if time.monotonic() >= deadline:
                self.send(tuple(state.pos for state in states))
                raise RuntimeError("从臂未在悬停位稳定，采集已中止")
            self.send(self.target)
            time.sleep(0.04)

    def wait_for_leaders(self, loop_args):
        print("[采集悬停] 已到位，等待主臂对齐后开始采集", flush=True)
        deadline = time.monotonic() + 60
        stable = 0
        last_report = 0.0
        teleop = loop_args["teleop"]
        while not self.events["stop_recording"] and not self.events["rerecord_episode"]:
            if not self.settled(self.read()):
                raise RuntimeError("对齐期间从臂偏离悬停位，采集已中止")
            observation = self.robot.get_observation()
            action = loop_args["teleop_action_processor"]((teleop.get_action(), observation))
            command = loop_args["robot_action_processor"]((action, observation))
            diffs = [
                (key, math.degrees(
                    math.radians(float(command.get(key, 0 if key.endswith("wrist_yaw.pos") else math.inf)))
                    * direction - target
                ), 11.5 if key.endswith("gripper.pos") else 5.0)
                for key, _, direction, target in self.channels
            ]
            aligned = all(abs(deg) <= tol for _, deg, tol in diffs)
            self.send(self.target)
            now = time.monotonic()
            if not aligned and now - last_report >= 0.8:
                worst_key, worst_deg, _ = max(diffs, key=lambda x: abs(x[1]))
                print(f"[采集悬停] 主臂最大偏差：{worst_key} {worst_deg:+.1f}°（需 ≤ 5.0°）", flush=True)
                last_report = now
            stable = stable + 1 if aligned else 0
            if stable >= 3:
                return
            if now >= deadline:
                raise RuntimeError("主臂未对齐悬停位，采集已中止")
            time.sleep(0.05)

    def reset_wait(self, seconds, label="回合冷却", is_start=False):
        wait_s = max(0.0, float(seconds or 0.0))
        if wait_s <= 0:
            return
        deadline = time.monotonic() + wait_s
        stage = "准备倒计时" if is_start else "回合间倒计时"
        print(f"[采集悬停] {stage} {wait_s:.3f}s", flush=True)
        last_sec = None
        while not self.events["stop_recording"] and not self.events["exit_early"]:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            states = self.read()
            if any(abs(state.pos - target) > 0.12 for state, target in zip(states, self.target, strict=True)):
                raise RuntimeError("等待期间从臂偏离悬停位，采集已中止")
            sec = math.ceil(rem)
            if sec != last_sec and sec <= 5:
                print(f"[采集悬停] {label}倒计时 {sec}s…", flush=True)
                last_sec = sec
            self.send(self.target)
            time.sleep(min(0.05, max(0, rem)))


def install(record_module, dataset_module):
    raw = os.environ.get(ENV_NAME)
    if not raw:
        return
    marker = json.loads(raw)
    try:
        start_wait_s = max(0.0, float(os.environ.get("REBOT_RECORD_HOVER_WAIT_S", "5") or 0))
    except (TypeError, ValueError):
        start_wait_s = 5.0
    dataset_cls = dataset_module.LeRobotDataset
    record_loop = record_module.record_loop
    save_episode = dataset_cls.save_episode
    motion = None
    at_hover = False
    current_dataset = None
    reset_seconds = None

    @functools.wraps(record_loop)
    def loop(**kwargs):
        nonlocal motion, at_hover, current_dataset, reset_seconds
        events = kwargs["events"]
        dataset = kwargs.get("dataset")
        if dataset is None:
            # Native LeRobot calls its reset loop before saving. Defer the reset
            # until successful save, without letting the leaders move the followers.
            if not events["rerecord_episode"]:
                reset_seconds = float(kwargs["control_time_s"] or 0)
                events["exit_early"] = False
            return
        current_dataset = dataset
        reset_seconds = None
        if motion is None:
            motion = HoverMotion(kwargs["robot"], marker, events)
        if not at_hover and not events["stop_recording"]:
            motion.move()
            at_hover = not events["stop_recording"]
            if at_hover and start_wait_s > 0:
                events["exit_early"] = False
                motion.reset_wait(start_wait_s, label="开始前准备", is_start=True)
        if events["stop_recording"]:
            events["rerecord_episode"] = True  # Native loop clears the empty buffer on exit.
            return
        if events["rerecord_episode"]:
            return
        events["exit_early"] = False
        print("[采集悬停] 开始采集", flush=True)
        at_hover = False
        return record_loop(**kwargs)

    @functools.wraps(save_episode)
    def save(dataset, *args, **kwargs):
        nonlocal reset_seconds, at_hover
        delay = reset_seconds if dataset is current_dataset else None
        reset_seconds = None
        result = save_episode(dataset, *args, **kwargs)
        if delay is not None and not motion.events["stop_recording"]:
            try:
                motion.move(returning=True)
                if not motion.events["stop_recording"]:
                    at_hover = True
                    motion.events["exit_early"] = False
                    motion.reset_wait(delay, label="回合冷却")
                    if not motion.events["stop_recording"]:
                        motion.events.update(exit_early=False, rerecord_episode=False)
            except RuntimeError as error:
                print(f"[采集悬停] 保存后中止：{error}", flush=True)
                raise
        return result

    record_module.record_loop = loop
    dataset_cls.save_episode = save
