"""Run LeRobot replay and record commanded and measured joint angles."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys
import time

DIRECTIONS = {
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


def joint_positions(values):
    return {name: float(value) for name, value in values.items() if name.endswith(".pos")}


class ReplayTrace:
    def __init__(self, robot, output):
        self.robot = robot
        self.output = output
        self.frame = 0
        self.started_at = None
        self.measured = {}
        self._prepositioned = False

    def __getattr__(self, name):
        return getattr(self.robot, name)

    def get_observation(self):
        observation = self.robot.get_observation()
        self.measured = joint_positions(observation)
        return observation

    def _move_to_first_frame(self, action):
        """回放第 0 帧前，先将双臂平滑移动到首帧起始位（悬停位）并闭环等到位。"""
        target = joint_positions(action)
        if not target:
            return
        obs = joint_positions(self.robot.get_observation())
        if not obs:
            return
        start = {
            k: obs.get(k, 0.0) / DIRECTIONS.get(k, 1.0)
            for k in target
        }
        arm_delta = max(
            (abs((target[k] - start[k]) * DIRECTIONS.get(k, 1.0)) for k in target if "gripper" not in k),
            default=0.0,
        )
        all_delta = max(
            (abs((target[k] - start[k]) * DIRECTIONS.get(k, 1.0)) for k in target),
            default=0.0,
        )
        if all_delta < 5.0:
            return
        hz = 30.0
        dt = 1.0 / hz
        duration_s = max(2.0, min(4.5, max(arm_delta / 35.0, all_delta / 90.0)))
        steps = max(1, int(round(duration_s * hz)))
        print(
            f"[数据集回放] 正在平滑移动到首帧起始位（最大关节位移 {arm_delta:.1f}°，约 {duration_s:.1f}s）…",
            flush=True,
        )
        for i in range(1, steps + 1):
            t0 = time.monotonic()
            alpha = 0.5 * (1.0 - math.cos(math.pi * i / steps))
            interp = {k: start[k] + (target[k] - start[k]) * alpha for k in target}
            self.robot.send_action(interp)
            rem = dt - (time.monotonic() - t0)
            if rem > 0:
                time.sleep(rem)

        settle_deadline = time.monotonic() + 2.5
        final_arm_err = 999.0
        while time.monotonic() < settle_deadline:
            t0 = time.monotonic()
            self.robot.send_action(target)
            cur = joint_positions(self.robot.get_observation())
            final_arm_err = max(
                (abs(target[k] * DIRECTIONS.get(k, 1.0) - cur.get(k, 0.0)) for k in target if "gripper" not in k),
                default=0.0,
            )
            if final_arm_err <= 3.0:
                break
            rem = dt - (time.monotonic() - t0)
            if rem > 0:
                time.sleep(rem)

        for _ in range(8):
            self.robot.send_action(target)
            time.sleep(dt)
        self.measured = joint_positions(self.robot.get_observation())
        print(
            f"[数据集回放] 已到达首帧起始位（最大残差 {final_arm_err:.1f}°），开始回放轨迹。",
            flush=True,
        )

    def send_action(self, action):
        if not self._prepositioned:
            self._prepositioned = True
            self._move_to_first_frame(action)
        target = joint_positions(action)
        now = time.monotonic()
        if self.started_at is None:
            self.started_at = now
        sent = self.robot.send_action(action)
        sent_positions = joint_positions(sent)
        record = {
            "frame": self.frame,
            "elapsed_s": round(now - self.started_at, 6),
            "target_dataset_deg": target,
            "sent_motor_deg": sent_positions,
            "measured_motor_deg": self.measured,
        }
        self.output.write(json.dumps(record) + "\n")
        self.frame += 1
        return sent

    def disconnect(self):
        self.output.flush()
        return self.robot.disconnect()


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument("--half-speed", dest="half_speed", action="store_true")
    speed.add_argument("--normal-speed", dest="half_speed", action="store_false")
    parser.set_defaults(half_speed=True)
    parser.add_argument("--lead-frames", dest="lead_frames", type=int, default=0)
    options, replay_args = parser.parse_known_args()

    from lerobot.scripts import lerobot_replay

    make_robot = lerobot_replay.make_robot_from_config
    dataset_class = lerobot_replay.LeRobotDataset
    original_args = sys.argv
    original_announce = lerobot_replay.log_say

    class HalfSpeedReplayDataset(dataset_class):
        @property
        def fps(self):
            return super().fps / 2

    lead = max(0, int(options.lead_frames))

    class _LeadFrames:
        """第 t 帧发送数据集第 t+lead 帧的动作，用来补偿执行滞后（末尾重复最后一帧）。"""

        def __init__(self, base):
            self._base = base

        def filter(self, *args, **kwargs):
            result = self._base.filter(*args, **kwargs)
            n = len(result)
            if lead and n:
                result = result.select([min(i + lead, n - 1) for i in range(n)])
            return result

        def __getattr__(self, name):
            return getattr(self._base, name)

    def with_lead(cls):
        class LeadDataset(cls):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.hf_dataset = _LeadFrames(self.hf_dataset)

        return LeadDataset

    with ExitStack() as files:
        def traced_robot(config):
            log_dir = Path(__file__).resolve().parent.parent / "logs" / "dataset_replay"
            log_dir.mkdir(parents=True, exist_ok=True)
            name = f"replay_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000_000:09d}.jsonl"
            path = log_dir / name
            output = files.enter_context(path.open("x", encoding="utf-8"))
            return ReplayTrace(make_robot(config), output)

        lerobot_replay.make_robot_from_config = traced_robot
        lerobot_replay.log_say = lambda *args, **kwargs: None
        try:
            sys.argv = [original_args[0], *replay_args]
            if options.half_speed:
                lerobot_replay.LeRobotDataset = HalfSpeedReplayDataset
            if lead:
                lerobot_replay.LeRobotDataset = with_lead(lerobot_replay.LeRobotDataset)
            lerobot_replay.main()
        finally:
            sys.argv = original_args
            lerobot_replay.LeRobotDataset = dataset_class
            lerobot_replay.make_robot_from_config = make_robot
            lerobot_replay.log_say = original_announce


if __name__ == "__main__":
    main()
