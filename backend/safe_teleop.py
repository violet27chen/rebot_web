#!/usr/bin/env python3
"""Run LeRobot teleoperation while holding the final pose on exit.

The stock teleoperation cleanup calls ``robot.disconnect()``, which performs a
slow safe-zero homing followed by torque disable. That is unsuitable when the
arm is being positioned at a demonstration start pose immediately before a
policy evaluation. This wrapper keeps the motors' final setpoints and closed
transport alive for the hardware CAN timeout window, then closes the local bus.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("REBOT_KEEP_POSE", "1")

try:
    from lerobot_robot_seeed_b601.seeed_b601_follower import (
        SeeedB601FollowerBase,
    )
except Exception:  # noqa: BLE001
    SeeedB601FollowerBase = None


_original_disconnect = (
    SeeedB601FollowerBase.disconnect if SeeedB601FollowerBase is not None else None
)


def _keep_pose_disconnect(self):
    """Close local transports without homing or disabling the motors."""
    if os.environ.get("REBOT_KEEP_POSE") != "1":
        return _original_disconnect(self)

    for motor in self.motors.values():
        try:
            motor.set_can_timeout_ms(600000)
        except Exception:  # noqa: BLE001
            pass
        try:
            motor.clear_error()
        except Exception:  # noqa: BLE001
            pass
        try:
            motor.close()
        except Exception:  # noqa: BLE001
            pass

    try:
        if self.bus is not None:
            self.bus.close()
    except Exception:  # noqa: BLE001
        pass
    self.bus = None

    for camera in self.cameras.values():
        try:
            if camera.is_connected:
                camera.disconnect()
        except Exception:  # noqa: BLE001
            pass
    print(
        "[safe_teleop] 遥操作结束：保持当前姿态与力矩，不回零、不失能",
        flush=True,
    )


if SeeedB601FollowerBase is not None:
    from backend.record_hover import JOINTS
    from backend.telemetry_client import FeedbackPublisher

    publisher = FeedbackPublisher()
    original_observation = SeeedB601FollowerBase.get_observation

    def _observed_pose(self):
        observation = original_observation(self)
        if self.config.can_adapter == "damiao" and all(f"{joint}.pos" in observation for joint in JOINTS):
            positions = [math.radians(observation[f"{joint}.pos"]) for joint in JOINTS]
            publisher.send(self.config.port, positions[:-1], gripper=positions[-1])
        return observation

    SeeedB601FollowerBase.get_observation = _observed_pose
    SeeedB601FollowerBase.disconnect = _keep_pose_disconnect

from lerobot.scripts.lerobot_teleoperate import main  # noqa: E402


if __name__ == "__main__":
    main()
