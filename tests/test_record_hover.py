import math
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend import record_hover
from backend.recording_progress import RecordingProgress


class RecordHoverTests(unittest.TestCase):
    def setUp(self):
        self.calls = calls = []
        self.events = dict(stop_recording=False, exit_early=False, rerecord_episode=False)
        self.fail_save = False

        class Dataset:
            def save_episode(dataset):
                calls.append("save")
                if self.fail_save:
                    raise OSError("disk")

        class Motion:
            def __init__(motion, robot, marker, events):
                motion.events = events

            def move(motion, *, returning=False):
                calls.append("move")

            def wait_for_leaders(motion, kwargs):
                calls.append("align")

            def reset_wait(motion, seconds, *, label, is_start=False):
                calls.append(("wait", seconds))

        self.dataset = Dataset()
        self.recorder = SimpleNamespace(record_loop=lambda **kw: calls.append("record"))
        with patch.dict(os.environ, {record_hover.ENV_NAME: "{}", "REBOT_RECORD_HOVER_WAIT_S": "0"}), patch.object(record_hover, "HoverMotion", Motion):
            # Motion is constructed when the first loop starts.
            record_hover.install(self.recorder, SimpleNamespace(LeRobotDataset=Dataset))
            self.record()

    def record(self):
        self.recorder.record_loop(robot=object(), dataset=self.dataset, events=self.events)

    def reset(self):
        self.recorder.record_loop(robot=object(), events=self.events, control_time_s=3)

    def test_save_precedes_move_and_next_round_starts_at_marker(self):
        self.reset()
        self.dataset.save_episode()
        self.record()
        self.dataset.save_episode()
        self.assertEqual(self.calls, [
            "move", "record", "save", "move", ("wait", 3),
            "record", "save",
        ])

    def test_failed_save_skips_hover(self):
        self.reset()
        self.fail_save = True
        with self.assertRaises(OSError):
            self.dataset.save_episode()
        self.assertEqual(self.calls, ["move", "record", "save"])

    def test_stop_during_save_skips_hover(self):
        self.reset()
        self.events["stop_recording"] = True
        self.dataset.save_episode()
        self.assertEqual(self.calls, ["move", "record", "save"])

    def test_rerecord_returns_before_restarting_same_episode(self):
        self.events["rerecord_episode"] = True
        self.reset()
        self.events["rerecord_episode"] = False
        self.record()
        self.dataset.save_episode()
        self.assertEqual(self.calls, ["move", "record", "move", "record", "save"])


class HoverFeedbackTests(unittest.TestCase):
    def make_motion(self):
        arms = []
        for side in ("left", "right"):
            port = os.path.realpath(f"/dev/mock-{side}")
            config = SimpleNamespace(
                port=port, can_adapter="damiao", force_pos_torque_ration=0.12,
                joint_directions=dict.fromkeys(record_hover.JOINTS, -1),
                joint_limits=dict.fromkeys(record_hover.JOINTS, (-180, 180)),
            )
            motors = {name: Mock() for name in record_hover.JOINTS}
            arms.append(SimpleNamespace(config=config, motors=motors, motor_type="dm"))
        robot = SimpleNamespace(left_arm=arms[0], right_arm=arms[1], send_action=Mock())
        positions = [math.radians(-12)] * 6 + [math.radians(-120)]
        marker = {"arms": [
            {"side": side, "port": arm.config.port, "positions": positions}
            for side, arm in zip(("left", "right"), arms, strict=True)
        ]}
        return robot, record_hover.HoverMotion(robot, marker, {"stop_recording": False})

    def test_sends_motor_radians_and_bounded_velocity_for_both_arms(self):
        robot, motion = self.make_motion()
        motion.send(motion.target)
        robot.send_action.assert_not_called()
        for arm in (robot.left_arm, robot.right_arm):
            arm.motors["elbow_flex"].send_pos_vel.assert_called_once_with(
                math.radians(-12), record_hover.HOME_COMMAND_SPEED_RAD_S)
            arm.motors["gripper"].send_force_pos.assert_called_once_with(
                math.radians(-120), record_hover.HOME_COMMAND_SPEED_RAD_S, 0.12)

    def test_gripper_travel_does_not_slow_arm_profile(self):
        _, motion = self.make_motion()
        start = (0.0,) * len(motion.target)
        points = [positions for _, positions in motion.motion_targets(start, returning=True)]
        self.assertEqual(points[-1], motion.target)
        arm_finished = next(i for i, point in enumerate(points) if point[2] == motion.target[2])
        self.assertLess(arm_finished, len(points) // 2)
        self.assertNotEqual(points[arm_finished][6], motion.target[6])

    def test_startup_reuses_original_homing_profile(self):
        _, motion = self.make_motion()
        start = (0.0,) * len(motion.target)
        self.assertEqual(list(motion.motion_targets(start, returning=False)),
                         list(record_hover.trajectory(start, motion.target)))

    def test_following_error_holds_measured_pose_before_aborting(self):
        robot, motion = self.make_motion()
        states = [SimpleNamespace(pos=0.0, vel=0.0) for _ in motion.target]
        bad_targets = (-0.5,) * len(states)
        with patch.object(motion, "read", return_value=states), \
                patch.object(motion, "motion_targets", return_value=[(0.02, bad_targets)] * 5), \
                patch.object(record_hover.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "未能跟随悬停轨迹"):
                motion.move()
        for arm in (robot.left_arm, robot.right_arm):
            motor = arm.motors["elbow_flex"]
            self.assertEqual(motor.send_pos_vel.call_args.args, (0.0, record_hover.HOME_COMMAND_SPEED_RAD_S))

    def test_return_waits_at_previous_setpoint_until_feedback_catches_up(self):
        _, motion = self.make_motion()
        start = (0.0,) * len(motion.target)
        intermediate = (-0.5,) * len(start)
        feedback = lambda positions: [SimpleNamespace(pos=pos, vel=0.0) for pos in positions]
        samples = [start, start, start, intermediate, motion.target, motion.target, motion.target]
        with patch.object(motion, "read", side_effect=map(feedback, samples)), \
                patch.object(motion, "motion_targets", return_value=[(0.02, intermediate), (0.02, motion.target)]), \
                patch.object(motion, "send") as send, patch.object(record_hover.time, "sleep"):
            motion.move(returning=True)
        self.assertEqual([call.args[0] for call in send.call_args_list[:3]],
                         [intermediate, intermediate, motion.target])

    def test_return_aborts_when_follower_stays_behind(self):
        _, motion = self.make_motion()
        states = [SimpleNamespace(pos=0.0, vel=0.0) for _ in motion.target]
        intermediate = (-0.5,) * len(states)
        with patch.object(motion, "read", return_value=states), \
                patch.object(motion, "motion_targets", return_value=[(0.02, intermediate), (0.02, motion.target)]), \
                patch.object(motion, "send") as send, patch.object(record_hover.time, "sleep"), \
                patch.object(record_hover.time, "monotonic", side_effect=range(10)):
            with self.assertRaisesRegex(RuntimeError, "未能跟随悬停轨迹"):
                motion.move(returning=True)
        self.assertEqual([call.args[0] for call in send.call_args_list],
                         [intermediate, (0.0,) * len(states)])

    def test_replan_only_allows_in_limit_gripper_progress_toward_marker(self):
        _, motion = self.make_motion()
        previous = (0.0,) * len(motion.target)
        states = [SimpleNamespace(pos=0.0) for _ in previous]
        states[6].pos = -1.0
        errors = [("left_gripper.pos", -57.3)]
        self.assertTrue(motion.can_replan_grippers(states, previous, errors))
        states[6].pos = 1.0
        self.assertFalse(motion.can_replan_grippers(states, previous, errors))
        states[6].pos = -1.0
        self.assertFalse(motion.can_replan_grippers(states, previous, [("left_elbow_flex.pos", 15)]))
        states[6].pos = -3.5
        self.assertFalse(motion.can_replan_grippers(states, previous, errors))

    def test_mark_uses_current_physical_feedback_and_rejects_stale_sample(self):
        from backend import main

        port = os.path.realpath("/dev/mock-follower")
        cfg = {"follower": {"port": port, "type": main.FOLLOWER_TYPE, "can_adapter": "damiao"}}
        feedback = {"port": port, "timestamp": 99.9, "joints": [0.1] * 6, "gripper": -1.5}
        snapshot = {"time": 100, "paused": False, "arms": {"left": feedback}}
        with patch.object(main.STATE, "running", return_value=False), patch.object(main, "DEVICES_RELEASED", False), \
                patch.object(main, "load_config", return_value=cfg), \
                patch.object(main.TELEMETRY, "snapshot", return_value=snapshot), patch.object(main, "save_config") as save:
            marker = main.api_record_hover({})["marker"]
            self.assertEqual(marker["arms"], [{"side": "left", "port": port, "positions": [0.1] * 6 + [-1.5]}])
            save.assert_called_once_with({"record_hover": marker})
            self.assertEqual(main._record_hover_marker({**cfg, "record_hover": marker}), marker)
            with self.assertRaises(main.ApiError):
                main._record_hover_marker({**cfg, "record_hover": marker,
                                          "follower": {**cfg["follower"], "port": "/dev/changed"}})
            feedback["timestamp"] = 98
            with self.assertRaises(main.ApiError):
                main.api_record_hover({})
            self.assertEqual(save.call_count, 1)


class HoverProgressTests(unittest.TestCase):
    def test_return_fault_keeps_saved_count_and_exposes_reason(self):
        progress = RecordingProgress({"hover": True, "num_episodes": 10})
        progress.feed("Recording episode 8")
        progress.feed("[采集悬停] 开始采集")
        progress.feed("[剧集保存] 已完成 · 用时 12.4s")
        self.assertFalse(progress.feed("[剧集保存] 已完成 · 用时 12.4s"))
        progress.feed("[采集悬停] 正在返回标记位")
        progress.feed("[采集悬停] 保存后中止：左夹爪跟随异常")
        self.assertEqual(progress.snapshot()["saved_episodes"], 1)
        self.assertEqual(progress.snapshot()["stop_reason"], "左夹爪跟随异常")
        self.assertEqual(progress.snapshot()["phase"], "closing")

    def test_return_and_cooldown_never_start_next_recording_clock(self):
        now = [100]
        progress = RecordingProgress({"hover": True, "episode_time_s": 30, "num_episodes": 2},
                                     clock=lambda: now[0])
        progress.feed("Recording episode 0")
        progress.feed("[采集悬停] 准备倒计时 5.000s")
        self.assertEqual(progress.snapshot()["remaining_s"], 5)
        self.assertFalse(progress.snapshot()["has_started"])
        progress.feed("[采集悬停] 开始采集")
        progress.feed("[剧集保存] 已完成")
        progress.feed("[采集悬停] 正在返回标记位")
        self.assertEqual(progress.snapshot()["phase"], "returning")
        self.assertIsNone(progress.snapshot()["remaining_s"])
        progress.feed("[采集悬停] 回合间倒计时 3.000s")
        now[0] += 4
        self.assertEqual(progress.snapshot()["phase"], "hover_cooldown")
        self.assertEqual(progress.snapshot()["remaining_s"], 0)
        progress.feed("Recording episode 1")
        progress.feed("[采集悬停] 开始采集")
        self.assertEqual(progress.snapshot()["episode"], 2)
        self.assertEqual(progress.snapshot()["remaining_s"], 30)

    def test_only_actual_recording_starts_countdown(self):
        progress = RecordingProgress({"hover": True, "episode_time_s": 5})
        progress.feed("Recording episode 0")
        self.assertFalse(progress.snapshot()["has_started"])
        self.assertIsNone(progress.snapshot()["remaining_s"])
        progress.feed("[采集悬停] 已到位，等待主臂对齐后开始采集")
        self.assertEqual(progress.snapshot()["phase"], "aligning")
        progress.feed("[采集悬停] 开始采集")
        self.assertTrue(progress.snapshot()["has_started"])
        self.assertEqual(progress.snapshot()["phase"], "recording")
        self.assertFalse(progress.feed("Reset the environment"))
        progress.feed("[剧集保存] 已完成")
        self.assertEqual(progress.snapshot()["phase"], "saving")
        progress.feed("[采集悬停] 正在移动至标记位")
        progress.feed("[采集悬停] 已到位，等待布置下一回合")
        self.assertEqual(progress.snapshot()["phase"], "reset")


if __name__ == "__main__":
    unittest.main()
