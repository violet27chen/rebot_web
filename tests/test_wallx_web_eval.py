import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

import backend.main as main
from backend.model_evaluation import prepare_wallx_evaluation
from backend.training import read_policy
from backend.vision_process import RGBCameras
from backend.async_action_buffer import AsyncActionError, limit_action
from backend.wallx_eval_entry import (
    ACTION_NAMES,
    DIRECTIONS,
    GRIPPER_INDICES,
    SAFE_HIGH,
    CameraPump,
    action_signs,
    camera_source,
    parse_args,
    wallx_soft_bounds,
)


class WallXWebEvaluationTests(unittest.TestCase):
    def test_wallx_grippers_use_motor_bounds_and_keep_slew_limit(self):
        motor_limits = np.tile([-180., 180.], (len(ACTION_NAMES), 1))
        motor_limits[GRIPPER_INDICES] = [-270., 0.]
        low, high = wallx_soft_bounds(motor_limits)
        target = np.zeros(len(ACTION_NAMES))
        target[GRIPPER_INDICES] = 35.
        np.testing.assert_array_equal(np.clip(target, low, high)[GRIPPER_INDICES], [35., 35.])
        self.assertEqual(high[0], SAFE_HIGH[0])
        measured = np.zeros_like(target)
        for _ in range(30):
            next_command = limit_action(
                np.clip(target, low, high), measured, measured, DIRECTIONS,
                max_step=8., max_lead=26., max_jump=30.,
                joint_names=ACTION_NAMES, motor_limits=motor_limits,
            )
            self.assertLessEqual(float(np.max(np.abs((next_command - measured) * DIRECTIONS))), 8.0001)
            measured = next_command
        np.testing.assert_allclose(measured[GRIPPER_INDICES], [35., 35.])
        target[GRIPPER_INDICES] = [-6., 60.]
        np.testing.assert_array_equal(np.clip(target, low, high)[GRIPPER_INDICES], [0., 45.])
        with self.assertRaises(AsyncActionError):
            limit_action(
                np.clip(target, low, high), np.zeros_like(measured), measured, DIRECTIONS,
                max_step=8., max_lead=26., max_jump=30.,
                joint_names=ACTION_NAMES, motor_limits=motor_limits,
            )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = self.root / "models" / "wallx_ep6"
        self.model.mkdir(parents=True)
        (self.model / "config.json").write_text(json.dumps({
            "architectures": ["Qwen2_5_VLForConditionalGeneration"],
            "model_type": "qwen2_5_vl",
        }))
        (self.model / "config.yml").write_text(
            "model_type: qwen2_5\n"
            "task:\n"
            "  action_horizon: 32\n"
            "  action_horizon_flow: 32\n"
            "  dof_config:\n"
            "    left_arm_joint_pos: 6\n"
            "    left_gripper: 1\n"
            "    right_arm_joint_pos: 6\n"
            "    right_gripper: 1\n"
            "    action_padding: 12\n",
            encoding="utf-8",
        )
        for name in (
            "model.safetensors", "norm_stats.json", "preprocessor_config.json",
            "tokenizer.json", "tokenizer_config.json",
        ):
            (self.model / name).write_bytes(b"fixture")

        self.data = self.root / "all_1"
        (self.data / "meta").mkdir(parents=True)
        (self.data / "meta" / "info.json").write_text(json.dumps({
            "total_episodes": 30,
            "features": {
                "action": {"shape": [14]},
                "observation.state": {"shape": [14]},
                "observation.images.left_深度相机": {"shape": [360, 640, 3]},
                "observation.images.left_左": {"shape": [360, 640, 3]},
                "observation.images.left_右": {"shape": [360, 640, 3]},
            },
        }), encoding="utf-8")

        self.config_file = self.root / "web.json"
        cfg = copy.deepcopy(main.DEFAULT_CONFIG)
        cfg["model_eval"].update({
            "base_model": str(self.model),
            "repo_id": "all_1",
            "dataset_dir": str(self.data),
            "episodes": "",
            "max_samples": 4,
            "batch_size": 2,
            "device": "cuda",
        })
        cfg["eval"]["policy_path"] = str(self.model)
        cfg["eval"]["single_task"] = "把快递盒向左推"
        cfg["dual_arm"]["enabled"] = True
        cfg["dual_arm"]["left"]["follower_port"] = "/dev/ttyACM0"
        cfg["dual_arm"]["right"]["follower_port"] = "/dev/ttyACM1"
        cfg["cameras"] = [
            {"name": "左", "index_or_path": 4, "width": 1920, "height": 1080, "fps": 30},
            {"name": "深度相机", "index_or_path": 0, "width": 1920, "height": 1080, "fps": 30},
            {"name": "右", "index_or_path": 6, "width": 1920, "height": 1080, "fps": 30},
        ]
        self.config_file.write_text(json.dumps(cfg), encoding="utf-8")
        self.patches = [
            patch.object(main, "ROOT", self.root),
            patch.object(main, "CONFIG_FILE", self.config_file),
            patch.object(main, "OUTPUTS_DIR", self.root / "outputs"),
            patch.object(main, "_MODEL_EVAL_JOBS", {}),
            patch.object(main.STATE, "job", None),
        ]
        for item in self.patches:
            item.start()
        self.client = TestClient(main.app)

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_native_checkpoint_is_detected_and_listed_for_offline_evaluation(self):
        policy = read_policy(self.model)
        self.assertEqual(policy["type"], "wallx")
        self.assertEqual(policy["chunk_size"], 32)
        listed = {item["path"]: item for item in main.list_checkpoints()}
        entry = listed["models/wallx_ep6"]
        self.assertEqual(entry["policy_type"], "wallx")
        self.assertTrue(entry["can_offline_eval"])
        self.assertTrue(entry["can_robot_eval"])
        self.assertFalse(entry["can_finetune"])

    def test_log_all_ticks_defaults_on_and_can_be_disabled(self):
        common = ["--checkpoint", str(self.model)]
        self.assertTrue(parse_args(common).log_all_ticks)
        self.assertTrue(parse_args(common + ["--log-all-ticks"]).log_all_ticks)
        self.assertFalse(parse_args(common + ["--no-log-all-ticks"]).log_all_ticks)

    def test_wallx_offline_parameters_use_held_out_split_and_cuda(self):
        params = prepare_wallx_evaluation(
            json.loads(self.config_file.read_text())["model_eval"],
            self.root,
            self.root,
        )
        self.assertEqual(params["policy_type"], "wallx")
        self.assertEqual(params["max_batches"], 2)
        self.assertEqual(params["device"], "cuda")
        with self.assertRaisesRegex(ValueError, "留出剧集"):
            prepare_wallx_evaluation(
                {**params, "base_model": str(self.model), "episodes": "0"},
                self.root,
                self.root,
            )

    def test_web_offline_api_dispatches_to_wallx_worker_without_robot(self):
        def spawn(kind, name, cmd, **kwargs):
            self.assertEqual(kind, "model-eval")
            self.assertIn("wallx_model_eval_worker.py", cmd[-2])
            self.assertNotIn("--robot.", str(cmd))
            self.assertIn("wallx_eval_deps", kwargs["env_extra"]["PYTHONPATH"])
            main.STATE.job = main.Job(name=name, kind=kind, command=cmd, display="fixture")
            return {"ok": True, "job_id": main.STATE.job.job_id}

        with patch.object(main, "require_env"), \
                patch.object(main.STATE, "running", return_value=False), \
                patch.object(main, "_spawn", side_effect=spawn):
            response = self.client.post("/api/model-eval/start", json={"max_samples": 4, "batch_size": 2})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["evaluation_id"])
        self.assertEqual(response.json()["policy_type"], "wallx")

    def test_real_robot_command_uses_wallx_entry_and_explicit_cameras(self):
        cfg = json.loads(self.config_file.read_text())
        cfg["eval"]["async_max_step_deg"] = 8
        command = main.build_command("eval", cfg)
        args = parse_args(command[2:])
        self.assertEqual((args.max_step_deg, args.max_lead_deg, args.max_jump_deg), (8, 26, 30))
        self.assertTrue(command[1].endswith("backend/wallx_eval_entry.py"))
        self.assertIn("--left-port", command)
        self.assertIn("/dev/ttyACM0", command)
        self.assertIn("/dev/ttyACM1", command)
        self.assertIn("--front-camera", command)
        self.assertIn("0", command)
        self.assertIn("4", command)
        self.assertIn("6", command)
        self.assertIn("--invert-action-dims", command)
        self.assertEqual(command[command.index("--invert-action-dims") + 1], "")
        self.assertIn("--execute", command)

    def test_real_robot_command_accepts_english_camera_names_and_features(self):
        cfg = json.loads(self.config_file.read_text())
        cfg["cameras"] = [
            {"name": "left", "feature_name": "left", "index_or_path": 4},
            {"name": "depth", "feature_name": "depth", "index_or_path": 0},
            {"name": "right", "feature_name": "right", "index_or_path": 6},
        ]
        command = main.build_command("eval", cfg)
        self.assertEqual(command[command.index("--front-camera") + 1], "0")
        self.assertEqual(command[command.index("--left-camera") + 1], "4")
        self.assertEqual(command[command.index("--right-camera") + 1], "6")

    def test_eighth_action_dimension_is_inverted_before_robot_execution(self):
        signs, dimensions = action_signs("8")
        self.assertEqual(dimensions, [8])
        self.assertEqual(signs[7], -1.0)
        self.assertEqual([index for index, value in enumerate(signs) if value == -1], [7])
        with self.assertRaisesRegex(ValueError, "1–14"):
            action_signs("15")

    def test_numeric_camera_sources_are_opened_as_integer_v4l2_indexes(self):
        self.assertEqual(camera_source("0"), 0)
        self.assertEqual(camera_source("4"), 4)
        self.assertEqual(camera_source("/dev/video6"), "/dev/video6")

    def test_camera_pump_publishes_preview_from_the_policy_frame(self):
        pump = CameraPump({"face_view": 0}, 0, 1, preview_dir=self.root)
        frame = np.full((360, 640, 3), (10, 80, 170), dtype=np.uint8)

        def read():
            pump.stop_event.set()
            return True, frame

        with patch.object(cv2, "VideoCapture") as capture:
            pump.captures["face_view"] = capture.return_value
            capture.return_value.read.side_effect = read
            pump._run()
        observed, error = pump.snapshot()
        self.assertIsNone(error)
        np.testing.assert_array_equal(observed["face_view"], frame[..., ::-1])
        preview = cv2.imread(str(self.root / "face_view.jpg"))
        np.testing.assert_allclose(preview[0, 0], frame[0, 0], atol=3)


class CameraStreamCleanupTests(unittest.TestCase):
    async def call_inline(self, fn, *args):
        return fn(*args)

    class Lease:
        def __init__(self):
            self.session = self
            self.error = "视觉服务测试断开"
            self.released = False
            self.calls = 0

        def jpeg(self, fresh=False):
            self.calls += 1
            if self.calls == 1:
                return b"jpeg"
            from backend.camera_manager import CameraError
            raise CameraError(self.error)

        def release(self):
            self.released = True

    def test_stream_error_releases_rpc_lease_without_local_session_stop(self):
        lease = self.Lease()

        async def drain():
            with patch.object(main, "camera_probe", return_value=lease), patch.object(
                main.asyncio, "to_thread", self.call_inline
            ):
                response = await main.api_camera_stream()
                return [chunk async for chunk in response.body_iterator]

        self.assertTrue(asyncio.run(drain()))
        self.assertTrue(lease.released)

    def test_stream_switches_to_wallx_frames_and_back_without_reconnecting(self):
        normal = self.Lease()
        resumed = self.Lease()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        relay = Path(directory.name) / "face_view.jpg"
        relay.write_bytes(b"wallx-frame")
        job = main.Job(name="Wall-X", kind="eval", command=[], display="")
        job.camera_preview_paths[main.source_key(0)] = relay

        async def check_stream():
            with (
                patch.object(main.STATE, "job", None),
                patch.object(main, "DEVICES_RELEASED", False),
                patch.object(main.asyncio, "to_thread", self.call_inline),
                patch.object(main, "camera_probe", side_effect=[normal, resumed]) as probe,
            ):
                response = await main.api_camera_stream()
                chunks = response.body_iterator
                try:
                    self.assertIn(b"jpeg", await anext(chunks))
                    main.STATE.job = job
                    self.assertIn(b"wallx-frame", await anext(chunks))
                    self.assertTrue(normal.released)
                    self.assertEqual(probe.call_count, 1)
                    job.finished.set()
                    self.assertIn(b"jpeg", await anext(chunks))
                    self.assertEqual(probe.call_count, 2)
                finally:
                    await chunks.aclose()
                self.assertTrue(resumed.released)

        asyncio.run(check_stream())

    def test_wallx_job_releases_camera_exclusive_on_finish(self):
        cmd = ["--front-camera", "0", "--left-camera", "4", "--right-camera", "6"]
        job = main.Job(name="Wall-X", kind="eval", command=cmd, display="")
        manager = main.CameraManager()

        class VisionRPC:
            def alive(self):
                return True

            def request(self, method, *args, start=True):
                if method == "snapshot-rgb":
                    return (1, 0.0, b"cached-jpeg")
                if method == "close-rgb":
                    return manager.close_all(*args)
                raise AssertionError(method)

        with patch.object(main, "CAMERAS", RGBCameras(VisionRPC())):
            env = {}
            main._reserve_wallx_preview(job, env)
            folder = Path(job.camera_preview_dir.name)
            self.assertEqual(Path(env["REBOT_WALLX_PREVIEW_DIR"]), folder)
            self.assertEqual((folder / "face_view.jpg").read_bytes(), b"cached-jpeg")
            self.assertTrue(manager.status()["exclusive"])
            self.assertTrue(main._finish_job_once(job, 0))
            self.assertFalse(manager.status()["exclusive"])
            self.assertFalse(folder.exists())


if __name__ == "__main__":
    unittest.main()
