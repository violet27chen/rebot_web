"""Remote training auto-discovery and Wall-OSS curve parsing."""
import unittest
from unittest.mock import patch

from backend import remote_training_metrics_v2 as metrics


class RemoteTrainingMetricsTests(unittest.TestCase):
    def setUp(self):
        metrics._CACHE.update(ts=0.0, data=None)
        metrics._FAILED_UNTIL = 0.0

    def snapshot(self, stdout):
        return patch.object(
            metrics.subprocess,
            "run",
            return_value=type(
                "Result",
                (),
                {"returncode": 0, "stdout": stdout, "stderr": ""},
            )(),
        )

    def test_wallx_curve_uses_latest_discovered_run(self):
        stdout = (
            "RUNNING\t1\n"
            "RUN_NAME\txh_all\n"
            "CONFIG_PATH\tworkspace/example/seeed/config_xh_all.yml\n"
            "LOG_PATH\t/home/vla_seeed/wallx_ft_xh_all.log\n"
            "FRAMEWORK\twall-oss-0.5\n"
            "TASK\tWall-OSS-0.5 微调\n"
            "__LOG__\n"
            "2026-11-19 19:53:20 - [rank0] - INFO -  epoch   0/  8 | "
            "iter      1/  1057 | loss 0.209371 | flow_loss 0.209371 | "
            "lr 0.000000 | time_current_backward_step 17.196389s |\n"
            "2026-11-19 19:53:37 - [rank0] - INFO -  epoch   0/  8 | "
            "iter      3/  1057 | loss 0.151200 | flow_loss 0.151200 | "
            "lr 0.000001 | time_current_backward_step 16.500000s |\n"
            "2026-11-19 19:54:00 - [rank0] - INFO - [Validation] step 3 | "
            "val_loss 0.1750 | val_flow_loss 0.180000\n"
        )
        with self.snapshot(stdout):
            result = metrics.get_remote_training_metrics(force=True)
        self.assertTrue(result["running"])
        self.assertTrue(result["available"])
        self.assertEqual(result["run_name"], "xh_all")
        self.assertEqual(result["task"], "Wall-OSS-0.5 微调")
        self.assertEqual([point["step"] for point in result["points"]], [1, 3])
        self.assertEqual(result["val_points"], [{"step": 3, "value": 0.175}])
        self.assertEqual(result["latest"]["val_loss"], 0.175)
        self.assertEqual(result["latest"]["max_steps"], 8 * 1057)
        self.assertIn("xh_all", result["summary"])

    def test_stopped_training_returns_no_remote_curve(self):
        stdout = (
            "RUNNING\t0\n"
            "RUN_NAME\t\n"
            "CONFIG_PATH\t\n"
            "LOG_PATH\t\n"
            "FRAMEWORK\t\n"
            "TASK\t\n"
            "__LOG__\n"
            "stale Step 999/1000, Epoch 8 Loss 0.1\n"
        )
        with self.snapshot(stdout):
            result = metrics.get_remote_training_metrics(force=True)
        self.assertFalse(result["running"])
        self.assertFalse(result["available"])
        self.assertEqual(result["points"], [])
        self.assertEqual(result["latest"], {})

    def test_unreachable_server_returns_graceful_state_and_suppresses_retry_storm(self):
        timeout = metrics.subprocess.TimeoutExpired(["ssh"], 5)
        with patch.object(metrics.subprocess, "run", side_effect=timeout) as run:
            first = metrics.get_remote_training_metrics(force=True)
            second = metrics.get_remote_training_metrics(force=False)
        self.assertFalse(first["running"])
        self.assertFalse(first["available"])
        self.assertEqual(first["points"], [])
        self.assertIn("无法读取远端训练状态", first["summary"])
        self.assertFalse(second["running"])
        run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
