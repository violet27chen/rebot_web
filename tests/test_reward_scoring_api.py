import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import backend.main as web_main
from backend import eval_reward_scorer


EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]",
    flags=re.UNICODE,
)


class RewardScoringApiTests(unittest.TestCase):
    def test_merge_reward_results_upserts_and_sorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "reward_scores.json"
            out_json.write_text(
                json.dumps([
                    {"run_id": "20261126_100000_1", "total_reward": 1.0, "chunks": []},
                    {"run_id": "20261127_100000_2", "total_reward": -1.0, "chunks": []},
                ]),
                encoding="utf-8",
            )
            merged = eval_reward_scorer._merge_reward_results(
                out_json,
                [
                    {"run_id": "20261127_100000_2", "total_reward": 2.5, "chunks": []},
                    {"run_id": "20261130_193622_626489", "total_reward": 3.0, "chunks": []},
                ],
            )
            self.assertEqual(
                [item["run_id"] for item in merged],
                ["20261126_100000_1", "20261127_100000_2", "20261130_193622_626489"],
            )
            self.assertEqual(merged[1]["total_reward"], 2.5)

    def test_eval_ui_contains_reward_controls_and_zero_emojis(self):
        root = Path(__file__).resolve().parent.parent
        html = (root / "frontend" / "pages" / "eval.html").read_text(encoding="utf-8")
        js = (root / "frontend" / "static" / "js" / "eval.js").read_text(encoding="utf-8")
        self.assertIsNone(EMOJI_RE.search(html), "eval.html must not contain emojis")
        self.assertIsNone(EMOJI_RE.search(js), "eval.js must not contain emojis")
        for ident in ("btnRunRewardScore", "rewardRunSelect", "rewardPreviewImg", "rewardChunkTable"):
            self.assertIn(ident, html)
            self.assertIn(ident, js)

    def test_reward_scoring_endpoints_latest_run_and_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            diag_dir = tmp_path / "logs"
            out_dir = tmp_path / "out"
            diag_dir.mkdir(parents=True)
            out_dir.mkdir(parents=True)

            run_id = "20261130_193622_626489"
            run_dir = diag_dir / run_id
            run_dir.mkdir()
            (run_dir / "run.json").write_text(
                json.dumps({"model_dir": "models/lingbot_zzx95_wm_v6_step3200"}),
                encoding="utf-8",
            )
            (run_dir / "inference.jsonl").write_text(
                '{"request_id": 1}\n{"request_id": 2}\n',
                encoding="utf-8",
            )

            # Invalid traversal & missing image checks
            client = TestClient(web_main.app)
            with mock.patch.object(web_main, "LINGBOT_DIAGNOSTICS_DIR", diag_dir), mock.patch.object(
                web_main, "REWARD_SCORING_DIR", out_dir
            ):
                bad_img = client.get("/api/eval/reward-scoring/image", params={"run_id": "../secret"})
                self.assertEqual(bad_img.status_code, 400)

                miss_img = client.get("/api/eval/reward-scoring/image", params={"run_id": run_id})
                self.assertEqual(miss_img.status_code, 404)

                latest_empty = client.get("/api/eval/reward-scoring/latest")
                self.assertEqual(latest_empty.status_code, 200)
                body = latest_empty.json()
                self.assertIsNone(body["selected"])
                self.assertEqual(len(body["available_runs"]), 1)
                self.assertFalse(body["available_runs"][0]["scored"])

                def fake_subprocess_run(cmd, **kwargs):
                    (out_dir / f"preview_{run_id}.jpg").write_bytes(b"\xff\xd8\xff\xe0FAKEJPG")
                    (out_dir / "reward_scores.json").write_text(
                        json.dumps([
                            {
                                "run_id": run_id,
                                "model": "lingbot_zzx95_wm_v6_step3200",
                                "num_reqs": 2,
                                "detected_frames": 2,
                                "total_dx_px": -120.5,
                                "good_chunks": 1,
                                "bad_chunks": 0,
                                "total_reward": 1.8,
                                "chunks": [
                                    {
                                        "chunk_idx": 0,
                                        "label": "GOOD_RIGHT_PUSH",
                                        "reward": 1.8,
                                        "reason": "右臂向左推走 120像素",
                                    }
                                ],
                            }
                        ]),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

                with mock.patch.object(web_main.subprocess, "run", side_effect=fake_subprocess_run):
                    res = client.post("/api/eval/reward-scoring/run", json={})
                    self.assertEqual(res.status_code, 200)
                    data = res.json()
                    self.assertEqual(data["selected"]["run_id"], run_id)
                    self.assertEqual(data["selected"]["total_reward"], 1.8)
                    self.assertEqual(
                        data["selected"]["chunks"][0]["label_zh"],
                        "奖励：右臂成功推走",
                    )
                    self.assertTrue(data["selected"]["preview_url"].startswith(
                        f"/api/eval/reward-scoring/image?run_id={run_id}"
                    ))

                img_resp = client.get("/api/eval/reward-scoring/image", params={"run_id": run_id})
                self.assertEqual(img_resp.status_code, 200)
                self.assertEqual(img_resp.headers["content-type"], "image/jpeg")
                self.assertTrue(img_resp.content.startswith(b"\xff\xd8"))

                # Conflict when lock is already held
                acquired = web_main._REWARD_SCORING_LOCK.acquire(blocking=False)
                self.assertTrue(acquired)
                try:
                    busy = client.post("/api/eval/reward-scoring/run", json={})
                    self.assertEqual(busy.status_code, 409)
                finally:
                    web_main._REWARD_SCORING_LOCK.release()


if __name__ == "__main__":
    unittest.main()
