"""Offline unit tests for voice command matching, atomic IPC, and FastAPI voice standby routes."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import backend.main as main
import backend.voice_service as voice_service
from backend.voice_service import VoiceControlService, match_voice_command, read_voice_state, write_voice_trigger


class VoiceMatcherTests(unittest.TestCase):
    def test_matches_push_abort_and_shutdown_commands(self):
        for phrase in ("开始推快递", "推快递", "帮我推一下快递！", "推到左边", "开始分拣", "推一个。"):
            self.assertEqual(match_voice_command(phrase), "push", phrase)
        for phrase in ("停止", "停下来", "暂停一下", "别推了"):
            self.assertEqual(match_voice_command(phrase), "abort_round", phrase)
        for phrase in ("收工归零", "收工", "结束演示", "退出待命"):
            self.assertEqual(match_voice_command(phrase), "shutdown", phrase)
        for phrase in ("开始热身", "准备干活", "启动热备"):
            self.assertEqual(match_voice_command(phrase), "start_standby", phrase)

    def test_ignores_unrelated_chatter(self):
        for phrase in ("", "你好", "今天天气不错", "各位评委老师好", "快递单号已扫描"):
            self.assertIsNone(match_voice_command(phrase), phrase)

    def test_cooldown_prevents_duplicate_dispatch(self):
        dispatched = []
        svc = VoiceControlService(on_command=lambda act, txt: dispatched.append((act, txt)))
        rec = MagicMock()
        stream = MagicMock()
        self.assertTrue(svc._maybe_dispatch("开始推快递", rec, stream))
        self.assertFalse(svc._maybe_dispatch("开始推快递", rec, stream))
        self.assertEqual(len(dispatched), 1)
        self.assertEqual(dispatched[0][0], "push")


class VoiceIpcTests(unittest.TestCase):
    def test_atomic_trigger_and_state_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            trig_path = Path(tmp) / "trig.json"
            state_path = Path(tmp) / "state.json"
            with patch.object(voice_service, "VOICE_TRIGGER_FILE", trig_path), \
                 patch.object(voice_service, "VOICE_STATE_FILE", state_path):
                first = write_voice_trigger("push", text="开始推快递", source="voice")
                second = write_voice_trigger("abort_round", text="停下来", source="ui")
                self.assertEqual(first["id"], 1)
                self.assertEqual(second["id"], 2)
                self.assertEqual(second["action"], "abort_round")
                self.assertEqual(read_voice_state(), {})
                state_path.write_text('{"state": "standby", "round_count": 3}', encoding="utf-8")
                self.assertEqual(read_voice_state()["round_count"], 3)


class VoiceApiTests(unittest.TestCase):
    def test_status_and_trigger_reject_when_not_in_standby(self):
        client = TestClient(main.app)
        resp = client.get("/api/voice/status")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("standby", body)
        self.assertEqual(body["standby"]["state"], "idle")

        trig_resp = client.post("/api/voice/trigger", json={"action": "push"})
        self.assertEqual(trig_resp.status_code, 409)

    def test_trigger_succeeds_when_standby_ready(self):
        client = TestClient(main.app)
        with tempfile.TemporaryDirectory() as tmp:
            trig_path = Path(tmp) / "trig.json"
            state_path = Path(tmp) / "state.json"
            state_path.write_text('{"state": "standby", "round_count": 1}', encoding="utf-8")
            with patch.object(voice_service, "VOICE_TRIGGER_FILE", trig_path), \
                 patch.object(voice_service, "VOICE_STATE_FILE", state_path), \
                 patch.object(main, "_is_voice_standby_running", return_value=True):
                resp = client.post("/api/voice/trigger", json={"action": "push", "text": "开始推快递"})
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertEqual(data["trigger"]["action"], "push")
                self.assertEqual(data["standby"]["state"], "standby")


if __name__ == "__main__":
    unittest.main()
