"""Offline unit tests for cloud end-to-end voice assistant 「小机」 helpers, tool routing, and FastAPI routes."""
import asyncio
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import backend.main as main
import backend.omni_voice_service as omni_mod
from backend.omni_voice_service import (
    DEFAULT_ASSISTANT_NAME,
    DEFAULT_INTENT_MODEL,
    DEFAULT_OMNI_MODEL,
    DEFAULT_OMNI_WS_URL,
    OMNI_TOOLS,
    OmniVoiceService,
    build_omni_instructions,
    build_omni_ws_url,
    build_session_update_payload,
    classify_intent_llm,
    detect_fallback_tool,
    is_echo_guarded,
    mask_api_key,
)


class OmniVoiceHelperTests(unittest.TestCase):
    def test_build_omni_ws_url_appends_and_replaces_model_cleanly(self):
        self.assertEqual(
            build_omni_ws_url("", ""),
            f"{DEFAULT_OMNI_WS_URL}?model={DEFAULT_OMNI_MODEL}",
        )
        self.assertEqual(
            build_omni_ws_url("wss://ws-demo.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?region=bj", "m-v2"),
            "wss://ws-demo.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?region=bj&model=m-v2",
        )
        self.assertEqual(
            build_omni_ws_url("wss://example.com/ws?model=old&foo=1", "new"),
            "wss://example.com/ws?foo=1&model=new",
        )

    def test_mask_api_key_redacts_secrets(self):
        self.assertEqual(mask_api_key(""), "")
        self.assertEqual(mask_api_key("short"), "s***t")
        masked = mask_api_key("sk-test-1234567890abcdefXYZ")
        self.assertTrue(masked.startswith("sk-t"))
        self.assertTrue(masked.endswith("XYZ"))
        self.assertIn("...", masked)
        self.assertNotIn("1234567890", masked)

    def test_build_omni_instructions_includes_persona_and_all_tools(self):
        prompt = build_omni_instructions(DEFAULT_ASSISTANT_NAME, "请幽默一点")
        self.assertIn("小机", prompt)
        for tool in OMNI_TOOLS:
            self.assertIn(tool["name"], prompt)
        self.assertIn("请幽默一点", prompt)

    def test_build_session_update_payload_has_flat_tools_and_server_vad(self):
        payload = build_session_update_payload(voice="Tina", instructions="hi")
        self.assertEqual(payload["type"], "session.update")
        sess = payload["session"]
        self.assertEqual(sess["modalities"], ["text", "audio"])
        self.assertEqual(sess["voice"], "Tina")
        self.assertEqual(sess["turn_detection"]["type"], "server_vad")
        self.assertEqual(sess["turn_detection"]["prefix_padding_ms"], 400)
        self.assertEqual(sess["input_audio_transcription"]["language"], "zh")
        self.assertEqual(len(sess["tools"]), 5)
        for tool in sess["tools"]:
            self.assertEqual(tool["type"], "function")
            self.assertIn("name", tool)
            self.assertNotIn("function", tool)

    def test_is_echo_guarded(self):
        self.assertFalse(is_echo_guarded(echo_guard=False, assistant_speaking=True, now=10.0, playing_until=20.0))
        self.assertTrue(is_echo_guarded(echo_guard=True, assistant_speaking=True, now=10.0, playing_until=5.0))
        self.assertTrue(is_echo_guarded(echo_guard=True, assistant_speaking=False, now=10.2, playing_until=10.0, tail_s=0.35))
        self.assertFalse(is_echo_guarded(echo_guard=True, assistant_speaking=False, now=10.4, playing_until=10.0, tail_s=0.35))

    def test_detect_fallback_tool_for_shutdown_and_abort(self):
        for phrase in ("收工收工。", "归零", "下班了", "结束演示", "结束待命", "关闭热备"):
            self.assertEqual(detect_fallback_tool(user_text=phrase), "shutdown_standby", phrase)
        self.assertEqual(detect_fallback_tool(user_text="停下来！"), "abort_current_round")
        self.assertEqual(detect_fallback_tool(user_text="别推了"), "abort_current_round")
        self.assertEqual(detect_fallback_tool(user_text="小机开始热身"), "start_standby")
        self.assertEqual(detect_fallback_tool(user_text="准备干活"), "start_standby")
        self.assertEqual(detect_fallback_tool(user_text="再推一次。"), "start_push_parcel")
        self.assertEqual(
            detect_fallback_tool(assistant_text="好嘞，这就开始热身并加载模型。"),
            "start_standby",
        )
        self.assertIsNone(detect_fallback_tool(assistant_text="还没启动热备呢。"))
        self.assertEqual(
            detect_fallback_tool(assistant_text="这就让双臂归零收工，今天辛苦啦。"),
            "shutdown_standby",
        )
        self.assertEqual(
            detect_fallback_tool(assistant_text="好嘞，这就收工休息。"),
            "shutdown_standby",
        )
        self.assertEqual(
            detect_fallback_tool(assistant_text="这就开始推快递啦。"),
            "start_push_parcel",
        )
        self.assertEqual(
            detect_fallback_tool(assistant_text="好嘞，这就再帮你推一次。"),
            "start_push_parcel",
        )
        self.assertEqual(
            detect_fallback_tool(assistant_text="没问题，我这就把箱子弄走。"),
            "start_push_parcel",
        )
        self.assertEqual(
            detect_fallback_tool(
                assistant_text="小机还没热身呢，得先开机待命才能推快递。这就帮你启动热备，稍等十几秒加载模型就好。"
            ),
            "start_standby",
        )
        self.assertIsNone(
            detect_fallback_tool(assistant_text="热身完成，双臂已就位，随时可以开始推快递啦！")
        )
        self.assertIsNone(detect_fallback_tool(assistant_text="热备正闲着，还没收工呢。"))
        self.assertIsNone(detect_fallback_tool(assistant_text="还没开始推快递呢。"))
        self.assertIsNone(detect_fallback_tool(assistant_text="需要我再推一次吗？"))
        self.assertIsNone(detect_fallback_tool(assistant_text="机械臂正回悬停位，稍等片刻。"))
        self.assertIsNone(detect_fallback_tool(assistant_text="机械臂现在处于热备待命状态，还没开始推快递。"))
        self.assertIsNone(detect_fallback_tool(user_text="你推快递用的是什么模型？"))
        self.assertIsNone(detect_fallback_tool(user_text="你有手吗？"))

    def test_post_tool_reply_skips_verbal_fallback_retrigger(self):
        calls = []

        def fake_tool(name, args):
            calls.append(name)
            return {"ok": True, "message": "已推"}

        class DummyWs:
            async def send(self, _data):
                return None

        svc = OmniVoiceService(tool_handler=fake_tool)
        svc._post_tool_reply = True
        asyncio.run(svc._handle_event(DummyWs(), {
            "type": "response.audio_transcript.done",
            "transcript": "这就开始推快递了。",
        }))
        self.assertEqual(calls, [])

        # Same tool after function_call_output is suppressed, while cross-tool promise executes.
        svc2 = OmniVoiceService(tool_handler=fake_tool)
        svc2._post_tool_reply_tool = "start_push_parcel"
        asyncio.run(svc2._handle_event(DummyWs(), {
            "type": "response.audio_transcript.done",
            "transcript": "这就开始推快递了。",
        }))
        self.assertEqual(calls, [])
        asyncio.run(svc2._handle_event(DummyWs(), {
            "type": "response.audio_transcript.done",
            "transcript": "小机还没热身呢，得先开机待命才能推快递。这就帮你启动热备，稍等十几秒加载模型就好。",
        }))
        self.assertEqual(calls, ["start_standby"])

    def test_standby_ready_transition_announces_once(self):
        with patch.object(main, "_LAST_STANDBY_STATE", "warming"), \
             patch.object(main, "_is_voice_standby_running", return_value=True), \
             patch.object(main, "read_voice_state", return_value={"state": "standby", "round_count": 0}), \
             patch.object(main.OMNI_VOICE, "announce_system_event", return_value=True) as mock_ann:
            st1 = main._voice_standby_status()
            st2 = main._voice_standby_status()
            self.assertEqual(st1["state"], "standby")
            self.assertEqual(st2["state"], "standby")
            mock_ann.assert_called_once()

    def test_execute_tool_with_dedupe_skips_duplicate_shutdown(self):
        calls = []

        def fake_tool(name, args):
            calls.append((name, args))
            return {"ok": True, "action": "shutdown", "message": "已收工"}

        svc = OmniVoiceService(tool_handler=fake_tool)
        first = asyncio.run(svc._execute_tool_with_dedupe("shutdown_standby", {}, source_label="语音兜底"))
        second = asyncio.run(svc._execute_tool_with_dedupe("shutdown_standby", {}, source_label="model"))
        self.assertTrue(first["ok"])
        self.assertFalse(first.get("deduplicated", False))
        self.assertTrue(second["ok"])
        self.assertTrue(second["deduplicated"])
        self.assertEqual(len(calls), 1)

    def test_classify_intent_llm_parses_clamps_and_handles_errors(self):
        class DummyResp:
            def __init__(self, body: dict):
                self._body = json.dumps(body).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return self._body

        with patch("urllib.request.urlopen", return_value=DummyResp({
            "choices": [{"message": {"content": '{"tool": "shutdown_standby", "confidence": 1.4}'}}]
        })):
            res = classify_intent_llm("今天先到这吧", api_key="sk-fake", standby_state="standby")
            self.assertEqual(res["tool"], "shutdown_standby")
            self.assertEqual(res["confidence"], 1.0)

        with patch("urllib.request.urlopen", return_value=DummyResp({
            "choices": [{"message": {"content": '{"tool": "unknown_tool", "confidence": 0.9}'}}]
        })):
            res = classify_intent_llm("随便聊聊", api_key="sk-fake")
            self.assertEqual(res["tool"], "none")

        with patch("urllib.request.urlopen", side_effect=TimeoutError("network timeout")):
            res = classify_intent_llm("你好", api_key="sk-fake")
            self.assertEqual(res["tool"], "none")
            self.assertEqual(res["confidence"], 0.0)
            self.assertIn("network timeout", res["error"])

    def test_semantic_intent_router_triggers_ignores_banter_and_deduplicates(self):
        calls = []

        def fake_tool(name, args):
            calls.append(name)
            return {"ok": True, "message": "已收工"}

        svc = OmniVoiceService(tool_handler=fake_tool, state_provider=lambda: "standby")
        svc.configure({"api_key": "sk-fake", "intent_router_enabled": True})

        with patch("backend.omni_voice_service.classify_intent_llm", return_value={"tool": "shutdown_standby", "confidence": 0.95}):
            asyncio.run(svc._run_semantic_intent_router("今天先到这吧"))
        self.assertEqual(calls, ["shutdown_standby"])

        # Same tool called again in the same turn is skipped cleanly.
        with patch("backend.omni_voice_service.classify_intent_llm", return_value={"tool": "shutdown_standby", "confidence": 0.99}):
            asyncio.run(svc._run_semantic_intent_router("收工吧"))
        self.assertEqual(calls, ["shutdown_standby"])

        # Casual banter ("none" or low confidence) never triggers tools.
        svc._turn_called_tools.clear()
        with patch("backend.omni_voice_service.classify_intent_llm", return_value={"tool": "none", "confidence": 0.0}):
            asyncio.run(svc._run_semantic_intent_router("你这人真棒"))
        with patch("backend.omni_voice_service.classify_intent_llm", return_value={"tool": "start_push_parcel", "confidence": 0.4}):
            asyncio.run(svc._run_semantic_intent_router("嗯哼"))
        self.assertEqual(calls, ["shutdown_standby"])


class OmniToolRoutingTests(unittest.TestCase):
    def test_start_push_parcel_states_and_triggers(self):
        with patch.object(main, "_voice_standby_status", return_value={"running": False, "state": "idle", "round_count": 0}):
            res = main._handle_omni_tool("start_push_parcel", {})
            self.assertFalse(res["ok"])
            self.assertEqual(res["reason"], "not_standby")

        with patch.object(main, "_voice_standby_status", return_value={"running": True, "state": "running", "round_count": 1}):
            res = main._handle_omni_tool("start_push_parcel", {})
            self.assertFalse(res["ok"])
            self.assertEqual(res["reason"], "busy")

        calls = []
        with patch.object(main, "_voice_standby_status", return_value={"running": True, "state": "standby", "round_count": 2}), \
             patch.object(main, "write_voice_trigger", side_effect=lambda *a, **kw: calls.append((a, kw)) or {"id": 9}):
            res = main._handle_omni_tool("start_push_parcel", {"task": "向左推"})
            self.assertTrue(res["ok"])
            self.assertEqual(res["round_next"], 3)
            self.assertEqual(calls[0][0][0], "push")
            self.assertEqual(calls[0][1]["source"], "omni")

    def test_abort_shutdown_and_status_tools(self):
        with patch.object(main, "_voice_standby_status", return_value={"running": True, "state": "running", "round_count": 1}), \
             patch.object(main, "write_voice_trigger") as mock_trig:
            res = main._handle_omni_tool("abort_current_round", {})
            self.assertTrue(res["ok"])
            mock_trig.assert_called_once()

        with patch.object(main, "_voice_standby_status", return_value={"running": True, "state": "standby", "round_count": 1}), \
             patch.object(main, "write_voice_trigger") as mock_trig:
            res = main._handle_omni_tool("shutdown_standby", {})
            self.assertTrue(res["ok"])
            mock_trig.assert_called_once()

        with patch.object(main, "_voice_standby_status", return_value={"running": False, "state": "idle", "round_count": 0}), \
             patch.object(main.STATE, "running", return_value=False), \
             patch.object(main, "api_home_and_disable", return_value={"ok": True, "started": True}) as mock_home:
            res = main._handle_omni_tool("shutdown_standby", {})
            self.assertTrue(res["ok"])
            self.assertEqual(res["action"], "home_and_disable")
            mock_home.assert_called_once_with({"confirm": True})

        with patch.object(main, "_voice_standby_status", return_value={"running": False, "state": "idle", "round_count": 0}), \
             patch.object(main, "_ensure_waybill_loaded"), \
             patch.object(main, "_WAYBILL_HISTORY", [{"text": "SF123"}]), \
             patch.object(main, "_WAYBILL_LATEST", {"text": "SF123"}), \
             patch.object(main, "load_config", return_value={"eval": {"policy_path": "models/test"}, "voice_omni": {"assistant_name": "小机"}}):
            res = main._handle_omni_tool("get_system_status", {})
            self.assertTrue(res["ok"])
            self.assertEqual(res["waybill_count"], 1)
            self.assertEqual(res["assistant_name"], "小机")

    def test_eval_ui_contains_no_emoji_glyphs(self):
        emoji_re = re.compile(r"[\U0001F000-\U0001FAFF\u2300-\u27BF\uFE0F]")
        root = Path(__file__).resolve().parent.parent
        for rel in ("frontend/pages/eval.html", "frontend/static/js/eval.js"):
            txt = (root / rel).read_text(encoding="utf-8")
            self.assertIsNone(emoji_re.search(txt), f"Unexpected emoji in {rel}")


class OmniVoiceApiRouteTests(unittest.TestCase):
    def test_voice_status_masks_api_key_and_omni_config_preserves_blank_key(self):
        fake_secret = "sk-fake-secret-value-987654321"
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "config.json"
            cfg_file.write_text(json.dumps({
                "voice_omni": {
                    "mode": "omni",
                    "assistant_name": "小机",
                    "voice": "Tina",
                    "api_key": fake_secret,
                }
            }), encoding="utf-8")
            with patch.object(main, "CONFIG_FILE", cfg_file), \
                 patch.object(omni_mod, "list_audio_sources", return_value=[]):
                client = TestClient(main.app)
                st = client.get("/api/voice/status")
                self.assertEqual(st.status_code, 200)
                raw_text = st.text
                self.assertNotIn(fake_secret, raw_text)
                body = st.json()
                self.assertEqual(body["assistant_name"], "小机")
                self.assertTrue(body["omni"]["has_api_key"])
                self.assertTrue(body["omni"]["intent_router_enabled"])
                self.assertEqual(body["omni"]["intent_model"], DEFAULT_INTENT_MODEL)
                self.assertIn("...", body["omni"]["api_key_masked"])

                # Updating voice/name without passing api_key preserves existing key.
                upd = client.post("/api/voice/omni/config", json={"voice": "Chelsie", "api_key": ""})
                self.assertEqual(upd.status_code, 200)
                saved = json.loads(cfg_file.read_text(encoding="utf-8"))
                self.assertEqual(saved["voice_omni"]["voice"], "Chelsie")
                self.assertEqual(saved["voice_omni"]["api_key"], fake_secret)

                # Sending text while disconnected returns 409 cleanly.
                send_res = client.post("/api/voice/omni/text", json={"text": "你好"})
                self.assertEqual(send_res.status_code, 409)


if __name__ == "__main__":
    unittest.main()
