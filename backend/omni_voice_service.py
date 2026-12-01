"""Cloud end-to-end realtime voice assistant ("小机") over DashScope Qwen-Omni-Realtime WebSocket."""
from __future__ import annotations

import asyncio
import base64
from collections import deque
import json
import os
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import urllib.request

import numpy as np

from backend.voice_service import _audio_env, list_audio_sources, match_voice_command

DEFAULT_OMNI_WS_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
DEFAULT_OMNI_MODEL = "qwen3.8-omni-flash-realtime"
DEFAULT_OMNI_VOICE = "Tina"
DEFAULT_ASSISTANT_NAME = "小机"
DEFAULT_INTENT_API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
DEFAULT_INTENT_MODEL = "qwen-flash"

VALID_INTENT_TOOLS = frozenset({
    "start_standby",
    "start_push_parcel",
    "abort_current_round",
    "shutdown_standby",
    "get_system_status",
    "none",
})
ACTION_INTENT_TOOLS = frozenset({
    "start_standby",
    "start_push_parcel",
    "abort_current_round",
    "shutdown_standby",
})

OMNI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "start_push_parcel",
        "description": "当用户想让机械臂推快递、把箱子/包裹推走、再来一个、继续分拣或处理下一个包裹时调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "可选任务描述；默认沿用当前配置的任务指令。",
                },
            },
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "abort_current_round",
        "description": "当用户想让机械臂停一下、别动了、暂停、急停或中止当前这一轮动作时调用。",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "shutdown_standby",
        "description": "当用户想收工、下班、休息、不干了、结束演示、让机械臂回去/归零/收起来/卸力失能时调用。",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "start_standby",
        "description": "当用户想热身、开始热身、预热、准备干活、开机待命、起床干活、启动热备或加载机械臂模型时调用。",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "get_system_status",
        "description": "当用户询问机械臂状态、进展、推了几个、用了什么模型或扫了多少快递单号时调用。",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
]


def build_omni_ws_url(ws_url: str = "", model: str = "") -> str:
    """Ensure the realtime WebSocket URL includes `?model=<model>` without duplicating query params."""
    base = str(ws_url or "").strip() or DEFAULT_OMNI_WS_URL
    chosen_model = str(model or "").strip() or DEFAULT_OMNI_MODEL
    parts = urlsplit(base)
    query_items = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "model"]
    query_items.append(("model", chosen_model))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query_items), parts.fragment))


def mask_api_key(key: str) -> str:
    """Return a redacted preview of an API key so raw secrets are never exposed via HTTP."""
    clean = str(key or "").strip()
    if not clean:
        return ""
    if len(clean) <= 8:
        return clean[0] + "***" + clean[-1]
    return f"{clean[:4]}...{clean[-3:]}"


def build_omni_instructions(
    assistant_name: str = DEFAULT_ASSISTANT_NAME,
    custom_instructions: str = "",
) -> str:
    """Build the system instructions defining natural colloquial intent understanding and tool discipline."""
    name = str(assistant_name or "").strip() or DEFAULT_ASSISTANT_NAME
    base = (
        f"你是具身智能双臂快递分拣机械臂助手「{name}」。你擅长理解用户自然口语和真实意图，绝不要求用户说固定话术。\n"
        "硬件与算法系统：Seeed reBot B601-DM 六自由度双臂从臂、多路相机与奥比中光深度相机，"
        "搭载 LingBot-VLA 2.0（6B 视觉-语言-动作大模型）与双世界模型（MoRGBD + DINO-Video）进行闭环推快递与分拣。\n"
        "回复风格：用自然、幽默、亲切且简练的中文口语回答，每次回复控制在 1~2 句话，方便语音播放。\n"
        "自然意图与工具调用准则（容忍口音与同音错词，如“催快递/取快递”指推快递、“少恭/小光”指收工、“小七/小鸡”指你）：\n"
        "1. 只要用户表达想推快递、把箱子/包裹推走、再来一个、继续分拣、处理下一个（如“把这个箱子弄走”“继续吧”“再推一个”），必须立刻调用 start_push_parcel。\n"
        "2. 只要用户表达想停一下、别动了、暂停、等一下、急停、中止当前动作，必须立刻调用 abort_current_round。\n"
        "3. 只要用户表达想收工、下班、休息、不干了、结束了、让机械臂回去/归零/收起来/关掉，必须立刻调用 shutdown_standby。\n"
        "4. 只要用户表达想热身、开始热身、预热、准备干活、启动热备、开机待命、起床干活、加载模型，必须立刻调用 start_standby。\n"
        "5. 只要用户询问机械臂状态、进展、第几轮、用了什么模型或扫了多少单号，必须调用 get_system_status。\n"
        "6. 【最重要规则】：只要判断用户意图对应某个动作，必须先真正调用对应函数工具，绝不能只口头答应“这就开始 / 这就收工休息”而不调用工具。\n"
        "7. 必须严格依据工具返回的真实 JSON 字段播报状态与数量，不编造数字。"
    )
    extra = str(custom_instructions or "").strip()
    return f"{base}\n\n补充设定：{extra}" if extra else base


_PUNCT_STRIP_RE = re.compile(r"[\s，。！？、,.!?;:：；“”\"'‘’（）()\[\]【】\-_]+")
_QUESTION_RE = re.compile(r"[？?]|(吗|呢|要不要|是否|需要我|什么|怎么|为什么)$|需要我.{0,8}吗")
_EXTRA_USER_SHUTDOWN_KW = ("下班", "失能", "卸力")

_USER_PUSH_IMPERATIVE_RE = re.compile(r"(再|继续|重新|马上|帮我|开始)?推.{0,3}(一次|一下|一个|过去|过来|走|快递|包裹|箱子)")
_USER_PUSH_NEGATION_RE = re.compile(r"(别推|不要推|不用推|不推|暂停|停)")

_USER_STANDBY_IMPERATIVE_RE = re.compile(r"(开始|启动|进入|帮我|先|去)?(热身|热备|预热|准备干活|起床干活|上电待命|开机待命)")
_USER_STANDBY_NEGATION_RE = re.compile(r"(别|不要|不用|结束|退出|关闭|停止|取消)")

_ASSISTANT_SHUTDOWN_NEGATION_RE = re.compile(r"(还没收工|未收工|尚未收工|不能收工|未处于热备|没有收工|无法执行收工|不要收工)")
_ASSISTANT_SHUTDOWN_COMMIT_RES = (
    re.compile(r"(这就|马上|立刻|好的|好嘞|我这就|正在|行|好).{0,8}(收工|归零|下班|结束待命|失能|卸力|收起来)"),
    re.compile(r"(双臂|机械臂).{0,4}(归零|收工|失能)"),
)

_ASSISTANT_ABORT_NEGATION_RE = re.compile(r"(没有|无法|未)")
_ASSISTANT_ABORT_COMMIT_RE = re.compile(r"(这就|马上|立刻|已|正在|先).{0,6}(中止|急停|停下来|停止推|返回悬停)")

_ASSISTANT_STANDBY_NEGATION_RE = re.compile(r"(还没|未|无法|失败|已在运行|已经|不要|结束|关闭|退出|完成)")
_ASSISTANT_STANDBY_COMMIT_RE = re.compile(r"(这就|马上|立刻|开始|好嘞|好的|没问题).{0,8}(热身|热备|预热|加载模型|启动待命|进入待命)")

_ASSISTANT_PUSH_NEGATION_RE = re.compile(
    r"(还没开始推|还没推|无法推|不能推|请先启动热备|尚未启动|正在执行|稍等|回悬停|正在回|未处于|先等待|不要推|随时可以|可以开始推|热身完成|请你)"
)
_ASSISTANT_PUSH_COMMIT_RES = (
    re.compile(r"(这就|马上|立刻|现在|好嘞|好的|没问题|行|那我).{0,10}(再|帮你|去|开始|继续)?(推|分拣|移走|弄走)"),
    re.compile(r"(再|帮你|开始|继续|马上|这就).{0,6}(推一次|推一下|推一个|推走|推过去|推过来|推快递|推包裹|推箱子)"),
)
_SENTENCE_CHUNK_RE = re.compile(r"[^。！？!?\n；;]+[。！？!?\n；;]?")


def detect_fallback_tool(user_text: str = "", assistant_text: str = "") -> Optional[str]:
    """Deterministically catch safety/action intents from user imperatives or assistant verbal commitments."""
    raw_user = str(user_text or "").strip()
    user_clean = _PUNCT_STRIP_RE.sub("", raw_user).strip()
    if user_clean and not _QUESTION_RE.search(raw_user):
        cmd = match_voice_command(user_clean)
        if cmd == "shutdown":
            return "shutdown_standby"
        if cmd == "abort_round":
            return "abort_current_round"
        for kw in _EXTRA_USER_SHUTDOWN_KW:
            if kw in user_clean:
                return "shutdown_standby"
        if (
            len(user_clean) <= 14
            and not _USER_STANDBY_NEGATION_RE.search(user_clean)
            and _USER_STANDBY_IMPERATIVE_RE.search(user_clean)
        ):
            return "start_standby"
        if (
            len(user_clean) <= 14
            and not _USER_PUSH_NEGATION_RE.search(user_clean)
            and _USER_PUSH_IMPERATIVE_RE.search(user_clean)
        ):
            return "start_push_parcel"

    raw_asst = str(assistant_text or "").strip()
    if raw_asst:
        for seg in _SENTENCE_CHUNK_RE.findall(raw_asst):
            raw_seg = seg.strip()
            asst_clean = _PUNCT_STRIP_RE.sub("", raw_seg).strip()
            if not asst_clean or _QUESTION_RE.search(raw_seg):
                continue
            if not _ASSISTANT_SHUTDOWN_NEGATION_RE.search(asst_clean):
                if any(pat.search(asst_clean) for pat in _ASSISTANT_SHUTDOWN_COMMIT_RES):
                    return "shutdown_standby"
            if not _ASSISTANT_ABORT_NEGATION_RE.search(asst_clean) and _ASSISTANT_ABORT_COMMIT_RE.search(asst_clean):
                return "abort_current_round"
            if not _ASSISTANT_STANDBY_NEGATION_RE.search(asst_clean) and _ASSISTANT_STANDBY_COMMIT_RE.search(asst_clean):
                return "start_standby"
            if not _ASSISTANT_PUSH_NEGATION_RE.search(asst_clean):
                if any(pat.search(asst_clean) for pat in _ASSISTANT_PUSH_COMMIT_RES):
                    return "start_push_parcel"
    return None


_INTENT_ROUTER_SYSTEM_PROMPT = (
    "你是双臂快递分拣机械臂的语义意图路由器。根据用户口语"
    "（容忍ASR同音错词如“催快递/取快递/退快递/打烂快递”=推快递、“少恭/小光”=收工、“小七/小鸡”=小机）"
    "和当前机械臂状态，输出严格JSON：\n"
    '{"tool":"start_standby|start_push_parcel|abort_current_round|shutdown_standby|get_system_status|none","confidence":0.0}\n'
    "工具含义：\n"
    "- start_standby：用户想开始热身、预热、启动热备待命、准备干活、开机抬臂（如“热身一下”“起来干活”）。\n"
    "- start_push_parcel：用户想让机械臂推一次快递/包裹/箱子、再来一个、继续分拣、把东西移走/弄过去（如“再推一次”“再来一个”“把这个箱子弄走”“催快递”“继续”“下一个”）。\n"
    "- abort_current_round：用户想让机械臂立刻停下来、暂停、别推了、等一下、急停。\n"
    "- shutdown_standby：用户想收工、下班、不干了、休息吧、结束演示、让机械臂归零/收起来/放手/卸力（如“行了不干了，休息吧”“今天先到这吧”“完美收工”“少恭”）。\n"
    "- get_system_status：用户询问机械臂状态、第几轮、用了什么模型、扫了几个快递单号。\n"
    "- none：纯粹闲聊、夸奖、问原理、打招呼、无动作意图（如“你真棒”“你好”“你用的是什么模型”“推快递的原理是什么”）。\n"
    "注意：疑问句问原理或问能不能做，不算执行指令，输出 none（问当前状态/单号数输出 get_system_status）。只输出JSON。"
)


def classify_intent_llm(
    user_text: str,
    *,
    api_key: str,
    standby_state: str = "idle",
    recent_messages: Optional[list[dict[str, Any]]] = None,
    model: str = DEFAULT_INTENT_MODEL,
    api_url: str = DEFAULT_INTENT_API_URL,
    timeout_s: float = 2.5,
) -> dict[str, Any]:
    """Classify natural Mandarin spoken intent via DashScope fast JSON router without local VRAM cost."""
    clean = str(user_text or "").strip()
    key = str(api_key or "").strip()
    if not clean or not key:
        return {"tool": "none", "confidence": 0.0}

    ctx_lines = []
    for m in (recent_messages or [])[-2:]:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
            ctx_lines.append(f"{m.get('name') or m['role']}：{str(m.get('text') or '')[:80]}")
    ctx_block = ("\n最近对话：\n" + "\n".join(ctx_lines)) if ctx_lines else ""

    payload = {
        "model": str(model or "").strip() or DEFAULT_INTENT_MODEL,
        "temperature": 0.0,
        "max_tokens": 60,
        "enable_thinking": False,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _INTENT_ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": f"当前机械臂状态：{standby_state or 'idle'}{ctx_block}\n用户说：{clean}"},
        ],
    }
    req = urllib.request.Request(
        str(api_url or "").strip() or DEFAULT_INTENT_API_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        content = str((((raw.get("choices") or [{}])[0].get("message") or {}).get("content")) or "").strip()
        parsed = json.loads(content)
        tool = str(parsed.get("tool") or "none").strip()
        if tool not in VALID_INTENT_TOOLS:
            tool = "none"
        try:
            conf = float(parsed.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))
        return {"tool": tool, "confidence": conf}
    except Exception as exc:
        return {"tool": "none", "confidence": 0.0, "error": str(exc)}


def build_session_update_payload(
    *,
    voice: str = DEFAULT_OMNI_VOICE,
    instructions: str = "",
    tools: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Construct the verified Qwen-Omni-Realtime `session.update` event payload."""
    return {
        "type": "session.update",
        "session": {
            "modalities": ["text", "audio"],
            "voice": str(voice or "").strip() or DEFAULT_OMNI_VOICE,
            "instructions": str(instructions or "").strip() or build_omni_instructions(),
            "input_audio_format": "pcm",
            "output_audio_format": "pcm",
            "input_audio_transcription": {"model": "qwen3-asr-flash-realtime", "language": "zh"},
            "turn_detection": {
                "type": "server_vad",
                "threshold": 0.45,
                "silence_duration_ms": 650,
                "prefix_padding_ms": 400,
                "create_response": True,
                "interrupt_response": True,
            },
            "tools": list(OMNI_TOOLS if tools is None else tools),
        },
    }


def is_echo_guarded(
    *,
    echo_guard: bool,
    assistant_speaking: bool,
    now: float,
    playing_until: float,
    tail_s: float = 0.35,
) -> bool:
    """Return True while speaker playback is active (or within tail cooldown) and echo guard is enabled."""
    if not echo_guard:
        return False
    return bool(assistant_speaking or now < float(playing_until) + float(tail_s))


class OmniVoiceService:
    """Thread-safe bidirectional WebSocket voice client for 「小机」 with zero GPU VRAM usage."""

    def __init__(
        self,
        *,
        tool_handler: Callable[[str, dict[str, Any]], dict[str, Any]],
        on_log: Optional[Callable[[str, str], None]] = None,
        state_provider: Optional[Callable[[], str]] = None,
    ) -> None:
        self.tool_handler = tool_handler
        self.on_log = on_log
        self.state_provider = state_provider
        self._lock = threading.RLock()

        # Configurable parameters
        self._assistant_name = DEFAULT_ASSISTANT_NAME
        self._ws_url = DEFAULT_OMNI_WS_URL
        self._model = DEFAULT_OMNI_MODEL
        self._voice = DEFAULT_OMNI_VOICE
        self._api_key = ""
        self._custom_instructions = ""
        self._speaker_enabled = True
        self._echo_guard = True
        self._intent_router_enabled = True
        self._intent_model = DEFAULT_INTENT_MODEL
        self._intent_confidence_threshold = 0.75

        # Runtime handles & synchronization
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._main_thread: Optional[threading.Thread] = None
        self._mic_thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws: Any = None
        self._mic_queue: Optional[asyncio.Queue] = None
        self._parec_proc: Optional[subprocess.Popen] = None
        self._paplay_proc: Optional[subprocess.Popen] = None
        self._paplay_lock = threading.Lock()

        # Live telemetry & conversation state
        self._connected = False
        self._connection_state = "disconnected"
        self._listening = False
        self._assistant_speaking = False
        self._user_speaking = False
        self._playing_until = 0.0
        self._source = ""
        self._audio_level = 0
        self._assistant_partial_text = ""
        self._last_user_text = ""
        self._last_assistant_text = ""
        self._last_error = ""
        self._messages: deque[dict[str, Any]] = deque(maxlen=30)
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=15)
        self._recent_tool_results: dict[str, tuple[float, dict[str, Any]]] = {}
        self._turn_called_tools: set[str] = set()
        self._post_tool_reply = False
        self._post_tool_reply_tool = ""

    def _log(self, msg: str, level: str = "info") -> None:
        if self.on_log is not None:
            try:
                self.on_log(msg, level)
            except Exception:
                pass

    def configure(self, cfg: dict[str, Any]) -> None:
        """Update runtime configuration without restarting unless explicitly stopped/started."""
        if not isinstance(cfg, dict):
            return
        with self._lock:
            if "assistant_name" in cfg:
                self._assistant_name = str(cfg.get("assistant_name") or "").strip() or DEFAULT_ASSISTANT_NAME
            if "ws_url" in cfg:
                self._ws_url = str(cfg.get("ws_url") or "").strip() or DEFAULT_OMNI_WS_URL
            if "model" in cfg:
                self._model = str(cfg.get("model") or "").strip() or DEFAULT_OMNI_MODEL
            if "voice" in cfg:
                self._voice = str(cfg.get("voice") or "").strip() or DEFAULT_OMNI_VOICE
            if "api_key" in cfg:
                self._api_key = str(cfg.get("api_key") or "").strip()
            if "instructions" in cfg:
                self._custom_instructions = str(cfg.get("instructions") or "").strip()
            if "speaker_enabled" in cfg:
                self._speaker_enabled = bool(cfg.get("speaker_enabled"))
            if "echo_guard" in cfg:
                self._echo_guard = bool(cfg.get("echo_guard"))
            if "intent_router_enabled" in cfg:
                self._intent_router_enabled = bool(cfg.get("intent_router_enabled"))
            if "intent_model" in cfg:
                self._intent_model = str(cfg.get("intent_model") or "").strip() or DEFAULT_INTENT_MODEL
            if "intent_confidence_threshold" in cfg:
                try:
                    self._intent_confidence_threshold = max(0.0, min(1.0, float(cfg["intent_confidence_threshold"])))
                except (TypeError, ValueError):
                    pass

    def _effective_api_key(self) -> str:
        with self._lock:
            key = self._api_key
        return key or str(os.getenv("DASHSCOPE_API_KEY") or "").strip()

    def _append_message(self, role: str, text: str, *, name: str = "", tool_name: str = "") -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        item: dict[str, Any] = {
            "role": role,
            "name": name or (self._assistant_name if role == "assistant" else role),
            "text": clean,
            "ts": round(time.time(), 3),
        }
        if tool_name:
            item["tool_name"] = tool_name
        with self._lock:
            self._messages.append(item)

    def _terminate_proc(self, proc: Optional[subprocess.Popen]) -> None:
        if proc is None:
            return
        try:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _close_speaker(self) -> None:
        with self._paplay_lock:
            proc = self._paplay_proc
            self._paplay_proc = None
        self._terminate_proc(proc)

    def _write_speaker_pcm(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        with self._lock:
            enabled = self._speaker_enabled
        if not enabled:
            return
        paplay = shutil.which("paplay")
        if not paplay:
            return

        with self._paplay_lock:
            proc = self._paplay_proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                self._terminate_proc(proc)
                try:
                    proc = subprocess.Popen(
                        [
                            paplay,
                            "--raw",
                            "--format=s16le",
                            "--rate=24000",
                            "--channels=1",
                            "--latency-msec=80",
                        ],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        bufsize=0,
                        env=_audio_env(),
                    )
                    self._paplay_proc = proc
                except Exception as exc:
                    self._log(f"[小机语音] 启动扬声器播放失败：{exc}", "warn")
                    return
            try:
                assert proc.stdin is not None
                proc.stdin.write(pcm_bytes)
                proc.stdin.flush()
                now = time.monotonic()
                dur_s = len(pcm_bytes) / 48000.0  # 24kHz * mono * 2 bytes/sample
                with self._lock:
                    self._playing_until = max(now, self._playing_until) + dur_s
            except (BrokenPipeError, OSError):
                self._terminate_proc(proc)
                self._paplay_proc = None

    def start(self, source: str = "") -> dict[str, Any]:
        """Connect to Qwen-Omni-Realtime and begin streaming microphone audio."""
        parec = shutil.which("parec")
        if not parec:
            raise RuntimeError("未找到 parec 音频采集工具（PulseAudio / PipeWire-Pulse）")
        api_key = self._effective_api_key()
        if not api_key:
            raise RuntimeError("未配置阿里云百炼 API Key（voice_omni.api_key 或 DASHSCOPE_API_KEY）")

        source_clean = str(source or "").strip()
        with self._lock:
            if (
                self._main_thread is not None
                and self._main_thread.is_alive()
                and self._source == source_clean
                and self._connection_state in ("connecting", "connected")
            ):
                return self.status()

        self.stop()

        with self._lock:
            self._stop_event.clear()
            self._ready_event.clear()
            self._source = source_clean
            self._connected = False
            self._connection_state = "connecting"
            self._listening = False
            self._assistant_speaking = False
            self._user_speaking = False
            self._playing_until = 0.0
            self._audio_level = 0
            self._assistant_partial_text = ""
            self._last_error = ""
            self._main_thread = threading.Thread(
                target=self._run_loop_thread,
                name="omni-voice-session",
                daemon=True,
            )
            self._main_thread.start()

        # Wait briefly so initial handshake or auth failures surface promptly.
        self._ready_event.wait(timeout=4.0)
        return self.status()

    def stop(self) -> dict[str, Any]:
        """Disconnect cleanly and terminate mic/speaker subprocesses."""
        with self._lock:
            self._stop_event.set()
            loop = self._loop
            ws = self._ws
            parec_proc = self._parec_proc
            main_thread = self._main_thread
            mic_thread = self._mic_thread
            self._parec_proc = None
            self._connected = False
            self._connection_state = "disconnected"
            self._listening = False
            self._assistant_speaking = False
            self._user_speaking = False
            self._audio_level = 0
            self._assistant_partial_text = ""

        if loop is not None and ws is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(ws.close(), loop)
            except Exception:
                pass

        self._terminate_proc(parec_proc)
        self._close_speaker()

        if mic_thread is not None and mic_thread.is_alive():
            mic_thread.join(timeout=1.5)
        if main_thread is not None and main_thread.is_alive():
            main_thread.join(timeout=2.5)

        with self._lock:
            self._loop = None
            self._ws = None
            self._mic_queue = None
            self._mic_thread = None
            self._main_thread = None
        return self.status()

    def send_text(self, text: str) -> dict[str, Any]:
        """Send a user text turn to the active realtime conversation and request an audio/text reply."""
        clean = str(text or "").strip()
        if not clean:
            raise ValueError("消息内容不能为空")
        with self._lock:
            loop = self._loop
            ws = self._ws
            connected = self._connected
            assistant_name = self._assistant_name
        if not connected or loop is None or ws is None or loop.is_closed():
            raise RuntimeError(f"「{assistant_name}」实时语音尚未连接，请先开启「语音对话/监听」")

        async def _send() -> None:
            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": clean}],
                },
            }))
            await ws.send(json.dumps({"type": "response.create"}))

        fut = asyncio.run_coroutine_threadsafe(_send(), loop)
        fut.result(timeout=5.0)
        with self._lock:
            self._last_user_text = clean
            self._turn_called_tools.clear()
            self._post_tool_reply = False
            self._post_tool_reply_tool = ""
        self._append_message("user", clean, name="我")
        fallback_tool = detect_fallback_tool(user_text=clean)
        if fallback_tool:
            asyncio.run_coroutine_threadsafe(
                self._execute_tool_with_dedupe(fallback_tool, {}, source_label="文字兜底"),
                loop,
            )
        else:
            asyncio.run_coroutine_threadsafe(self._run_semantic_intent_router(clean), loop)
        return self.status()

    def announce_system_event(self, prompt_text: str) -> bool:
        """Fire-and-forget a spoken system notification turn without adding a fake user message."""
        clean = str(prompt_text or "").strip()
        if not clean:
            return False
        with self._lock:
            connected = self._connected
            loop = self._loop
            ws = self._ws
            if not connected or loop is None or ws is None or loop.is_closed():
                return False
            self._post_tool_reply = True

        async def _announce() -> None:
            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": clean}],
                },
            }, ensure_ascii=False))
            await ws.send(json.dumps({"type": "response.create"}))

        try:
            fut = asyncio.run_coroutine_threadsafe(_announce(), loop)
        except Exception as exc:
            self._log(f"[小机语音] 系统播报调度失败：{exc}", "warn")
            return False

        def _on_done(f: Any) -> None:
            try:
                exc = f.exception()
                if exc is not None:
                    self._log(f"[小机语音] 系统播报发送失败：{exc}", "warn")
            except Exception:
                pass

        fut.add_done_callback(_on_done)
        return True

    def _run_loop_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        with self._lock:
            self._loop = loop
        try:
            loop.run_until_complete(self._session_supervisor(loop))
        finally:
            try:
                loop.close()
            except Exception:
                pass
            with self._lock:
                self._loop = None
                self._connected = False
                self._listening = False
                if self._stop_event.is_set():
                    self._connection_state = "disconnected"

    def _start_mic_thread(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue) -> None:
        parec = shutil.which("parec")
        if not parec:
            raise RuntimeError("未找到 parec 音频采集工具")
        with self._lock:
            source_clean = self._source
        cmd = [parec, "--format=s16le", "--rate=16000", "--channels=1", "--raw"]
        if source_clean:
            cmd.extend(["--device", source_clean])
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=_audio_env(),
        )
        with self._lock:
            self._parec_proc = proc
            self._listening = True
            self._mic_thread = threading.Thread(
                target=self._mic_capture_loop,
                args=(proc, loop, queue),
                name="omni-mic-capture",
                daemon=True,
            )
            self._mic_thread.start()

    def _stop_mic_thread(self) -> None:
        with self._lock:
            proc = self._parec_proc
            thread = self._mic_thread
            self._parec_proc = None
            self._mic_thread = None
            self._listening = False
            self._audio_level = 0
        self._terminate_proc(proc)
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)

    @staticmethod
    def _enqueue_audio_b64(queue: asyncio.Queue, b64_audio: str) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(b64_audio)
        except asyncio.QueueFull:
            pass

    def _mic_capture_loop(
        self,
        proc: subprocess.Popen,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue,
    ) -> None:
        chunk_bytes = 3200  # 100ms @ 16kHz mono s16le
        stdout = proc.stdout
        try:
            while not self._stop_event.is_set():
                if stdout is None:
                    break
                buf = b""
                while len(buf) < chunk_bytes and not self._stop_event.is_set():
                    piece = stdout.read(chunk_bytes - len(buf))
                    if not piece:
                        break
                    buf += piece
                if not buf:
                    break

                samples_i16 = np.frombuffer(buf, dtype=np.int16)
                if samples_i16.size == 0:
                    continue
                samples_f32 = samples_i16.astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(np.square(samples_f32))))
                level = max(0, min(100, int(round(rms * 420.0))))
                now = time.monotonic()
                with self._lock:
                    self._audio_level = level
                    guarded = is_echo_guarded(
                        echo_guard=self._echo_guard,
                        assistant_speaking=self._assistant_speaking,
                        now=now,
                        playing_until=self._playing_until,
                    )
                if guarded or loop.is_closed():
                    continue
                b64_audio = base64.b64encode(buf).decode("ascii")
                try:
                    loop.call_soon_threadsafe(self._enqueue_audio_b64, queue, b64_audio)
                except RuntimeError:
                    break
        except Exception as exc:
            with self._lock:
                if not self._last_error:
                    self._last_error = f"麦克风采集异常：{exc}"
        finally:
            if not self._stop_event.is_set():
                err_msg = ""
                try:
                    if proc.stderr:
                        err_msg = proc.stderr.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
                with self._lock:
                    self._listening = False
                    self._audio_level = 0
                    if err_msg and not self._last_error:
                        self._last_error = f"麦克风流中断：{err_msg[:200]}"
            self._terminate_proc(proc)

    async def _session_supervisor(self, loop: asyncio.AbstractEventLoop) -> None:
        import websockets

        backoff = 1.5
        while not self._stop_event.is_set():
            with self._lock:
                ws_url = build_omni_ws_url(self._ws_url, self._model)
                voice = self._voice
                assistant_name = self._assistant_name
                instructions = build_omni_instructions(assistant_name, self._custom_instructions)
                self._connection_state = "connecting"
                self._connected = False
            api_key = self._effective_api_key()
            if not api_key:
                with self._lock:
                    self._last_error = "未配置 API Key"
                    self._connection_state = "error"
                self._ready_event.set()
                break

            queue: asyncio.Queue = asyncio.Queue(maxsize=32)
            with self._lock:
                self._mic_queue = queue

            try:
                async with websockets.connect(
                    ws_url,
                    additional_headers={"Authorization": f"Bearer {api_key}"},
                    open_timeout=10,
                    ping_interval=20,
                    ping_timeout=20,
                    max_size=16 * 1024 * 1024,
                ) as ws:
                    with self._lock:
                        self._ws = ws

                    # 1. Wait for session.created then configure session & tools.
                    first_raw = await asyncio.wait_for(ws.recv(), timeout=8.0)
                    first_ev = json.loads(first_raw)
                    if first_ev.get("type") == "error":
                        raise RuntimeError(json.dumps(first_ev, ensure_ascii=False))

                    await ws.send(json.dumps(
                        build_session_update_payload(voice=voice, instructions=instructions, tools=OMNI_TOOLS),
                        ensure_ascii=False,
                    ))

                    # Consume events until session.updated (handling any early errors).
                    deadline = time.monotonic() + 8.0
                    while time.monotonic() < deadline and not self._stop_event.is_set():
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=8.0)
                        ev = json.loads(raw_msg)
                        etype = ev.get("type")
                        if etype == "error":
                            raise RuntimeError(json.dumps(ev.get("error") or ev, ensure_ascii=False))
                        if etype == "session.updated":
                            break

                    self._start_mic_thread(loop, queue)
                    with self._lock:
                        self._connected = True
                        self._connection_state = "connected"
                        self._last_error = ""
                    backoff = 1.5
                    self._ready_event.set()
                    self._log(f"[小机语音] 「{assistant_name}」端到端实时语音已连接（音色：{voice}）", "ok")

                    sender_task = asyncio.create_task(self._ws_sender_loop(ws, queue))
                    receiver_task = asyncio.create_task(self._ws_receiver_loop(ws))
                    done, pending = await asyncio.wait(
                        {sender_task, receiver_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass
                        except Exception:
                            pass
                    for task in done:
                        exc = task.exception()
                        if exc is not None and not self._stop_event.is_set():
                            raise exc

            except Exception as exc:
                msg = str(exc).strip() or exc.__class__.__name__
                is_auth_err = any(code in msg for code in ("401", "403", "Unauthorized", "InvalidApiKey"))
                with self._lock:
                    self._connected = False
                    self._assistant_speaking = False
                    self._user_speaking = False
                    self._last_error = f"「{assistant_name}」连接异常：{msg[:260]}"
                    self._connection_state = "error" if is_auth_err else "reconnecting"
                self._ready_event.set()
                self._log(f"[小机语音] {self._last_error}", "warn")
                if is_auth_err:
                    break
            finally:
                self._stop_mic_thread()
                with self._lock:
                    self._ws = None
                    self._connected = False
                    self._assistant_speaking = False

            if self._stop_event.is_set():
                break
            for _ in range(int(backoff * 10)):
                if self._stop_event.is_set():
                    break
                await asyncio.sleep(0.1)
            backoff = min(5.0, backoff * 1.5)

    async def _ws_sender_loop(self, ws: Any, queue: asyncio.Queue) -> None:
        while not self._stop_event.is_set():
            try:
                b64_audio = await asyncio.wait_for(queue.get(), timeout=0.4)
            except asyncio.TimeoutError:
                continue
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": b64_audio,
            }))

    async def _ws_receiver_loop(self, ws: Any) -> None:
        while not self._stop_event.is_set():
            try:
                raw_msg = await asyncio.wait_for(ws.recv(), timeout=0.6)
            except asyncio.TimeoutError:
                continue
            ev = json.loads(raw_msg)
            await self._handle_event(ws, ev)

    async def _execute_tool_with_dedupe(
        self,
        tool_name: str,
        args: Optional[dict[str, Any]] = None,
        *,
        source_label: str = "model",
        dedupe_s: float = 6.0,
    ) -> dict[str, Any]:
        """Run tool_handler while deduplicating safety/motion calls triggered within `dedupe_s`."""
        clean_name = str(tool_name or "").strip()
        clean_args = dict(args or {})
        now = time.monotonic()

        if clean_name in ("shutdown_standby", "abort_current_round", "start_push_parcel", "start_standby"):
            window = 8.0 if clean_name == "start_standby" else dedupe_s
            with self._lock:
                prev = self._recent_tool_results.get(clean_name)
                if prev is not None and (now - prev[0]) < window:
                    cached = dict(prev[1])
                    cached["deduplicated"] = True
                    self._turn_called_tools.add(clean_name)
                    return cached

        self._log(
            f"[小机工具调用·{source_label}] {clean_name}({json.dumps(clean_args, ensure_ascii=False)})",
            "info",
        )
        try:
            result = await asyncio.to_thread(self.tool_handler, clean_name, clean_args)
        except Exception as exc:
            result = {"ok": False, "error": str(exc)}

        if not isinstance(result, dict):
            result = {"ok": bool(result), "message": str(result)}

        summary = str(result.get("message") or result.get("error") or ("已执行" if result.get("ok") else "执行失败"))
        with self._lock:
            self._turn_called_tools.add(clean_name)
            if result.get("ok"):
                self._recent_tool_results[clean_name] = (time.monotonic(), dict(result))
            self._recent_events.appendleft({
                "action": clean_name,
                "text": summary,
                "ok": bool(result.get("ok")),
                "ts": round(time.time(), 3),
            })
        self._append_message("tool", summary, name="系统动作", tool_name=clean_name)
        return result

    async def _run_semantic_intent_router(self, transcript: str) -> None:
        """Run fast semantic classification in parallel and trigger missed action intents."""
        clean = str(transcript or "").strip()
        if not clean:
            return
        with self._lock:
            enabled = self._intent_router_enabled
            model = self._intent_model
            threshold = self._intent_confidence_threshold
            recent = list(self._messages)[-2:]
        api_key = self._effective_api_key()
        if not enabled or not api_key:
            return

        standby_state = "idle"
        if self.state_provider is not None:
            try:
                standby_state = str(self.state_provider() or "idle")
            except Exception:
                standby_state = "idle"

        res = await asyncio.to_thread(
            classify_intent_llm,
            clean,
            api_key=api_key,
            standby_state=standby_state,
            recent_messages=recent,
            model=model,
        )
        tool = str(res.get("tool") or "none")
        conf = float(res.get("confidence") or 0.0)
        if tool not in ACTION_INTENT_TOOLS or conf < threshold:
            return

        with self._lock:
            if tool in self._turn_called_tools:
                return
        await self._execute_tool_with_dedupe(tool, {}, source_label="语义路由")

    async def _handle_event(self, ws: Any, ev: dict[str, Any]) -> None:
        etype = str(ev.get("type") or "")

        if etype == "error":
            err = ev.get("error") or ev
            msg = err.get("message") if isinstance(err, dict) else str(err)
            with self._lock:
                self._last_error = f"云端事件错误：{str(msg)[:240]}"
            self._log(f"[小机语音] {self._last_error}", "warn")
            return

        if etype == "response.created":
            with self._lock:
                self._turn_called_tools.clear()
            return

        if etype == "input_audio_buffer.speech_started":
            with self._lock:
                self._user_speaking = True
                self._turn_called_tools.clear()
                self._post_tool_reply = False
                self._post_tool_reply_tool = ""
            return

        if etype == "input_audio_buffer.speech_stopped":
            with self._lock:
                self._user_speaking = False
            return

        if etype == "conversation.item.input_audio_transcription.completed":
            transcript = str(ev.get("transcript") or "").strip()
            if transcript:
                with self._lock:
                    self._last_user_text = transcript
                self._append_message("user", transcript, name="我")
                self._log(f"[我 → 小机] {transcript}", "info")
                fallback_tool = detect_fallback_tool(user_text=transcript)
                if fallback_tool:
                    await self._execute_tool_with_dedupe(fallback_tool, {}, source_label="语音兜底")
                elif self._intent_router_enabled:
                    asyncio.create_task(self._run_semantic_intent_router(transcript))
            return

        if etype == "response.audio_transcript.delta":
            delta = str(ev.get("delta") or "")
            if delta:
                with self._lock:
                    self._assistant_partial_text += delta
            return

        if etype == "response.audio_transcript.done":
            transcript = str(ev.get("transcript") or "").strip()
            with self._lock:
                if not transcript:
                    transcript = self._assistant_partial_text.strip()
                self._assistant_partial_text = ""
                if transcript:
                    self._last_assistant_text = transcript
                name = self._assistant_name
                already_called = set(self._turn_called_tools)
                post_tool = self._post_tool_reply
                post_tool_name = self._post_tool_reply_tool
            if transcript:
                self._append_message("assistant", transcript, name=name)
                self._log(f"[{name}] {transcript}", "ok")
                if not post_tool:
                    fallback_tool = detect_fallback_tool(assistant_text=transcript)
                    if fallback_tool and fallback_tool not in already_called and fallback_tool != post_tool_name:
                        await self._execute_tool_with_dedupe(fallback_tool, {}, source_label="语义兜底")
            return

        if etype == "response.audio.delta":
            b64 = ev.get("delta") or ""
            if b64:
                with self._lock:
                    self._assistant_speaking = True
                try:
                    pcm_bytes = base64.b64decode(b64)
                    self._write_speaker_pcm(pcm_bytes)
                except Exception as exc:
                    self._log(f"[小机语音] 音频解码/播放失败：{exc}", "warn")
            return

        if etype in ("response.audio.done", "response.done"):
            with self._lock:
                self._assistant_speaking = False
                if etype == "response.done":
                    self._post_tool_reply = False
                    self._post_tool_reply_tool = ""
            return

        if etype == "response.function_call_arguments.done":
            tool_name = str(ev.get("name") or "").strip()
            call_id = str(ev.get("call_id") or "").strip()
            raw_args = str(ev.get("arguments") or "{}").strip()
            try:
                args = json.loads(raw_args) if raw_args else {}
                if not isinstance(args, dict):
                    args = {}
            except Exception:
                args = {}

            result = await self._execute_tool_with_dedupe(tool_name, args, source_label="model")

            if call_id:
                with self._lock:
                    self._post_tool_reply_tool = tool_name
                await ws.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps(result, ensure_ascii=False),
                    },
                }, ensure_ascii=False))
                await ws.send(json.dumps({"type": "response.create"}))

    def status(self) -> dict[str, Any]:
        """Return a snapshot of connection, audio, and conversation status with API key masked."""
        with self._lock:
            has_key = bool(self._api_key or os.getenv("DASHSCOPE_API_KEY"))
            effective = self._api_key or str(os.getenv("DASHSCOPE_API_KEY") or "").strip()
            return {
                "mode": "omni",
                "assistant_name": self._assistant_name,
                "connected": self._connected,
                "connection_state": self._connection_state,
                "listening": self._listening,
                "speaking": self._assistant_speaking,
                "user_speaking": self._user_speaking,
                "source": self._source,
                "sources": list_audio_sources(),
                "voice": self._voice,
                "model": self._model,
                "ws_url": self._ws_url,
                "has_api_key": has_key,
                "api_key_masked": mask_api_key(effective),
                "speaker_enabled": self._speaker_enabled,
                "echo_guard": self._echo_guard,
                "intent_router_enabled": self._intent_router_enabled,
                "intent_model": self._intent_model,
                "audio_level": self._audio_level,
                "partial_text": self._assistant_partial_text,
                "last_user_text": self._last_user_text,
                "last_assistant_text": self._last_assistant_text,
                "last_final_text": self._last_assistant_text or self._last_user_text,
                "last_error": self._last_error,
                "messages": list(self._messages),
                "recent_events": list(self._recent_events),
            }
