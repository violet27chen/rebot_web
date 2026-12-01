"""Offline CPU Chinese streaming ASR + voice command routing for LingBot-VLA standby demos."""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Callable, Optional

import numpy as np

ASR_MODEL_DIR = Path("/media/legion/Data/rebot_models/asr/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30")
VOICE_TRIGGER_FILE = Path("/tmp/lingbot_voice_trigger.json")
VOICE_STATE_FILE = Path("/tmp/lingbot_voice_state.json")

_PUNCT_RE = re.compile(r"[\s，。！？、,.!?;:：；“”\"'‘’（）()\[\]【】\-_]+")

_SHUTDOWN_KEYWORDS = (
    "收工归零",
    "收工",
    "归零",
    "结束演示",
    "结束待命",
    "退出待命",
    "停止待命",
    "关闭热备",
)
_ABORT_KEYWORDS = (
    "停止推",
    "停下来",
    "别推了",
    "不要推",
    "急停",
    "停止",
    "停下",
    "暂停",
)
_STANDBY_KEYWORDS = (
    "开始热身",
    "启动热身",
    "机械臂热身",
    "热身一下",
    "开始热备",
    "启动热备",
    "开始预热",
    "准备干活",
)
_PUSH_KEYWORDS = (
    "开始推快递",
    "开始推包裹",
    "开始推箱子",
    "推快递",
    "推包裹",
    "推箱子",
    "推一下",
    "推一个",
    "开始分拣",
    "推到左边",
    "向左推",
    "往左推",
    "开始推",
    "开始执行",
)
_PUSH_REGEXES = (
    re.compile(r"推.{0,3}(快递|包裹|箱|左|一下|一个)"),
    re.compile(r"(开始|启动|执行).{0,3}(推|分拣)"),
)


def match_voice_command(text: str) -> Optional[str]:
    """Map normalized Mandarin transcript text to one of {'push', 'abort_round', 'shutdown', 'start_standby'} or None."""
    cleaned = _PUNCT_RE.sub("", str(text or "")).strip()
    if not cleaned:
        return None
    for kw in _SHUTDOWN_KEYWORDS:
        if kw in cleaned:
            return "shutdown"
    for kw in _ABORT_KEYWORDS:
        if kw in cleaned:
            return "abort_round"
    for kw in _STANDBY_KEYWORDS:
        if kw in cleaned:
            return "start_standby"
    for kw in _PUSH_KEYWORDS:
        if kw in cleaned:
            return "push"
    for pattern in _PUSH_REGEXES:
        if pattern.search(cleaned):
            return "push"
    return None


def _audio_env() -> dict[str, str]:
    """Ensure systemd-hosted child processes can reach the desktop user's PipeWire/Pulse socket."""
    env = dict(os.environ)
    uid = os.getuid()
    runtime_dir = env.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"
    if Path(runtime_dir).is_dir():
        env.setdefault("XDG_RUNTIME_DIR", runtime_dir)
        pulse_dir = Path(runtime_dir) / "pulse"
        if pulse_dir.is_dir():
            env.setdefault("PULSE_RUNTIME_PATH", str(pulse_dir))
            native_sock = pulse_dir / "native"
            if native_sock.exists():
                env.setdefault("PULSE_SERVER", f"unix:{native_sock}")
    return env


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _safe_read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


_TRIGGER_WRITE_LOCK = threading.Lock()


def write_voice_trigger(action: str, *, text: str = "", source: str = "voice", task: str = "") -> dict:
    """Atomically write an incrementing trigger event for the warm-standby evaluator."""
    action_clean = str(action or "").strip()
    if action_clean not in ("push", "abort_round", "shutdown"):
        raise ValueError(f"Unsupported voice trigger action: {action!r}")
    with _TRIGGER_WRITE_LOCK:
        prev = _safe_read_json(VOICE_TRIGGER_FILE)
        next_id = int(prev.get("id") or 0) + 1
        payload = {
            "id": next_id,
            "action": action_clean,
            "text": str(text or ""),
            "source": str(source or "voice"),
            "task": str(task or ""),
            "ts": round(time.time(), 3),
        }
        _atomic_write_json(VOICE_TRIGGER_FILE, payload)
        return payload


def read_voice_state() -> dict:
    """Read current standby evaluator state written atomically by lingbot_eval_entry."""
    return _safe_read_json(VOICE_STATE_FILE)


def list_audio_sources() -> list[dict[str, str]]:
    """Discover non-monitor PulseAudio/PipeWire microphone sources."""
    pactl = shutil.which("pactl")
    if not pactl:
        return []
    try:
        proc = subprocess.run(
            [pactl, "list", "short", "sources"],
            capture_output=True,
            text=True,
            timeout=3,
            env=_audio_env(),
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    sources: list[dict[str, str]] = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        name = parts[1].strip()
        if not name or name.endswith(".monitor") or ".monitor" in name:
            continue
        low = name.lower()
        if "orbbec" in low or "depth_sensor" in low:
            label = f"奥比中光相机麦克风 ({name})"
        elif "analog-stereo" in low or "pch" in low or "alc" in low:
            label = f"本机内置/面板麦克风 ({name})"
        else:
            label = name
        sources.append({"id": name, "label": label})
    return sources


def _find_model_files(model_dir: Path) -> Optional[dict[str, Path]]:
    if not model_dir.is_dir():
        return None
    tokens = model_dir / "tokens.txt"
    encoders = sorted(model_dir.glob("*encoder*.onnx"))
    decoders = sorted(model_dir.glob("*decoder*.onnx"))
    joiners = sorted(model_dir.glob("*joiner*.onnx"))
    if not (tokens.is_file() and encoders and decoders and joiners):
        return None
    # Prefer int8 quantized files when multiple variants are present.
    def pick(cands: list[Path]) -> Path:
        for c in cands:
            if "int8" in c.name:
                return c
        return cands[0]

    return {
        "tokens": tokens,
        "encoder": pick(encoders),
        "decoder": pick(decoders),
        "joiner": pick(joiners),
    }


class VoiceControlService:
    """Thread-safe offline CPU Chinese streaming ASR listener backed by sherpa-onnx + parec."""

    COOLDOWNS_S = {
        "push": 3.0,
        "abort_round": 1.5,
        "shutdown": 2.0,
        "start_standby": 8.0,
    }

    def __init__(
        self,
        *,
        model_dir: Path = ASR_MODEL_DIR,
        on_command: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.on_command = on_command
        self._lock = threading.RLock()
        self._recognizer = None
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._stop_event = threading.Event()
        self._listening = False
        self._source = ""
        self._partial_text = ""
        self._last_final_text = ""
        self._last_error = ""
        self._audio_level = 0
        self._last_action_at: dict[str, float] = {}
        self._recent_events: deque[dict] = deque(maxlen=12)

    def model_files(self) -> Optional[dict[str, Path]]:
        return _find_model_files(self.model_dir)

    def _ensure_recognizer(self):
        with self._lock:
            if self._recognizer is not None:
                return self._recognizer
            files = self.model_files()
            if not files:
                raise RuntimeError(f"离线中文语音模型未就绪：{self.model_dir}")
            import sherpa_onnx

            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(files["tokens"]),
                encoder=str(files["encoder"]),
                decoder=str(files["decoder"]),
                joiner=str(files["joiner"]),
                num_threads=2,
                sample_rate=16000,
                feature_dim=80,
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=1.2,
                rule2_min_trailing_silence=0.6,
                rule3_min_utterance_length=12.0,
                decoding_method="greedy_search",
                provider="cpu",
            )
            return self._recognizer

    def _maybe_dispatch(self, text: str, recognizer, stream) -> bool:
        action = match_voice_command(text)
        if not action:
            return False
        now = time.monotonic()
        cooldown = float(self.COOLDOWNS_S.get(action, 2.0))
        with self._lock:
            last = self._last_action_at.get(action, -1e9)
            if now - last < cooldown:
                return False
            self._last_action_at[action] = now
            self._last_final_text = text.strip()
            self._partial_text = ""
            self._recent_events.appendleft({
                "action": action,
                "text": text.strip(),
                "ts": round(time.time(), 3),
            })
        recognizer.reset(stream)
        if self.on_command is not None:
            try:
                self.on_command(action, text.strip())
            except Exception:
                pass
        return True

    def start_listening(self, source: str = "") -> dict:
        parec = shutil.which("parec")
        if not parec:
            raise RuntimeError("未找到 parec 音频采集工具（PulseAudio / PipeWire-Pulse）")
        source_clean = str(source or "").strip()
        with self._lock:
            if self._listening and self._source == source_clean and self._thread and self._thread.is_alive():
                return self.status()
        # Load recognizer outside lock/before spawning audio thread so errors raise synchronously.
        recognizer = self._ensure_recognizer()
        self.stop_listening()

        cmd = [parec, "--format=s16le", "--rate=16000", "--channels=1", "--raw"]
        if source_clean:
            cmd.extend(["--device", source_clean])

        with self._lock:
            self._stop_event.clear()
            self._source = source_clean
            self._partial_text = ""
            self._last_error = ""
            self._audio_level = 0
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    env=_audio_env(),
                )
            except Exception as exc:
                self._last_error = f"启动麦克风采集失败：{exc}"
                raise RuntimeError(self._last_error) from exc
            self._listening = True
            self._thread = threading.Thread(
                target=self._listen_loop,
                args=(recognizer, self._proc),
                name="voice-asr-listener",
                daemon=True,
            )
            self._thread.start()
            return self.status()

    def stop_listening(self) -> dict:
        with self._lock:
            self._stop_event.set()
            proc = self._proc
            thread = self._thread
            self._proc = None
            self._listening = False
            self._audio_level = 0
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            self._thread = None
        return self.status()

    def _listen_loop(self, recognizer, proc: subprocess.Popen) -> None:
        stream = recognizer.create_stream()
        chunk_bytes = 3200  # 100ms @ 16kHz mono int16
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
                with self._lock:
                    self._audio_level = level

                stream.accept_waveform(16000, samples_f32)
                while recognizer.is_ready(stream):
                    recognizer.decode_stream(stream)
                raw_text = str(recognizer.get_result(stream) or "").strip()
                if raw_text:
                    with self._lock:
                        self._partial_text = raw_text
                    if self._maybe_dispatch(raw_text, recognizer, stream):
                        continue
                if recognizer.is_endpoint(stream):
                    if raw_text:
                        with self._lock:
                            self._last_final_text = raw_text
                            self._partial_text = ""
                        self._maybe_dispatch(raw_text, recognizer, stream)
                    else:
                        with self._lock:
                            self._partial_text = ""
                    recognizer.reset(stream)
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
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
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass

    def status(self) -> dict:
        with self._lock:
            return {
                "listening": self._listening,
                "source": self._source,
                "sources": list_audio_sources(),
                "model_ready": self.model_files() is not None,
                "model_dir": str(self.model_dir),
                "recognizer_loaded": self._recognizer is not None,
                "partial_text": self._partial_text,
                "last_final_text": self._last_final_text,
                "audio_level": self._audio_level,
                "last_error": self._last_error,
                "recent_events": list(self._recent_events),
            }
