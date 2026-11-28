"""Discover and parse the latest running remote training job."""
from __future__ import annotations

import ast
import math
import re
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

_CACHE_LOCK = threading.Lock()
_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
CACHE_TTL = 3.0
FAILURE_CACHE_TTL = 5.0
_FAILED_UNTIL = 0.0


_DISCOVER_SCRIPT = r"""
running="$(ps -eo cmd= | grep -E 'wall_x/trainer/fsdp_trainer/train_fsdp\.py|tasks/vla/train_lingbotvla\.py' | grep -v grep | head -n 1)"
is_running=0
run_name=""
config_path=""
log_path=""
framework=""
task=""
num_steps=""
if [ -n "$running" ]; then
  is_running=1
  case "$running" in
    *train_fsdp.py*)
      framework="wall-oss-0.5"
      config_path="$(printf '%s\n' "$running" | sed -n 's/.*--config[ =]\([^ ]*\).*/\1/p')"
      run_name="$(basename "$config_path" .yml | sed 's/^config_//')"
      if [ -z "$run_name" ] || [ "$run_name" = "." ]; then run_name="wallx"; fi
      preferred="/home/vla_seeed/wallx_ft_${run_name}.log"
      if [ -f "$preferred" ]; then
        log_path="$preferred"
      else
        log_path="$(ls -1t \
          "/home/vla_seeed/${run_name}.log" \
          "/home/vla_seeed/wallx_${run_name}.log" \
          "/home/vla_seeed/output/${run_name}"/training_log_*.log \
          "/home/vla_seeed/output/wallx_${run_name}"/training_log_*.log \
          2>/dev/null | grep -v '_stderr\.log$' | head -n 1)"
        if [ -z "$log_path" ]; then
          log_path="$(ls -1t /home/vla_seeed/wallx_*.log /home/vla_seeed/output/*/training_log_*.log 2>/dev/null | grep -v '_stderr\.log$' | head -n 1)"
        fi
      fi
      task="Wall-OSS-0.5 微调"
      ;;
    *)
      framework="lingbot-vla"
      config_path="$(printf '%s\n' "$running" | sed -n 's/.*train_lingbotvla\.py[[:space:]]\+\([^[:space:]]*\.ya\?ml\).*/\1/p')"
      run_name="lingbot"
      log_path="$(ls -1t /home/vla_seeed/output/lingbot_*.log /home/vla_seeed/output/seeed_fast_expert.log /home/vla_seeed/workspace/lingbot-vla-v2/log.txt 2>/dev/null | head -n 1)"
      if [ -n "$log_path" ]; then
        run_name="$(basename "$log_path" .log)"
      fi
      task="LingBot-VLA 2.0 动作专家微调"
      if [ -n "$config_path" ]; then
        cfg_full="$config_path"
        case "$cfg_full" in
          /*) : ;;
          *) cfg_full="/home/vla_seeed/workspace/lingbot-vla-v2/$cfg_full" ;;
        esac
        if [ -f "$cfg_full" ]; then
          num_steps="$(sed -n 's/^[[:space:]]*max_steps:[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$cfg_full" | head -n 1)"
          if grep -Eq 'future_(video|depth)_loss_weight:[[:space:]]*0?\.[0-9]*[1-9]' "$cfg_full" 2>/dev/null; then
            task="LingBot-VLA 2.0 联合微调（双世界模型）"
          fi
        fi
      fi
      ;;
  esac
  if [ -n "$config_path" ] && [ -z "$num_steps" ]; then
    cfg_full="$config_path"
    case "$cfg_full" in
      /*) : ;;
      *) cfg_full="/home/vla_seeed/workspace/wall-x/$cfg_full" ;;
    esac
    if [ -f "$cfg_full" ]; then
      num_steps="$(sed -n 's/^[[:space:]]*num_training_steps:[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$cfg_full" | head -n 1)"
    fi
  fi
fi
printf 'RUNNING\t%s\n' "$is_running"
printf 'RUN_NAME\t%s\n' "$run_name"
printf 'CONFIG_PATH\t%s\n' "$config_path"
printf 'LOG_PATH\t%s\n' "$log_path"
printf 'FRAMEWORK\t%s\n' "$framework"
printf 'TASK\t%s\n' "$task"
printf 'NUM_STEPS\t%s\n' "$num_steps"
printf '__LOG__\n'
if [ "$is_running" = 1 ] && [ -n "$log_path" ] && [ -f "$log_path" ]; then
  tail -n 1800 "$log_path"
fi
"""


def _remote_snapshot(host: str) -> tuple[Dict[str, str], List[str]]:
    process = subprocess.run(
        [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
            "-o", "ControlMaster=auto", "-o", "ControlPersist=300",
            "-o", "ControlPath=/tmp/rebot-ssh-%r@%h:%p",
            host, _DISCOVER_SCRIPT,
        ],
        capture_output=True,
        text=True,
        timeout=25,
    )
    if process.returncode != 0:
        raise RuntimeError((process.stderr or process.stdout or "SSH failed").strip())
    header_text, _, log_text = process.stdout.partition("__LOG__\n")
    header: Dict[str, str] = {}
    for line in header_text.splitlines():
        key, separator, value = line.partition("\t")
        if separator:
            header[key.strip()] = value.strip()
    return header, log_text.splitlines()


def _finite(value: Any):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_points(
    lines: List[str],
    num_steps: Optional[int] = None,
) -> tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]], Dict[str, Any]]:
    points: Dict[int, Dict[str, Any]] = {}
    val_points: Dict[int, Dict[str, Any]] = {}
    latest: Dict[str, Any] = {}
    seen_prog_max: Optional[int] = None

    for line in lines:
        prog = re.search(r"Step:\s*(\d+)/(\d+)", line)
        if prog:
            seen_prog_max = int(prog.group(2))

        validation = re.search(
            r"\[Validation\]\s+step\s+(\d+).*?\bval_loss\s+([0-9.eE+-]+)",
            line,
        )
        if validation:
            step = int(validation.group(1))
            value = _finite(validation.group(2))
            if value is not None:
                val_points[step] = {"step": step, "value": value}
                latest["val_step"] = step
                latest["val_loss"] = value
            continue

        wall = re.search(
            r"epoch\s+(\d+)/\s*(\d+)\s*\|\s*iter\s+(\d+)/\s*(\d+)\s*"
            r"\|\s*loss\s*([0-9.eE+-]+).*?"
            r"time_current_backward_step\s+([0-9.]+)s",
            line,
        )
        if wall:
            epoch_index, total_epochs, iteration, iterations, loss, step_time = wall.groups()
            epoch_index = int(epoch_index)
            total_epochs = int(total_epochs)
            iteration = int(iteration)
            iterations = int(iterations)
            loss_value = _finite(loss)
            if loss_value is None:
                continue
            step = epoch_index * iterations + iteration
            max_steps = total_epochs * iterations
            if num_steps:
                max_steps = num_steps
            points[step] = {
                "step": step,
                "value": loss_value,
                "step_time": _finite(step_time),
            }
            latest = {
                "step": step,
                "max_steps": max_steps,
                "epoch": epoch_index + 1,
                "total_epochs": total_epochs,
                "iteration": iteration,
                "iterations_per_epoch": iterations,
                "loss": loss_value,
                "step_time": _finite(step_time),
            }
            continue

        fsdp = re.search(r"\[FSDP Train\] Step (\d+): (\{.*\})", line)
        if fsdp:
            step = int(fsdp.group(1))
            try:
                metrics = ast.literal_eval(fsdp.group(2))
            except (SyntaxError, ValueError):
                metrics = {}
            value = _finite(metrics.get("train_loss", metrics.get("flow_loss")))
            if value is not None:
                points[step] = {"step": step, "value": value, "step_time": None}
            continue

        legacy = re.search(r"Step\s*(\d+)/(\d+),\s*Epoch\s*(\d+)", line)
        if legacy:
            step = int(legacy.group(1))
            steps_per_epoch = int(legacy.group(2))
            epoch = int(legacy.group(3))
            max_steps = num_steps or (int(prog.group(2)) if prog else seen_prog_max) or steps_per_epoch
            loss_match = re.search(r"\bLoss\s*([0-9.eE+-]+)", line)
            loss_value = _finite(loss_match.group(1)) if loss_match else None
            if loss_value is None:
                continue
            time_match = re.search(r"\bStepTime\s*([0-9.eE+-]+)s", line)
            grad_match = re.search(r"\bGradNorm\s*([0-9.eE+-]+)", line)
            vla_match = re.search(r"\bVLA_Loss\s*([0-9.eE+-]+)", line)
            depth_match = re.search(r"\bDepth_Loss\s*([0-9.eE+-]+)", line)
            fut_depth_match = re.search(r"\bFuture_Depth_Loss\s*([0-9.eE+-]+)", line)
            fut_video_match = re.search(r"\bFutureVideo_Loss\s*([0-9.eE+-]+)", line)
            seq_match = re.search(r"\bSeqWise_Loss\s*([0-9.eE+-]+)", line)
            lr_match = re.search(r"\bLR\s*([0-9.eE+-]+)", line)
            exp_lr_match = re.search(r"\bExpert_LR\s*([0-9.eE+-]+)", line)

            vla_loss = _finite(vla_match.group(1)) if vla_match else None
            depth_loss = _finite(depth_match.group(1)) if depth_match else None
            fut_depth_loss = _finite(fut_depth_match.group(1)) if fut_depth_match else None
            fut_video_loss = _finite(fut_video_match.group(1)) if fut_video_match else None
            seqwise_loss = _finite(seq_match.group(1)) if seq_match else None
            step_time = _finite(time_match.group(1)) if time_match else None
            grad_norm = _finite(grad_match.group(1)) if grad_match else None
            lr_val = _finite(lr_match.group(1)) if lr_match else None
            exp_lr_val = _finite(exp_lr_match.group(1)) if exp_lr_match else None
            has_wm = any(v is not None for v in (depth_loss, fut_depth_loss, fut_video_loss))
            eta_seconds = (
                round(max(0, max_steps - step) * step_time)
                if step_time and max_steps > step
                else None
            )

            points[step] = {
                "step": step,
                "value": loss_value,
                "vla_loss": vla_loss,
                "depth_loss": depth_loss,
                "future_depth_loss": fut_depth_loss,
                "future_video_loss": fut_video_loss,
                "seqwise_loss": seqwise_loss,
                "step_time": step_time,
                "grad_norm": grad_norm,
                "lr": lr_val,
                "expert_lr": exp_lr_val,
            }
            latest = {
                "step": step,
                "max_steps": max_steps,
                "steps_per_epoch": steps_per_epoch,
                "epoch": epoch,
                "loss": loss_value,
                "vla_loss": vla_loss,
                "depth_loss": depth_loss,
                "future_depth_loss": fut_depth_loss,
                "future_video_loss": fut_video_loss,
                "seqwise_loss": seqwise_loss,
                "step_time": step_time,
                "grad_norm": grad_norm,
                "lr": lr_val,
                "expert_lr": exp_lr_val,
                "eta_seconds": eta_seconds,
                "has_world_model": has_wm,
            }

    return points, val_points, latest


def get_remote_training_metrics(
    host: str = "root@172.16.221.13",
    log_path: str = "",
    force: bool = False,
) -> Dict[str, Any]:
    """Return the newest running remote training job and its monotonic loss curve."""
    global _FAILED_UNTIL
    now = time.time()
    with _CACHE_LOCK:
        if not force and _CACHE["data"] is not None and now - _CACHE["ts"] < CACHE_TTL:
            return dict(_CACHE["data"])
        if not force and _CACHE["data"] is not None and now < _FAILED_UNTIL:
            return dict(_CACHE["data"])

    try:
        header, lines = _remote_snapshot(host)
    except Exception as exc:
        result = {
            "ok": True,
            "running": False,
            "available": False,
            "server": host.split("@")[-1],
            "task": "远程训练监控",
            "run_name": "",
            "log_path": log_path,
            "latest": {},
            "summary": f"无法读取远端训练状态：{exc}",
            "points": [],
            "val_points": [],
            "ts": round(time.time(), 3),
        }
        with _CACHE_LOCK:
            _CACHE.update(ts=now, data=result)
            _FAILED_UNTIL = now + FAILURE_CACHE_TTL
        return dict(result)

    running = header.get("RUNNING") == "1"
    discovered_log = header.get("LOG_PATH") or log_path
    run_name = header.get("RUN_NAME", "")
    framework = header.get("FRAMEWORK", "")
    task = header.get("TASK", "远程训练")
    num_steps = None
    num_steps_raw = header.get("NUM_STEPS", "")
    if num_steps_raw:
        try:
            num_steps = int(num_steps_raw)
        except ValueError:
            num_steps = None

    if not running:
        result = {
            "ok": True,
            "running": False,
            "available": False,
            "server": host.split("@")[-1],
            "task": task or "远程训练",
            "run_name": run_name,
            "framework": framework,
            "log_path": discovered_log,
            "latest": {},
            "summary": "远端训练当前未运行",
            "points": [],
            "val_points": [],
            "ts": round(time.time(), 3),
        }
        with _CACHE_LOCK:
            _CACHE.update(ts=now, data=result)
            _FAILED_UNTIL = 0.0
        return dict(result)

    points_by_step, val_points_by_step, latest = _parse_points(lines, num_steps)
    points = [points_by_step[step] for step in sorted(points_by_step)]
    val_points = [val_points_by_step[step] for step in sorted(val_points_by_step)]
    values = [point["value"] for point in points]
    if values:
        last_value = values[-1]
        summary = (
            f"{run_name or framework} · 进度 {latest.get('step', 0)}/{latest.get('max_steps', '?')} · "
            f"Loss {last_value:.4f}"
        )
        if latest.get("vla_loss") is not None:
            summary += f" · VLA {latest['vla_loss']:.4f}"
        if latest.get("depth_loss") is not None:
            summary += f" · Depth {latest['depth_loss']:.4f}"
        if latest.get("future_depth_loss") is not None:
            summary += f" · FutDepth {latest['future_depth_loss']:.4f}"
        if latest.get("future_video_loss") is not None:
            summary += f" · FutVideo {latest['future_video_loss']:.4f}"
        if latest.get("step_time") is not None:
            summary += f" · {latest['step_time']:.1f}s/步"
        if latest.get("epoch") and latest.get("total_epochs"):
            summary += f" · epoch {latest['epoch']}/{latest['total_epochs']}"
        if latest.get("val_loss") is not None:
            summary += f" · Val {latest['val_loss']:.4f}"
    else:
        summary = f"{run_name or '远端训练'} 已启动，等待首批 Loss 指标…"

    result = {
        "ok": True,
        "running": True,
        "available": True,
        "server": host.split("@")[-1],
        "task": task,
        "run_name": run_name,
        "framework": framework,
        "has_world_model": bool(latest.get("has_world_model")),
        "config_path": header.get("CONFIG_PATH", ""),
        "run_id": f"{host}:{framework}:{run_name}:{discovered_log}",
        "log_path": discovered_log,
        "latest": latest,
        "summary": summary,
        "points": points,
        "val_points": val_points,
        "ts": round(time.time(), 3),
    }
    with _CACHE_LOCK:
        _CACHE.update(ts=now, data=result)
        _FAILED_UNTIL = 0.0
    return dict(result)
