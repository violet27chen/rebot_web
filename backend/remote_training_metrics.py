"""
远程微调监控与指标提取模块 (Remote Training Metrics Collector)
================================================================
定期或按需通过免密 SSH 获取远端服务器（如 172.16.221.13）上的 LingBot-VLA 2.0
训练进程状态、提取实时 Loss 曲线及各阶段指标，供 Web 前端图表展示。
"""
from __future__ import annotations

import math
import re
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

_CACHE_LOCK = threading.Lock()
_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
CACHE_TTL = 3.0  # 3 秒内存缓存，避免多客户端刷新时瞬时并发产生大量 SSH 连接


def get_remote_training_metrics(
    host: str = "root@172.16.221.13",
    log_path: str = "/home/vla_seeed/output/seeed_fast_expert.log",
    force: bool = False,
) -> Dict[str, Any]:
    """
    通过 SSH 采集远端训练进程和最新 Loss 指标。
    """
    now = time.time()
    with _CACHE_LOCK:
        if not force and _CACHE["data"] is not None and (now - _CACHE["ts"] < CACHE_TTL):
            return dict(_CACHE["data"])

    # 1. 检查远端训练进程是否存活
    is_running = False
    try:
        p_check = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", host,
             "pgrep -f 'tasks/vla/train_lingbotvla.py'"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        is_running = bool(p_check.stdout.strip())
    except Exception:
        is_running = False

    # 2. 读取远端日志尾部指标行
    lines: List[str] = []
    try:
        # 匹配 Step 行
        p_log = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", host,
             f"grep -E 'Step [0-9]+/[0-9]+' {log_path} | tail -n 600"],
            capture_output=True,
            text=True,
            timeout=6,
        )
        if p_log.returncode == 0 and p_log.stdout:
            lines = p_log.stdout.splitlines()
    except Exception:
        lines = []

    # 3. 正则解析所有 Step 与 Loss
    points: List[Dict[str, Any]] = []
    latest: Dict[str, Any] = {}
    seen_steps = set()

    for line in lines:
        m_max = re.search(r'Step:\s*(\d+)/(\d+)', line)
        m_epoch = re.search(r'Step\s*(\d+)/(\d+),\s*Epoch\s*(\d+)', line)
        m_loss = re.search(r'\bLoss\s*([0-9.]+)', line)
        m_vla = re.search(r'\bVLA_Loss\s*([0-9.]+)', line)
        m_time = re.search(r'\bStepTime\s*([0-9.]+)s', line)
        m_grad = re.search(r'\bGradNorm\s*([0-9.]+)', line)

        if m_loss:
            step = int(m_max.group(1)) if m_max else (int(m_epoch.group(1)) if m_epoch else None)
            if step is None:
                continue
            val = float(m_loss.group(1))
            if not math.isfinite(val):
                continue

            max_steps = int(m_max.group(2)) if m_max else None
            epoch = int(m_epoch.group(3)) if m_epoch else 1
            step_time = float(m_time.group(1)) if m_time else None
            vla_loss = float(m_vla.group(1)) if m_vla else None
            grad_norm = float(m_grad.group(1)) if m_grad else None

            if step not in seen_steps:
                seen_steps.add(step)
                points.append({
                    "step": step,
                    "value": val,
                    "vla_loss": vla_loss,
                    "step_time": step_time,
                })

            latest = {
                "step": step,
                "max_steps": max_steps or 1000,
                "epoch": epoch,
                "loss": val,
                "vla_loss": vla_loss,
                "step_time": step_time,
                "grad_norm": grad_norm,
            }

    points.sort(key=lambda p: p["step"])

    vals = [p["value"] for p in points]
    summary = ""
    if vals:
        last_v = vals[-1]
        min_v = min(vals)
        avg_v = sum(vals) / len(vals)
        cur_s = latest.get("step", 0)
        tot_s = latest.get("max_steps", 1000)
        st_str = f" · 单步 {latest['step_time']:.1f}s" if latest.get("step_time") else ""
        summary = (
            f"最新 {last_v:.4f} · 最小 {min_v:.4f} · 平均 {avg_v:.4f} · "
            f"{len(vals)} 点 · 进度 {cur_s}/{tot_s} 步{st_str}"
        )
    else:
        summary = "等待远端微调生成指标…"

    result = {
        "ok": True,
        "running": is_running,
        "server": host.split("@")[-1],
        "task": "LingBot-VLA 2.0 动作专家微调（机械臂分拣）",
        "log_path": log_path,
        "latest": latest,
        "summary": summary,
        "points": points,
        "ts": round(time.time(), 3),
    }

    with _CACHE_LOCK:
        _CACHE["ts"] = now
        _CACHE["data"] = result

    return result
