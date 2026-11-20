#!/usr/bin/env python3
"""Independent Web worker for native Wall-OSS-0.5 offline evaluation."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_DIR = ROOT / "model_trainer" / "wall_oss_05"
if str(EVALUATOR_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATOR_DIR))

from wallx_offline_eval import main as evaluate_wallx


def evaluate(params):
    output_dir = Path(params["result_path"]).with_suffix("")
    output_dir.mkdir(parents=True, exist_ok=True)
    arguments = [
        "--wallx-dir", "/home/legion/wall-x",
        "--checkpoint", params["base_model"],
        "--dataset-root", params["dataset_dir"],
        "--output-dir", str(output_dir),
        "--max-batches", str(params["max_batches"]),
        "--batch-size", str(params["batch_size"]),
        "--train-test-split", str(params["train_test_split"]),
        "--device", "cuda",
        # The KV-cache generation path builds Flash-Attention row indices
        # relative to the action suffix without the prefix-cache offset, which
        # makes the generated action blind to the prompt/image prefix. Use the
        # full-sequence no-cache path so the web UI reports the same numbers as
        # training-forward (verified ~3.3° instead of ~8.6° MAE on overfit xh7).
        "--no-cache-generation",
    ]
    print("[Wall-X 离线评估] " + " ".join(arguments), flush=True)
    evaluate_wallx(arguments)
    report_path = output_dir / "report.json"
    result = json.loads(report_path.read_text(encoding="utf-8"))
    result.update(
        policy_type="wallx",
        model_path=params["base_model"],
        dataset_dir=params["dataset_dir"],
        episodes=params.get("episodes"),
        device=params.get("device", "cuda"),
        note=(
            "Wall-OSS-0.5 原生开环动作误差；使用训练配置的留出剧集，"
            "不连接机械臂，离线误差不等同于真机任务成功率。"
        ),
    )
    destination = Path(params["result_path"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    print("REBOT_MODEL_EVAL_RESULT " + json.dumps(result, ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    try:
        evaluate(json.loads(sys.argv[1]))
    except Exception as exc:
        print("[Wall-X 离线评估失败] " + str(exc), flush=True)
        raise
