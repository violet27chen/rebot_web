#!/usr/bin/env python3
"""Offline LingBot-VLA 2.0 evaluation over recorded LeRobot episodes."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINGBOT_ROOT = Path("/media/legion/Data/lingbot-vla-v2")
QWEN3VL_PATH = Path("/media/legion/Data/rebot_models/qwen3_vl_base")

for path in (ROOT, LINGBOT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
os.environ.setdefault("QWEN3VL_PATH", str(QWEN3VL_PATH))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--robo-name", default="seeed")
    parser.add_argument(
        "--norm-path",
        type=Path,
        default=LINGBOT_ROOT / "assets/norm_stats/seeed.json",
    )
    parser.add_argument("--traj-ids", type=int, nargs="+", default=[28, 29])
    parser.add_argument("--use-length", type=int, default=20)
    parser.add_argument("--max-infer-time", type=int, default=3)
    parser.add_argument("--denoising-steps", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args(argv)
    if args.use_length < 1 or args.max_infer_time < 1 or args.denoising_steps < 1:
        parser.error("use-length、max-infer-time、denoising-steps 必须为正整数")
    return args


def load_official_module():
    path = LINGBOT_ROOT / "scripts/open_loop_eval.py"
    spec = importlib.util.spec_from_file_location("lingbot_open_loop_eval", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TaskTextDataset:
    """Resolve LeRobot v3 integer task indices to the stored task strings."""

    def __init__(self, dataset):
        self.inner = dataset
        self.meta = dataset.meta
        tasks = dataset.meta.tasks
        if "task" not in tasks.columns:
            tasks = tasks.reset_index().rename(columns={"index": "task"})
        self.task_map = {
            int(row.task_index): str(row.task)
            for row in tasks[["task", "task_index"]].itertuples(index=False)
        }

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, index):
        item = dict(self.inner[index])
        task_index = int(item.get("task_index", item.get("task", -1)))
        if task_index not in self.task_map:
            raise ValueError(f"数据帧缺少有效任务索引：{task_index}")
        item["task"] = self.task_map[task_index]
        return item


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def episode_bounds(dataset, episode):
    rows = dataset.meta.episodes
    if hasattr(rows, "to_pandas"):
        rows = rows.to_pandas()
    row = rows[rows["episode_index"] == episode].iloc[0]
    return int(row["dataset_from_index"]), int(row["dataset_to_index"])


def evaluate(args):
    official = load_official_module()
    os.chdir(LINGBOT_ROOT)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    PolicyServer = official.load_policy_server("qwen3vl", str(args.model_path))
    started = time.time()
    policy = PolicyServer(
        path_to_pi_model=str(args.model_path),
        robot_norm_path=str(args.norm_path),
        use_length=args.use_length,
        use_bf16=not args.fp32,
        use_fp32=args.fp32,
        chunk_ret=True,
        use_compile=False,
    )
    load_s = time.time() - started

    source_dataset = official.LeRobotDataset(
        args.dataset_root.name,
        root=str(args.dataset_root),
        delta_timestamps={
            "action": [step / 30.0 for step in range(args.use_length)],
        },
    )
    dataset = TaskTextDataset(source_dataset)
    policy.reset(args.robo_name)
    action_names = list(source_dataset.meta.features["action"].get("names") or [])
    results = []

    for episode in args.traj_ids:
        start, end = episode_bounds(source_dataset, episode)
        ground_truth, predictions, states = [], [], []
        inference_times = []
        for offset, frame in enumerate(range(start, end, args.use_length)):
            if offset >= args.max_infer_time:
                break
            observation, original = official.prepare_eval_observation(
                policy, dataset[frame]
            )
            action_keys = policy.vla.feature_transform.org_features["actions"]
            state_keys = policy.vla.feature_transform.org_features["states"]
            ground_truth.append(np.concatenate(
                [to_numpy(original[key])[: args.use_length] for key in action_keys],
                axis=-1,
            ))
            states.append(np.concatenate(
                [to_numpy(original[key]).reshape(1, -1) for key in state_keys],
                axis=-1,
            ))
            before = time.perf_counter()
            prediction = policy.infer(observation)
            inference_times.append(time.perf_counter() - before)
            predictions.append(np.concatenate(
                [to_numpy(prediction[key]) for key in action_keys],
                axis=-1,
            ))

        gt = np.concatenate(ground_truth, axis=0)
        pred = np.concatenate(predictions, axis=0)
        state = np.concatenate(states, axis=0)
        if gt.shape != pred.shape:
            raise ValueError(f"动作形状不一致 ground_truth={gt.shape} prediction={pred.shape}")
        difference = pred - gt
        per_joint_mae = np.abs(difference).mean(axis=0)
        per_joint_rmse = np.sqrt(np.square(difference).mean(axis=0))
        item = {
            "episode": episode,
            "frames": int(len(gt)),
            "mae": float(np.abs(difference).mean()),
            "rmse": float(np.sqrt(np.square(difference).mean())),
            "max_error": float(np.abs(difference).max()),
            "mean_inference_s": float(np.mean(inference_times)),
            "per_joint_mae": per_joint_mae.tolist(),
            "per_joint_rmse": per_joint_rmse.tolist(),
        }
        results.append(item)
        official.plot_trajectory_results(
            state_joints_across_time=state,
            gt_action_across_time=gt,
            pred_action_across_time=pred,
            traj_id=episode,
            action_keys=["action"],
            action_horizon=args.use_length,
            save_plot_path=str(output_dir / f"episode_{episode}.png"),
        )
        print(
            f"episode {episode}: frames={item['frames']} MAE={item['mae']:.3f} "
            f"RMSE={item['rmse']:.3f}",
            flush=True,
        )

    report = {
        "policy_type": "lingbotvla",
        "mode": "offline_open_loop",
        "model_path": str(args.model_path),
        "dataset_root": str(args.dataset_root),
        "episodes": args.traj_ids,
        "use_length": args.use_length,
        "max_infer_time": args.max_infer_time,
        "denoising_steps": args.denoising_steps,
        "model_load_s": load_s,
        "action_names": action_names,
        "results": results,
        "mae": float(np.mean([item["mae"] for item in results])),
        "rmse": float(np.mean([item["rmse"] for item in results])),
        "hardware_commands_sent": 0,
        "note": "离线开环动作误差，不连接机械臂，不等同于真机任务成功率。",
        "created_at": time.time(),
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("REBOT_LINGBOT_OFFLINE_RESULT " + json.dumps(report, ensure_ascii=False), flush=True)
    return report


def main(argv=None):
    return evaluate(parse_args(argv))


if __name__ == "__main__":
    main()
