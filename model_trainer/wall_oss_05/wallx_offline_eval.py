#!/usr/bin/env python3
"""Offline open-loop evaluation for a deployed Wall-X checkpoint.

The evaluator reads recorded LeRobot episodes and never imports a robot or
camera controller. It evaluates the checkpoint with the inference machine's
local dataset and processor files, then writes a JSON report and plots.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
import logging
import os
import socket
import sys
import time
from pathlib import Path


REAL_ACTION_DIM = 14
CAMERA_ALIASES = {
    "observation.images.left_depth": "observation.images.left_深度相机",
    "observation.images.left_left": "observation.images.left_左",
    "observation.images.left_right": "observation.images.left_右",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wallx-dir", type=Path, default=Path("/home/legion/wall-x"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-batches", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--train-test-split", type=float, default=0.95)
    parser.add_argument(
        "--overfit-episode",
        type=int,
        default=None,
        help="可选：仅评估指定回合，并让 train/val 使用同一条轨迹以检查拟合",
    )
    parser.add_argument(
        "--inference-timesteps",
        type=int,
        default=0,
        help="Flow 去噪步数；0 表示使用检查点模型配置",
    )
    parser.add_argument(
        "--no-cache-generation",
        action="store_true",
        help="逐样本使用完整序列生成，绕开当前错误的 Flash-Attention KV-cache mask",
    )
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    return parser.parse_args(argv)


def free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def local_camera_mapping(config, dataset_root: Path) -> dict[str, str]:
    """Map model camera names to the equivalent keys in the local dataset."""
    info = json.loads((dataset_root / "meta/info.json").read_text(encoding="utf-8"))
    features = set(info.get("features") or {})
    configured = dict(config.data.key_mappings["camera"])
    if set(configured).issubset(features):
        return configured

    aliases = {
        model_key: CAMERA_ALIASES.get(model_key, model_key)
        for model_key in configured
    }
    missing = {
        model_key: local_key
        for model_key, local_key in aliases.items()
        if local_key not in features
    }
    if missing:
        raise ValueError(
            "本地数据缺少 Wall-X 所需相机键："
            + json.dumps(missing, ensure_ascii=False)
        )
    return {local_key: configured[model_key] for model_key, local_key in aliases.items()}


def initialize_runtime(args):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("WALLX_INIT_DEVICE", "cpu")
    os.environ.setdefault("WALLX_VISION_ATTN_IMPLEMENTATION", "flash_attention_2")
    os.environ.setdefault("ENABLE_FAST_PREPROCESS", "false")
    os.environ["LOCAL_RANK"] = "0"
    os.environ["LOCAL_WORLD_SIZE"] = "1"
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(free_tcp_port()))

    import numpy as np
    import torch
    import torch.distributed as dist
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from wall_x.config.loader import load_config
    from wall_x.data.backends.lerobot.build import load_lerobot_normalizers
    from wall_x.trainer.adapters import ADAPTER_REGISTRY
    from wall_x.trainer.fsdp_trainer import checkpoint_io

    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=0, world_size=1)
    torch.manual_seed(0)
    np.random.seed(0)
    return {
        "np": np,
        "torch": torch,
        "plt": plt,
        "load_config": load_config,
        "load_lerobot_normalizers": load_lerobot_normalizers,
        "ADAPTER_REGISTRY": ADAPTER_REGISTRY,
        "checkpoint_io": checkpoint_io,
    }


def main(argv=None):
    args = parse_args(argv)
    checkpoint = args.checkpoint.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()
    wallx_dir = args.wallx_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(checkpoint / "model.safetensors")
    if not (dataset_root / "meta/info.json").is_file():
        raise FileNotFoundError(dataset_root / "meta/info.json")
    if not (wallx_dir / "wall_x").is_dir():
        raise FileNotFoundError(wallx_dir)
    if args.max_batches < 1 or args.batch_size < 1:
        raise ValueError("max-batches 和 batch-size 必须为正整数")
    if not 0 < args.train_test_split < 1:
        raise ValueError("train-test-split 必须在 0 到 1 之间")

    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "eval.log", encoding="utf-8"),
        ],
    )
    log = logging.getLogger("wallx-offline-eval")
    if str(wallx_dir) not in sys.path:
        sys.path.insert(0, str(wallx_dir))

    runtime = initialize_runtime(args)
    np = runtime["np"]
    torch = runtime["torch"]
    plt = runtime["plt"]
    config = runtime["load_config"](checkpoint / "config.yml")

    # Resolve all training-time paths to this inference device without altering
    # the delivered checkpoint.
    config.model.config_path = str(checkpoint / "config.json")
    config.model.processor_path = str(checkpoint)
    config.model.pretrained_path = str(checkpoint)
    config.data.norm_stats_path = str(checkpoint / "norm_stats.json")
    source_dataset_config = config.data.lerobot_config or {}
    checkpoint_validation = source_dataset_config.get("validation_episodes")
    split_ratio = args.train_test_split
    config.data.lerobot_config = {
        # Normalizer modules use repo_id as a PyTorch module name. Keep the
        # logical name free of dots while retaining the real local root.
        "repo_id": "local_" + dataset_root.name.replace(".", "_"),
        "root": str(dataset_root),
    }
    if args.overfit_episode is not None:
        if args.overfit_episode < 0:
            raise ValueError("overfit-episode 必须为非负整数")
        config.data.lerobot_config["episodes"] = [args.overfit_episode]
        config.data.lerobot_config["overfit_single_episode"] = True
        config.data.lerobot_config["overfit_episode"] = args.overfit_episode
        raw_yaml = getattr(config, "_raw_yaml", None)
        if isinstance(raw_yaml, dict):
            raw_data = raw_yaml.setdefault("data", {})
            raw_data["overfit_single_episode"] = True
            raw_data["overfit_episode"] = args.overfit_episode
        expected_episodes = [args.overfit_episode]
    else:
        episode_count = json.loads((dataset_root / "meta/info.json").read_text())["total_episodes"]
        if checkpoint_validation is None:
            expected_episodes = list(range(int(episode_count * split_ratio), episode_count))
        else:
            scope = source_dataset_config.get("episodes") or list(range(episode_count))
            if (
                not checkpoint_validation
                or len(set(checkpoint_validation)) != len(checkpoint_validation)
                or not set(checkpoint_validation).issubset(scope)
                or not set(scope).issubset(range(episode_count))
            ):
                raise ValueError("检查点的验证回合与本地数据集不匹配")
            expected_episodes = sorted(checkpoint_validation)
            heldout = set(expected_episodes)
            training_episodes = sorted(set(scope) - heldout)
            if not training_episodes:
                raise ValueError("检查点的验证回合划分没有剩余训练回合")
            config.data.lerobot_config["episodes"] = training_episodes + expected_episodes
            split_ratio = len(training_episodes) / len(config.data.lerobot_config["episodes"])
            if int(len(config.data.lerobot_config["episodes"]) * split_ratio) != len(training_episodes):
                split_ratio = (len(training_episodes) + 0.5) / len(config.data.lerobot_config["episodes"])
    config.data.key_mappings["camera"] = local_camera_mapping(config, dataset_root)
    config.data.train_test_split = split_ratio
    config.data.num_workers = 0
    config.hyperparams.batch_size_per_gpu = args.batch_size

    log.info("loading config and model from %s", checkpoint)
    adapter = runtime["ADAPTER_REGISTRY"][config.model_type](
        cfg=config, logger=log, model_type=config.model_type
    )
    normalizer_action, normalizer_propri, _, _ = (
        runtime["load_lerobot_normalizers"](config)
    )
    adapter.normalizer_action = normalizer_action
    adapter.normalizer_propri = normalizer_propri
    processor_data = adapter.load_processor(None)
    processor = processor_data["processor"]
    tokenizer_mixin = processor_data.get("tokenizer_mixin")
    model_config = adapter.build_model_config()
    model = adapter.create_model(processor, tokenizer_mixin, model_config)
    runtime["checkpoint_io"].load_weights(
        model=model,
        resume_config={"ckpt": str(checkpoint / "model.safetensors")},
        model_class=None,
        log_fn=log.info,
    )
    if hasattr(model, "set_normalizer"):
        model.set_normalizer(normalizer_action, normalizer_propri)
    model = model.to(torch.bfloat16).cuda().eval()
    log.info("model ready on CUDA")

    dataset, _, _ = adapter.load_dataset(
        adapter._build_processor_dict(),
        processor,
        0,
        1,
        model_config=model_config,
        tokenizer_mixin=tokenizer_mixin,
        normalizer_action=adapter.normalizer_action,
        normalizer_propri=adapter.normalizer_propri,
    )
    val_loader = dataset.get_val_dataloader()
    if val_loader is None:
        raise ValueError("数据配置没有生成验证集")
    validation_dataset = val_loader.dataset._dataset
    actual_episodes = getattr(validation_dataset, "episodes", None)
    if actual_episodes is None or list(actual_episodes) != expected_episodes:
        raise ValueError(
            f"验证回合与指定划分不一致：预期 {expected_episodes}，实际 {actual_episodes}。"
            "请使用按完整回合划分的 Wall-X 加载器。"
        )
    camera_slots = config.data.key_mappings["camera"]
    sample = validation_dataset[0]
    views, *_ = val_loader.dataset._vision_preprocess(sample)
    if len(views) != len(camera_slots):
        raise ValueError("送入模型的图像数量与相机槽位不一致")
    single_view = copy(val_loader.dataset)
    for image, (key, slot) in zip(views, camera_slots.items()):
        single_view._cam_key_mapping = {key: slot}
        try:
            reference, *_ = single_view._vision_preprocess(sample)
        except KeyError as error:
            raise ValueError("Wall-X 图像加载仍按数据集元数据排序，请同步相机顺序修复") from error
        if not np.array_equal(np.asarray(image), np.asarray(reference[0])):
            raise ValueError(f"Wall-X 验证样本的相机图像与提示词槽位不一致：{slot}")
    action_dim = int(model.action_preprocessor.action_dim)
    horizon = int(config.task.action_horizon_flow)
    log.info(
        "validation batches=%d action_dim=%d horizon=%d dataset=%s",
        len(val_loader),
        action_dim,
        horizon,
        dataset_root,
    )
    log.info("verified validation episodes: %s", expected_episodes)
    log.info("verified camera slots: %s", list(camera_slots.values()))

    total_abs = 0.0
    total_sq = 0.0
    total_values = 0
    max_error = 0.0
    joint_abs = np.zeros(REAL_ACTION_DIM, dtype=np.float64)
    joint_sq = np.zeros(REAL_ACTION_DIM, dtype=np.float64)
    inference_times = []
    batches = []
    pred_min, pred_max = float("inf"), float("-inf")
    gt_min, gt_max = float("inf"), float("-inf")
    all_predictions = []
    all_targets = []

    with torch.inference_mode():
        for batch_index, batch in enumerate(val_loader):
            if batch_index >= args.max_batches:
                break
            batch = {
                key: (
                    value.cuda().to(torch.bfloat16)
                    if torch.is_tensor(value) and value.is_floating_point()
                    else (value.cuda() if torch.is_tensor(value) else value)
                )
                for key, value in batch.items()
            }
            started = time.perf_counter()
            generation_kwargs = (
                {"num_inference_timesteps": args.inference_timesteps}
                if args.inference_timesteps > 0
                else {}
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if args.no_cache_generation:
                    predictions = []
                    targets = []
                    batch_size = next(
                        value.shape[0]
                        for value in batch.values()
                        if torch.is_tensor(value) and value.shape
                    )
                    for sample_index in range(batch_size):
                        sample_batch = {
                            key: (
                                value[sample_index : sample_index + 1]
                                if torch.is_tensor(value)
                                and value.shape
                                and value.shape[0] == batch_size
                                else (
                                    [value[sample_index]]
                                    if isinstance(value, list)
                                    and len(value) == batch_size
                                    else value
                                )
                            )
                            for key, value in batch.items()
                        }
                        sample_output = model.generate_flow_action_no_cache(
                            action_horizon=horizon,
                            action_dim=action_dim,
                            **generation_kwargs,
                            **sample_batch,
                        )
                        predictions.append(sample_output["predict_action"])
                        targets.append(sample_output["gt_action"])
                    output = {
                        "predict_action": torch.cat(predictions, dim=0),
                        "gt_action": torch.cat(targets, dim=0),
                    }
                else:
                    output = model.generate_flow_action(
                        action_horizon=horizon,
                        action_dim=action_dim,
                        **generation_kwargs,
                        **batch,
                    )
            torch.cuda.synchronize()
            inference_times.append(time.perf_counter() - started)

            prediction = output["predict_action"]
            target = output["gt_action"]
            prediction = (
                prediction.detach().float().cpu().numpy()
                if torch.is_tensor(prediction)
                else np.asarray(prediction)
            )
            target = (
                target.detach().float().cpu().numpy()
                if torch.is_tensor(target)
                else np.asarray(target)
            )
            if prediction.ndim == 4:
                prediction = prediction[:, 0]
            if target.ndim == 4:
                target = target[:, 0]
            if prediction.ndim != 3 or target.ndim != 3:
                raise ValueError(
                    f"动作形状错误 prediction={prediction.shape} target={target.shape}"
                )

            prediction = prediction[..., :REAL_ACTION_DIM]
            target = target[..., :REAL_ACTION_DIM]
            flat_prediction = prediction.reshape(-1, REAL_ACTION_DIM)
            flat_target = target.reshape(-1, REAL_ACTION_DIM)
            count = min(len(flat_prediction), len(flat_target))
            flat_prediction = flat_prediction[:count]
            flat_target = flat_target[:count]
            all_predictions.append(flat_prediction.copy())
            all_targets.append(flat_target.copy())
            difference = flat_prediction - flat_target
            absolute = np.abs(difference)
            total_abs += float(absolute.sum())
            total_sq += float(np.square(difference).sum())
            total_values += int(difference.size)
            max_error = max(max_error, float(absolute.max()))
            joint_abs += absolute.sum(axis=0, dtype=np.float64)
            joint_sq += np.square(difference).sum(axis=0, dtype=np.float64)
            pred_min = min(pred_min, float(flat_prediction.min()))
            pred_max = max(pred_max, float(flat_prediction.max()))
            gt_min = min(gt_min, float(flat_target.min()))
            gt_max = max(gt_max, float(flat_target.max()))

            batch_mae = float(absolute.mean())
            batches.append(
                {
                    "batch": batch_index,
                    "prediction_shape": list(prediction.shape),
                    "target_shape": list(target.shape),
                    "mae_deg": batch_mae,
                    "inference_s": inference_times[-1],
                }
            )
            log.info(
                "batch %d MAE=%.3f pred=[%.1f, %.1f] gt=[%.1f, %.1f]",
                batch_index,
                batch_mae,
                flat_prediction.min(),
                flat_prediction.max(),
                flat_target.min(),
                flat_target.max(),
            )

            if batch_index < 3:
                figure, axes = plt.subplots(4, 4, figsize=(16, 9), squeeze=False)
                for joint in range(REAL_ACTION_DIM):
                    axis = axes[joint // 4][joint % 4]
                    axis.plot(flat_target[:horizon, joint], "o-", ms=3, label="gt")
                    axis.plot(flat_prediction[:horizon, joint], "s-", ms=3, label="pred")
                    axis.set_title(f"Action {joint}")
                    axis.legend(fontsize=7)
                figure.tight_layout()
                figure.savefig(output_dir / f"wallx_open_b{batch_index}.png")
                plt.close(figure)

    if total_values == 0:
        raise ValueError("验证集没有可评估动作")
    action_names = json.loads(
        (dataset_root / "meta/info.json").read_text(encoding="utf-8")
    )["features"]["action"].get("names")
    report = {
        "mode": "offline_open_loop",
        "policy_type": "wallx",
        "model": str(checkpoint),
        "model_path": str(checkpoint),
        "dataset_root": str(dataset_root),
        "split": {
            "train_test_split": split_ratio,
            "validation_episodes": expected_episodes,
        },
        "camera_slots": camera_slots,
        "observation_windows": sum(item["prediction_shape"][0] for item in batches),
        "samples": total_values // REAL_ACTION_DIM,
        "action_values": total_values,
        "real_action_dim": REAL_ACTION_DIM,
        "action_horizon": horizon,
        "mae_deg": total_abs / total_values,
        "rmse_deg": (total_sq / total_values) ** 0.5,
        "max_error_deg": max_error,
        "mae": total_abs / total_values,
        "rmse": (total_sq / total_values) ** 0.5,
        "max_error": max_error,
        "inference_ms": float(np.mean(inference_times)) * 1000.0,
        "generation_mode": "no_cache" if args.no_cache_generation else "cache",
        "action_names": action_names,
        "per_joint_mae": (joint_abs / (total_values / REAL_ACTION_DIM)).tolist(),
        "per_joint_rmse": [
            float(value**0.5)
            for value in (joint_sq / (total_values / REAL_ACTION_DIM)).tolist()
        ],
        "per_joint_mae_deg": (joint_abs / (total_values / REAL_ACTION_DIM)).tolist(),
        "per_joint_rmse_deg": (
            joint_sq / (total_values / REAL_ACTION_DIM)
        ).tolist(),
        "prediction_range_deg": [pred_min, pred_max],
        "target_range_deg": [gt_min, gt_max],
        "mean_inference_s": float(np.mean(inference_times)),
        "max_inference_s": float(np.max(inference_times)),
        "batches": batches,
        "hardware_commands_sent": 0,
        "note": (
            "开环动作误差使用模型输出与同一观测下的示教目标计算；"
            "不等同于真机任务成功率。Camera keys were mapped explicitly "
            "to the local LeRobot dataset aliases."
        ),
        "created_at": time.time(),
    }
    report["per_joint_rmse_deg"] = [
        value**0.5 for value in report["per_joint_rmse_deg"]
    ]
    np.savez(
        output_dir / "preds.npz",
        pred=np.concatenate(all_predictions, axis=0),
        gt=np.concatenate(all_targets, axis=0),
    )
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log.info(
        "DONE samples=%d MAE=%.3f RMSE=%.3f mean_inference=%.3fs",
        report["samples"],
        report["mae_deg"],
        report["rmse_deg"],
        report["mean_inference_s"],
    )
    print("WALLX_OFFLINE_EVAL_RESULT " + json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as error:
        print(f"Wall-X 离线评估失败：{error}", file=sys.stderr)
        raise SystemExit(1)
