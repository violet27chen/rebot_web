#!/usr/bin/env python3
"""离线采集：同一批示教帧上，逐帧记录某个 LingBot 模型的 50 步动作块预测。

每个模型单独一个进程（独占显存），输出 npz 供 training_comparison_render.py 对比出图。
只做开环离线推理，不连接机械臂。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, "/media/legion/Data/rebot_models/lingbot_eval_deps")

import numpy as np  # noqa: E402

import lingbot_offline_eval as lo  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--robo-name", default="seeed_zzx")
    p.add_argument("--episode-step", type=int, default=3, help="每隔 N 局取 1 局")
    p.add_argument("--frame-stride", type=int, default=10, help="局内每隔 N 帧取 1 个推理点")
    p.add_argument("--use-length", type=int, default=50)
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    args.output = args.output.resolve()
    official = lo.load_official_module()
    lo.os.chdir(lo.LINGBOT_ROOT)
    norm_path = args.model_path / "seeed_zzx.json"
    PolicyServer = official.load_policy_server("qwen3vl", str(args.model_path))
    t0 = time.time()
    policy = PolicyServer(
        path_to_pi_model=str(args.model_path),
        robot_norm_path=str(norm_path),
        use_length=args.use_length,
        use_bf16=True,
        use_fp32=False,
        chunk_ret=True,
        use_compile=False,
    )
    print(f"model loaded in {time.time() - t0:.1f}s", flush=True)

    source = official.LeRobotDataset(
        args.dataset_root.name,
        root=str(args.dataset_root),
        delta_timestamps={"action": [s / 30.0 for s in range(args.use_length)]},
    )
    dataset = lo.TaskTextDataset(source)
    policy.reset(args.robo_name)
    total_eps = int(source.meta.total_episodes)
    episodes = list(range(0, total_eps, args.episode_step))

    gts, preds, states, ep_ids, frame_ids, ep_lens = [], [], [], [], [], []
    for ep in episodes:
        start, end = lo.episode_bounds(source, ep)
        n = end - start
        for frame in range(start, end - args.use_length + 1, args.frame_stride):
            obs, original = official.prepare_eval_observation(policy, dataset[frame])
            akeys = policy.vla.feature_transform.org_features["actions"]
            skeys = policy.vla.feature_transform.org_features["states"]
            gt = np.concatenate([lo.to_numpy(original[k])[: args.use_length] for k in akeys], axis=-1)
            st = np.concatenate([lo.to_numpy(original[k]).reshape(1, -1) for k in skeys], axis=-1)
            pr = policy.infer(obs)
            pred = np.concatenate([lo.to_numpy(pr[k]) for k in akeys], axis=-1)
            if gt.shape != pred.shape:
                raise ValueError(f"shape mismatch gt={gt.shape} pred={pred.shape}")
            gts.append(gt)
            preds.append(pred)
            states.append(st[0])
            ep_ids.append(ep)
            frame_ids.append(frame - start)
            ep_lens.append(n)
        print(f"episode {ep}: collected {len(gts)} samples so far", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        gt=np.stack(gts).astype(np.float32),
        pred=np.stack(preds).astype(np.float32),
        state=np.stack(states).astype(np.float32),
        episode=np.array(ep_ids),
        frame=np.array(frame_ids),
        ep_len=np.array(ep_lens),
        model=str(args.model_path),
        dataset=str(args.dataset_root),
    )
    print(f"saved {args.output} samples={len(gts)}", flush=True)


if __name__ == "__main__":
    main()
