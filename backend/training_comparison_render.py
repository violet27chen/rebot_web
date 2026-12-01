#!/usr/bin/env python3
"""训练对比报表：旧版纯监督基线 vs 强化优化版 V6。

数据全部来自真实文件：
  - 远端训练日志（loss 曲线）
  - training_comparison_collect.py 产出的两个模型在同一批示教帧上的离线预测
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "outputs" / "training_report" / "raw"
OUT = ROOT / "outputs" / "training_report"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

ARM_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]  # 去掉两个夹爪
HOLD_DEG, KEY_DEG = 4.0, 15.0  # 动作块内关节位移阈值（度）

C_OLD, C_NEW, C_MEAN = "#8b95a5", "#0f766e", "#c2410c"
C_INK, C_SUB, C_LINE = "#0f172a", "#475569", "#dbe3ee"

TIERS = [
    ("right", "右臂主导（压住推件）"),
    ("left", "左臂主导（接力推件）"),
    ("both", "双臂同时动作"),
]
LEFT_IDX = [0, 1, 2, 3, 4, 5]
RIGHT_IDX = [7, 8, 9, 10, 11, 12]


def parse_loss(log: Path):
    steps, vla = [], []
    text = log.read_text(errors="ignore").replace("\r", "\n")
    for m in re.finditer(r"Step (\d+)/\d+, Epoch \d+, Loss ([\d.]+), VLA_Loss ([\d.]+)", text):
        steps.append(int(m.group(1)))
        vla.append(float(m.group(3)))
    return np.array(steps), np.array(vla)


def smooth(y, k=40):
    if len(y) < k:
        return y
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def tier_of(gt):
    dl = np.abs(gt[:, -1, LEFT_IDX] - gt[:, 0, LEFT_IDX]).mean(axis=1)
    dr = np.abs(gt[:, -1, RIGHT_IDX] - gt[:, 0, RIGHT_IDX]).mean(axis=1)
    tier = np.where(dr > 1.5 * dl, 0, np.where(dl > 1.5 * dr, 1, 2))
    return tier, dl + dr


def analyse(old, new, global_mean):
    gt = old["gt"]
    assert gt.shape == new["gt"].shape and np.allclose(gt, new["gt"]), "两个模型的评测帧不一致"
    tier, _ = tier_of(gt)
    state = old["state"]

    def mae(pred, idx):
        return float(np.abs(pred[idx] - gt[idx])[:, :, ARM_IDX].mean())

    def amp(pred, idx):
        d_pred = np.abs(pred[idx][:, -1, ARM_IDX] - pred[idx][:, 0, ARM_IDX]).mean()
        d_gt = np.abs(gt[idx][:, -1, ARM_IDX] - gt[idx][:, 0, ARM_IDX]).mean()
        return float(d_pred / max(d_gt, 1e-6))

    mean_pred = np.broadcast_to(global_mean, gt.shape)
    hold_pred = np.broadcast_to(state[:, None, :], gt.shape)
    res = {"n_samples": int(len(gt)), "episodes": sorted(set(old["episode"].tolist())), "tiers": {}}
    allidx = np.arange(len(gt))
    for ti, (key, label) in enumerate(TIERS):
        idx = np.where(tier == ti)[0]
        if len(idx) == 0:
            continue
        res["tiers"][key] = {
            "label": label,
            "samples": int(len(idx)),
            "share": float(len(idx) / len(gt)),
            "mae_old": mae(old["pred"], idx),
            "mae_new": mae(new["pred"], idx),
            "mae_mean_baseline": mae(mean_pred, idx),
            "mae_hold_baseline": mae(hold_pred, idx),
            "amp_old": amp(old["pred"], idx),
            "amp_new": amp(new["pred"], idx),
        }
    wins = 0
    eps = sorted(set(old["episode"].tolist()))
    for e in eps:
        idx = np.where(old["episode"] == e)[0]
        wins += int(mae(new["pred"], idx) < mae(old["pred"], idx))
    res["episode_wins_new"] = wins
    res["episode_total"] = len(eps)
    res["amp_overall_old"] = amp(old["pred"], allidx)
    res["amp_overall_new"] = amp(new["pred"], allidx)
    res["overall"] = {
        "mae_old": mae(old["pred"], allidx),
        "mae_new": mae(new["pred"], allidx),
        "mae_mean_baseline": mae(mean_pred, allidx),
        "mae_hold_baseline": mae(hold_pred, allidx),
    }
    return res


def card(ax, x, title, big, sub, color):
    ax.add_patch(plt.Rectangle((x, 0.04), 0.31, 0.92, transform=ax.transAxes, fc="white", ec=C_LINE, lw=1.2))
    ax.text(x + 0.02, 0.80, title, transform=ax.transAxes, fontsize=14, color=C_SUB)
    ax.text(x + 0.02, 0.40, big, transform=ax.transAxes, fontsize=32, color=color, weight="bold")
    ax.text(x + 0.02, 0.12, sub, transform=ax.transAxes, fontsize=11.5, color=C_SUB)


def render(res, loss_old, loss_new, out_png):
    font_manager.fontManager.addfont(FONT_BOLD)
    font_manager.fontManager.addfont(FONT_REG)
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(20, 11.25), facecolor="#f1f5f9")
    fig.text(0.04, 0.945, "训练对比报表：纯监督基线 vs 强化优化版 V6", fontsize=34, weight="bold", color=C_INK)
    fig.text(0.042, 0.905, "同一批真实示教帧上的离线开环对比（不连接机械臂） · 评测局均为两版都训练过的 zzx_clean_58 示教", fontsize=14, color=C_SUB)

    t = res["tiers"]
    ov = res["overall"]
    axc = fig.add_axes([0.04, 0.73, 0.92, 0.15])
    axc.axis("off")
    gain = (ov["mae_old"] - ov["mae_new"]) / ov["mae_old"] * 100
    card(axc, 0.0, "动作预测误差 MAE（度，越低越好）",
         f"{ov['mae_old']:.1f} → {ov['mae_new']:.1f}",
         f"旧版 → V6，下降 {gain:.0f}% · {res['episode_wins_new']}/{res['episode_total']} 局 V6 更优", C_NEW)
    card(axc, 0.345, "动作幅度保持率（预测/示教，1.0 为理想）",
         f"{res['amp_overall_old']:.2f} → {res['amp_overall_new']:.2f}",
         "旧版动作偏保守，V6 幅度更贴近示教", C_NEW)
    card(axc, 0.69, "对照「全程平均动作」基线 MAE",
         f"{ov['mae_mean_baseline']:.1f}",
         f"两版均远低于它，说明都不是只会输出平均动作", C_INK)

    # 左：训练损失
    ax1 = fig.add_axes([0.06, 0.17, 0.27, 0.50], facecolor="white")
    for (s, v), c, lab in ((loss_old, C_OLD, "旧版 纯监督（clean58，2400 步）"),
                           (loss_new, C_NEW, "V6 强化版（接续 V5，3200 步）")):
        ax1.plot(s, smooth(v), color=c, lw=2.4, label=lab)
    ax1.set_title("训练动作损失（VLA_Loss，滑动平均）", fontsize=15, color=C_INK, loc="left")
    ax1.set_xlabel("训练步数", fontsize=12, color=C_SUB)
    ax1.set_ylabel("损失", fontsize=12, color=C_SUB)
    ax1.set_ylim(0, 0.30)
    ax1.grid(color=C_LINE)
    ax1.legend(frameon=False, fontsize=11, loc="upper right")
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    fig.text(0.06, 0.06, "两版训练数据与起点不同（V6 含 zuo1-5 左臂接力示教），损失绝对值不宜直接横比。", fontsize=10.5, color=C_SUB)

    # 中：各动作段 MAE
    ax2 = fig.add_axes([0.40, 0.17, 0.29, 0.50], facecolor="white")
    keys = [k for k, _ in TIERS if k in t]
    x = np.arange(len(keys))
    w = 0.26
    ax2.bar(x - w, [t[k]["mae_old"] for k in keys], w, color=C_OLD, label="旧版")
    ax2.bar(x, [t[k]["mae_new"] for k in keys], w, color=C_NEW, label="V6")
    ax2.bar(x + w, [t[k]["mae_mean_baseline"] for k in keys], w, color=C_MEAN, alpha=0.75, label="「全程平均动作」基线")
    for i, k in enumerate(keys):
        for dx, f in ((-w, "mae_old"), (0, "mae_new"), (w, "mae_mean_baseline")):
            ax2.text(i + dx, t[k][f] + 0.3, f"{t[k][f]:.1f}", ha="center", fontsize=10, color=C_INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{t[k]['label'].split('（')[0]}\n占时长 {t[k]['share'] * 100:.0f}%" for k in keys], fontsize=11)
    ax2.set_title("按主导手臂分段的预测误差 MAE（度）", fontsize=15, color=C_INK, loc="left")
    ax2.grid(axis="y", color=C_LINE)
    ax2.set_ylim(0, 23)
    ax2.legend(frameon=False, fontsize=11, loc="upper left")
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    # 右：幅度保持率
    ax3 = fig.add_axes([0.76, 0.17, 0.2, 0.50], facecolor="white")
    ax3.bar(x - 0.18, [t[k]["amp_old"] for k in keys], 0.34, color=C_OLD, label="旧版")
    ax3.bar(x + 0.18, [t[k]["amp_new"] for k in keys], 0.34, color=C_NEW, label="V6")
    ax3.axhline(1.0, color=C_INK, lw=1.2, ls="--")
    for i, k in enumerate(keys):
        ax3.text(i - 0.18, t[k]["amp_old"] + 0.02, f"{t[k]['amp_old']:.2f}", ha="center", fontsize=10)
        ax3.text(i + 0.18, t[k]["amp_new"] + 0.02, f"{t[k]['amp_new']:.2f}", ha="center", fontsize=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels(["右臂主导", "左臂主导", "双臂同时"][: len(keys)], fontsize=11)
    ax3.set_title("动作幅度保持率", fontsize=15, color=C_INK, loc="left")
    ax3.grid(axis="y", color=C_LINE)
    ax3.set_ylim(0, 1.3)
    ax3.legend(frameon=False, fontsize=11, loc="upper left", ncol=2)
    for sp in ("top", "right"):
        ax3.spines[sp].set_visible(False)

    fig.text(0.40, 0.06,
             f"评测：{len(res['episodes'])} 局示教 / {res['n_samples']} 个推理点（每 10 帧 1 点，50 步动作块）；"
             "分段依据：50 步动作块内哪只手臂位移更大（超过另一只 1.5 倍）。数据来源：真实示教与真实模型推理。",
             fontsize=10.5, color=C_SUB)
    fig.savefig(out_png, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, default=RAW / "pred_old.npz")
    ap.add_argument("--new", type=Path, default=RAW / "pred_new.npz")
    ap.add_argument("--dataset", type=Path, default=Path("/media/legion/Data/rebot_storage/lerobot_datasets/zzx_clean_58"))
    ap.add_argument("--out", type=Path, default=OUT / "训练对比报表_旧版vsV6.png")
    ap.add_argument("--stats-only", action="store_true", help="只打印统计，不出图")
    args = ap.parse_args()

    old, new = dict(np.load(args.old)), dict(np.load(args.new))
    import glob
    import pandas as pd
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(args.dataset / "data/**/*.parquet"), recursive=True))])
    global_mean = np.stack(df["action"].values).mean(axis=0)
    res = analyse(old, new, global_mean)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "comparison_stats.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.stats_only:
        return
    loss_old = parse_loss(RAW / "lingbot_zzx_clean58_from3600.log")
    loss_new = parse_loss(RAW / "lingbot_zzx95_wm_v6_3200.log")
    render(res, loss_old, loss_new, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
