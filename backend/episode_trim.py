"""Lossless frame-level episode trimming for LeRobot v3.0 datasets.

Updates data parquet rows/indices, meta/episodes parquet lengths/dataset ranges/
video from_timestamp & to_timestamp, and meta/info.json total_frames without
re-encoding MP4 video files. Always creates a backup under
``meta/.rebot_trim_backup/`` before writing.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def _write_parquet_atomic(df: pd.DataFrame, target: Path, schema: pa.Schema) -> None:
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _backup_metadata_and_data(root: Path, episode_index: int) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup_dir = root / "meta" / ".rebot_trim_backup" / f"{stamp}_ep{episode_index}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "meta" / "info.json", backup_dir / "info.json")
    for sub in ("meta/episodes", "data"):
        src_dir = root / sub
        if src_dir.is_dir():
            for p in sorted(src_dir.rglob("*.parquet")):
                rel = p.relative_to(root)
                dst = backup_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
    return backup_dir


def trim_episode(
    dataset_root: Path,
    episode_index: int,
    start_frame: int,
    end_frame: int,
    min_frames: int = 10,
) -> dict:
    """Trim ``episode_index`` in ``dataset_root`` to keep [start_frame, end_frame] inclusive."""
    root = Path(dataset_root).resolve()
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"找不到数据集元信息：{info_path}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    fps = float(info.get("fps") or 30.0)
    if fps <= 0:
        raise ValueError(f"数据集 fps 无效：{fps}")

    ep_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    data_files = sorted((root / "data").rglob("*.parquet"))
    if not ep_files or not data_files:
        raise FileNotFoundError("数据集缺少 episodes 或 data parquet 文件")

    # Load episode metadata files preserving schema
    ep_tables = []
    target_length = None
    for path in ep_files:
        table = pq.read_table(path)
        df = table.to_pandas()
        ep_tables.append((path, table.schema, df))
        match = df[df["episode_index"] == episode_index]
        if len(match) == 1:
            target_length = int(match["length"].iloc[0])

    if target_length is None:
        raise ValueError(f"数据集中找不到第 {episode_index} 集")

    start_frame = int(start_frame)
    end_frame = int(end_frame)
    if start_frame < 0 or end_frame >= target_length or start_frame > end_frame:
        raise ValueError(
            f"剪辑帧范围无效：[{start_frame}, {end_frame}]，本集共 {target_length} 帧（0–{target_length - 1}）"
        )
    new_length = end_frame - start_frame + 1
    if new_length < min_frames:
        raise ValueError(f"保留帧数不能少于 {min_frames} 帧（当前仅 {new_length} 帧）")
    if start_frame == 0 and end_frame == target_length - 1:
        raise ValueError("剪辑范围与原回合完全相同，无需修改")

    # Backup before any mutation
    backup_dir = _backup_metadata_and_data(root, episode_index)

    # 1. Update data parquet files and reindex global `index`
    global_idx = 0
    found_data_rows = 0
    updated_data = []
    for path in data_files:
        table = pq.read_table(path)
        df = table.to_pandas()
        is_target = df["episode_index"] == episode_index
        if is_target.any():
            keep_mask = (~is_target) | (
                (df["frame_index"] >= start_frame) & (df["frame_index"] <= end_frame)
            )
            df = df.loc[keep_mask].reset_index(drop=True)
            t_mask = df["episode_index"] == episode_index
            found_data_rows += int(t_mask.sum())
            new_fi = np.arange(int(t_mask.sum()), dtype=np.int64)
            df.loc[t_mask, "frame_index"] = new_fi
            if "timestamp" in df.columns:
                ts_dtype = df["timestamp"].dtype
                df.loc[t_mask, "timestamp"] = (new_fi.astype(np.float64) / fps).astype(ts_dtype)
        n_rows = len(df)
        if "index" in df.columns:
            df["index"] = np.arange(global_idx, global_idx + n_rows, dtype=np.int64)
        global_idx += n_rows
        updated_data.append((path, table.schema, df))

    if found_data_rows != new_length:
        raise RuntimeError(
            f"数据帧数校验失败：预期保留 {new_length} 帧，实际匹配 {found_data_rows} 帧"
        )

    # 2. Update episode metadata (length, video timestamps, dataset_from/to_index)
    cursor = 0
    for _, _, df in ep_tables:
        t_mask = df["episode_index"] == episode_index
        if t_mask.any():
            idx = df.index[t_mask][0]
            df.at[idx, "length"] = int(new_length)
            for col in df.columns:
                if col.startswith("videos/") and col.endswith("/from_timestamp"):
                    to_col = col[: -len("from_timestamp")] + "to_timestamp"
                    if to_col in df.columns:
                        old_from = float(df.at[idx, col])
                        old_to = float(df.at[idx, to_col])
                        new_from = old_from + start_frame / fps
                        new_to = min(old_to, old_from + (end_frame + 1) / fps)
                        if new_to <= new_from:
                            new_to = new_from + new_length / fps
                        df.at[idx, col] = new_from
                        df.at[idx, to_col] = new_to
        if "dataset_from_index" in df.columns and "dataset_to_index" in df.columns:
            for row_i in df.index:
                ep_len = int(df.at[row_i, "length"])
                df.at[row_i, "dataset_from_index"] = cursor
                cursor += ep_len
                df.at[row_i, "dataset_to_index"] = cursor

    # 3. Commit writes atomically
    for path, schema, df in updated_data:
        _write_parquet_atomic(df, path, schema)
    for path, schema, df in ep_tables:
        _write_parquet_atomic(df, path, schema)

    info["total_frames"] = int(global_idx)
    tmp_info = info_path.with_name(f".info.json.{os.getpid()}.tmp")
    tmp_info.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_info, info_path)

    return {
        "ok": True,
        "episode": episode_index,
        "old_length": target_length,
        "new_length": new_length,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "fps": fps,
        "total_frames": int(global_idx),
        "backup_dir": str(backup_dir),
    }
