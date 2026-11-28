#!/usr/bin/env python3
"""Merge an explicit list of compatible LeRobot v3 datasets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


def vector_column(values):
    return np.stack([np.asarray(value, dtype=np.float64) for value in values])


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": values.min(0).tolist(),
        "max": values.max(0).tolist(),
        "mean": values.mean(0).tolist(),
        "std": values.std(0).tolist(),
        "count": [len(values)],
        "q01": np.percentile(values, 1, axis=0).tolist(),
        "q10": np.percentile(values, 10, axis=0).tolist(),
        "q50": np.percentile(values, 50, axis=0).tolist(),
        "q90": np.percentile(values, 90, axis=0).tolist(),
        "q99": np.percentile(values, 99, axis=0).tolist(),
    }


def merge(sources, output):
    infos = [json.loads((source / "meta/info.json").read_text()) for source in sources]
    reference = infos[0]
    camera_keys = sorted(
        key for key in reference["features"] if key.startswith("observation.images.")
    )
    for source, info in zip(sources, infos):
        if info.get("fps") != reference.get("fps"):
            raise SystemExit(f"fps mismatch: {source}")
        if info["features"]["action"].get("shape") != reference["features"]["action"].get("shape"):
            raise SystemExit(f"action shape mismatch: {source}")
        if sorted(
            key for key in info["features"] if key.startswith("observation.images.")
        ) != camera_keys:
            raise SystemExit(f"camera key mismatch: {source}")

    (output / "data/chunk-000").mkdir(parents=True)
    (output / "meta/episodes/chunk-000").mkdir(parents=True)
    data_frames = []
    episode_frames = []
    tasks = []
    task_index_by_text = {}
    next_video_index = dict.fromkeys(camera_keys, 0)
    episode_offset = 0
    index_offset = 0
    chunks_size = int(reference.get("chunks_size", 1000))
    video_path = reference["video_path"] if camera_keys else None

    for source, info in zip(sources, infos):
        data = pd.read_parquet(source / "data/chunk-000/file-000.parquet")
        episodes = pd.read_parquet(
            source / "meta/episodes/chunk-000/file-000.parquet"
        )
        source_tasks = pd.read_parquet(source / "meta/tasks.parquet")

        task_map = {}
        for task_text, row in source_tasks.iterrows():
            source_index = int(row["task_index"])
            if task_text not in task_index_by_text:
                task_index_by_text[task_text] = len(tasks)
                tasks.append({"task": task_text, "task_index": len(tasks)})
            task_map[source_index] = task_index_by_text[task_text]

        data = data.copy()
        data["episode_index"] = data["episode_index"].astype(int) + episode_offset
        data["index"] = np.arange(index_offset, index_offset + len(data))
        data["task_index"] = data["task_index"].astype(int).map(task_map)
        data_frames.append(data)

        episodes = episodes.copy()
        episodes["episode_index"] = episodes["episode_index"].astype(int) + episode_offset
        episodes["dataset_from_index"] = (
            episodes["dataset_from_index"].astype(int) + index_offset
        )
        episodes["dataset_to_index"] = (
            episodes["dataset_to_index"].astype(int) + index_offset
        )
        # Timestamps are relative to their original video file. Copy each file
        # intact and remap its address so those timestamps still resolve.
        for camera_key in camera_keys:
            prefix = f"videos/{camera_key}/"
            columns = [prefix + "chunk_index", prefix + "file_index"]
            groups = episodes.groupby(columns, sort=True, dropna=False).groups
            for (source_chunk, source_file), rows in groups.items():
                source_video = source / info["video_path"].format(
                    video_key=camera_key, chunk_index=int(source_chunk),
                    file_index=int(source_file),
                )
                chunk, file = divmod(next_video_index[camera_key], chunks_size)
                destination = output / video_path.format(
                    video_key=camera_key, chunk_index=chunk, file_index=file,
                )
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_video, destination)
                episodes.loc[rows, columns] = [chunk, file]
                next_video_index[camera_key] += 1
        episode_frames.append(episodes)
        episode_offset += len(episodes)
        index_offset += len(data)

    merged = pd.concat(data_frames, ignore_index=True)
    merged.to_parquet(output / "data/chunk-000/file-000.parquet", index=False)
    pd.concat(episode_frames, ignore_index=True).to_parquet(
        output / "meta/episodes/chunk-000/file-000.parquet",
        index=False,
    )
    pd.DataFrame(tasks).set_index("task")[["task_index"]].to_parquet(
        output / "meta/tasks.parquet"
    )

    info = dict(reference)
    info["total_episodes"] = episode_offset
    info["total_frames"] = index_offset
    info["total_tasks"] = len(tasks)
    info["splits"] = {"train": f"0:{episode_offset}"}
    (output / "meta/info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2)
    )

    merged_stats = {
        "action": stats(vector_column(merged["action"])),
        "observation.state": stats(vector_column(merged["observation.state"])),
    }
    reference_stats = json.loads((sources[0] / "meta/stats.json").read_text())
    for key, value in reference_stats.items():
        if key.startswith("observation.images."):
            merged_stats[key] = value
    (output / "meta/stats.json").write_text(
        json.dumps(merged_stats, ensure_ascii=False)
    )
    return episode_offset, index_offset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", help=argparse.SUPPRESS)
    args = parser.parse_args()

    sources = [source.expanduser().resolve() for source in args.sources]
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".merge-", dir=output.parent) as staging:
        staged_dataset = Path(staging) / "dataset"
        episodes, frames = merge(sources, staged_dataset)
        staged_dataset.rename(output)
    print(f"merged {len(sources)} datasets: {episodes} episodes, {frames} frames -> {output}")


if __name__ == "__main__":
    main()
