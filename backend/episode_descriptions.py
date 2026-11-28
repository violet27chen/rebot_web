"""Store episode edits atomically and apply them to a LeRobot v3 export."""

import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path


DESCRIPTIONS = Path("meta/rebot_episode_descriptions.json")
BACKUP_DIR = Path("meta/.rebot_description_backup")
MAX_LENGTH = 1000
_WRITE_LOCK = threading.Lock()


def episode_files(root):
    return sorted((root / "meta/episodes").glob("chunk-*/*.parquet"))


def episode_token(row):
    # Reindexed or replaced episodes must not silently inherit a different clip's label.
    data = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def load_descriptions(root):
    try:
        return json.loads((root / DESCRIPTIONS).read_text("utf-8"))
    except FileNotFoundError:
        return {}


def save_description(root, episode, token, description):
    import pyarrow.parquet as pq

    with _WRITE_LOCK:
        for path in episode_files(root):
            rows = pq.read_table(path, filters=[("episode_index", "=", episode)]).to_pylist()
            if rows:
                if episode_token(rows[0]) != token:
                    raise ValueError("本集数据已变化，请刷新后重新确认描述")
                break
        else:
            raise LookupError("找不到这一个回合，请刷新数据集")

        edits = load_descriptions(root)
        edits[str(episode)] = {"token": token, "description": description}
        fd, name = tempfile.mkstemp(prefix=".rebot-descriptions-", dir=root / "meta")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(edits, stream, ensure_ascii=False, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, root / DESCRIPTIONS)
        finally:
            Path(name).unlink(missing_ok=True)


def _prune_task_indexes(root, staging, replacements):
    """Rebuild task indexes from the final episode tasks, dropping orphans."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    def staged(relative):
        path = replacements.get(Path(relative), root / relative)
        return pq.read_table(path)

    def output(relative):
        path = staging / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        replacements[Path(relative)] = path
        return path

    episode_paths = sorted((root / 'meta/episodes').glob('chunk-*/*.parquet'))
    episode_tables = {}
    episode_tasks = {}
    for path in episode_paths:
        relative = path.relative_to(root)
        table = staged(relative)
        episode_tables[relative] = table
        for row in table.select(['episode_index', 'tasks']).to_pylist():
            names = row['tasks']
            if isinstance(names, str):
                names = [names]
            names = [str(name) for name in (names or []) if str(name).strip()]
            if len(names) != 1:
                raise ValueError(f"第 {row['episode_index']} 集必须且只能有一个任务文本")
            episode_tasks[int(row['episode_index'])] = names[0]

    task_names = []
    for episode in sorted(episode_tasks):
        name = episode_tasks[episode]
        if name not in task_names:
            task_names.append(name)
    task_index = {name: index for index, name in enumerate(task_names)}

    for relative, table in episode_tables.items():
        names_by_episode = table['episode_index'].to_pylist()
        tasks_column = table.schema.field('tasks')
        table = table.set_column(
            table.schema.get_field_index('tasks'),
            tasks_column,
            pa.array(
                [[episode_tasks[int(ep)]] for ep in names_by_episode],
                type=tasks_column.type,
            ),
        )
        for field in table.schema:
            if field.name.startswith('stats/task_index/') and not field.name.endswith('/count'):
                values = [
                    [task_index[episode_tasks[int(ep)]]]
                    for ep in names_by_episode
                ]
                table = table.set_column(
                    table.schema.get_field_index(field.name),
                    field,
                    pa.array(values, type=field.type),
                )
        pq.write_table(table, output(relative))

    frame_only = []
    frame_counts = {}
    for path in sorted((root / 'data').glob('chunk-*/*.parquet')):
        relative = path.relative_to(root)
        table = staged(relative)
        episodes = table['episode_index'].to_pylist()
        try:
            indices = [task_index[episode_tasks[int(ep)]] for ep in episodes]
        except KeyError as exc:
            raise ValueError(f"数据帧引用了不存在的剧集：{exc.args[0]}") from exc
        field = table.schema.field('task_index')
        table = table.set_column(
            table.schema.get_field_index('task_index'),
            field,
            pa.array(indices, type=field.type),
        )
        pq.write_table(table, output(relative))
        frame_only.extend(indices)
        for index in indices:
            frame_counts[index] = frame_counts.get(index, 0) + 1

    old_tasks = pd.read_parquet(root / 'meta/tasks.parquet')
    tasks = pd.DataFrame(
        {'task_index': list(range(len(task_names)))},
        index=pd.Index(task_names, name=old_tasks.index.name),
    )
    tasks.to_parquet(output(Path('meta/tasks.parquet')))

    info = json.loads((root / 'meta/info.json').read_text('utf-8'))
    info['total_tasks'] = len(task_names)
    output(Path('meta/info.json')).write_text(
        json.dumps(info, ensure_ascii=False, indent=2),
        'utf-8',
    )

    stats_path = root / 'meta/stats.json'
    if stats_path.is_file() and frame_only:
        stats = json.loads(stats_path.read_text('utf-8'))
        population = np.asarray(frame_only, dtype=np.float64)
        stats['task_index'] = {
            'min': [float(population.min())],
            'max': [float(population.max())],
            'mean': [float(population.mean())],
            'std': [float(population.std())],
            'count': [int(len(population))],
            'q01': [float(np.quantile(population, .01))],
            'q10': [float(np.quantile(population, .10))],
            'q50': [float(np.quantile(population, .50))],
            'q90': [float(np.quantile(population, .90))],
            'q99': [float(np.quantile(population, .99))],
        }
        output(Path('meta/stats.json')).write_text(
            json.dumps(stats, ensure_ascii=False, indent=2),
            'utf-8',
        )


def prepare_export(root, staging, edits):
    """Write replacement Parquet files under staging and return paths relative to root."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not edits:
        return {}
    replacements = {}

    def output(relative):
        path = staging / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        replacements[relative] = path
        return path

    task_path = Path("meta/tasks.parquet")
    tasks = pd.read_parquet(root / task_path)
    task_indices = {task: int(idx) for task, idx in tasks["task_index"].items()}
    next_index = max(task_indices.values(), default=-1) + 1
    per_file = {}
    for path in episode_files(root):
        table = pq.read_table(path)
        task_lists = table["tasks"].to_pylist()
        updates = {}
        for position, row in enumerate(table.to_pylist()):
            episode = row["episode_index"]
            edit = edits.get(str(episode))
            if not edit:
                continue
            if edit["token"] != episode_token(row):
                raise ValueError(f"第 {episode} 集的数据已变化，请在数据查看重新确认描述后导出")
            description = edit["description"]
            if description not in task_indices:
                task_indices[description] = next_index
                tasks.loc[description, "task_index"] = next_index
                next_index += 1
            task_lists[position] = [description]
            data_file = Path("data") / f"chunk-{row['data/chunk_index']:03d}" / f"file-{row['data/file_index']:03d}.parquet"
            per_file.setdefault(data_file, {})[episode] = (task_indices[description], row["length"])
            updates[position] = task_indices[description]
        if updates:
            column = table.schema.field("tasks")
            table = table.set_column(table.schema.get_field_index("tasks"), column,
                                     pa.array(task_lists, type=column.type))
            for field in table.schema:
                if not field.name.startswith("stats/task_index/") or field.name.endswith("/count"):
                    continue
                values = table[field.name].to_pylist()
                for position, task_index in updates.items():
                    values[position] = [0 if field.name.endswith("/std") else task_index]
                table = table.set_column(table.schema.get_field_index(field.name), field,
                                         pa.array(values, type=field.type))
            pq.write_table(table, output(path.relative_to(root)))

    if not per_file:
        return {}
    for relative, mapping in per_file.items():
        table = pq.read_table(root / relative)
        indices = table["task_index"].to_pylist()
        counts = dict.fromkeys(mapping, 0)
        for position, episode in enumerate(table["episode_index"].to_pylist()):
            if episode in mapping:
                indices[position] = mapping[episode][0]
                counts[episode] += 1
        if any(counts[episode] != length for episode, (_, length) in mapping.items()):
            raise ValueError(f"数据分片 {relative} 帧数与回合元数据不符")
        column = table.schema.field("task_index")
        table = table.set_column(table.schema.get_field_index("task_index"), column,
                                 pa.array(indices, type=column.type))
        pq.write_table(table, output(relative))

    tasks["task_index"] = tasks["task_index"].astype("int64")
    tasks.to_parquet(output(task_path))
    info_path = Path("meta/info.json")
    info = json.loads((root / info_path).read_text("utf-8"))
    info["total_tasks"] = len(tasks)
    output(info_path).write_text(json.dumps(info, ensure_ascii=False, indent=2), "utf-8")
    stats_path = Path("meta/stats.json")
    if (root / stats_path).is_file():
        stats = json.loads((root / stats_path).read_text("utf-8"))
        if "task_index" in stats:
            counts = Counter()
            for path in (root / "data").glob("chunk-*/*.parquet"):
                data = replacements.get(path.relative_to(root), path)
                counts.update(pq.read_table(data, columns=["task_index"])["task_index"].to_pylist())
            count = sum(counts.values())
            mean = sum(index * size for index, size in counts.items()) / count
            std = (sum((index - mean) ** 2 * size for index, size in counts.items()) / count) ** .5
            stats["task_index"] = {"min": [min(counts)], "max": [max(counts)],
                                   "mean": [mean], "std": [std], "count": [count]}
            output(stats_path).write_text(json.dumps(stats, ensure_ascii=False, indent=2), "utf-8")
    _prune_task_indexes(root, staging, replacements)
    return replacements


def apply_descriptions(root):
    """Apply saved description overrides to the source LeRobot dataset.

    Replacement files are prepared completely before any source file changes.
    Originals are copied to a timestamped backup directory and each file is
    replaced atomically. On an I/O failure, already replaced files are restored.
    """
    root = Path(root)
    with _WRITE_LOCK:
        edits = load_descriptions(root)
        if not edits:
            return {"applied": 0, "backup": ""}

        staging = Path(tempfile.mkdtemp(
            prefix=".rebot-description-apply-", dir=root
        ))
        try:
            replacements = prepare_export(root, staging / "new", edits)
            if not replacements:
                return {"applied": 0, "backup": ""}

            stamp = time.strftime("%Y%m%d_%H%M%S")
            backup = root / BACKUP_DIR / stamp
            manifest = {
                "created_at": time.time(),
                "replacements": [path.as_posix() for path in replacements],
                "edits": edits,
            }
            for relative in replacements:
                source = root / relative
                if not source.is_file():
                    raise FileNotFoundError(f"待更新文件不存在：{relative}")
                target = backup / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            backup.mkdir(parents=True, exist_ok=True)
            (backup / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            committed = []
            try:
                for relative in replacements:
                    source = staging / "new" / relative
                    destination = root / relative
                    os.replace(source, destination)
                    committed.append(relative)
            except Exception:
                for relative in reversed(committed):
                    shutil.copy2(backup / relative, root / relative)
                raise

            (root / DESCRIPTIONS).unlink(missing_ok=True)
            return {"applied": len(edits), "backup": str(backup)}
        finally:
            shutil.rmtree(staging, ignore_errors=True)
