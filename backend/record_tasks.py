"""Patch LeRobot recording to use one task text per recorded episode."""
from __future__ import annotations

import functools
import json
import os


ENV_NAME = "REBOT_RECORD_TASKS"


def _load_tasks():
    raw = os.environ.get(ENV_NAME, "")
    if not raw.strip():
        return []
    try:
        values = json.loads(raw)
    except ValueError as exc:
        raise RuntimeError("逐回合任务描述不是有效 JSON") from exc
    if not isinstance(values, list):
        raise RuntimeError("逐回合任务描述必须是文本列表")
    tasks = [str(value).strip() for value in values]
    if any(not value for value in tasks):
        raise RuntimeError("逐回合任务描述不能包含空行")
    return tasks


def install(dataset_module):
    """Install a task queue without changing the original single-task fallback."""
    tasks = _load_tasks()
    if not tasks:
        return
    cls = dataset_module.LeRobotDataset
    if getattr(cls, "_rebot_episode_tasks", False):
        return
    original = cls.add_frame

    @functools.wraps(original)
    def add_frame(self, frame):
        current = None
        if isinstance(getattr(self, "episode_buffer", None), dict):
            current = self.episode_buffer.get("episode_index")
        if current is None:
            current = int(self.meta.total_episodes)
        if not hasattr(self, "_rebot_task_base_episode"):
            self._rebot_task_base_episode = int(current)
        offset = int(current) - int(self._rebot_task_base_episode)
        if 0 <= offset < len(tasks):
            frame = dict(frame)
            frame["task"] = tasks[offset]
            if not getattr(self, "_rebot_task_logged", None) == current:
                self._rebot_task_logged = current
                print(
                    f"[逐回合任务] episode={current} task={tasks[offset]!r}",
                    flush=True,
                )
        return original(self, frame)

    cls.add_frame = add_frame
    cls._rebot_episode_tasks = True
