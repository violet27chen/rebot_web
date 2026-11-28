import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.record_tasks import install
from backend.recording_settings import episode_tasks


class RecordTaskTests(unittest.TestCase):
    def test_per_episode_text_uses_current_episode_and_rerecord_slot(self):
        class Dataset:
            def __init__(self):
                self.meta = SimpleNamespace(total_episodes=0)
                self.episode_buffer = None
                self.tasks = []

            def add_frame(self, frame):
                self.tasks.append(frame["task"])
                return frame

        module = SimpleNamespace(LeRobotDataset=Dataset)
        with patch.dict(os.environ, {
            "REBOT_RECORD_TASKS": '["把快递盒向左推", "把快递袋向左推"]'
        }, clear=False):
            install(module)
        dataset = Dataset()
        dataset.add_frame({"task": "默认任务"})
        dataset.meta.total_episodes = 1
        dataset.add_frame({"task": "默认任务"})
        dataset.add_frame({"task": "默认任务"})
        self.assertEqual(dataset.tasks, ["把快递盒向左推", "把快递袋向左推", "把快递袋向左推"])

    def test_queue_must_have_exactly_one_nonempty_text_per_episode(self):
        values = episode_tasks({
            "num_episodes": 2,
            "single_task": "把快递盒向左推",
            "episode_tasks": "把画面中的一个快递向左推",
        })
        self.assertEqual(values, ["把画面中的一个快递向左推", "把画面中的一个快递向左推"])
        with self.assertRaisesRegex(ValueError, "每个回合"):
            episode_tasks({
                "num_episodes": 2,
                "single_task": "把快递盒向左推",
                "episode_tasks": "把快递盒向左推\n\n",
            })
        with self.assertRaisesRegex(ValueError, "正好 2 行"):
            episode_tasks({
                "num_episodes": 2,
                "single_task": "worker",
                "episode_tasks": "one\ntwo\nthree",
            })


if __name__ == "__main__":
    unittest.main()
