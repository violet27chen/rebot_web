import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from backend.wallx_vision_trace import CAMERA_NAMES, VisionTrace


class WallXVisionTraceTests(unittest.TestCase):
    def test_preserves_model_input_and_links_discarded_chunk(self):
        frames = {
            name: np.full((8, 12, 3), (i, 20, 40), dtype=np.uint8)
            for i, name in enumerate(CAMERA_NAMES)
        }
        observation = {**frames, "state": np.zeros(14)}
        result = {
            "request_id": 3,
            "episode": 1,
            "generation": 1,
            "start_tick": 50,
            "observation": observation,
            "inference_s": 0.7,
            "visual_model_input": {"image_grid_thw": [[1, 8, 12]] * 3},
            "actions": np.zeros((128, 14)),
        }
        with tempfile.TemporaryDirectory() as directory, patch(
            "backend.wallx_vision_trace.load_parcel_detector",
            side_effect=FileNotFoundError("missing weights"),
        ):
            trace = VisionTrace(Path(directory))
            try:
                self.assertTrue(trace.submit(result, 2, 5, 0.8, False))
            finally:
                trace.close()
            record = json.loads(trace.path.read_text())
            self.assertEqual(record["request_id"], 3)
            self.assertEqual((record["episode"], record["receipt_episode"]), (1, 2))
            self.assertFalse(record["accepted"])
            self.assertEqual(len(record["predicted_actions"]), 128)
            self.assertEqual(record["visual_model_input"], result["visual_model_input"])
            self.assertEqual(record["parcel_detection"]["status"], "unavailable")
            for name, frame in frames.items():
                path = Path(directory) / record["images"][name]["file"]
                saved = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                np.testing.assert_array_equal(saved, frame)
