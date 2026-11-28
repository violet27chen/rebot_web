"""Record WALL-X inputs and independent parcel detections off the control loop."""

import json
from pathlib import Path
import queue
import threading

import cv2


ROOT = Path(__file__).resolve().parent.parent
CAMERA_NAMES = ("face_view", "left_wrist_view", "right_wrist_view")
DETECTOR_WEIGHTS = ROOT / "models" / "yoloe-26s-seg.pt"
# Visual prompt from the cardboard parcel in xh_all3 episode 41 (top camera).
DETECTOR_PROMPT = Path(__file__).resolve().parent / "assets" / "wallx_parcel_box_prompt.npz"
DETECTOR_CONFIDENCE = 0.30


def load_parcel_detector():
    from ultralytics import YOLO

    if not DETECTOR_WEIGHTS.is_file():
        raise FileNotFoundError(DETECTOR_WEIGHTS)
    detector = YOLO(str(DETECTOR_WEIGHTS))
    detector.load_prompt_embeddings(DETECTOR_PROMPT)
    return detector


def locate_parcels(detector, bgr):
    result = detector.predict(
        bgr, device="cpu", imgsz=640, conf=DETECTOR_CONFIDENCE, verbose=False
    )[0]
    boxes = []
    for xyxy, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
        x1, y1, x2, y2 = xyxy
        boxes.append({
            "bbox_xyxy_px": [round(value, 1) for value in xyxy],
            "center_xy_px": [round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)],
            "confidence": round(conf, 3),
        })
    return boxes


class VisionTrace:
    def __init__(self, directory):
        self.directory = directory
        self.requests = queue.Queue(maxsize=8)
        self.stop_event = threading.Event()
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "trace.jsonl"
        self.thread = threading.Thread(target=self._run, name="wallx-vision-trace", daemon=True)
        self.thread.start()

    def submit(self, result, episode, receipt_tick, age_s, accepted):
        try:
            self.requests.put_nowait((result, episode, receipt_tick, age_s, accepted))
        except queue.Full:
            return False
        return True

    def _run(self):
        detector = None
        detector_error = None
        try:
            with self.path.open("w", encoding="utf-8") as trace:
                while not self.stop_event.is_set() or not self.requests.empty():
                    try:
                        entry = self.requests.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    record, top_bgr = self._save_observation(*entry)
                    if detector is None and detector_error is None:
                        try:
                            detector = load_parcel_detector()
                        except Exception as exc:
                            detector_error = str(exc)
                    detection = {
                        "source": "independent_yoloe_visual_prompt",
                        "class": "parcel_box",
                        "camera": "face_view",
                        "confidence_threshold": DETECTOR_CONFIDENCE,
                    }
                    try:
                        if detector is None:
                            detection.update(status="unavailable", error=detector_error)
                        else:
                            boxes = locate_parcels(detector, top_bgr)
                            detection.update(status="detected" if boxes else "no_detection", boxes=boxes)
                    except Exception as exc:
                        detection.update(status="error", error=str(exc))
                    record["parcel_detection"] = detection
                    trace.write(json.dumps(record, ensure_ascii=False) + "\n")
                    trace.flush()
                    centers = [box["center_xy_px"] for box in detection.get("boxes", [])]
                    print(
                        f"[Wall-X 视觉] 请求 {record['request_id']} · "
                        f"独立包裹检测 {detection['status']} {centers} · "
                        f"动作块{'已接收' if record['accepted'] else '已丢弃'}",
                        flush=True,
                    )
        except Exception as exc:
            print(f"[Wall-X 视觉] 诊断日志写入失败：{exc}", flush=True)

    def _save_observation(self, result, receipt_episode, receipt_tick, age_s, accepted):
        request_id = result["request_id"]
        observation = result["observation"]
        images = {}
        top_bgr = None
        for name in CAMERA_NAMES:
            bgr = cv2.cvtColor(observation[name], cv2.COLOR_RGB2BGR)
            if name == "face_view":
                top_bgr = bgr
            filename = f"request_{request_id:05d}_{name}.png"
            image = {"width": bgr.shape[1], "height": bgr.shape[0]}
            try:
                if not cv2.imwrite(str(self.directory / filename), bgr):
                    raise OSError("cv2.imwrite failed")
                image["file"] = filename
            except (OSError, cv2.error) as exc:
                image["error"] = str(exc)
            images[name] = image

        record = {
            "request_id": request_id,
            "episode": result["episode"],
            "receipt_episode": receipt_episode,
            "buffer_generation": result["generation"],
            "observation_tick": result["start_tick"],
            "receipt_tick": receipt_tick,
            "observation_age_s": round(age_s, 3),
            "accepted": accepted,
            "inference_s": result["inference_s"],
            "images": images,
            "visual_model_input": result["visual_model_input"],
            "observation_state": observation["state"].tolist(),
            "predicted_actions": result["actions"].tolist(),
        }
        return record, top_bgr

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            print("[Wall-X 视觉] 日志线程收尾超时，部分请求可能未写入", flush=True)
