#!/usr/bin/env python3
"""Wall-X 实时视觉检测：模型跑在实时相机上，浏览器里看实时画面 + 动作预测。

用法:
    python wallx_live_vision.py [相机索引或路径] [检查点路径] [端口]

启动后在浏览器打开 http://localhost:8765/ 查看实时画面和叠加的动作预测。
Ctrl+C 退出。
"""
from __future__ import annotations

import http.server
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = "/media/legion/Data/rebot_models/models/wallx_xhall2_2500"


def camera_source(value):
    text = str(value).strip()
    return int(text) if text.isdecimal() else text


def main():
    cam = camera_source(sys.argv[1] if len(sys.argv) > 1 else "/dev/video0")
    ckpt = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_CKPT
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 8765

    sys.path.insert(0, str(ROOT))
    from backend.wallx_eval_entry import WallXPolicy

    print(f"加载模型 {ckpt} ...")
    policy = WallXPolicy(Path(ckpt), "把最靠近机械臂的快递向左推", None)
    print(f"模型就绪（{policy.load_seconds:.1f}s），打开相机 {cam} ...")

    # 视觉编码器 + 图像预处理，用于“有没有物体”的实时判断
    visual = policy.adapter._model.visual
    ip = policy.adapter._processor.image_processor

    def embed(rgb_uint8):
        out = ip(images=[rgb_uint8], return_tensors="pt")
        pv = out["pixel_values"].cuda().to(torch.bfloat16)
        grid = out["image_grid_thw"].cuda()
        with torch.no_grad():
            feats = visual(pv, grid_thw=grid)
        v = feats.float().cpu().numpy().reshape(1, -1)
        return v / (np.linalg.norm(v) + 1e-9)

    baseline = embed(np.full((360, 640, 3), 128, dtype=np.uint8))

    cap = cv2.VideoCapture(cam, cv2.CAP_V4L2)
    if not cap.isOpened() and str(cam).rsplit("video", 1)[-1].isdigit():
        cap.release()
        cap = cv2.VideoCapture(int(str(cam).rsplit("video", 1)[-1]), cv2.CAP_V4L2)
    if not cap.isOpened():
        print("无法打开相机，请确认设备编号/路径，并确认相机没被 web 服务占用。")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    lock = threading.Lock()
    latest = {"frame": None, "overlay": "推理中..."}

    def infer_loop():
        while True:
            with lock:
                frame = None if latest["frame"] is None else latest["frame"].copy()
            if frame is None:
                time.sleep(0.05)
                continue
            small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            blank = np.full_like(rgb, 128, dtype=np.uint8)
            obs = {
                "state": np.zeros(14, dtype=np.float32),
                "face_view": rgb,
                "left_wrist_view": blank,
                "right_wrist_view": blank,
            }
            t0 = time.perf_counter()
            try:
                a = policy.predict(obs)
                emb = embed(rgb)
                sim = float((emb * baseline).sum())
                detected = "检测到物体" if sim < 0.6 else "未检测到"
                with lock:
                    latest["overlay"] = (
                        f"{detected}  pan={float(a[0, 0]):+.0f}  "
                        f"lift={float(a[0, 1]):+.0f}  elbow={float(a[0, 2]):+.0f}  "
                        f"infer={(time.perf_counter()-t0)*1000:.0f}ms"
                    )
            except Exception as exc:
                with lock:
                    latest["overlay"] = f"推理错误: {exc}"
            time.sleep(0.02)

    threading.Thread(target=infer_loop, daemon=True).start()

    class Stream(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/index.html"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with lock:
                        frame = None if latest["frame"] is None else latest["frame"].copy()
                        overlay = latest["overlay"]
                    if frame is None:
                        time.sleep(0.05)
                        continue
                    disp = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
                    cv2.putText(disp, overlay, (12, 34), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, (0, 255, 0), 2, cv2.LINE_AA)
                    ok, buf = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if not ok:
                        continue
                    self.wfile.write(b"--frame\r\n")
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(buf)))
                    self.end_headers()
                    self.wfile.write(buf.tobytes())
                    self.wfile.write(b"\r\n")
                    time.sleep(0.04)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), Stream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"浏览器打开 http://localhost:{port}/ 查看实时画面。Ctrl+C 退出。")

    try:
        while True:
            ok, frame = cap.read()
            if ok:
                with lock:
                    latest["frame"] = frame
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
