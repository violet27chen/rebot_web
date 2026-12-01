#!/usr/bin/env python3
"""
LingBot-VLA 真机评测「摄像头裁判」自动物理打分脚本
==================================================
利用本地快递检测模型 (package_detection.pt) 对 logs/lingbot_eval/ 中的真机评测顶视图
进行逐 chunk 快递位移跟踪，并结合双臂关节扫动幅度自动标注物理奖惩分 (Reward)：
  - 绿牌 (+1.0 ~ +2.0): 成功将快递向左推进 (dx <= -25 px)
  - 红牌 (-1.0)       : 机械臂大幅扫动但快递几乎未动 (滑空错题)
  - 重罚 (-2.0)       : 快递被推向反方向右侧 (dx >= +25 px)
  - 中性 (0.0)        : 准备 / 回位 / 过渡段

输出:
  1. 终端可读的逐局、逐 chunk 裁判报告
  2. 结构化 reward_scores.json (供后续奖励加权 / Flow-DPO 训练直接使用)
  3. 带检测框与分数标注的抽检对比图 (outputs/reward_scoring/preview_*.jpg)
"""

import argparse
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ZH_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
LABEL_ZH = {
    "GOOD_RIGHT_PUSH": "奖励：右臂成功推走",
    "GOOD_LEFT_PUSH": "奖励：左臂成功推走",
    "GOOD_PUSH_OUT_LEFT": "奖励：已推至左侧出画",
    "MISS_LEFT_SHALLOW": "惩罚：左臂没压到推空（高度偏浅）",
    "MISS_RIGHT_SHALLOW": "惩罚：右臂没压到推空（高度偏浅）",
    "MISS_LEFT_OFFSET": "惩罚：左臂位置偏了未碰实",
    "MISS_RIGHT_OFFSET": "惩罚：右臂位置偏了未碰实",
    "BAD_LEFT_SKEW": "惩罚：左臂推歪/蹭偏",
    "BAD_RIGHT_SKEW": "惩罚：右臂推歪/蹭偏",
    "BAD_LEFT_TIP_OVER": "重罚：左臂把盒子推立起来/推翻",
    "BAD_RIGHT_TIP_OVER": "重罚：右臂把盒子推立起来/推翻",
    "BAD_RIGHT_REVERSE": "重罚：右臂推反（向右）",
    "BAD_LEFT_REVERSE": "重罚：左臂推反（向右）",
    "BAD_RIGHT_DRAG_BACK": "重罚：右臂撤回未抬高带回",
    "BAD_LEFT_DRAG_BACK": "重罚：左臂回摆/对准未抬高蹭回",
    "BAD_RIGHT_OVERPRESS": "重罚：右臂压过头/扎箱",
    "BAD_LEFT_OVERPRESS": "重罚：左臂压过头/扎箱",
    "BAD_RIGHT_FLUNG": "重罚：右臂用力过猛把快递抽飞/丢失",
    "BAD_LEFT_FLUNG": "重罚：左臂用力过猛把快递抽飞/丢失",
    "UNSAFE_OVERLOAD": "重罚：物理校验异常（过载/撞限位）",
    "UNSAFE_COLLISION": "重罚：物理校验异常（双臂干涉冲突）",
    "PREPARE_REACH": "中性：右臂起步就位",
    "RETREAT_RESET": "中性：右臂推完撤回",
    "NEUTRAL": "中性：微调过渡",
    "HUMAN_INTERVENTION": "跳过：检测到人手介入",
    "OCCLUDED_OR_NODET": "跳过：盒子被遮挡/未检出",
    "SKIP_STALE": "跳过：过期块未执行",
}


DEFAULT_MODEL = "/media/legion/Data/rebot_models/models/yolov8s-world.pt"
DEFAULT_LOG_ROOT = "/home/legion/rebot_web/logs/lingbot_eval"
DEFAULT_OUT_DIR = "/home/legion/rebot_web/outputs/reward_scoring"
BOX_CLASSES = ["cardboard box", "brown box", "parcel", "package", "mail bag", "plastic bag", "grey bag", "human hand", "person"]
PARCEL_CLASS_IDS = {0, 1, 2, 3, 4, 5, 6}
HAND_CLASS_IDS = {7, 8}


def load_detector(model_path: str) -> YOLO:
    yolo = YOLO(model_path)
    if "world" in Path(model_path).name.lower() or "yoloe" in Path(model_path).name.lower():
        try:
            yolo.set_classes(BOX_CLASSES)
        except Exception:
            pass
    return yolo


def crop_top_view(img: np.ndarray) -> np.ndarray:
    """从三路拼接源图 [top | left | right] 中裁出左侧顶视图，并去掉顶部文字黑边。"""
    h, w = img.shape[:2]
    top_w = w // 3
    # 顶部标题条高度通常约 28~36px，自适应跳过纯黑顶部行
    row_means = img[:, :top_w].mean(axis=(1, 2))
    y0 = 0
    for y in range(min(60, h)):
        if row_means[y] > 12.0:
            y0 = y
            break
    return img[y0:, :top_w]


def detect_parcel(model: YOLO, top_img: np.ndarray, conf: float = 0.12, device: str = ""):
    """返回 (工作区置信度最高的快递盒 bbox, 是否检出人手介入)。"""
    h, w = top_img.shape[:2]
    predict_kwargs = {"conf": conf, "verbose": False}
    if device:
        predict_kwargs["device"] = device
    try:
        res = model.predict(top_img, **predict_kwargs)
    except RuntimeError:
        if device == "cpu":
            raise
        res = model.predict(top_img, conf=conf, verbose=False, device="cpu")
    if not res or res[0].boxes is None or len(res[0].boxes) == 0:
        return None, False
    boxes = res[0].boxes
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    cands = []
    hand_detected = False
    for k in range(len(confs)):
        x1, y1, x2, y2 = [float(v) for v in xyxy[k]]
        bw, bh = x2 - x1, y2 - y1
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        cls_id = int(clss[k])
        if cls_id in HAND_CLASS_IDS:
            if float(confs[k]) >= 0.20 and y2 > 0.25 * h:
                hand_detected = True
            continue
        # 过滤工作区外(上方笔记本区域 cy < 0.30*h)与过小/过大的误检框
        if cy < 0.30 * h or bw < 40 or bh < 30 or bw > 0.55 * w or bh > 0.70 * h:
            continue
        cands.append((float(confs[k]), x1, y1, x2, y2, cx, cy, bw, bh))
    if not cands:
        return None, hand_detected
    cands.sort(key=lambda t: t[0], reverse=True)
    c, x1, y1, x2, y2, cx, cy, bw, bh = cands[0]
    return {
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "cx": cx, "cy": cy, "w": bw, "h": bh, "conf": c,
    }, hand_detected


def estimate_box_height_cm(depth_path: Path, box: dict, rgb_shape: tuple):
    """用 16-bit 毫米深度图估算盒子物理高度（带倾斜桌面线性平面拟合矫正）。"""
    if box is None or not depth_path.exists():
        return None
    d = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if d is None or d.ndim != 2:
        return None
    dh, dw = d.shape[:2]
    rh, rw = rgb_shape[:2]
    sx, sy = dw / max(rw, 1), dh / max(rh, 1)

    x1, y1, x2, y2 = box["x1"] * sx, box["y1"] * sy, box["x2"] * sx, box["y2"] * sy
    cx, cy, bw, bh = box["cx"] * sx, box["cy"] * sy, box["w"] * sx, box["h"] * sy

    # 沿工作区 y=0.30~0.92 采样 12 条横带（掩蔽掉盒子±15%区域），拟合倾斜桌面 z_table(y) = m*y + b
    mx1, my1 = max(0, int(x1 - 0.15 * bw)), max(0, int(y1 - 0.15 * bh))
    mx2, my2 = min(dw, int(x2 + 0.15 * bw)), min(dh, int(y2 + 0.15 * bh))
    pts_y, pts_z = [], []
    for row_frac in np.linspace(0.30, 0.92, 12):
        ry = int(row_frac * dh)
        band = d[max(0, ry - 8):min(dh, ry + 8), :].copy()
        if my1 <= ry <= my2:
            band[:, mx1:mx2] = 0
        valid = band[(band > 400) & (band < 2000)]
        if valid.size > 200:
            pts_y.append(float(ry))
            pts_z.append(float(np.percentile(valid, 80)))

    if len(pts_y) >= 3:
        py = np.array(pts_y, dtype=float)
        pz = np.array(pts_z, dtype=float)
        coef = None
        for _ in range(3):
            coef = np.polyfit(py, pz, 1)
            resid = np.abs(pz - np.polyval(coef, py))
            keep = resid <= max(18.0, float(np.median(resid)) * 2.5)
            if int(keep.sum()) >= 3:
                py, pz = py[keep], pz[keep]
        z_table_local = float(np.polyval(coef, cy))
    else:
        table_roi = d[int(0.35 * dh):int(0.95 * dh), :]
        valid_t = table_roi[(table_roi > 250) & (table_roi < 2500)]
        if valid_t.size < 100:
            return None
        z_table_local = float(np.percentile(valid_t, 85))

    # 盒顶区域深度：取中央 60% 区域 65% 分位，避开机械臂近点干扰
    bx1 = max(0, int(cx - 0.30 * bw))
    bx2 = min(dw, int(cx + 0.30 * bw))
    by1 = max(0, int(cy - 0.30 * bh))
    by2 = min(dh, int(cy + 0.30 * bh))
    if bx2 <= bx1 or by2 <= by1:
        return None
    box_roi = d[by1:by2, bx1:bx2]
    valid_b = box_roi[(box_roi > 300) & (box_roi < 2000)]
    if valid_b.size < 20:
        return None
    z_box = float(np.percentile(valid_b, 65))
    return round(max(0.0, (z_table_local - z_box) / 10.0), 1)


def score_run(model: YOLO, run_dir: Path, conf: float = 0.25, device: str = ""):
    inf_path = run_dir / "inference.jsonl"
    run_meta_path = run_dir / "run.json"
    if not inf_path.exists():
        return None
    rows = [json.loads(line) for line in open(inf_path) if line.strip()]
    if len(rows) < 2:
        return None
    meta = json.loads(run_meta_path.read_text()) if run_meta_path.exists() else {}
    model_name = Path(meta.get("model_dir", "unknown")).name

    # 读取 control.jsonl 用于物理校验层（过载跟随误差 / 物理限位碰撞）
    ctrl_rows = []
    ctrl_path = run_dir / "control.jsonl"
    if ctrl_path.exists():
        ctrl_rows = [json.loads(line) for line in open(ctrl_path) if line.strip()]
    ctrl_hz = float(meta.get("control_hz", 15.0) or 15.0)
    chunk_steps = float(meta.get("action_steps", 50) or 50)
    chunk_dur_s = chunk_steps / max(ctrl_hz, 1.0)

    # 用 camera_captured_at 对齐真实推理时间戳（比估算 chunk_dur_s 精确，避免步间串帧/重复扣分）
    raw_req_ts = []
    for r in rows:
        cc = r.get("camera_captured_at") or {}
        vals = [float(v) for v in cc.values() if isinstance(v, (int, float))] if isinstance(cc, dict) else []
        raw_req_ts.append(min(vals) if vals else None)
    if all(t is not None for t in raw_req_ts):
        t0_abs = raw_req_ts[0]
        req_ts = [float(t - t0_abs) for t in raw_req_ts]
    else:
        req_ts = [idx * chunk_dur_s for idx in range(len(rows))]

    # 逐 request 检测快递位置、人手介入与物理高度(如有深度图)
    dets = []
    hands = []
    img_paths = []
    for i, r in enumerate(rows):
        req_id = int(r.get("request_id", i + 1))
        src_img = run_dir / "inputs" / f"request_{req_id:05d}_source.jpg"
        depth_img = run_dir / "inputs" / f"request_{req_id:05d}_depth.png"
        img_paths.append(str(src_img))
        if not src_img.exists():
            dets.append(None)
            hands.append(False)
            continue
        bgr = cv2.imread(str(src_img))
        if bgr is None:
            dets.append(None)
            hands.append(False)
            continue
        top = crop_top_view(bgr)
        box, has_hand = detect_parcel(model, top, conf=conf, device=device)
        if box is not None:
            box["height_cm"] = estimate_box_height_cm(depth_img, box, top.shape)
        dets.append(box)
        hands.append(has_hand)

    # 逐 chunk 评估物理结果 (req[i] 的动作执行后到达 req[i+1] 的画面与状态)
    chunks = []
    for i in range(len(rows) - 1):
        r0, r1 = rows[i], rows[i + 1]
        if not r0.get("accepted_by_buffer", True):
            chunks.append({
                "chunk_idx": i,
                "request_id": r0.get("request_id", i + 1),
                "label": "SKIP_STALE",
                "label_zh": LABEL_ZH.get("SKIP_STALE", "SKIP_STALE"),
                "reward": 0.0,
                "reason": "过期丢弃块，未执行",
            })
            continue

        st0, st1 = r0["state_action_deg"], r1["state_action_deg"]
        d_l_pan = abs(st1["left_shoulder_pan.pos"] - st0["left_shoulder_pan.pos"])
        d_r_pan = abs(st1["right_shoulder_pan.pos"] - st0["right_shoulder_pan.pos"])
        l_lift_min = min(st0["left_shoulder_lift.pos"], st1["left_shoulder_lift.pos"])
        r_lift_min = min(st0["right_shoulder_lift.pos"], st1["right_shoulder_lift.pos"])
        active_arm = "left" if d_l_pan > d_r_pan else "right"
        max_pan_move = max(d_l_pan, d_r_pan)

        b0, b1 = dets[i], dets[i + 1]
        dx = (b1["cx"] - b0["cx"]) if (b0 and b1) else None
        dy = (b1["cy"] - b0["cy"]) if (b0 and b1) else None

        # 前溯/后溯最近的有效检测框（最多跨 2 帧），防止临时遮挡漏判滑空
        prev_b = next((dets[k] for k in range(i, max(-1, i - 3), -1) if dets[k] is not None), None)
        next_b = next((dets[k] for k in range(i + 1, min(len(dets), i + 4)) if dets[k] is not None), None)
        l_push_left = st1["left_shoulder_pan.pos"] - st0["left_shoulder_pan.pos"]
        r_push_left = st1["right_shoulder_pan.pos"] - st0["right_shoulder_pan.pos"]

        # 规则打分：在顶视图中向左推 => cx 减小 (dx < 0)
        reward = 0.0
        label = "NEUTRAL"
        reason = ""
        is_right_retreat = (
            st0["right_shoulder_pan.pos"] > 25.0
            and st1["right_shoulder_pan.pos"] < st0["right_shoulder_pan.pos"] - 15.0
        )
        width_jump = (
            abs(b1["w"] - b0["w"]) / max(b0["w"], 1.0)
            if (b0 and b1)
            else 0.0
        )
        is_left_retreat = (
            st0["left_shoulder_pan.pos"] > 10.0
            and st1["left_shoulder_pan.pos"] < st0["left_shoulder_pan.pos"] - 12.0
        )
        if hands[i] or hands[i + 1]:
            reward = 0.0
            label = "HUMAN_INTERVENTION"
            reason = "画面检测到人手介入扶/挪快递，本步不计机械臂奖惩"
        elif dx is None:
            # 结合动作信息 + 跨多帧锚定（同时检查中心 cx 和左边缘 x1，防止右侧电机被框入导致中心假漂移）
            span_not_moved = (
                prev_b is not None
                and next_b is not None
                and (
                    abs(next_b["cx"] - prev_b["cx"]) < 26.0
                    or abs(next_b["x1"] - prev_b["x1"]) < 25.0
                )
            )
            # 遮挡解除瞬间：若跨遮挡净向左推进 >= 40px，补记跨遮挡成功推进
            span_dx_clear = (b1["cx"] - prev_b["cx"]) if (b0 is None and b1 is not None and prev_b is not None) else None
            if span_dx_clear is not None and span_dx_clear <= -40.0:
                prev_st = rows[max(0, i - 1)]["state_action_deg"]
                span_r_push = max(r_push_left, st0["right_shoulder_pan.pos"] - prev_st["right_shoulder_pan.pos"])
                span_l_push = max(l_push_left, st0["left_shoulder_pan.pos"] - prev_st["left_shoulder_pan.pos"])
                span_r_lift = min(r_lift_min, prev_st["right_shoulder_lift.pos"])
                span_l_lift = min(l_lift_min, prev_st["left_shoulder_lift.pos"])
                if prev_b["cx"] >= 260.0 and span_r_push > 15.0 and span_r_lift < -85.0:
                    bonus = min(1.0, abs(span_dx_clear) / 150.0)
                    reward = round(1.0 + bonus, 2)
                    label = "GOOD_RIGHT_PUSH"
                    dx = span_dx_clear
                    b0 = prev_b
                    reason = f"跨遮挡确认：右臂向左推走 {abs(span_dx_clear):.0f}像素（横坐标 {prev_b['cx']:.0f}→{b1['cx']:.0f}）"
                elif prev_b["cx"] < 380.0 and span_l_push > 15.0 and span_l_lift < -85.0:
                    bonus = min(1.0, abs(span_dx_clear) / 150.0)
                    reward = round(1.0 + bonus, 2)
                    label = "GOOD_LEFT_PUSH"
                    dx = span_dx_clear
                    b0 = prev_b
                    reason = f"跨遮挡确认：左臂向左推走 {abs(span_dx_clear):.0f}像素（横坐标 {prev_b['cx']:.0f}→{b1['cx']:.0f}）"
                else:
                    reward = 0.0
                    label = "OCCLUDED_OR_NODET"
                    reason = f"遮挡解除后位移 {span_dx_clear:+.0f}像素（未匹配有效主动推臂，不误发奖励）"
            elif span_not_moved and not is_right_retreat:
                span_dx = next_b["x1"] - prev_b["x1"]
                if r_push_left > 20.0 and prev_b["cx"] >= 280.0:
                    reward = -1.0
                    if r_lift_min > -115.0:
                        label = "MISS_RIGHT_SHALLOW"
                        reason = f"动作+跨帧确认：右臂下压偏浅({r_lift_min:.1f}°)没压到推空，左推 {r_push_left:.1f}° 后盒子左沿未动({span_dx:+.0f}px)"
                    else:
                        label = "MISS_RIGHT_OFFSET"
                        reason = f"动作+跨帧确认：右臂压深({r_lift_min:.1f}°)但位置偏了未碰实，盒子左沿未动({span_dx:+.0f}px)"
                elif l_push_left > 15.0 and prev_b["cx"] < 380.0:
                    reward = -1.0
                    if l_lift_min > -110.0:
                        label = "MISS_LEFT_SHALLOW"
                        reason = f"动作+跨帧确认：左臂下压偏浅({l_lift_min:.1f}°)没压到推空，左推 {l_push_left:.1f}° 后盒子左沿未动({span_dx:+.0f}px)"
                    else:
                        label = "MISS_LEFT_OFFSET"
                        reason = f"动作+跨帧确认：左臂压深({l_lift_min:.1f}°)但位置偏了未碰实，盒子左沿未动({span_dx:+.0f}px)"
                elif i == 0 and active_arm == "right" and r_push_left < -10.0:
                    reward = 0.0
                    label = "PREPARE_REACH"
                    reason = f"右臂起步向右就位（摆动 {d_r_pan:.1f}°）"
                elif active_arm == "left" and prev_b["cx"] >= 380.0:
                    reward = 0.0
                    label = "NEUTRAL"
                    reason = f"盒子仍在最右侧(横坐标 {prev_b['cx']:.0f})，超出左臂可达区，不误罚左臂"
                else:
                    reward = 0.0
                    label = "OCCLUDED_OR_NODET"
                    reason = f"盒子临时被遮挡（无有效左推动作，前={'有' if b0 else '无'}，后={'有' if b1 else '无'}）"
            # 仅在盒子已非常靠左(cx0 < 180)且左臂确实推到位(L_pan > 35°)时判出画，否则排查是否被抽飞/遮挡
            elif b0 is not None and b1 is None and b0["cx"] < 180 and st1["left_shoulder_pan.pos"] > 35.0:
                reward = 1.5
                label = "GOOD_PUSH_OUT_LEFT"
                reason = f"左臂推至左侧({st1['left_shoulder_pan.pos']:.1f}°)，盒子移出左视野"
            else:
                miss_streak = 0
                for kk in range(i + 1, len(dets)):
                    if dets[kk] is None:
                        miss_streak += 1
                    else:
                        break
                if (
                    b0 is not None
                    and b1 is None
                    and b0["cx"] >= 220.0
                    and miss_streak >= 3
                    and (r_push_left > 20.0 or l_push_left > 20.0 or max_pan_move > 25.0)
                ):
                    flung_arm = "right" if (b0["cx"] >= 280.0 and d_r_pan >= d_l_pan) else "left"
                    reward = -1.5
                    label = f"BAD_{flung_arm.upper()}_FLUNG"
                    reason = (
                        f"动作+图像：{'右' if flung_arm == 'right' else '左'}臂快速扫推后"
                        f"快递连续 {miss_streak} 帧从桌面工作区消失（疑似抽飞/撞翻）"
                    )
                else:
                    reward = 0.0
                    label = "OCCLUDED_OR_NODET"
                    reason = f"盒子被机械臂遮挡或未检出（前={'有' if b0 else '无'}，后={'有' if b1 else '无'}）"
        elif is_right_retreat and dx > -25.0:
            if dx >= 20.0 and width_jump <= 0.25:
                reward = -2.0
                label = "BAD_RIGHT_DRAG_BACK"
                reason = f"动作+图像：右臂撤回未抬高（下压 {r_lift_min:.1f}°）把盒子往右带回 +{dx:.0f}像素"
            else:
                reward = 0.0
                label = "RETREAT_RESET"
                reason = f"右臂推完撤回让位（摆动 {d_r_pan:.1f}°，未带回盒子）"
        elif is_left_retreat and dx >= 20.0 and width_jump <= 0.25:
            reward = -2.0
            label = "BAD_LEFT_DRAG_BACK"
            reason = f"动作+图像：左臂撤回未抬高（下压 {l_lift_min:.1f}°）把盒子往右带回 +{dx:.0f}像素"
        elif (
            b0 is not None
            and b1 is not None
            and (
                # 体积守恒双校验：真实高度骤增(>=5.5cm) 且 顶面投影变窄/高宽比上升（排除机械臂压在盒顶造成的近点干扰）
                (
                    b0.get("height_cm") is not None
                    and b1.get("height_cm") is not None
                    and (b1["height_cm"] - b0["height_cm"]) >= 5.5
                    and (
                        b1["w"] <= b0["w"] * 0.88
                        or (b1["w"] * b1["h"]) <= (b0["w"] * b0["h"]) * 0.85
                        or ((b1["h"] / max(b1["w"], 1.0)) - (b0["h"] / max(b0["w"], 1.0))) >= 0.18
                    )
                )
                or (
                    # 无深度图时的 2D 几何近似兜底
                    (b0.get("height_cm") is None or b1.get("height_cm") is None)
                    and (b1["h"] / max(b1["w"], 1.0)) >= 1.20
                    and ((b1["h"] / max(b1["w"], 1.0)) - (b0["h"] / max(b0["w"], 1.0))) >= 0.20
                    and b1["w"] <= b0["w"] * 0.86
                    and (abs(dx) >= 30.0 or abs(dy) >= 30.0)
                )
            )
        ):
            # 盒子被推立起来/推翻：属于错误动作，绝不发绿牌奖励！
            tip_arm = "left" if (b0["cx"] < 380.0 and l_push_left >= r_push_left) else "right"
            reward = -1.5
            label = f"BAD_{tip_arm.upper()}_TIP_OVER"
            if b0.get("height_cm") is not None and b1.get("height_cm") is not None:
                reason = (
                    f"物理深度确认：{'左' if tip_arm == 'left' else '右'}臂把盒子推立起来"
                    f"（盒顶高度 {b0['height_cm']:.1f}cm→{b1['height_cm']:.1f}cm，骤增 +{b1['height_cm']-b0['height_cm']:.1f}cm）"
                )
            else:
                r0_hw = b0["h"] / max(b0["w"], 1.0)
                r1_hw = b1["h"] / max(b1["w"], 1.0)
                reason = (
                    f"{'左' if tip_arm == 'left' else '右'}臂把盒子推立起来/推翻"
                    f"（高宽比 {r0_hw:.2f}→{r1_hw:.2f}，宽度 {b0['w']:.0f}→{b1['w']:.0f}px，位移 {dx:+.0f}/{dy:+.0f}px）"
                )
        elif dy is not None and abs(dy) > 55.0 and abs(dy) > 1.2 * abs(dx) and width_jump <= 0.25:
            # 纵向跑偏大于横向推进 => 推歪/蹭偏！按哪只手臂下压更深（实际接触箱子）归属
            contact_arm = "right" if r_lift_min < l_lift_min else "left"
            reward = -1.2
            label = f"BAD_{contact_arm.upper()}_SKEW"
            reason = f"{'左' if contact_arm == 'left' else '右'}臂把盒子推歪/蹭偏（横向 {dx:+.0f}px，纵向跑偏 {dy:+.0f}px）"
        elif dx <= -25.0:
            # 物理方向 + 可达区 + 下压深度三重校验：防止把另一只没碰盒子的臂错算功劳
            left_valid = l_push_left > 10.0 and b0["cx"] < 380.0 and l_lift_min < -85.0
            right_valid = r_push_left > 10.0 and b0["cx"] >= 260.0 and r_lift_min < -85.0
            if left_valid or right_valid:
                if left_valid and right_valid:
                    push_arm = "left" if l_push_left >= r_push_left else "right"
                else:
                    push_arm = "left" if left_valid else "right"
                bonus = min(1.0, abs(dx) / 150.0)
                reward = round(1.0 + bonus, 2)
                label = f"GOOD_{push_arm.upper()}_PUSH"
                reason = f"{'左' if push_arm == 'left' else '右'}臂向左推走 {abs(dx):.0f}像素（横坐标 {b0['cx']:.0f}→{b1['cx']:.0f}）"
            else:
                reward = 0.0
                label = "NEUTRAL"
                reason = f"双臂未在可达区做有效下压左推（框抖动/顺带滑移 {abs(dx):.0f}像素，不误发奖励）"
        elif dx >= 25.0:
            if width_jump > 0.25:
                reward = 0.0
                label = "NEUTRAL"
                reason = f"检测框宽度变化 {width_jump:.0%}（遮挡解除导致中心偏移 {dx:+.0f}像素，不计推反）"
            else:
                reward = -2.0
                label = f"BAD_{active_arm.upper()}_REVERSE"
                reason = f"推反向右 +{dx:.0f}像素（横坐标 {b0['cx']:.0f}→{b1['cx']:.0f}）"
        elif abs(dx) < 18.0 and max_pan_move >= 15.0:
            # 动作+图像双边联合：必须动作方向真的在“向左推”(pan增大 > 12°)，才判滑空；往右伸去对准/准备不判罚！
            if i == 0 and active_arm == "right" and r_push_left < -10.0:
                reward = 0.0
                label = "PREPARE_REACH"
                reason = f"动作+图像：右臂起步向右就位（右摆 {r_push_left:+.1f}°，下压 {r_lift_min:.1f}°）"
            elif active_arm == "left" and l_push_left < 12.0:
                reward = 0.0
                label = "NEUTRAL"
                reason = f"动作+图像：左臂正在向右伸/调整对准（左摆 {l_push_left:+.1f}°，非左推阶段，不判滑空）"
            elif active_arm == "right" and r_push_left < 15.0:
                reward = 0.0
                label = "NEUTRAL"
                reason = f"动作+图像：右臂正在向右摆/复位（右摆 {r_push_left:+.1f}°，非左推阶段，不判滑空）"
            elif active_arm == "left" and b0["cx"] >= 380.0:
                reward = 0.0
                label = "NEUTRAL"
                reason = f"动作+图像：盒子仍在最右侧(横坐标 {b0['cx']:.0f})，未进入左臂可达区，不误罚左臂"
            else:
                reward = -1.0
                cur_lift = l_lift_min if active_arm == "left" else r_lift_min
                cur_push = l_push_left if active_arm == "left" else r_push_left
                shallow_thr = -110.0 if active_arm == "left" else -115.0
                if cur_lift > shallow_thr:
                    label = f"MISS_{active_arm.upper()}_SHALLOW"
                    reason = f"动作+图像：{'左' if active_arm == 'left' else '右'}臂向左扫推 {cur_push:+.1f}° 但下压偏浅({cur_lift:.1f}°)没压到推空（盒位移 {dx:+.0f}px）"
                else:
                    label = f"MISS_{active_arm.upper()}_OFFSET"
                    reason = f"动作+图像：{'左' if active_arm == 'left' else '右'}臂向左扫推 {cur_push:+.1f}° 且压深({cur_lift:.1f}°)但位置偏了未碰实（盒位移 {dx:+.0f}px）"
        else:
            reward = 0.0
            label = "NEUTRAL"
            reason = f"微调过渡（位移 {dx:+.0f}像素，左摆 {d_l_pan:.1f}°，右摆 {d_r_pan:.1f}°）"

        # 物理校验层①：砸桌/过载/撞限位检测（仅统计 12 个臂关节，排除 6x 减速比夹爪的正常快速开合滞后）
        t_lo = i * chunk_dur_s
        t_hi = (i + 1) * chunk_dur_s + 0.5
        seg_ctrl = [cr for cr in ctrl_rows if t_lo <= float(cr.get("elapsed_s", -1)) <= t_hi]
        arm_errs = [
            float(j.get("following_error_motor_deg", 0.0))
            for cr in seg_ctrl
            for j in cr.get("joints", [])
            if "gripper" not in str(j.get("name", ""))
        ]
        max_follow_err = max(arm_errs, default=0.0)
        had_limit_hit = any(
            bool([p for p in cr.get("projected_targets", []) if "gripper" not in str(p.get("joint", ""))])
            for cr in seg_ctrl
        )

        # 物理校验层②：双臂中央冲突干涉检测（右臂深左探且左臂深右探）
        arms_conflict = (
            (st0["right_shoulder_pan.pos"] > 40.0 and st0["left_shoulder_pan.pos"] < -30.0)
            or (st1["right_shoulder_pan.pos"] > 40.0 and st1["left_shoulder_pan.pos"] < -30.0)
        )

        # 物理校验层③：压过头/扎箱检测（contact区指令深扎过冲 / 高盒深压过头 / 纸箱压至软袋贴桌深度）
        h0_cm = b0.get("height_cm") if b0 is not None else None
        h1_cm = b1.get("height_cm") if b1 is not None else None
        if h0_cm is not None and h1_cm is not None:
            box_h_cm = min(h0_cm, h1_cm)
        else:
            box_h_cm = h0_cm if h0_cm is not None else h1_cm

        overpress_cands = []
        for arm_side in ("left", "right"):
            jname = f"{arm_side}_shoulder_lift.pos"
            arm_zh = "左" if arm_side == "left" else "右"
            max_meas = None
            max_buf = None
            max_contact_over = None
            tall_over_hit = None
            for cr in seg_ctrl:
                for j in cr.get("joints", []):
                    if str(j.get("name", "")) != jname:
                        continue
                    m_val = j.get("measured_action_deg")
                    b_val = j.get("buffer_target_action_deg")
                    if m_val is not None:
                        m_f = float(m_val)
                        max_meas = m_f if max_meas is None else max(max_meas, m_f)
                    if b_val is not None:
                        b_f = float(b_val)
                        max_buf = b_f if max_buf is None else max(max_buf, b_f)
                    if m_val is not None and b_val is not None:
                        m_f, b_f = float(m_val), float(b_val)
                        diff = b_f - m_f
                        if m_f >= 95.0:
                            max_contact_over = diff if max_contact_over is None else max(max_contact_over, diff)
                        if m_f >= 98.0 and b_f >= 115.0 and diff >= 10.0:
                            if tall_over_hit is None or diff > tall_over_hit[2]:
                                tall_over_hit = (m_f, b_f, diff)
            peak_cmd = max((v for v in (max_meas, max_buf) if v is not None), default=None)
            if max_contact_over is not None and max_contact_over >= 25.0:
                overpress_cands.append((
                    max_contact_over,
                    arm_side,
                    f"{arm_zh}臂接触箱顶后仍深压过冲 +{max_contact_over:.1f}°",
                ))
            elif box_h_cm is not None and box_h_cm >= 20.0 and (
                tall_over_hit is not None or (max_meas is not None and max_meas >= 118.0)
            ):
                if tall_over_hit is not None:
                    detail = f"实测 {tall_over_hit[0]:.1f}°/目标 {tall_over_hit[1]:.1f}°(+{tall_over_hit[2]:.1f}°)"
                    sev = tall_over_hit[2] + 10.0
                else:
                    detail = f"实测深压 {max_meas:.1f}°"
                    sev = max_meas - 100.0
                overpress_cands.append((
                    sev,
                    arm_side,
                    f"高纸箱({box_h_cm:.1f}cm){arm_zh}臂下压过头({detail})",
                ))
            elif box_h_cm is not None and box_h_cm >= 12.0 and peak_cmd is not None and peak_cmd >= 142.0:
                overpress_cands.append((
                    peak_cmd - 120.0,
                    arm_side,
                    f"纸箱({box_h_cm:.1f}cm){arm_zh}臂下压深达贴桌区({peak_cmd:.1f}°)",
                ))

        overpress_arm = None
        overpress_reason = ""
        if overpress_cands:
            overpress_cands.sort(key=lambda x: x[0], reverse=True)
            _, overpress_arm, overpress_reason = overpress_cands[0]

        physics_note = ""
        if had_limit_hit or max_follow_err > 28.0:
            reward = -2.0
            label = "UNSAFE_OVERLOAD"
            physics_note = f"跟随滞后={max_follow_err:.1f}°, 撞限位={'是' if had_limit_hit else '否'}"
            reason = f"物理校验拦截：{physics_note}（防暴力砸桌/过载，取消奖励并重罚）"
        elif arms_conflict:
            reward = -2.0
            label = "UNSAFE_COLLISION"
            physics_note = f"L_pan={st1['left_shoulder_pan.pos']:.1f}°, R_pan={st1['right_shoulder_pan.pos']:.1f}°"
            reason = f"物理校验拦截：双臂同时闯入中央冲突区（{physics_note}）"
        elif overpress_arm is not None and label != "HUMAN_INTERVENTION":
            reward = -1.5
            label = f"BAD_{overpress_arm.upper()}_OVERPRESS"
            reason = f"物理校验拦截：{overpress_reason}（取消奖励并扣分）"

        chunks.append({
            "chunk_idx": i,
            "request_id": r0.get("request_id", i + 1),
            "active_arm": active_arm,
            "d_l_pan": round(d_l_pan, 1),
            "d_r_pan": round(d_r_pan, 1),
            "l_push_left": round(l_push_left, 1),
            "r_push_left": round(r_push_left, 1),
            "l_lift_min": round(l_lift_min, 1),
            "r_lift_min": round(r_lift_min, 1),
            "max_follow_err_deg": round(max_follow_err, 1),
            "had_limit_hit": had_limit_hit,
            "arms_conflict": arms_conflict,
            "overpress_detail": overpress_reason,
            "box_before": b0,
            "box_after": b1,
            "dx_px": round(dx, 1) if dx is not None else None,
            "dy_px": round(dy, 1) if dy is not None else None,
            "label": label,
            "label_zh": LABEL_ZH.get(label, label),
            "reward": reward,
            "reason": reason,
            "img_before": img_paths[i],
            "img_after": img_paths[i + 1],
        })

    # 汇总整局总位移
    valid_dets = [(i, d) for i, d in enumerate(dets) if d is not None]
    total_dx = (valid_dets[-1][1]["cx"] - valid_dets[0][1]["cx"]) if len(valid_dets) >= 2 else None
    n_good = sum(1 for c in chunks if c["reward"] > 0)
    n_miss = sum(1 for c in chunks if c["reward"] < 0)
    return {
        "run_id": run_dir.name,
        "model": model_name,
        "num_reqs": len(rows),
        "detected_frames": len(valid_dets),
        "total_dx_px": round(total_dx, 1) if total_dx is not None else None,
        "good_chunks": n_good,
        "bad_chunks": n_miss,
        "total_reward": round(sum(c["reward"] for c in chunks), 2),
        "chunks": chunks,
    }


def save_preview(run_result: dict, out_path: Path):
    """生成该局全部步骤的顶视图检测框与纯中文奖惩标签拼图（每行 3 列，自动换行）。
    第 0 格为初始画面，后续每格显示该步**执行完后**的真实画面（青色细框=起点，绿色实框=终点，黄箭头=位移）。
    """
    try:
        font = ImageFont.truetype(ZH_FONT_PATH, 20)
    except Exception:
        font = ImageFont.load_default()
    tiles = []
    # 第 0 格：初始起点画面 (req[0])
    if run_result["chunks"]:
        c0 = run_result["chunks"][0]
        p0 = c0.get("img_before")
        if p0 and os.path.exists(p0):
            bgr0 = cv2.imread(p0)
            if bgr0 is not None:
                top0 = crop_top_view(bgr0).copy()
                b_init = c0.get("box_before")
                if b_init:
                    cv2.rectangle(top0, (int(b_init["x1"]), int(b_init["y1"])), (int(b_init["x2"]), int(b_init["y2"])), (0, 255, 0), 2)
                    cv2.circle(top0, (int(b_init["cx"]), int(b_init["cy"])), 5, (0, 255, 255), -1)
                bar_h = 36
                bar0 = np.zeros((bar_h, top0.shape[1], 3), dtype=np.uint8)
                pil_bar0 = Image.fromarray(bar0)
                draw0 = ImageDraw.Draw(pil_bar0)
                draw0.text((8, 6), "初始画面（第0帧起点）", font=font, fill=(180, 220, 255))
                tiles.append(np.vstack([cv2.cvtColor(np.array(pil_bar0), cv2.COLOR_RGB2BGR), top0]))

    for c in run_result["chunks"]:
        p = c.get("img_after")
        if not p or not os.path.exists(p):
            continue
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        top = crop_top_view(bgr).copy()
        b0 = c.get("box_before")
        b1 = c.get("box_after")
        if b0:
            # 青色细框标出本步执行前的旧位置
            cv2.rectangle(top, (int(b0["x1"]), int(b0["y1"])), (int(b0["x2"]), int(b0["y2"])), (255, 220, 0), 1)
        if b1:
            # 绿色实框标出本步执行后的新位置
            cv2.rectangle(top, (int(b1["x1"]), int(b1["y1"])), (int(b1["x2"]), int(b1["y2"])), (0, 255, 0), 2)
            cv2.circle(top, (int(b1["cx"]), int(b1["cy"])), 5, (0, 255, 255), -1)
        if b0 and b1:
            cv2.arrowedLine(
                top,
                (int(b0["cx"]), int(b0["cy"])),
                (int(b1["cx"]), int(b1["cy"])),
                (0, 255, 255),
                2,
                tipLength=0.25,
            )
        # 顶部加纯黑底条并用 PIL 写纯中文
        bar_h = 36
        bar = np.zeros((bar_h, top.shape[1], 3), dtype=np.uint8)
        pil_bar = Image.fromarray(bar)
        draw = ImageDraw.Draw(pil_bar)
        rgb_color = (80, 255, 100) if c["reward"] > 0 else ((255, 80, 80) if c["reward"] < 0 else (220, 220, 220))
        zh_label = LABEL_ZH.get(c["label"], c["label"])
        dx_str = f"位移{c['dx_px']:+.0f}px" if c.get("dx_px") is not None else "未检出"
        h_cm = b1.get("height_cm") if b1 else None
        h_str = f" | 高{h_cm:.1f}cm" if h_cm is not None else ""
        txt = f"第{c['chunk_idx']+1}步结果 | {zh_label} ({c['reward']:+.1f}分) | {dx_str}{h_str}"
        draw.text((8, 6), txt, font=font, fill=rgb_color)
        bar_bgr = cv2.cvtColor(np.array(pil_bar), cv2.COLOR_RGB2BGR)
        tiles.append(np.vstack([bar_bgr, top]))
    if not tiles:
        return
    cols = 3
    while len(tiles) % cols != 0:
        tiles.append(np.zeros_like(tiles[0]))
    rows_img = [np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]
    grid = np.vstack(rows_img)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def write_chinese_report(results: list, out_dir: Path):
    """生成纯中文 Markdown 审查报告。"""
    lines = [
        "# 摄像头裁判 · 真机评测自动奖惩审查报告\n",
        "- **🟢 奖励（正分）**：快递盒被明显向左推动（后续训练时**划重点多学**）",
        "- **🔴 惩罚（负分）**：机械臂在盒顶大幅扫动但盒子没动（**滑空错题**，后续训练时**专门扣分惩罚**）",
        "- **⚪ 中性（0分）**：起步就位、推完撤回让位、微调或被机械臂遮挡\n",
    ]
    for r in results:
        img_name = f"preview_{r['run_id']}.jpg"
        lines.append(f"## 局次 `{r['run_id']}`（模型：`{r['model']}`）")
        lines.append(
            f"- **识别率**：{r['detected_frames']}/{r['num_reqs']} 帧 ｜ "
            f"**总横向位移**：`{r['total_dx_px']}` 像素（负值 = 向左推） ｜ "
            f"**绿牌**：{r['good_chunks']} 段 ｜ **红牌错题**：{r['bad_chunks']} 段 ｜ **总分**：`{r['total_reward']:+.2f}`\n"
        )
        if (out_dir / img_name).exists():
            lines.append(f"![{r['run_id']}]({img_name})\n")
        lines.append("| 步骤 | 裁判结果 | 分数 | 具体说明 |")
        lines.append("|---|---|---:|---|")
        for c in r["chunks"]:
            icon = "🟢" if c["reward"] > 0 else ("🔴" if c["reward"] < 0 else "⚪")
            zh = LABEL_ZH.get(c["label"], c["label"])
            lines.append(f"| 第 {c['chunk_idx']+1} 步 | {icon} {zh} | `{c['reward']:+.1f}` | {c['reason']} |")
        lines.append("")
    report_path = out_dir / "裁判审查报告.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _merge_reward_results(out_json: Path, new_results: list) -> list:
    """将本次评分结果按 run_id 合并更新进既有 reward_scores.json，并按时间顺序排列。"""
    by_id = {}
    if out_json.exists():
        try:
            existing = json.loads(out_json.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                for item in existing:
                    if isinstance(item, dict) and item.get("run_id"):
                        by_id[str(item["run_id"])] = item
        except Exception:
            pass
    for item in new_results:
        if isinstance(item, dict) and item.get("run_id"):
            by_id[str(item["run_id"])] = item
    return [by_id[k] for k in sorted(by_id.keys())]


def main():
    parser = argparse.ArgumentParser(description="LingBot 真机日志摄像头裁判自动打分")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="YOLO 快递检测权重路径")
    parser.add_argument("--log-root", default=DEFAULT_LOG_ROOT, help="lingbot_eval 日志根目录")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="输出目录")
    parser.add_argument("--limit", type=int, default=12, help="扫描最近 N 局")
    parser.add_argument("--model-filter", default="", help="只保留模型名包含该子串的局次，如 clean58")
    parser.add_argument("--run-id", default="", help="仅评分指定 run_id 局次目录")
    parser.add_argument("--merge", action="store_true", help="将新评分结果合并更新到既有 reward_scores.json")
    parser.add_argument("--device", default="", help="推理设备（如 cpu / cuda:0，留空自动且显存不足回退 CPU）")
    parser.add_argument("--conf", type=float, default=0.12, help="YOLO 置信度阈值")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_id = str(args.run_id or "").strip()
    if run_id:
        target_dir = Path(args.log_root) / run_id
        if not target_dir.is_dir() or not (target_dir / "inference.jsonl").is_file():
            print(f"[裁判错误] 评测日志目录或 inference.jsonl 不存在: {target_dir}")
            raise SystemExit(1)
        run_dirs = [target_dir]
    else:
        all_dirs = sorted(Path(args.log_root).glob("2026*"))
        if args.model_filter:
            filtered = []
            for d in all_dirs:
                meta_p = d / "run.json"
                if meta_p.exists() and args.model_filter in meta_p.read_text(errors="ignore"):
                    filtered.append(d)
            run_dirs = filtered[-args.limit:]
        else:
            run_dirs = all_dirs[-args.limit:]

    print(f"[裁判] 加载快递检测模型: {args.model}")
    yolo = load_detector(args.model)
    print(f"[裁判] 模型类别: {yolo.names}")

    results = []
    total_good = 0
    total_bad = 0
    for d in run_dirs:
        res = score_run(yolo, d, conf=args.conf, device=args.device)
        if res is None:
            continue
        results.append(res)
        total_good += res["good_chunks"]
        total_bad += res["bad_chunks"]
        print(
            f"\n=== {res['run_id']} ({res['model']}) | 检出 {res['detected_frames']}/{res['num_reqs']} 帧 | "
            f"总位移 dx={res['total_dx_px']}px | 绿牌={res['good_chunks']} 红牌={res['bad_chunks']} 总分={res['total_reward']:+.2f} ==="
        )
        for c in res["chunks"]:
            icon = "🟢" if c["reward"] > 0 else ("🔴" if c["reward"] < 0 else "⚪")
            print(f"  {icon} chunk[{c['chunk_idx']}] {c['label']:20s} R={c['reward']:+5.2f} | {c['reason']}")

    if run_id and not results:
        print(f"[裁判错误] 局次 {run_id} 有效推理步骤不足 2 步，无法完成打分")
        raise SystemExit(1)

    # 为每局保存纯中文可视化核验拼图，并生成纯中文审查报告
    for r in results:
        save_preview(r, out_dir / f"preview_{r['run_id']}.jpg")

    out_json = out_dir / "reward_scores.json"
    all_results = _merge_reward_results(out_json, results) if args.merge else results
    out_json.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = write_chinese_report(all_results, out_dir)
    print(f"\n[裁判完成] 本次评分 {len(results)} 局 | 绿牌正例 {total_good} 段 | 红牌错题 {total_bad} 段")
    print(f"[中文报告] {report_path}")
    print(f"[数据文件] {out_json}")


if __name__ == "__main__":
    main()
