"""B601-DM 双臂协与真机评估。"""
import os
from pathlib import Path
import sys


def dispatch_dual_action(left_arm, right_arm, action):
    """双臂在同一控制周期内拆分并下发一帧动作。"""
    left = {}
    right = {}
    for key,value in action.items():
        if key.startswith("left_"):
            new_key = key.removeprefix("left_")
            left[new_key] = value
        elif key.startswith("right_"):
            new_key = key.removeprefix("right_")
            right[new_key] = value
    sent_left = left_arm.send_action(left)
    sent_right = right_arm.send_action(right)
    
    result = {}
    for key,value in sent_left.items():
        result["left_"+ key] = value
    for key,value in sent_right:
        result["right" + key] = value
    return result

def checkpoint(self, hold=None, *, value=0.0):
    """
    等待同伴机械臂到达，期间持续调用 hold 回调维持本臂力矩。
    """
    self.check()
    time = time()
    deadline = time.monotonic() + self.timeout
    with self.condition:
        generation = self.generation
        self.values.setdefault(generation, []).append(value)
        self.arrivals += 1
        if self.arrivals == self.participants:
            result = self.results[generation] = max(self.values.pop(generation))
            self.arrivals = 0
            self.generation += 1
            self.condition.notify_all()
            return result

    while True:
        self.check()
        with self.condition:
            if generation != self.generation:
                return self.results[generation]
            self.condition.wait(0.03)
        self.check()
        if time.monotonic() > deadline:
            self.abort()
            raise
        if hold is not None:
            hold()
def run(left_port, right_port):
    """结束后由驱动协调归零和失能。"""
    root = Path(__file__).resolve().parents[3]
    command = [
        sys.executable, "-u", str(root / "backend" / "replay_entry.py"),
        "--half-speed",
        "--robot.type=bi_seeed_b601_dm_follower",
        f"--robot.left_arm.port={left_port}",
        "--robot.left_arm.id=left_follower",
        f"--robot.right_arm.port={right_port}",
        "--robot.right_arm.id=right_follower",
        "--dataset.repo_id=zx2",
        "--dataset.root=/home/legion/.cache/huggingface/lerobot/hui3",
        "--dataset.episode=0",
        "--play_sounds=false",
    ]
    os.execv(sys.executable, command)


def main():
    try:
        left = int(input("左从臂 ttyACM 编号（例如 0）："))
        right = int(input("右从臂 ttyACM 编号（例如 1）："))
    except ValueError:
        raise SystemExit("请输入数字串口编号。") from None
    if min(left, right) < 0 or left == right:
        raise SystemExit("左右从臂须使用不同的非负串口编号。")
    run(f"/dev/ttyACM{left}", f"/dev/ttyACM{right}")


if __name__ == "__main__":
    main()

