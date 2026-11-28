"""Pure-Python B601 dataset and launch contract. No ML or hardware imports."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

LEROBOT_REVISION = 'b00571809f7cab69abeee19744d8dd3c18977aa2'
BASE_REVISION = '32d0a32a881c351d28b6c970ab4ecbc119d29e79'
JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_yaw', 'wrist_roll', 'gripper']
NAMES = [f'{side}_{joint}.pos' for side in ('left', 'right') for joint in JOINTS]
CAMERAS = ['observation.images.camera_top', 'observation.images.camera_wrist_left',
           'observation.images.camera_wrist_right']
DEFAULTS = {
    'base_model': 'lerobot/lingbot_vla_v2_base', 'base_revision': BASE_REVISION,
    'dataset_dir': '/data/datasets/all_1', 'repo_id': 'local/all_1',
    'output_dir': '/models/rebot/lingbot_vla_v2_parcel_v1',
    'gpus': 8, 'batch_size': 1, 'grad_accum': 4, 'steps': 20000,
    'learning_rate': 1e-5, 'mode': 'lora', 'lora_rank': 16,
    'n_action_steps': 16, 'workers': 4, 'save_freq': 1000,
    'camera_map': {
        'observation.images.left_深度相机': CAMERAS[0],
        'observation.images.left_左': CAMERAS[1],
        'observation.images.left_右': CAMERAS[2],
    },
}


def normalize(values=None):
    if values is not None and not isinstance(values, dict):
        raise ValueError('微调配置必须为JSON对象')
    unknown = set(values or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError('未知微调参数：' + ', '.join(sorted(unknown)))
    cfg = copy.deepcopy(DEFAULTS)
    cfg.update(copy.deepcopy(values or {}))
    limits = {'gpus': (1, 8), 'batch_size': (1, 128), 'grad_accum': (1, 256),
              'steps': (1, 10000000), 'lora_rank': (1, 256), 'n_action_steps': (1, 50),
              'workers': (0, 32), 'save_freq': (1, 1000000)}
    for key, (low, high) in limits.items():
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f'{key}必须为{low}–{high}的整数')
    lr = cfg['learning_rate']
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or not 0 < lr <= 1e-3:
        raise ValueError('learning_rate必须大于0且不超过0.001')
    if cfg['mode'] not in ('lora', 'full'):
        raise ValueError('mode必须为lora或full')
    for key in ('dataset_dir', 'output_dir'):
        value = cfg[key]
        if not isinstance(value, str) or not PurePosixPath(value).is_absolute() or '\x00' in value:
            raise ValueError(key + '必须为远端Linux绝对路径')
        if PurePosixPath(value) == PurePosixPath('/') or '..' in PurePosixPath(value).parts:
            raise ValueError(key + '不能为根目录或含有上级目录跳转')
    data, output = PurePosixPath(cfg['dataset_dir']), PurePosixPath(cfg['output_dir'])
    if data == output or data in output.parents or output in data.parents:
        raise ValueError('输出目录与原始数据集不能互相包含，避免修改或覆盖数据')
    if not isinstance(cfg['repo_id'], str) or not re.fullmatch(r'[\w.-]+/[\w.-]+', cfg['repo_id'], re.ASCII):
        raise ValueError('repo_id格式应为用户/数据集')
    base = cfg['base_model']
    if not isinstance(base, str) or not (base.startswith('/') or re.fullmatch(r'[\w.-]+/[\w.-]+', base, re.ASCII)):
        raise ValueError('base_model必须为Hub模型ID或远端绝对路径')
    if not isinstance(cfg['base_revision'], str) or not re.fullmatch(r'[\w./-]+', cfg['base_revision']):
        raise ValueError('base_revision必须为有效提交或版本')
    mapping = cfg['camera_map']
    # The Web autosave stores the three sources atomically as an ordered array;
    # JSON dictionary deep-merges cannot remove a renamed source key.
    if isinstance(mapping, list):
        if len(mapping) != 3 or not all(isinstance(v, str) for v in mapping):
            raise ValueError('相机源数组必须按顶部、左腕、右腕提供三个完整键')
        mapping = cfg['camera_map'] = dict(zip(mapping, CAMERAS))
    if (not isinstance(mapping, dict) or len(mapping) != 3 or
            not all(isinstance(v, str) for v in mapping.values()) or set(mapping.values()) != set(CAMERAS)):
        raise ValueError('必须唯一指定顶部、左腕、右腕三个RGB相机映射')
    if any(not isinstance(k, str) or not k.startswith('observation.images.') for k in mapping):
        raise ValueError('相机源必须使用数据集完整observation.images.*键')
    return cfg


def slots(key):
    # Dataset order: left6,left_gripper,right6,right_gripper. No unit conversion.
    return {
        f'{key}.arm.position': {'origin_keys': [{key: {'start': 0, 'end': 6}},
                                              {key: {'start': 7, 'end': 13}}]},
        f'{key}.effector.position': {'origin_keys': [{key: {'start': 6, 'end': 7}},
                                                   {key: {'start': 13, 'end': 14}}]},
    }


def inspect_dataset(cfg):
    root = Path(cfg['dataset_dir']).resolve()
    info_path = root / 'meta/info.json'
    info = json.loads(info_path.read_text('utf-8'))
    if not str(info.get('codebase_version', '')).startswith('v3.'):
        raise ValueError('此入口使用LeRobot v3数据；请先用官方工具转换旧数据副本')
    if int(info.get('total_episodes', 0)) < 1 or int(info.get('total_frames', 0)) < 1:
        raise ValueError('数据集没有已完成的剧集/帧')
    features = info.get('features', {})
    for key in ('observation.state', 'action'):
        spec = features.get(key, {})
        if spec.get('shape') != [14] or spec.get('names') != NAMES:
            raise ValueError(key + '必须为标准B601左右各7维顺序；不能猜测或交换关节')
    cameras = {k for k in features if k.startswith('observation.images.')}
    if cameras != set(cfg['camera_map']):
        raise ValueError('相机映射与数据集不一致：' + ', '.join(sorted(cameras)))
    if not next((root / 'data').rglob('*.parquet'), None):
        raise ValueError('缺少数据集parquet文件')
    for key in cameras:
        spec = features[key]
        shape = spec.get('shape', [])
        if spec.get('dtype') != 'video' or len(shape) != 3 or shape[-1] != 3 or min(shape) < 1:
            raise ValueError(key + '必须为HWC三通道RGB视频')
        if not next((root / 'videos' / key).rglob('*.mp4'), None):
            raise ValueError('缺少视频文件：' + key)
    stats = root / 'meta/stats.json'
    statistics = json.loads(stats.read_text('utf-8'))
    for key in ('observation.state', 'action'):
        for name in ('mean', 'std'):
            values = statistics.get(key, {}).get(name, [])
            if (len(values) != 14 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values)
                    or (name == 'std' and any(v < 0 for v in values))):
                raise ValueError(f'{key}缺少有效的14维{name}统计')
    return {'dataset_dir': str(root), 'episodes': info['total_episodes'], 'frames': info['total_frames'],
            'action_names': NAMES, 'state_names': NAMES,
            'info_sha256': hashlib.sha256(info_path.read_bytes()).hexdigest(),
            'stats_sha256': hashlib.sha256(stats.read_bytes()).hexdigest()}


def native_arguments(cfg, base_model=None):
    cfg = normalize(cfg)
    args = [f"--policy.path={base_model or cfg['base_model']}",
            f"--dataset.repo_id={cfg['repo_id']}", f"--dataset.root={cfg['dataset_dir']}",
            '--dataset.video_backend=pyav',
            f"--output_dir={cfg['output_dir']}", '--policy.device=cuda', '--policy.push_to_hub=false',
            '--policy.gradient_checkpointing=true', '--policy.freeze_vision_encoder=true',
            f"--policy.n_action_steps={cfg['n_action_steps']}",
            f"--policy.optimizer_lr={cfg['learning_rate']}",
            f"--policy.scheduler_decay_lr={cfg['learning_rate']}",
            '--policy.scheduler_warmup_steps=' + str(min(1000, max(1, cfg['steps'] // 10))),
            f"--steps={cfg['steps']}", f"--batch_size={cfg['batch_size']}",
            f"--num_workers={cfg['workers']}", f"--save_freq={cfg['save_freq']}", '--log_freq=10',
            '--env_eval_freq=0', '--checkpoint_format=safetensors', '--trackio.enable=false',
            f"--parallelism.dp_shard={cfg['gpus']}", '--accelerator.mixed_precision=bf16',
            f"--accelerator.gradient_accumulation.steps={cfg['grad_accum']}",
            '--rename_map=' + json.dumps(cfg['camera_map'], ensure_ascii=False),
            '--policy.state_slots=' + json.dumps(slots('observation.state')),
            '--policy.action_slots=' + json.dumps(slots('action'))]
    if cfg['mode'] == 'lora':
        # Use the policy's official q/k/v/o targets and trainable MoE gate hooks.
        args += ['--peft.method_type=LORA', f"--peft.r={cfg['lora_rank']}"]
    return args


def plan(values=None):
    cfg = normalize(values)
    return {'config': cfg, 'policy_type': 'lingbot_vla_v2', 'execution': 'remote_only',
            'lerobot_revision': LEROBOT_REVISION,
            'effective_batch_size': cfg['gpus'] * cfg['batch_size'] * cfg['grad_accum'],
            'command': 'python train_remote.py --config training.json --execute',
            'check_command': 'python train_remote.py --config training.json --check',
            'native_arguments': native_arguments(cfg),
            'note': '在远端独立Python 3.12环境运行；保持官方深度/视频蒸馏教师，本机只生成配置，不启动训练。'}
