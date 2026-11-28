"""Adapter for the official Robbyant export and the existing shared-memory actor."""

import os
from pathlib import Path
import sys


def native_plan(cfg, checkpoint):
    native = cfg.get('lingbot_native')
    if not isinstance(native, dict):
        raise ValueError('lingbot_native 必须为配置对象')
    paths = {}
    for key in ('repo', 'robot_config', 'norm_stats', 'tokenizer'):
        value = native.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError('请填写 lingbot_native.' + key)
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path(cfg['_root']) / path
        paths[key] = str(path.resolve())
    if not (Path(paths['repo']) / 'deploy/lingbot_vla_v2_policy.py').is_file():
        raise ValueError('找不到官方 LingBot 原生推理代码')
    for key in ('robot_config', 'norm_stats'):
        if not Path(paths[key]).is_file():
            raise ValueError('找不到训练导出的 ' + key)
    if not (Path(paths['tokenizer']) / 'config.json').is_file():
        raise ValueError('找不到本机 Qwen3-VL tokenizer 配置')
    if len(checkpoint.parents) < 3 or not (checkpoint.parents[2] / 'lingbotvla_cli.yaml').is_file():
        raise ValueError('请保留官方 checkpoint 目录结构及训练输出根目录的 lingbotvla_cli.yaml')
    if not any(checkpoint.glob('*.safetensors')):
        raise ValueError('缺少 LingBot 原生推理导出权重（safetensors）')
    keys = ['observation.images.' + camera['name'] for camera in cfg['cameras']]
    mapping = native.get('camera_map', dict(zip(keys, keys)))
    if (not isinstance(mapping, dict) or set(mapping) != set(keys) or
            not all(isinstance(v, str) and v.startswith('observation.images.') for v in mapping.values()) or
            len(set(mapping.values())) != 3):
        raise ValueError('LingBot 相机映射必须一一对应三路相机和训练配置')
    return {**paths, 'camera_map': mapping, 'image_shape': (3, 360, 640)}


def observation_payload(observation, task, camera_map):
    return {**{target: observation[source] for source, target in camera_map.items()},
            'observation.state': observation['observation.state'], 'task': task}


def open_policy(native, model_path, requested_steps, device):
    if not device.startswith('cuda'):
        raise ValueError('Robbyant 原生 LingBot 推理需要 CUDA')

    import numpy as np
    import torch

    sys.path.insert(0, native['repo'])
    os.environ['QWEN3VL_PATH'] = native['tokenizer']
    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
    from lingbotvla.data.vla_data.utils import FeatureTransform

    policy = LingbotVLAv2Server(path_to_pi_model=model_path, robot_norm_path=native['norm_stats'],
                                chunk_ret=True, use_length=-1, use_compile=False)
    horizon = int(policy.config.chunk_size)
    count = min(requested_steps or horizon, horizon)
    if not 1 <= count <= 1000:
        raise ValueError('LingBot 动作块长度无效')
    # Load the same mapping used for training. Use the YAML path expected by FeatureTransform.
    transform = FeatureTransform(native['robot_config'], policy.data_config, policy.config, policy.processor,
                                 chunk_size=horizon, norm_stats_path=native['norm_stats'])
    if (set(transform.org_features['states']) != {'observation.state'} or
            set(transform.org_features['actions']) != {'action'} or
            set(transform.org_features['images']) != set(native['camera_map'].values())):
        raise ValueError('LingBot 训练映射须从原始 observation.state / action 和三路相机还原 B601 契约')
    policy.vla.feature_transform = transform
    policy.action_key = transform.org_features['actions']
    # The inverse mappings must return each of the original 14 dimensions in raw dataset order.
    for key in ('observation.state', 'action'):
        inverse = transform.key_reverse_mapping.get(key)
        if not isinstance(inverse, list):
            raise ValueError(f'LingBot 缺少 {key} 的原始 14 维分段映射')
        indices = [idx for span in sorted(inverse, key=lambda span: span['end'])
                   for idx in range(span['start'], span['end'])]
        if indices != list(range(14)):
            raise ValueError(f'LingBot {key} 的关节分段无法还原原始 14 维顺序')

    def predict(observation, task='', robot_type=''):
        payload = observation_payload(observation, task, native['camera_map'])
        with torch.inference_mode():
            values = np.asarray(policy.infer(payload)['action'], dtype=np.float32)
        if values.shape != (horizon, 14) or not np.isfinite(values).all():
            raise ValueError('LingBot 返回了无效的原始 14 维动作块')
        return values[:count]

    def reset():
        policy.global_step = 0
        policy.last_action_chunk = None
        policy.last_normalized_action_chunk = None

    return predict, reset, count, horizon, int(getattr(policy.config, 'num_steps', 0))
