#!/usr/bin/env python3
"""LingBot-VLA 2.0 remote fine-tuning. Dry-run is the default; never opens hardware."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

try:
    from .contract import LEROBOT_REVISION, inspect_dataset, native_arguments, normalize, plan
except ImportError:
    from contract import LEROBOT_REVISION, inspect_dataset, native_arguments, normalize, plan


def check_environment(cfg):
    if sys.version_info < (3, 12):
        raise ValueError('远端环境需Python 3.12或更新版本；请使用独立训练环境')
    if sys.platform != 'linux':
        raise ValueError('远端训练入口要求Linux')
    try:
        import torch
        from lerobot.policies.lingbot_vla_v2.configuration_lingbot_vla_v2 import LingbotVLAV2Config
        from lerobot.configs.train import TrainPipelineConfig
        from lerobot.configs.accelerator import AcceleratorConfig
        from lerobot.configs.parallelism import ParallelismConfig
    except ImportError as exc:
        raise ValueError('缺少LingBot-VLA 2.0/FSDP2训练依赖；先在远端安装本目录requirements-train.txt') from exc
    metadata = importlib.metadata.distribution('lerobot')
    origin = json.loads(metadata.read_text('direct_url.json') or '{}')
    revision = origin.get('vcs_info', {}).get('commit_id')
    if revision != LEROBOT_REVISION:
        raise ValueError('LeRobot提交与交付版本不一致，请按requirements-train.txt安装固定提交；不升级控制环境')
    if not torch.cuda.is_available() or torch.cuda.device_count() < cfg['gpus']:
        raise ValueError(f"需要{cfg['gpus']}张可见CUDA GPU，当前不足；检查CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_bf16_supported():
        raise ValueError('GPU必须支持bf16')
    return {'torch': torch.__version__, 'lerobot_revision': revision,
            'visible_gpus': torch.cuda.device_count()}


def resolve_base(cfg):
    source = cfg['base_model']
    if source.startswith('/'):
        path = Path(source)
    else:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(source, revision=cfg['base_revision']))
    config = json.loads((path / 'config.json').read_text('utf-8'))
    if config.get('type') != 'lingbot_vla_v2':
        raise ValueError('请选择LeRobot格式的LingBot-VLA 2.0检查点；原生Robbyant权重不能直接混用')
    if not (path / 'model.safetensors').is_file() and not (path / 'model.safetensors.index.json').is_file():
        raise ValueError('基座缺少完整权重；LoRA适配器需使用官方PEFT加载流程，不能当作基座')
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true')
    modes.add_argument('--check', action='store_true', help='验证本地数据与训练环境，不下载权重或训练')
    modes.add_argument('--execute', action='store_true', help='在远端下载固定版本基座并启动官方训练')
    args = parser.parse_args(argv)
    try:
        cfg = normalize(json.loads(args.config.read_text('utf-8')))
        if not args.check and not args.execute:
            print(json.dumps(plan(cfg), ensure_ascii=False, indent=2))
            return 0
        reference = inspect_dataset(cfg)
        environment = check_environment(cfg)
        output = Path(cfg['output_dir'])
        if output.exists():
            raise ValueError('输出目录已存在，请更换新目录以保留原模型')
        print(json.dumps({'dataset': reference, 'environment': environment,
                          'effective_batch_size': cfg['gpus'] * cfg['batch_size'] * cfg['grad_accum']},
                         ensure_ascii=False, indent=2), flush=True)
        if args.check:
            return 0
        base = resolve_base(cfg)
        # Keep handoff/provenance beside the run: the official trainer requires an absent output_dir.
        output.parent.mkdir(parents=True, exist_ok=True)
        provenance = output.with_name(output.name + '.dataset_reference.json')
        with provenance.open('x', encoding='utf-8') as f:
            json.dump({**reference, 'training': cfg, 'base_model_local': str(base),
                       'lerobot_revision': LEROBOT_REVISION}, f, ensure_ascii=False, indent=2)
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                   '--nproc_per_node=' + str(cfg['gpus']), '--module', 'lerobot.scripts.lerobot_train',
                   *native_arguments(cfg, str(base))]
        print('[LingBot-VLA 2.0] 启动远端官方FSDP2微调；未连接机械臂', flush=True)
        result = subprocess.run(command, env=os.environ.copy())
        return result.returncode
    except (OSError, ValueError, KeyError) as exc:
        print('[LingBot-VLA 2.0] ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
