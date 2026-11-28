"""Remote LingBot planning/contract tests: no models, network or hardware."""
import copy
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from model_trainer.lingbot_vla_v2 import contract as c
from model_trainer.lingbot_vla_v2 import train_remote as remote

ROOT = Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
    def test_generated_flags_exist_in_the_pinned_official_dataclasses(self):
        ref = json.loads((ROOT / 'model_trainer/lingbot_vla_v2/upstream_reference.json').read_text())
        schema = ref['cli_dataclass_fields']
        owners = {'policy': 'LingbotVLAV2Config', 'dataset': 'DatasetConfig',
                  'parallelism': 'ParallelismConfig', 'accelerator': 'AcceleratorConfig',
                  'peft': 'PeftConfig', 'trackio': 'TrackioConfig'}
        for flag in c.native_arguments({}):
            name = flag.split('=', 1)[0].removeprefix('--')
            parts = name.split('.')
            if len(parts) == 1:
                self.assertIn(name, schema['TrainPipelineConfig'])
            elif parts[0] == 'policy' and parts[1] in ('path', 'device', 'push_to_hub'):
                continue  # Shared PreTrainedConfig fields / special checkpoint parser flag.
            else:
                self.assertIn(parts[1], schema[owners[parts[0]]], name)
                if len(parts) > 2:
                    self.assertEqual(parts[:2], ['accelerator', 'gradient_accumulation'])
                    self.assertIn(parts[2], schema['GradientAccumulationConfig'])
        self.assertEqual(ref['lerobot_revision'], c.LEROBOT_REVISION)

    def test_slots_separate_grippers_and_recover_exact_raw_joint_order(self):
        mapping = c.slots('action')
        canonical, spans = {}, {}
        for name, slot in mapping.items():
            indices = []
            for source in slot['origin_keys']:
                span = source['action']
                indices += list(range(span['start'], span['end']))
            spans[name] = indices
            canonical[name] = indices
        self.assertEqual(len(spans['action.arm.position']), 12)
        self.assertEqual(spans['action.effector.position'], [6, 13])
        self.assertNotIn(6, spans['action.arm.position'])
        self.assertNotIn(13, spans['action.arm.position'])
        restored = [None] * 14
        for name, indices in spans.items():
            for index, value in zip(indices, canonical[name]): restored[index] = value
        self.assertEqual(restored, list(range(14)))

    def test_default_is_remote_fsdp_lora_with_frozen_vision_and_teacher_branches_preserved(self):
        result = c.plan()
        self.assertEqual(result['execution'], 'remote_only')
        self.assertEqual(result['effective_batch_size'], 32)
        args = result['native_arguments']
        for flag in ['--parallelism.dp_shard=8', '--accelerator.mixed_precision=bf16',
                     '--accelerator.gradient_accumulation.steps=4', '--peft.method_type=LORA',
                     '--peft.r=16', '--policy.gradient_checkpointing=true', '--policy.n_action_steps=16',
                     '--policy.freeze_vision_encoder=true', '--trackio.enable=false']:
            self.assertIn(flag, args)
        self.assertFalse(any(a.startswith('--policy.align_params') for a in args))
        self.assertFalse(any(a.startswith('--policy.chunk_size') for a in args))
        self.assertFalse(any(a.startswith('--dataset.push_to_hub') for a in args))
        self.assertNotIn('--peft.method_type=LORA', c.native_arguments({'mode': 'full'}))
        self.assertEqual(json.loads(next(a.split('=', 1)[1] for a in args if a.startswith('--policy.action_slots='))), c.slots('action'))

    def test_invalid_settings_and_ambiguous_cameras_are_rejected(self):
        for payload in [{'gpus': 0}, {'gpus': True}, {'gpus': 1.5}, {'learning_rate': float('nan')},
                        {'dataset_dir': 'relative'}, {'output_dir': '/'}, {'output_dir': '/data/datasets'},
                        {'mode': 'scratch'}, {'n_action_steps': 51}, {'extra_flag': '--bad'},
                        {'camera_map': {}}, {'camera_map': {'a': [], 'b': 'b', 'c': 'c'}}]:
            with self.subTest(payload=payload), self.assertRaises(ValueError): c.normalize(payload)
        bad = copy.deepcopy(c.DEFAULTS['camera_map'])
        bad[next(iter(bad))] = c.CAMERAS[1]
        with self.assertRaises(ValueError): c.normalize({'camera_map': bad})

    def test_configuration_is_not_mutated_or_shell_concatenated(self):
        cfg = c.normalize({'dataset_dir': '/data/my datasets', 'output_dir': '/models/parcel 1'})
        old = copy.deepcopy(cfg)
        args = c.native_arguments(cfg)
        self.assertIn('--dataset.root=/data/my datasets', args)
        self.assertIn('--output_dir=/models/parcel 1', args)
        self.assertEqual(cfg, old)
        cfg['camera_map'].clear()
        self.assertEqual(len(c.DEFAULTS['camera_map']), 3)

    def test_web_camera_rename_replaces_sources_atomically(self):
        sources = ['observation.images.top_new', 'observation.images.left_new', 'observation.images.right_new']
        cfg = c.normalize({'camera_map': sources})
        self.assertEqual(cfg['camera_map'], dict(zip(sources, c.CAMERAS)))
        with self.assertRaises(ValueError): c.normalize({'camera_map': [sources[0]] * 3})


class DatasetTests(unittest.TestCase):
    def make_dataset(self, folder):
        root = Path(folder) / 'dataset'
        (root / 'meta').mkdir(parents=True)
        (root / 'data/chunk-000').mkdir(parents=True)
        (root / 'data/chunk-000/file-000.parquet').touch()
        features = {key: {'shape': [14], 'names': c.NAMES} for key in ('observation.state', 'action')}
        for key in c.DEFAULTS['camera_map']:
            features[key] = {'dtype': 'video', 'shape': [360, 640, 3]}
            path = root / 'videos' / key / 'chunk-000';path.mkdir(parents=True)
            (path / 'file-000.mp4').touch()
        info = {'codebase_version': 'v3.0', 'total_episodes': 3, 'total_frames': 300, 'features': features}
        (root / 'meta/info.json').write_text(json.dumps(info))
        stats = {key: {'mean': [0.] * 14, 'std': [1.] * 14} for key in ('observation.state', 'action')}
        (root / 'meta/stats.json').write_text(json.dumps(stats))
        return root, info

    def test_complete_v3_reference_and_explicit_joint_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root, info = self.make_dataset(folder)
            cfg = c.normalize({'dataset_dir': str(root)})
            before = (root / 'meta/info.json').read_bytes()
            result = c.inspect_dataset(cfg)
            self.assertEqual(result['episodes'], 3)
            self.assertEqual(result['action_names'], c.NAMES)
            self.assertEqual((root / 'meta/info.json').read_bytes(), before)
            info['features']['action']['names'] = list(reversed(c.NAMES))
            (root / 'meta/info.json').write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, '不能猜测'): c.inspect_dataset(cfg)

    def test_missing_camera_or_stats_fail_before_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root, _ = self.make_dataset(folder)
            cfg = c.normalize({'dataset_dir': str(root)})
            video = next((root / 'videos').rglob('*.mp4'));video.unlink()
            with self.assertRaisesRegex(ValueError, '缺少视频'): c.inspect_dataset(cfg)
            video.touch()
            (root / 'meta/stats.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, '统计'): c.inspect_dataset(cfg)


class EntryAndApiTests(unittest.TestCase):
    def test_standalone_folder_can_dry_run_without_project_or_ml_imports(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'trainer'
            shutil.copytree(ROOT / 'model_trainer/lingbot_vla_v2', source, ignore=shutil.ignore_patterns('__pycache__'))
            result = subprocess.run([sys.executable, str(source / 'train_remote.py'), '--config',
                                     str(source / 'training.example.json'), '--dry-run'],
                                    cwd=folder, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['policy_type'], 'lingbot_vla_v2')

    def test_check_and_existing_output_never_download_or_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = c.normalize({'dataset_dir': folder + '/dataset', 'output_dir': folder + '/output'})
            config = Path(folder) / 'training.json';config.write_text(json.dumps(cfg))
            with patch.object(remote, 'inspect_dataset', return_value={}), \
                 patch.object(remote, 'check_environment', return_value={}), \
                 patch.object(remote, 'resolve_base') as download, patch.object(remote.subprocess, 'run') as run:
                self.assertEqual(remote.main(['--config', str(config), '--check']), 0)
                download.assert_not_called();run.assert_not_called()
                Path(cfg['output_dir']).mkdir()
                self.assertEqual(remote.main(['--config', str(config), '--execute']), 2)
                download.assert_not_called();run.assert_not_called()

    def test_prepare_and_bundle_only_package_config_and_sources(self):
        from backend import main
        with patch.object(main, '_spawn') as spawn, patch.object(main, 'start_train') as start:
            result = main.api_lingbot_training_prepare({'gpus': 4, 'mode': 'full'})
            self.assertEqual(result['config']['gpus'], 4)
            self.assertEqual(result['execution'], 'remote_only')
            spawn.assert_not_called();start.assert_not_called()
        with patch.object(main, 'load_config', return_value={'lingbot_vla_v2': {'gpus': 4}}):
            response = main.api_lingbot_training_bundle()
        with zipfile.ZipFile(io.BytesIO(response.body)) as archive:
            cfg = json.loads(archive.read('lingbot_vla_v2/training.json'))
            self.assertEqual(cfg['gpus'], 4)
            self.assertIn('lingbot_vla_v2/train_remote.py', archive.namelist())
            self.assertFalse(any(n.endswith(('.safetensors', '.mp4', '.pyc')) for n in archive.namelist()))
        with self.assertRaises(main.ApiError): main.api_lingbot_training_prepare({'gpus': -1})


if __name__ == '__main__': unittest.main()
