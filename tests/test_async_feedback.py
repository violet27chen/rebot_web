"""Reproduce slow following and stalled arms without physical device access."""
import copy
import os
import time
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock

import numpy as np

from backend.async_action_buffer import AsyncActionError, FeedbackProgressWatchdog, limit_action


def delayed_motion_actor(connection, lock, specs, model, device, amp, options, chunk):
    size = chunk or 12
    connection.send({'type': 'ready', 'pid': os.getpid(), 'chunk_size': size, 'policy_type': 'smolvla'})
    while True:
        request = connection.recv()
        if request['type'] == 'close':
            break
        time.sleep(.02)
        actions = np.zeros((size, 2), np.float32)
        actions[size // 2:, 0] = 20
        connection.send({**request, 'type': 'chunk', 'actions': actions, 'inference_s': .02})
    connection.close()


class FeedbackTests(unittest.TestCase):
    def test_slow_arm_continues_instead_of_accumulating_a_30_degree_error(self):
        measured = np.array([0.])
        previous = measured.copy()
        watchdog = FeedbackProgressWatchdog()
        names = ['right_elbow_flex.pos']
        for tick in range(240):
            status = {}
            command = limit_action([80], measured, previous, [1], max_step=2,
                                   max_lead=6, joint_names=names, diagnostics=status)
            self.assertLessEqual(abs(command[0] - measured[0]), 6.00001)
            self.assertLessEqual(abs(command[0] - previous[0]), 2.00001)
            watchdog.update(command, measured, [1], names, tick / 30)
            measured += np.clip(command - measured, -.35, .35)
            previous = command
        self.assertGreater(measured[0], 79)

    def test_blocked_arm_stays_bounded_and_still_trips_the_progress_watchdog(self):
        previous = [0.]
        watchdog = FeedbackProgressWatchdog()
        fault = None
        for tick in range(100):
            command = limit_action([80], [0], previous, [1], max_lead=6,
                                   joint_names=['left_elbow_flex.pos'])
            self.assertLessEqual(float(command[0]), 6.00001)
            try:
                watchdog.update(command, [0], [1], ['left_elbow_flex.pos'], tick / 30)
            except AsyncActionError as error:
                fault = str(error)
                break
            previous = command
        self.assertIn('跟随停滞', fault or '')

    def test_both_arm_steps_use_the_same_fraction_when_one_arm_lags(self):
        value = limit_action([80, 80], [0, 0], [5, 1], [1, 1], max_lead=6,
                             joint_names=['left_elbow_flex.pos', 'right_elbow_flex.pos'])
        np.testing.assert_allclose(value, [6, 2])

    def test_gripper_contact_does_not_freeze_the_two_arms(self):
        names = ['left_shoulder_pan.pos', 'right_gripper.pos']
        value = limit_action([80, 45], [0, 0], [0, 1], [1, -6], max_lead=6, joint_names=names)
        np.testing.assert_allclose(value, [2, 1])
        watchdog = FeedbackProgressWatchdog()
        for stamp in [0., 1., 10.]:
            watchdog.update(value, [2, 0], [1, -6], names, stamp)

    def test_leash_does_not_hide_preexisting_tracking_loss_or_remove_slew_on_retreat(self):
        with self.assertRaisesRegex(AsyncActionError, '上一命令已失跟'):
            limit_action([80], [0], [31], [1], max_lead=6)
        value = limit_action([0], [0], [12], [1], max_lead=6)
        np.testing.assert_allclose(value, [10])

    def test_encoder_direction_and_gripper_ratio_are_applied_in_motor_space(self):
        value = limit_action([45], [0], [1], [-6], max_lead=6, joint_names=['gripper.pos'])
        self.assertAlmostEqual(float(value[0]), 1.)
        with self.assertRaisesRegex(AsyncActionError, '物理限位'):
            limit_action([60], [0], [0], [-6], max_lead=6,
                         joint_names=['gripper.pos'], motor_limits=[[-270, 0]])


class LaunchSnapshotTests(unittest.TestCase):
    def test_spawn_uses_snapshot_even_if_autosave_file_has_changed(self):
        from backend import main
        cfg = copy.deepcopy(main.DEFAULT_CONFIG)
        cfg['eval'].update(async_inference=True, n_action_steps=16, async_chunk_size=32)
        proc = NS(stdin=None)
        with patch.object(main.STATE, 'job', None), patch.object(main.STATE, 'running', return_value=False), \
             patch.object(main, 'load_config', side_effect=AssertionError('must not reread autosave')), \
             patch.object(main, '_popen', return_value=proc) as popen, \
             patch.object(main, 'read_policy', return_value={'type':'smolvla','chunk_size':50,'n_action_steps':50}), \
             patch.object(main.threading.Thread, 'start'), patch.object(main.HUB, 'log'), \
             patch.object(main.HUB, 'state'), patch.object(main.TELEMETRY, 'stop_observers'), \
             patch.object(main.TELEMETRY, 'environment', return_value={}), patch.object(main, '_ARM_PROC', None):
            result = main._spawn('eval', 'snapshot test', ['python', 'safe_record.py'], config_snapshot=cfg)
            self.assertEqual(popen.call_args.args[2]['REBOT_ASYNC_ACT'], '1')
            self.assertEqual(popen.call_args.args[2]['REBOT_ASYNC_CHUNK'], '16')
            self.assertEqual(result['inference_mode'], 'async_policy')
            self.assertEqual(main.STATE.job.inference_mode, 'async_policy')

    def test_eval_request_preserves_clicked_mode_over_an_older_autosave(self):
        from backend import main
        cfg = copy.deepcopy(main.DEFAULT_CONFIG)
        cfg['eval']['async_inference'] = False
        with patch.object(main, 'load_config', return_value=cfg), patch.object(main, 'start_job', return_value={}) as start:
            main.api_eval({'eval': {'async_inference': True}})
        self.assertTrue(start.call_args.args[2]['eval']['async_inference'])
        self.assertFalse(cfg['eval']['async_inference'])


class SmolVLAAsyncTests(unittest.TestCase):
    def test_web_accepts_smolvla_without_act_only_attributes(self):
        from backend import main
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / 'config.json'
            config.write_text(json.dumps({'type': 'smolvla', 'chunk_size': 50, 'n_action_steps': 50}))
            main.validate_async_eval({'policy_path': folder, 'async_chunk_size': 0})
            config.write_text(json.dumps({'type': 'wall_x'}))
            with self.assertRaises(main.ApiError):
                main.validate_async_eval({'policy_path': folder})

    def test_record_hook_takes_over_smolvla_instead_of_calling_synchronous_factory(self):
        from backend.async_record_hook import install
        module = NS(make_policy=Mock(side_effect=AssertionError('synchronous fallback')),
                    make_pre_post_processors=Mock(side_effect=AssertionError('synchronous processor')),
                    predict_action=Mock(), record_loop=Mock())
        close = install(module)
        self.addCleanup(close)
        cfg = NS(type='smolvla', device='cpu', use_amp=False, pretrained_path='/unused',
                 output_features={'action': NS(shape=(2,))})
        features = {'action': {'names': ['shoulder_pan.pos', 'gripper.pos'], 'shape': (2,)}}
        policy = module.make_policy(cfg, ds_meta=NS(features=features))
        self.assertEqual(policy.policy_type, 'smolvla')
        with patch.object(policy, 'start') as start:
            module.make_pre_post_processors(cfg, pretrained_path='/unused')
            start.assert_called_once_with({})

    def test_prefetch_cannot_keep_restarting_the_stationary_prefix(self):
        from backend.async_act_runtime import AsyncACTPolicy
        from test_async_act import robot
        cfg = NS(type='smolvla', device='cpu', use_amp=False, pretrained_path='/unused',
                 output_features={'action': NS(shape=(2,))})
        features = {'action': {'names': ['shoulder_pan.pos', 'gripper.pos'], 'shape': (2,)},
                    'observation.state': {'dtype': 'float32', 'shape': (2,)}}
        policy = AsyncACTPolicy(cfg, features, {'chunk_size': 12}, actor_target=delayed_motion_actor)
        self.addCleanup(policy.close)
        policy.start({}, startup_timeout=15)
        policy.attach(robot(), {}, 30)
        policy.reset()
        values = []
        for _ in range(25):
            values.append(float(policy.predict({'observation.state': np.zeros(2, np.float32)})[0, 0]))
            time.sleep(1 / 30)
        self.assertFalse(policy.failed)
        self.assertGreater(max(values), 0., 'the moving suffix must eventually be executed')

class LingBotEvalModeTests(unittest.TestCase):
    def test_async_prefetch_targets_the_chunk_boundary(self):
        from backend.lingbot_eval_entry import coherent_prefetch_lead
        # 0.65 s at 30 Hz is about 20 ticks. The fixed 60% ratio would request
        # ten ticks too early and leave the prefetched chunk unnecessarily old.
        self.assertEqual(coherent_prefetch_lead(50, .6, .65, 30), 22)
        self.assertEqual(coherent_prefetch_lead(50, .6, 0, 30), 30)
        self.assertEqual(coherent_prefetch_lead(1, .6, .65, 30), 1)

    def test_lingbot_sync_checkbox_adds_synchronous_chunk_flag(self):
        from backend import main
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'config.json').write_text('{}')
            cfg=copy.deepcopy(main.DEFAULT_CONFIG)
            cfg['eval'].update(policy_path=folder, async_inference=False)
            with patch.object(main, 'read_policy', return_value={'type':'lingbotvla'}):
                command=main.build_command('eval', cfg)
            self.assertIn('--synchronous_inference', command)

            cfg['eval']['async_inference']=True
            with patch.object(main, 'read_policy', return_value={'type':'lingbotvla'}):
                command=main.build_command('eval', cfg)
            self.assertNotIn('--synchronous_inference', command)

    def test_explicit_lingbot_checkpoint_is_used_without_step_number_fallback(self):
        from backend import lingbot_eval_entry
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / 'outputs/train/lingbotvla_step800/checkpoints/000800/pretrained_model'
            checkpoint.mkdir(parents=True)
            (checkpoint / 'model.safetensors.index.json').write_text('{}')
            with patch.object(lingbot_eval_entry, 'REBOT_WEB_ROOT', root):
                resolved = lingbot_eval_entry.resolve_model_dir(
                    'outputs/train/lingbotvla_step800/checkpoints/000800/pretrained_model'
                )
            self.assertEqual(resolved, str(checkpoint.resolve()))

    def test_missing_lingbot_checkpoint_does_not_fall_back_to_another_model(self):
        from backend import lingbot_eval_entry
        with tempfile.TemporaryDirectory() as folder, patch.object(
            lingbot_eval_entry, 'REBOT_WEB_ROOT', Path(folder)
        ):
            with self.assertRaises(FileNotFoundError):
                lingbot_eval_entry.resolve_model_dir(
                    'outputs/train/lingbotvla_step800/checkpoints/000800/pretrained_model'
                )

    def test_right_retract_interlock_lifts_before_sweeping_right(self):
        from backend.lingbot_eval_entry import NUM_JOINTS, _apply_right_retract_interlock
        measured = np.zeros(NUM_JOINTS, dtype=np.float32)
        measured[7] = -47.0
        measured[8] = 122.0
        target = measured.copy()
        target[7] = -10.0
        target[8] = 95.0
        self.assertTrue(_apply_right_retract_interlock(target, measured))
        self.assertLessEqual(float(target[8]), 68.0)
        self.assertLessEqual(float(target[7]), float(measured[7]) + 3.0)

        # Once lifted clear off cardboard (R_lift <= 102 deg), allow normal rightward retraction without pinning.
        cleared_measured = measured.copy()
        cleared_measured[8] = 95.0
        cleared_target = cleared_measured.copy()
        cleared_target[7] = -10.0
        cleared_target[8] = 75.0
        cleared_orig = cleared_target.copy()
        self.assertFalse(_apply_right_retract_interlock(cleared_target, cleared_measured))
        np.testing.assert_allclose(cleared_target, cleared_orig)

        push_target = measured.copy()
        push_target[7] = -55.0
        push_target[8] = 120.0
        push_orig = push_target.copy()
        self.assertFalse(_apply_right_retract_interlock(push_target, measured))
        np.testing.assert_allclose(push_target, push_orig)

        high_measured = measured.copy()
        high_measured[8] = 47.0
        high_target = high_measured.copy()
        high_target[7] = 10.0
        high_orig = high_target.copy()
        self.assertFalse(_apply_right_retract_interlock(high_target, high_measured))
        np.testing.assert_allclose(high_target, high_orig)

    def test_motion_aware_async_prefetch_defers_during_active_push_sweep(self):
        from backend.async_action_buffer import FullActionChunkBuffer
        from backend.lingbot_eval_entry import NUM_JOINTS, _should_prefetch_async
        buf = FullActionChunkBuffer(NUM_JOINTS, 18.0, max_age=1.5, align_obs_tick=True, blend_steps=4, overlap_handoff=False)
        actions = np.zeros((50, NUM_JOINTS), dtype=np.float32)
        actions[:, 7] = np.linspace(10.0, -50.0, 50, dtype=np.float32)
        actions[35:, 7] = np.linspace(-6.0, -50.0, 15, dtype=np.float32)
        self.assertTrue(buf.put({
            'generation': buf.generation,
            'request_id': 1,
            'start_tick': 0,
            'obs_exec_step': 0,
            'observed_at': 10.0,
            'actions': actions,
        }, 10.0, 0))
        # At tick 35, remaining is 15 > lead 14, and even at tick 36 (remaining=14), span is > 12 deg so defer.
        self.assertFalse(_should_prefetch_async(buf, 35, 14))
        self.assertFalse(_should_prefetch_async(buf, 36, 14))
        # By tick 46, remaining R_pan sweep (-40.6 -> -50.0) is <= 12 deg, so prefetch triggers.
        self.assertTrue(_should_prefetch_async(buf, 46, 14))
        # When remaining == 0 (tick 50), prefetch always triggers.
        self.assertTrue(_should_prefetch_async(buf, 50, 14))

    def test_transient_serial_timeout_detection(self):
        from backend.lingbot_eval_entry import _is_transient_serial_timeout
        self.assertTrue(
            _is_transient_serial_timeout(
                RuntimeError("request_feedback failed: dm-serial write failed: Operation timed out")
            )
        )
        self.assertTrue(
            _is_transient_serial_timeout(
                RuntimeError("send_pos_vel failed: dm-serial timeout")
            )
        )
        self.assertFalse(_is_transient_serial_timeout(RuntimeError("motor 1 fault 13")))
        self.assertFalse(_is_transient_serial_timeout(RuntimeError("Operation timed out")))

    def test_physical_lag_defers_prefetch_and_triggers_push_settle(self):
        from backend.async_action_buffer import FullActionChunkBuffer
        from backend.lingbot_eval_entry import NUM_JOINTS, _needs_push_settle, _should_prefetch_async
        buf = FullActionChunkBuffer(NUM_JOINTS, 18.0, max_age=1.5, align_obs_tick=True, blend_steps=4, overlap_handoff=False)
        actions = np.zeros((50, NUM_JOINTS), dtype=np.float32)
        actions[:, 7] = np.linspace(10.0, -52.0, 50, dtype=np.float32)
        actions[46:, 7] = np.array([-47.7, -50.2, -52.0, -52.0], dtype=np.float32)
        self.assertTrue(buf.put({
            'generation': buf.generation,
            'request_id': 1,
            'start_tick': 0,
            'obs_exec_step': 0,
            'observed_at': 10.0,
            'actions': actions,
        }, 10.0, 0))
        measured_lagging = np.zeros(NUM_JOINTS, dtype=np.float32)
        measured_lagging[7] = -9.1
        # Even at tick=46 where commanded tail span <= 12 deg, physical motor lags 42.9 deg behind -> defer!
        self.assertFalse(_should_prefetch_async(buf, 46, 14, measured=measured_lagging))
        # Once physical arm catches up within 14 deg (-42.0 vs -52.0), allow prefetch.
        measured_caught_up = measured_lagging.copy()
        measured_caught_up[7] = -42.0
        self.assertTrue(_should_prefetch_async(buf, 46, 14, measured=measured_caught_up))

        end_action = actions[-1]
        measured_half = np.zeros(NUM_JOINTS, dtype=np.float32)
        measured_half[7] = -29.6
        self.assertTrue(_needs_push_settle(end_action, measured_half))
        measured_gap_11_6 = np.zeros(NUM_JOINTS, dtype=np.float32)
        measured_gap_11_6[7] = -40.4
        self.assertTrue(_needs_push_settle(end_action, measured_gap_11_6))
        measured_settled = np.zeros(NUM_JOINTS, dtype=np.float32)
        measured_settled[7] = -46.0
        self.assertFalse(_needs_push_settle(end_action, measured_settled))

        # Mid-air right-arm lowering: R_lift lags 26.9 deg behind final 87.8 deg -> defer prefetch and trigger settle.
        buf_lift = FullActionChunkBuffer(NUM_JOINTS, 18.0, max_age=1.5, align_obs_tick=True, blend_steps=4, overlap_handoff=False)
        lift_actions = np.zeros((50, NUM_JOINTS), dtype=np.float32)
        lift_actions[:, 8] = np.linspace(30.0, 87.8, 50, dtype=np.float32)
        lift_actions[46:, 8] = np.array([84.0, 86.0, 87.8, 87.8], dtype=np.float32)
        self.assertTrue(buf_lift.put({
            'generation': buf_lift.generation,
            'request_id': 1,
            'start_tick': 0,
            'obs_exec_step': 0,
            'observed_at': 10.0,
            'actions': lift_actions,
        }, 10.0, 0))
        m_midair = np.zeros(NUM_JOINTS, dtype=np.float32)
        m_midair[8] = 60.9
        self.assertFalse(_should_prefetch_async(buf_lift, 46, 14, measured=m_midair))
        self.assertTrue(_needs_push_settle(lift_actions[-1], m_midair))
        m_landed = np.zeros(NUM_JOINTS, dtype=np.float32)
        m_landed[8] = 78.0
        self.assertTrue(_should_prefetch_async(buf_lift, 46, 14, measured=m_landed))
        self.assertFalse(_needs_push_settle(lift_actions[-1], m_landed))

    def test_center_collision_interlock_releases_left_arm_once_right_arm_lifts_clear(self):
        from backend.lingbot_eval_entry import NUM_JOINTS, _apply_center_collision_interlock
        # Case 1: Right arm low in center -> clamp left arm pan <= 5 and lift <= 75.
        m_low = np.zeros(NUM_JOINTS, dtype=np.float32)
        m_low[7], m_low[8] = -45.0, 110.0
        t_low = m_low.copy()
        t_low[0], t_low[1] = 35.0, 90.0
        self.assertTrue(_apply_center_collision_interlock(t_low, m_low))
        self.assertLessEqual(float(t_low[0]), 5.0)
        self.assertLessEqual(float(t_low[1]), 75.0)

        # Case 2: Right arm cleared above box top (R_lift <= 96) -> release left arm up to 28 and keep lift untouched.
        m_high = np.zeros(NUM_JOINTS, dtype=np.float32)
        m_high[7], m_high[8] = -40.0, 90.0
        t_high = m_high.copy()
        t_high[0], t_high[1] = 35.0, 90.0
        self.assertTrue(_apply_center_collision_interlock(t_high, m_high))
        self.assertEqual(float(t_high[0]), 28.0)
        self.assertEqual(float(t_high[1]), 90.0)

        # Case 3: Left arm in center -> clamp right arm pan >= -25.
        m_left = np.zeros(NUM_JOINTS, dtype=np.float32)
        m_left[0], m_left[7] = 20.0, -5.0
        t_left = m_left.copy()
        t_left[7] = -40.0
        self.assertTrue(_apply_center_collision_interlock(t_left, m_left))
        self.assertGreaterEqual(float(t_left[7]), -25.0)

    def test_left_retract_interlock_allows_center_relay_and_protects_deep_left(self):
        from backend.lingbot_eval_entry import NUM_JOINTS, _apply_left_retract_interlock
        # Case 1: Center relay reach & press (high or already lowered at L_pan >= 0) -> untouched.
        for l_pan, l_lift, tgt_pan, tgt_lift in (
            (16.8, 72.0, 34.7, 99.9),
            (14.6, 105.4, 34.7, 91.2),
        ):
            measured = np.zeros(NUM_JOINTS, dtype=np.float32)
            measured[0], measured[1] = l_pan, l_lift
            target = measured.copy()
            target[0], target[1] = tgt_pan, tgt_lift
            orig = target.copy()
            self.assertFalse(_apply_left_retract_interlock(target, measured))
            np.testing.assert_allclose(target, orig)

        # Case 2: Deep-left low rightward sweep-back -> lift first before sweeping right.
        deep_measured = np.zeros(NUM_JOINTS, dtype=np.float32)
        deep_measured[0], deep_measured[1] = -35.0, 95.0
        deep_target = deep_measured.copy()
        deep_target[0], deep_target[1] = 10.0, 90.0
        self.assertTrue(_apply_left_retract_interlock(deep_target, deep_measured))
        self.assertLessEqual(float(deep_target[1]), 68.0)
        self.assertLessEqual(float(deep_target[0]), float(deep_measured[0]) + 2.0)


if __name__ == '__main__':
    unittest.main()
