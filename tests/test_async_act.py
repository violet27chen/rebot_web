"""Exercise scheduling and real process IPC with simulated feedback, no devices."""
import json
import math
import os
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from multiprocessing import shared_memory
from types import SimpleNamespace as NS
import numpy as np
from backend.async_action_buffer import (
    ActionBuffer, AsyncActionError, FullActionChunkBuffer, limit_action,
)
from backend.async_act_runtime import AsyncACTPolicy, hold_feedback


def delayed_actor(connection, lock, specs, path, device, use_amp, options, chunk):
    connection.send({'type':'ready', 'pid':os.getpid(), 'chunk_size':chunk})
    while True:
        message = connection.recv()
        if message['type'] == 'close': break
        # Read the same shared-memory observation transport as the GPU actor.
        with lock:
            memory = shared_memory.SharedMemory(name=specs['observation.state']['memory'])
            state = np.ndarray((2,), np.float32, buffer=memory.buf).copy()
            memory.close()
        time.sleep(options.get('delay', .08))
        connection.send({**message, 'type':'chunk', 'inference_s':.08,
                         'actions':np.tile(state + .1, (chunk, 1))})
    connection.close()


def robot():
    return NS(config=NS(joint_directions={'shoulder_pan':-1, 'gripper':-6}),
              cameras={}, motors={key:NS(get_state=lambda:NS(pos=0.)) for key in ('shoulder_pan','gripper')})


class BufferTests(unittest.TestCase):
    def setUp(self): self.buffer = ActionBuffer(2, 30)
    def chunk(self, start=0, request=1, value=1, **extra):
        return dict(generation=self.buffer.generation, request_id=request,
                    start_tick=start, observed_at=10, actions=np.full((10,2), value,dtype=np.float32), **extra)
    def test_latency_drops_past_actions_and_overlap_is_time_aligned(self):
        b=self.buffer
        self.assertTrue(b.put(self.chunk(),10.1,3))
        self.assertEqual(b.remaining(3),7)
        np.testing.assert_allclose(b.take(3),[1,1])
        self.assertTrue(b.put(self.chunk(start=2,request=2,value=2),10.2,4))
        np.testing.assert_allclose(b.take(4),[1.2,1.2])
        self.assertIsNone(b.take(4))
        self.assertEqual(b.remaining(5),7)
    def test_previous_episode_stale_and_duplicate_chunks_are_rejected(self):
        old=self.chunk();self.buffer.reset()
        self.assertFalse(self.buffer.put(old,10.1,0))
        new=self.chunk();self.assertFalse(self.buffer.put(new,12,0))
        self.assertTrue(self.buffer.put(new,10.1,0))
        self.assertFalse(self.buffer.put(new,10.2,0))
        self.assertEqual(self.buffer.stale_chunks,1)
    def test_synchronous_chunk_starts_at_response_tick_without_mutating_result(self):
        result=self.chunk(start=0, value=1)
        self.assertTrue(self.buffer.put_synchronous(result,10.1,6))
        np.testing.assert_allclose(self.buffer.take(6),[1,1])
        self.assertEqual(result['start_tick'],0)
    def test_invalid_predictions_and_jump_are_rejected(self):
        bad=self.chunk();bad['actions'][0,0]=float('nan')
        with self.assertRaises(AsyncActionError):self.buffer.put(bad,10.1,0)
        with self.assertRaises(AsyncActionError):limit_action([50],[0],[40],[-1])
        with self.assertRaises(AsyncActionError):limit_action([0],[0],[0],[0])
    def test_slew_limits_apply_in_motor_space_including_gripper(self):
        result=limit_action([10,4],[0,0],[0,0],[-1,-6])
        np.testing.assert_allclose(result,[2,1/3],atol=1e-6)
    def test_raw_feedback_is_inverted_and_dual_ports_are_not_swapped(self):
        left,right=robot(),robot()
        left.motors['shoulder_pan'].get_state=lambda:NS(pos=math.radians(12))
        right.motors['gripper'].get_state=lambda:NS(pos=math.radians(-60))
        measured,dirs=hold_feedback(NS(left_arm=left,right_arm=right),['left_shoulder_pan.pos','right_gripper.pos'])
        np.testing.assert_allclose(measured,[-12,10]);np.testing.assert_allclose(dirs,[-1,-6])
        right.motors['gripper'].get_state=lambda:None
        with self.assertRaises(AsyncActionError):hold_feedback(right,['gripper.pos'])


class FullActionChunkBufferTests(unittest.TestCase):
    def setUp(self):
        self.buffer = FullActionChunkBuffer(2, 30, max_age=1.5)

    def chunk(self, request, value, observed_at=10.):
        return {
            'generation': self.buffer.generation,
            'request_id': request,
            'start_tick': 0,
            'observed_at': observed_at,
            'actions': np.full((10, 2), value, dtype=np.float32),
        }

    def test_latency_does_not_discard_the_learned_prefix(self):
        chunk = self.chunk(1, 1)
        self.assertTrue(self.buffer.put(chunk, 10.6, 20))
        np.testing.assert_allclose(self.buffer.take(20), [1, 1])
        self.assertEqual(self.buffer.remaining(20), 10)

    def test_prefetch_waits_and_switches_from_action_zero(self):
        self.assertTrue(self.buffer.put(self.chunk(1, 1), 10.1, 0))
        for tick in range(4):
            np.testing.assert_allclose(self.buffer.take(tick), [1, 1])
        self.assertTrue(self.buffer.needs_prediction(4, 6))
        self.assertTrue(self.buffer.put(self.chunk(2, 2), 10.2, 5))
        self.assertFalse(self.buffer.needs_prediction(5, 6))
        for tick in range(4, 10):
            np.testing.assert_allclose(self.buffer.take(tick), [1, 1])
        np.testing.assert_allclose(self.buffer.take(10), [2, 2])
        self.assertEqual(self.buffer.activated_chunks, 2)
        self.assertEqual(self.buffer.last_accepted_steps, 10)

    def test_stale_and_old_generation_chunks_never_activate(self):
        self.assertFalse(self.buffer.put(self.chunk(1, 1, observed_at=8.), 10., 0))
        self.assertEqual(self.buffer.stale_chunks, 1)
        old = self.chunk(2, 2)
        self.buffer.reset()
        self.assertFalse(self.buffer.put(old, 10.1, 0))
        self.assertEqual(self.buffer.stale_chunks, 0)
        self.assertIsNone(self.buffer.take(0))

    def test_async_align_obs_tick_skips_stale_prefix_without_rewind(self):
        buf = FullActionChunkBuffer(2, 25, max_age=1.5, align_obs_tick=True, blend_steps=4)
        c1 = {
            'generation': buf.generation,
            'request_id': 1,
            'start_tick': 0,
            'observed_at': 10.0,
            'actions': np.repeat(np.arange(50, dtype=np.float32)[:, None], 2, axis=1),
        }
        self.assertTrue(buf.put(c1, 10.1, 0))
        for t in range(50):
            act = buf.take(t)
            if t == 48:
                self.assertTrue(buf.needs_prediction(48, 15))
                c2 = {
                    'generation': buf.generation,
                    'request_id': 2,
                    'start_tick': 35,
                    'observed_at': 11.4,
                    'actions': np.repeat(np.arange(35, 85, dtype=np.float32)[:, None], 2, axis=1),
                }
                self.assertTrue(buf.put(c2, 11.8, 48))
        np.testing.assert_allclose(act, [49.0, 49.0])

        act50 = buf.take(50)
        self.assertEqual(buf.remaining(50), 35)
        self.assertGreaterEqual(float(act50[0]), 49.0)
        self.assertLessEqual(float(act50[0]), 50.0)
        np.testing.assert_allclose(buf.take(54), [54.0, 54.0])

        sync_chunk = {
            'generation': buf.generation,
            'request_id': 3,
            'start_tick': 80,
            'observed_at': 13.0,
            'actions': np.full((50, 2), 60.0, dtype=np.float32),
        }
        self.assertTrue(buf.put_synchronous(sync_chunk, 13.5, 100))
        self.assertEqual(buf.remaining(100), 50)
        np.testing.assert_allclose(buf.take(104), [60.0, 60.0])

    def test_async_idle_first_chunk_does_not_skip_prefix(self):
        buf = FullActionChunkBuffer(2, 18, max_age=1.5, align_obs_tick=True, blend_steps=5, overlap_handoff=True)
        # Submitted at tick=0 when executed_steps=0; robot holds still during inference until tick=12.
        c1 = {
            'generation': buf.generation,
            'request_id': 1,
            'start_tick': 0,
            'obs_exec_step': 0,
            'observed_at': 10.0,
            'actions': np.repeat(np.arange(50, dtype=np.float32)[:, None], 2, axis=1),
        }
        self.assertTrue(buf.put(c1, 10.65, 12))
        self.assertEqual(buf.last_skip_steps, 0)
        self.assertEqual(buf.remaining(12), 50)
        np.testing.assert_allclose(buf.take(12, now=10.65), [0.0, 0.0])

    def test_async_overlap_handoff_blends_live_tail_with_exact_exec_steps(self):
        buf = FullActionChunkBuffer(2, 18, max_age=1.5, align_obs_tick=True, blend_steps=5, overlap_handoff=True)
        c1 = {
            'generation': buf.generation,
            'request_id': 1,
            'start_tick': 0,
            'obs_exec_step': 0,
            'observed_at': 10.0,
            'actions': np.repeat(np.arange(50, dtype=np.float32)[:, None], 2, axis=1),
        }
        self.assertTrue(buf.put(c1, 10.0, 0))
        for t in range(38):
            buf.take(t, now=10.0 + t / 18.0)
        self.assertEqual(buf.executed_steps, 38)
        # Submitted at obs_exec_step=36; control executes up to tick=46 (executed_steps=47) before reply arrives at tick=47.
        for t in range(38, 47):
            buf.take(t, now=10.0 + t / 18.0)
        self.assertEqual(buf.executed_steps, 47)
        c2 = {
            'generation': buf.generation,
            'request_id': 2,
            'start_tick': 36,
            'obs_exec_step': 36,
            'observed_at': 12.0,
            'actions': np.repeat((np.arange(36, 86, dtype=np.float32) + 0.5)[:, None], 2, axis=1),
        }
        self.assertTrue(buf.put(c2, 12.6, 47))
        self.assertEqual(buf.activated_chunks, 2)
        self.assertEqual(buf.last_skip_steps, 11)
        prev = 46.0
        vals = [float(buf.take(t, now=12.6 + (t - 47) / 18.0)[0]) for t in range(47, 53)]
        for v in vals:
            self.assertGreaterEqual(v, prev)
            prev = v
        np.testing.assert_allclose(vals[-1], 52.5)

    def test_stale_prefetched_chunk_rejected_on_take(self):
        buf = FullActionChunkBuffer(2, 18, max_age=1.5, align_obs_tick=True, blend_steps=4, overlap_handoff=False)
        c1 = {
            'generation': buf.generation,
            'request_id': 1,
            'start_tick': 0,
            'observed_at': 10.0,
            'actions': np.full((5, 2), 1.0, dtype=np.float32),
        }
        c2 = {
            'generation': buf.generation,
            'request_id': 2,
            'start_tick': 3,
            'observed_at': 10.2,
            'actions': np.full((10, 2), 2.0, dtype=np.float32),
        }
        self.assertTrue(buf.put(c1, 10.1, 0))
        for t in range(5):
            buf.take(t, now=10.1 + t * 0.05)
        self.assertTrue(buf.put(c2, 11.0, 4))
        self.assertIsNone(buf.take(5, now=12.0))
        self.assertEqual(buf.stale_chunks, 1)


class ProcessTests(unittest.TestCase):
    def policy(self, delay=.08, timeout=1):
        config=NS(device='cpu',use_amp=False,pretrained_path='/unused',output_features={'action':NS(shape=(2,))})
        features={'action':{'names':['shoulder_pan.pos','gripper.pos'],'shape':(2,)},
                  'observation.state':{'dtype':'float32','shape':(2,)}}
        policy=AsyncACTPolicy(config,features,{'chunk_size':12,'wait_timeout_s':timeout},actor_target=delayed_actor)
        self.addCleanup(policy.close)
        policy.start({'delay':delay},startup_timeout=15)
        policy.attach(robot(),{'exit_early':False,'stop_recording':False},30);policy.reset()
        return policy
    def test_inference_runs_separately_and_control_does_not_wait_for_chunk(self):
        import torch  # Exclude first torch import from scheduling measurements.
        p=self.policy();names=[m.name for m in p.memories]
        self.assertNotEqual(p.process.pid,os.getpid())
        waits=[];durations=[];actions=[]
        for _ in range(25):
            start=time.monotonic();actions.append(p.predict({'observation.state':np.zeros(2,np.float32)}))
            durations.append(time.monotonic()-start);waits.append(p.waiting_for_prediction);time.sleep(1/30)
        self.assertFalse(p.failed)
        self.assertTrue(any(waits[:5]));self.assertTrue(any(not w for w in waits[5:]))
        self.assertFalse(any(waits[10:]),'prefetch must keep the buffer populated after startup')
        self.assertLess(max(durations),.07,'80ms model computation must not block control')
        self.assertGreater(p.sequence,2)
        p.close()
        for name in names:
            with self.assertRaises(FileNotFoundError):shared_memory.SharedMemory(name=name)
    def test_timeout_requests_normal_stop_without_sending_zero(self):
        p=self.policy(delay=1,timeout=.1)
        # Keep a nonzero command so a failure cannot be confused with zeroing.
        p.robot.motors['shoulder_pan'].get_state=lambda:NS(pos=math.radians(-5))
        p.predict({'observation.state':np.zeros(2,np.float32)});time.sleep(.12)
        result=p.predict({'observation.state':np.zeros(2,np.float32)})
        self.assertTrue(p.failed);self.assertTrue(p.events['stop_recording'])
        self.assertEqual(result[0,0],5)

    def test_periodic_joint_diagnostics_include_policy_command_and_feedback(self):
        p=self.policy(delay=.01)
        observation={'observation.state':np.zeros(2,np.float32)}
        p.predict(observation)
        time.sleep(.04)
        p.feedback_lead_deg=.05
        p.last_log=-math.inf
        output=StringIO()
        with redirect_stdout(output):
            p.predict(observation)

        line=next(line for line in output.getvalue().splitlines() if '逐关节诊断 · ' in line)
        diagnostics=json.loads(line.split('逐关节诊断 · ',1)[1])
        self.assertTrue(diagnostics['lead_limited'])
        self.assertEqual(
            diagnostics['joints']['shoulder_pan.pos'],
            {
                'policy_target_action_deg':0.1,
                'limited_command_action_deg':0.05,
                'measured_action_deg':0.0,
                'following_error_motor_deg':-0.05,
            },
        )


if __name__=='__main__':unittest.main()
