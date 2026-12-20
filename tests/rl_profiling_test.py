"""Trace-analysis tests using synthetic events, without running a profiler."""

import unittest

from scripts import summarize_rl_profile as profiling


def span(name, start, length, pid=2, tid=1):
  return dict(ph='X', name=name, ts=start, dur=length, pid=pid, tid=tid)


class ProfileSummaryTest(unittest.TestCase):

  def metadata(self):
    return [
        dict(ph='M', name='process_name', pid=1,
             args=dict(name='/device:GPU:0')),
        dict(ph='M', name='thread_name', pid=1, tid=14,
             args=dict(name='Stream #14(Compute)')),
        dict(ph='M', name='thread_name', pid=1, tid=15,
             args=dict(name='Stream #15(MemcpyH2D)')),
    ]

  def test_excludes_startup_and_counts_real_steps(self):
    events = self.metadata() + [
        span('start_trace', 0, 10000),
        span('rl_step', 10000, 1000),
        span('rl_step', 11000, 1000),
        span('PjitFunction(ppo_epoch)', 10100, 100),
        span('PjitFunction(ppo_epoch)', 10100, 99),
        span('PjitFunction(ppo_epoch)', 10300, 100),
        span('PjitFunction(ppo_epoch)', 10500, 100),
        span('export', 12000, 10000),
        span('gemm', 10100, 300, pid=1, tid=14),
    ]
    result = profiling.analyze(events)
    self.assertEqual(len(result['steps']), 2)
    self.assertEqual(result['wall'], 2000)
    self.assertEqual(result['gpu_active'], 300)

  def test_clips_and_merges_streams_ignores_device_annotations(self):
    events = self.metadata() + [
        span('rl_step', 1000, 1000),
        span('gemm', 900, 500, pid=1, tid=14),
        span('copy', 1300, 200, pid=1, tid=15),
        span('gemm', 1900, 300, pid=1, tid=14),
        span('rl_step', 1000, 1000, pid=1, tid=99),
        span('rl/learner', 1100, 700),
    ]
    result = profiling.analyze(events)
    self.assertEqual(result['gpu_active'], 600)
    self.assertEqual(result['phases']['rl/learner'], 700)
    self.assertEqual(result['kernel_counts']['gemm'], 2)

  def test_older_trace_uses_manager_steps_and_deduplicates(self):
    events = [span('start_trace', 0, 10000),
              span('$run_lib.py:295 step', 10000, 1000),
              span('$run_lib.py:295 step', 10000, 999),
              span('$run_lib.py:295 step', 11000, 2000)]
    result = profiling.analyze(events, step_index=1)
    self.assertEqual(len(result['steps']), 1)
    self.assertEqual(result['wall'], 2000)
    self.assertIn('older trace', result['source'])
    self.assertFalse(result['gpu_available'])

  def test_missing_steps_and_invalid_index_are_errors(self):
    with self.assertRaisesRegex(ValueError, 'No RL step'):
      profiling.analyze([span('start_trace', 0, 10000)])
    for index in (-1, 1):
      with self.assertRaisesRegex(ValueError, '--step'):
        profiling.analyze([span('rl_step', 0, 1000)], index)

  def test_rejects_truncated_capture(self):
    with self.assertRaisesRegex(ValueError, 'Expected 8.*found 2'):
      profiling.analyze([span('rl_step', 0, 1000),
                         span('rl_step', 1000, 1000)], expected_steps=8)

  def test_groups_device_activity_by_module(self):
    kernel = span('gemm', 100, 200, pid=1, tid=14)
    kernel['args'] = dict(hlo_module='jit_ppo_epoch')
    result = profiling.analyze(self.metadata() + [span('rl_step', 0, 1000),
                                                 kernel])
    self.assertEqual(result['modules']['jit_ppo_epoch'], 200)


if __name__ == '__main__':
  unittest.main()
