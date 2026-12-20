"""Time and trace the imitation learner step on real batches.

Builds the policy, value function and learner the way `train_lib._train` does
(same config, same single-device mesh and shard_map path), fetches a few real
training batches, then times `learner.step` on those cached device batches, so
the number is pure learner throughput (the trainer's data time is ~0).

  python scripts/profile_learner.py --ckpt untracked/il/b240_lstm/final.pkl \
      --trace_dir untracked/profile/lstm_base

Overrides change the model shape without a checkpoint for it; the weights are
freshly initialised either way.
"""
import dataclasses
import os
import pickle
import threading
import time

from absl import app, flags, logging
import jax
import numpy as np
from flax import nnx

from slippi_ai import data as data_lib, flag_utils
from slippi_ai.jax import jax_utils, learner as learner_lib, saving, train_lib

flags.DEFINE_string('ckpt', None, 'checkpoint whose config to use', required=True)
flags.DEFINE_integer('ffw', None, 'override tx_like ffw_multiplier (policy and value nets)')
flags.DEFINE_integer('layers', None, 'override policy tx_like num_layers')
flags.DEFINE_integer('hidden', None, 'override tx_like hidden_size (policy and value nets)')
flags.DEFINE_bool('vf', True, 'also train the separate value network')
flags.DEFINE_integer('batches', 4, 'distinct real batches to cycle through')
flags.DEFINE_integer('iters', 30, 'timed steps')
flags.DEFINE_string('trace_dir', None, 'if set, write a perfetto trace of --trace_steps steps')
flags.DEFINE_integer('trace_steps', 3, '')
flags.DEFINE_string('xla_dump', None, 'if set, dump optimized HLO here')
FLAGS = flags.FLAGS


class PowerSampler:
  """Mean board power (NVML, every 20 ms), SM clock and temperature over a
  `with` block. Power depends on temperature (leakage), so compare runs at
  similar temperatures."""

  def __init__(self, interval=0.02):
    import pynvml  # pylint: disable=g-import-not-at-top
    pynvml.nvmlInit()
    self._nvml = pynvml
    self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    self._interval = interval

  def __enter__(self):
    self.watts, self.mhz, self.temps = [], [], []
    self._stop = threading.Event()

    def run():
      while not self._stop.is_set():
        self.watts.append(self._nvml.nvmlDeviceGetPowerUsage(self._handle) / 1e3)
        self.mhz.append(self._nvml.nvmlDeviceGetClockInfo(self._handle, self._nvml.NVML_CLOCK_SM))
        self.temps.append(self._nvml.nvmlDeviceGetTemperature(
            self._handle, self._nvml.NVML_TEMPERATURE_GPU))
        time.sleep(self._interval)

    self._thread = threading.Thread(target=run, daemon=True)
    self._thread.start()
    return self

  def __exit__(self, *exc):
    self._stop.set()
    self._thread.join()

  @property
  def mean_watts(self) -> float:
    return float(np.mean(self.watts)) if self.watts else float('nan')

  @property
  def mean_mhz(self) -> float:
    return float(np.mean(self.mhz)) if self.mhz else float('nan')

  @property
  def mean_temp(self) -> float:
    return float(np.mean(self.temps)) if self.temps else float('nan')


def count_params(module) -> int:
  return sum(int(np.prod(p.shape)) for p in jax.tree.leaves(nnx.state(module, nnx.Param)))


def main(_):
  os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.9')
  with open(FLAGS.ckpt, 'rb') as f:
    combined = pickle.load(f)
  config = flag_utils.dataclass_from_dict(train_lib.Config, combined['config'])
  name_map = combined['name_map']
  del combined

  for net_config in (config.network, config.value_function.network):
    net = net_config[net_config['name']]
    if FLAGS.ffw is not None:
      net['ffw_multiplier'] = FLAGS.ffw
    if FLAGS.hidden is not None:
      net['hidden_size'] = FLAGS.hidden
  if FLAGS.layers is not None:
    config.network[config.network['name']]['num_layers'] = FLAGS.layers

  config.data.random_offset = config.policy.frame_skip
  mesh = jax_utils.get_mesh()
  data_sharding = jax_utils.data_sharding(mesh)

  rngs = nnx.Rngs(config.seed)
  policy = saving.policy_from_configs(
      network_config=config.network,
      controller_head_config=config.controller_head,
      embed_config=config.embed,
      policy_config=config.policy,
      max_name=config.max_names,
      rngs=rngs)
  value_function = train_lib.value_function_from_config(config, rngs)
  learner = learner_lib.Learner(
      policy=policy, value_function=value_function, mesh=mesh, config=config.learner)
  print(f'policy params {count_params(policy) / 1e6:.2f}M '
        f'(network {count_params(policy.network) / 1e6:.2f}M, '
        f'controller head {count_params(policy.controller_head) / 1e6:.2f}M), '
        f'value function {count_params(value_function) / 1e6:.2f}M', flush=True)

  train_data, test_data, _ = data_lib.build_sources(
      dataset_config=config.dataset,
      train_data_config=config.data,
      test_data_config=dataclasses.replace(config.data, num_workers=1),
      name_map=name_map,
      max_names=config.max_names,
      extra_frames=policy.delay + policy.frame_skip,
      observation_config=config.observation,
      reward_kwargs=dataclasses.asdict(config.reward),
      seed=0)
  test_data.shutdown()
  try:
    manager = train_lib.TrainManager(
        learner, train_data, frame_skip=config.policy.frame_skip,
        step_kwargs=dict(train=True, compile=True), rngs=rngs,
        data_sharding=data_sharding, prefetch=0)
    batches = []
    for _ in range(FLAGS.batches):
      _, _, frames = manager.fetch_batch()
      batches.append(jax_utils.device_put(frames, data_sharding))
  finally:
    train_data.shutdown()

  state = manager.hidden_state
  policy_state, value_state = state

  def step(frames, state):
    if FLAGS.vf:
      return learner.step(frames, state, train=True)
    metrics, policy_final = learner.sharded_train_policy(frames, state[0])
    return dict(policy=metrics), (policy_final, state[1])

  t = time.perf_counter()
  metrics, state = step(batches[0], state)
  jax.block_until_ready((metrics, state))
  print(f'first step (compile) {time.perf_counter() - t:.1f} s, '
        f'loss {float(np.mean(np.asarray(metrics["policy"]["loss"]))):.5f}', flush=True)
  for i in range(3):
    metrics, state = step(batches[i % len(batches)], state)
  jax.block_until_ready((metrics, state))

  times, watts, mhz, temps = [], [], [], []
  sampler = PowerSampler()
  for rep in range(3):
    with sampler:
      t = time.perf_counter()
      for i in range(FLAGS.iters):
        metrics, state = step(batches[i % len(batches)], state)
      jax.block_until_ready((metrics, state))
      times.append((time.perf_counter() - t) / FLAGS.iters)
    watts.append(sampler.mean_watts)
    mhz.append(sampler.mean_mhz)
    temps.append(sampler.mean_temp)
  loss = float(np.mean(np.asarray(metrics['policy']['loss'])))
  B, T = config.data.batch_size, config.data.unroll_length
  best = min(times)
  watt = float(np.mean(watts))
  print(f'STEP {best * 1e3:.1f} ms (reps {", ".join(f"{x * 1e3:.1f}" for x in times)}), '
        f'{1 / best:.2f} steps/s, {B * T / best / 1e3:.0f}k frames/s, '
        f'{watt:.0f} W at {np.mean(mhz):.0f} MHz {np.mean(temps):.0f} C, {watt * best:.1f} J/step, '
        f'{B * T / (watt * best):.0f} frames/J, loss {loss:.3f}, '
        f'B{B}xT{T} ffw={config.network["tx_like"]["ffw_multiplier"]} '
        f'layers={config.network["tx_like"]["num_layers"]} '
        f'hidden={config.network["tx_like"]["hidden_size"]} vf={FLAGS.vf}', flush=True)

  if FLAGS.trace_dir:
    jax.profiler.start_trace(FLAGS.trace_dir, create_perfetto_trace=True)
    for i in range(FLAGS.trace_steps):
      metrics, state = step(batches[i % len(batches)], state)
    jax.block_until_ready((metrics, state))
    jax.profiler.stop_trace()
    print(f'trace written under {FLAGS.trace_dir}', flush=True)


if __name__ == '__main__':
  app.run(main)
