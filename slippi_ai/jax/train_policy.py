"""Train a policy network via imitation learning - JAX version."""

import contextlib
import dataclasses
import datetime
import hashlib
import json
import os
import pickle
import secrets
import signal
import threading
import time
import typing as tp

from absl import logging

import jax
import numpy as np
from flax import nnx

import melee

from slippi_ai import (
    flag_utils,
    nametags,
    utils,
    data as data_lib,
    observations as obs_lib,
    reward as reward_lib,
)
from slippi_ai.policies import Platform

from slippi_ai.jax import (
    networks, controller_heads,
    jax_utils, saving,
    embed as embed_lib,
    policy_learner as learner_lib,
    policies as policies_lib,
)


def get_experiment_tag():
  today = datetime.date.today()
  return f'{today.year}-{today.month}-{today.day}_{secrets.token_hex(8)}'


class TrainManager:

  def __init__(
      self,
      learner: learner_lib.PolicyLearner,
      data_source: data_lib.AbstractDataSource,
      *,
      frame_skip: int,
      replay_prefix_steps: int = 0,
      step_kwargs={},
      prefetch: int = 0,
      rngs: tp.Optional[nnx.Rngs] = None,
      data_sharding: tp.Optional[jax.sharding.NamedSharding] = None,
      epoch_offset: float = 0,
  ):
    self.learner = learner
    self.data_source = data_source
    self.frame_skip = frame_skip
    self.replay_prefix_steps = replay_prefix_steps
    self.rngs = rngs or nnx.Rngs(0)
    self.step_kwargs = step_kwargs
    self.data_profiler = utils.Profiler()
    self.step_profiler = utils.Profiler()
    self.data_sharding = data_sharding
    self.epoch_offset = epoch_offset
    self.last_epoch = epoch_offset
    # AWR takes its returns from the data source.
    self.with_returns = learner.config.awr.enabled

    hidden_state = learner.initial_state(data_source.batch_size, self.rngs)
    if data_sharding is not None:
      hidden_state = jax_utils.device_put(hidden_state, data_sharding)
    self.hidden_state = hidden_state

    self._encode_state_action = learner.policy.network.encode

    self.prefetch = prefetch

    def iter_batches():
      while True:
        yield self.fetch_batch()

    self.batch_iterator = iter_batches()

    self.cleanup_fns = []

    if prefetch > 0:
      self.batch_iterator = utils.PrefetchIteratorMT(self.batch_iterator, prefetch)
      self.cleanup_fns.append(self.batch_iterator.stop)

  def fetch_batch(self) -> tuple[data_lib.BatchWithMeta, float, data_lib.Frames]:
    batch_with_meta, epoch = next(self.data_source)
    epoch += self.epoch_offset
    # The source may recycle this slot at the next fetch, including while an
    # asynchronous JAX step still owns a view into it on the CPU backend.
    batch_with_meta = batch_with_meta._replace(batch=jax.tree.map(np.copy, batch_with_meta.batch))
    batch = batch_with_meta.batch

    if np.any(batch.is_resetting[:, 1:]):
      raise ValueError("Unexpected mid-episode reset.")

    frames = batch.to_frames(self.frame_skip, with_returns=self.with_returns)
    frames = data_lib.align_replay_targets(frames, self.replay_prefix_steps)
    frames = frames._replace(state_action=self._encode_state_action(frames.state_action))

    if self.prefetch > 0:
      frames = jax_utils.device_put(frames, self.data_sharding)

    return (batch_with_meta, epoch, frames)

  def stop(self):
    for fn in self.cleanup_fns:
      fn()

  def step(self) -> tuple[dict, data_lib.BatchWithMeta]:
    stats = {}

    with self.data_profiler:
      batch, epoch, frames = next(self.batch_iterator)

    self.last_epoch = epoch

    with self.step_profiler:
      learner_stats, self.hidden_state = self.learner.step(
          frames, self.hidden_state, **self.step_kwargs)
      stats.update(learner_stats)

    return stats, batch


def mean(value):
  if isinstance(value, jax.Array):
    value = np.asarray(value)
  if isinstance(value, np.ndarray):
    value = value.mean().item()
  return value


def log_stats(
    stats: dict,
    step: tp.Optional[int] = None,
    take_mean: bool = True,
):
  import wandb
  if take_mean:
    stats = utils.map_nt(mean, stats)
  wandb.log(data=stats, step=step)


class StopOnSignal:
  """Notes a SIGINT or SIGTERM, so that training can stop and save its state.

  A second signal raises KeyboardInterrupt, to stop immediately.
  """

  def __init__(self):
    self.signal: tp.Optional[signal.Signals] = None
    self._previous_handlers = {}

  def _handle(self, signum, frame):
    del frame
    if self.signal is not None:
      raise KeyboardInterrupt
    self.signal = signal.Signals(signum)

  def __enter__(self) -> tp.Self:
    # Signal handlers can only be set from the main thread.
    if threading.current_thread() is threading.main_thread():
      for signum in (signal.SIGINT, signal.SIGTERM):
        self._previous_handlers[signum] = signal.signal(signum, self._handle)
    return self

  def __exit__(self, *exc_info):
    for signum, handler in self._previous_handlers.items():
      signal.signal(signum, handler)


_field = utils.field


@dataclasses.dataclass
class RuntimeConfig:
  max_runtime: int = 1 * 60 * 60  # maximum runtime in seconds
  max_step: tp.Optional[int] = None  # maximum number of training steps
  log_interval: int = 10  # seconds between logging
  # Seconds between saving the current state to checkpoint.pkl, so that
  # little is lost if the run dies. None to not save it.
  save_interval: tp.Optional[int] = None
  # Retain separate optimizer checkpoints at this update interval.
  checkpoint_every_steps: tp.Optional[int] = None

  num_evals_per_epoch: float = 1  # number evaluations per training epoch
  num_eval_epochs: float = 1  # number of epochs per evaluation
  max_eval_steps: tp.Optional[int] = None  # for testing
  eval_at_start: bool = False

  compile: bool = True  # whether to JIT compile the training step
  multi_device: bool = True  # whether to use multi-device data parallelism
  prefetch: int = 1  # number of batches to prefetch in data loader

  profile_server_port: tp.Optional[int] = None
  profile_trace_dir: tp.Optional[str] = None
  audit_replay_order: bool = False
  replay_order_reference: tp.Optional[str] = None
  # Match the action targets of a longer-delay run on the same replay windows.
  replay_window_delay: tp.Optional[int] = None


@dataclasses.dataclass
class Config:
  runtime: RuntimeConfig = _field(RuntimeConfig)

  dataset: data_lib.DatasetConfig = _field(data_lib.DatasetConfig)
  data: data_lib.DataConfig = _field(data_lib.DataConfig)
  observation: obs_lib.ObservationConfig = _field(obs_lib.ObservationConfig)
  reward: reward_lib.RewardConfig = _field(reward_lib.RewardConfig.default)

  learner: learner_lib.LearnerConfig = _field(learner_lib.LearnerConfig)

  network: dict = _field(networks.default_network_config)
  controller_head: dict = _field(controller_heads.default_config)

  embed: embed_lib.EmbedConfig = _field(embed_lib.EmbedConfig)

  policy: policies_lib.PolicyConfig = _field(policies_lib.PolicyConfig)

  max_names: int = 16

  expt_root: str = 'experiments/jax'
  expt_dir: tp.Optional[str] = None
  tag: tp.Optional[str] = None

  restore_path: tp.Optional[str] = None

  seed: int = 0
  version: int = 1
  platform: str = Platform.JAX.value

  def validate(self):
    if self.data.unroll_length % self.policy.frame_skip != 0:
      raise ValueError('unroll_length must be divisible by frame_skip')
    reference = self.runtime.replay_window_delay
    if reference is not None and (reference < self.policy.delay or
                                  (reference - self.policy.delay) % self.policy.frame_skip):
      raise ValueError('Replay window delay must cover the policy delay in whole frame skips')
    if self.runtime.checkpoint_every_steps is not None and self.runtime.checkpoint_every_steps < 1:
      raise ValueError('checkpoint_every_steps must be positive')
    if self.runtime.replay_order_reference and not self.runtime.audit_replay_order:
      raise ValueError('A replay order reference requires replay auditing')


def _get_loss(stats: dict):
  loss = stats['policy']['loss']
  if isinstance(loss, jax.Array):
    loss = np.asarray(loss, dtype=np.float32)
  if isinstance(loss, np.ndarray):
    return loss.mean().item()
  return loss


def train(config: Config):
  with contextlib.ExitStack() as exit_stack:
    _train(config, exit_stack)


def _audit_batch(digest, meta):
  digest.update(np.asarray(meta.meta.slp_md5, dtype='S32').tobytes())
  digest.update(np.asarray(meta.start, dtype='<i8').tobytes())
  digest.update(np.asarray(meta.end, dtype='<i8').tobytes())


def _restore_replay_cursor(cursor, step, target, train_data, test_data, train_digest, test_digest, directory):
  # Read the exact prefix again without doing model inference. The reconstructed
  # digests also validate the data seed, worker sharding and replay order.
  first = cursor['origin_step'] + 1
  records = []
  for index in range(first, step + 1):
    batch, _ = next(train_data)
    _audit_batch(train_digest, batch.meta)
    if index % 1000 == 0 or index == target:
      records.append(dict(first=first, last=index, sha256=train_digest.hexdigest()))
  for _ in range(cursor['test_steps']):
    batch, _ = next(test_data)
    _audit_batch(test_digest, batch.meta)
  if (train_digest.hexdigest(), test_digest.hexdigest()) != (cursor['train_digest'], cursor['test_digest']):
    raise ValueError('Reconstructed replay windows differ from the saved checkpoint')
  # A crash may leave ledger entries beyond the last durable optimizer state.
  path = os.path.join(directory, 'replay_order.jsonl')
  with open(path + '.tmp', 'w') as out:
    for record in records:
      print(json.dumps(record), file=out)
  os.replace(path + '.tmp', path)


def _train(config: Config, exit_stack: contextlib.ExitStack):
  # Giving XLA all available memory avoids fragmentation issues. Only a
  # default: under WSL2 a full preallocation leaves no headroom and any other
  # GPU client pushes the card into paging, so the launcher may set less.
  os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '1')

  config.validate()

  if config.runtime.profile_server_port is not None:
    jax.profiler.start_server(config.runtime.profile_server_port)

  tag = config.tag or get_experiment_tag()
  expt_dir = config.expt_dir
  if expt_dir is None:
    expt_dir = os.path.join(config.expt_root, tag)
    os.makedirs(expt_dir, exist_ok=True)
  config.expt_dir = expt_dir
  logging.info('experiment directory: %s', expt_dir)

  pickle_path = os.path.join(expt_dir, 'latest.pkl')

  restored = False
  combined_state: tp.Optional[dict] = None
  if os.path.exists(pickle_path):
    logging.info('restoring from %s', pickle_path)
    with open(pickle_path, 'rb') as f:
      combined_state = pickle.load(f)
    restored = True
    if config.restore_path is not None:
      logging.warning('found existing checkpoint, ignoring restore_path')
  elif config.restore_path:
    logging.info('restoring from %s', config.restore_path)
    with open(config.restore_path, 'rb') as f:
      combined_state = pickle.load(f)
    restored = True
  else:
    logging.info('not restoring any params')

  step = 0
  train_time = 0.0
  best_eval_loss = float('inf')
  total_frames = 0
  train_epoch = 0.0

  if restored:
    assert isinstance(combined_state, dict)
    counters: dict = combined_state['counters']

    step = counters['step']
    best_eval_loss = counters['best_eval_loss']
    train_time = counters['train_time']
    total_frames: int = counters['total_frames']
    train_epoch = counters.get('train_epoch', 0.0)

    restore_config = flag_utils.dataclass_from_dict(
        Config, combined_state['config'])

    unused_keys = ['value_function', 'value_optimizer']
    if not config.learner.awr.enabled:
      # The value head only exists for AWR.
      unused_keys += ['value_head', 'value_head_optimizer']
    for key in unused_keys:
      if key in combined_state['state']:
        del combined_state['state'][key]
        logging.warning(f'Removing {key} from state')

    if restore_config.policy.delay != config.policy.delay:
      logging.warning(
          f'Changing delay from {restore_config.policy.delay} to {config.policy.delay}.')
      best_eval_loss = float('inf')
      config.runtime.eval_at_start = True
    if restore_config.policy.frame_skip != config.policy.frame_skip:
      logging.warning(
          f'Changing frame skip from {restore_config.policy.frame_skip} to {config.policy.frame_skip}.')
      best_eval_loss = float('inf')
      config.runtime.eval_at_start = True

    for key in ['network', 'controller_head', 'embed', 'max_names']:
      current = getattr(config, key)
      previous = getattr(restore_config, key)
      if current != previous:
        if config.restore_path is None:
          raise ValueError(
              f'Requested {key} config doesn\'t match existing config.')
        logging.warning(
            f'Requested {key} config doesn\'t match, overriding from checkpoint.')
        setattr(config, key, previous)

  logging.info("Network configuration")
  for comp in ['network', 'controller_head']:
    logging.info(f'Using {comp}: {getattr(config, comp)["name"]}')

  # Randomize windows to improve data diversity across epochs.
  config.data.random_offset = config.policy.frame_skip
  config.dataset.with_ratings = config.embed.with_rating

  import wandb
  wandb.config.update(dataclasses.asdict(config), allow_val_change=True)

  runtime = config.runtime
  mesh: tp.Optional[jax.sharding.Mesh] = None
  data_sharding = None
  num_devices = jax_utils.num_devices()
  if runtime.multi_device:
    if num_devices == 1:
      logging.warning(
          'Multi-device training requested but only 1 device available.')
    else:
      logging.info('Multi-device training enabled with %d devices', num_devices)
    if config.data.batch_size % num_devices != 0:
      raise ValueError(
          f'Batch size {config.data.batch_size} must be divisible by '
          f'num_devices {num_devices}')
    mesh = jax_utils.get_mesh()
    data_sharding = jax_utils.data_sharding(mesh)
  else:
    if num_devices > 1:
      logging.warning(
          'Multiple devices detected but multi-device training not enabled.')
    if config.learner.use_shard_map:
      logging.warning(
          'Learner.use_shard_map enabled without multi-device training; disabling.')
      config.learner.use_shard_map = False
    logging.info('Single-device training')

  rngs = nnx.Rngs(config.seed)

  policy = saving.policy_from_configs(
      network_config=config.network,
      controller_head_config=config.controller_head,
      embed_config=config.embed,
      policy_config=config.policy,
      max_name=config.max_names,
      rngs=rngs,
  )

  learner = learner_lib.PolicyLearner(
      policy=policy,
      config=config.learner,
      mesh=mesh,
      rngs=rngs,
  )

  ### Dataset Creation ###
  name_map: tp.Optional[dict[str, int]] = None
  if restored:
    assert isinstance(combined_state, dict)
    name_map = combined_state['name_map']

  train_data_config = config.data
  test_data_config = dataclasses.replace(
      train_data_config,
      num_workers=2 * train_data_config.num_workers,
  )

  window_delay = policy.delay if runtime.replay_window_delay is None else runtime.replay_window_delay
  train_data, test_data, name_map = data_lib.build_sources(
      dataset_config=config.dataset,
      train_data_config=train_data_config,
      test_data_config=test_data_config,
      name_map=name_map,
      max_names=config.max_names,
      extra_frames=window_delay + config.policy.frame_skip,
      observation_config=config.observation,
      reward_kwargs=dict(dataclasses.asdict(config.reward), rest_labels_dir=config.dataset.rest_labels_dir),
      return_discount=config.learner.return_discount(),
  )
  exit_stack.callback(train_data.shutdown)
  exit_stack.callback(test_data.shutdown)

  logging.info(name_map)
  name_map_path = os.path.join(expt_dir, 'name_map.json')
  with open(name_map_path, 'w') as f:
    json.dump(name_map, f)
  wandb.save(name_map_path, policy='now')

  num_codes = nametags.max_name_code(name_map) + 1
  encode_name = nametags.name_encoder(name_map)
  encode_name_uint8 = lambda name: np.uint8(encode_name(name))
  batch_encode_name = np.vectorize(encode_name_uint8)

  if runtime.prefetch > 0 and config.learner.pack_data:
    logging.warning('Packing data, disabling prefetch')
    runtime.prefetch = 0

  audit = hashlib.sha256() if runtime.audit_replay_order else None
  test_audit = hashlib.sha256() if runtime.audit_replay_order else None
  reference = None
  if runtime.replay_order_reference:
    with open(runtime.replay_order_reference) as stream:
      reference = {record['last']: record for record in map(json.loads, stream)}
  cursor = combined_state.get('replay_cursor') if restored and runtime.audit_replay_order else None
  audit_start_step = cursor['origin_step'] if cursor is not None else step
  test_steps = cursor['test_steps'] if cursor is not None else 0
  if cursor is not None:
    logging.info('Restoring replay positions for %d train and %d test batches', step - audit_start_step, test_steps)
    _restore_replay_cursor(cursor, step, runtime.max_step, train_data, test_data, audit, test_audit, expt_dir)

  manager_kwargs = dict(
      rngs=rngs,
      data_sharding=data_sharding,
      prefetch=runtime.prefetch,
      frame_skip=config.policy.frame_skip,
      replay_prefix_steps=(window_delay - policy.delay) // config.policy.frame_skip,
  )

  train_manager = TrainManager(
      learner, train_data,
      step_kwargs=dict(train=True, compile=runtime.compile),
      epoch_offset=cursor['epoch_offset'] if cursor is not None else train_epoch,
      **manager_kwargs)
  test_manager = TrainManager(
      learner, test_data,
      step_kwargs=dict(train=False, compile=runtime.compile),
      **manager_kwargs)

  exit_stack.callback(train_manager.stop)
  exit_stack.callback(test_manager.stop)
  if cursor is not None:
    train_manager.hidden_state = jax_utils.device_put(cursor['train_hidden'], data_sharding)
    test_manager.hidden_state = jax_utils.device_put(cursor['test_hidden'], data_sharding)
    train_manager.last_epoch = train_epoch
    test_manager.last_epoch = cursor['test_epoch']

  # The startup loss probe runs an optimizer update. For audited experiments
  # every update, including the first, must go through the counted loop.
  if not runtime.audit_replay_order:
    train_stats, _ = train_manager.step()
    logging.info('loss initial: %f', _get_loss(train_stats))

  gpu_memory = jax_utils.get_process_gpu_memory_gb()
  if gpu_memory is not None:
    logging.info('initial GPU memory usage: %.2f GB', gpu_memory)
  else:
    logging.info('GPU memory usage not available (pynvml not installed)')

  def save(eval_loss=None, path=pickle_path):
    nonlocal best_eval_loss
    state = jax_utils.get_module_state(learner)

    counters = dict(
        step=step,
        total_frames=total_frames,
        train_time=train_time,
        best_eval_loss=eval_loss if eval_loss is not None else best_eval_loss,
        train_epoch=train_manager.last_epoch,
    )

    combined = dict(
        state=state,
        step=step,
        config=dataclasses.asdict(config),
        name_map=name_map,
        counters=counters,
    )
    if audit is not None and config.dataset.sampling_seed is not None:
      combined['replay_cursor'] = dict(
          origin_step=audit_start_step, epoch_offset=train_manager.epoch_offset,
          train_digest=audit.hexdigest(), test_digest=test_audit.hexdigest(),
          test_steps=test_steps, test_epoch=test_manager.last_epoch,
          train_hidden=jax.device_get(train_manager.hidden_state),
          test_hidden=jax.device_get(test_manager.hidden_state),
          last_train_epoch_evaluated=last_train_epoch_evaluated)
    pickled_state = pickle.dumps(combined)

    logging.info('saving state to %s', path)
    # Replaces the file in one step, so that being killed while saving
    # doesn't leave a truncated checkpoint.
    tmp_path = path + '.tmp'
    with open(tmp_path, 'wb') as f:
      f.write(pickled_state)
    os.replace(tmp_path, path)

  if restored:
    assert isinstance(combined_state, dict)
    jax_utils.set_module_state(learner, combined_state['state'])
    if not runtime.audit_replay_order:
      train_loss = _get_loss(train_manager.step()[0])
      logging.info('loss post-restore: %f', train_loss)

  FRAMES_PER_MINUTE = 60 * 60
  FRAMES_PER_STEP = config.data.batch_size * config.data.unroll_length

  step_tracker = utils.Tracker(step)
  epoch_tracker = utils.Tracker(train_manager.last_epoch)
  log_tracker = utils.Tracker(time.time())

  @utils.periodically(runtime.log_interval)
  def maybe_log(train_stats: dict):
    """Do a test step, then log both train and test stats."""
    elapsed_time = log_tracker.update(time.time())
    total_steps = step
    steps = step_tracker.update(total_steps)
    num_frames = steps * FRAMES_PER_STEP

    epoch = train_manager.last_epoch
    delta_epoch = epoch_tracker.update(epoch)

    sps = steps / elapsed_time
    mps = num_frames / FRAMES_PER_MINUTE / elapsed_time
    eph = delta_epoch / elapsed_time * 60 * 60
    data_time = train_manager.data_profiler.mean_time()
    step_time = train_manager.step_profiler.mean_time()

    timings = dict(
        sps=sps,
        mps=mps,
        eph=eph,
        data=data_time,
        step=step_time,
    )

    all_stats = dict(
        train=train_stats,
        timings=timings,
        num_frames=num_frames,
        total_frames=total_frames,
        train_time=train_time,
    )
    log_stats(all_stats, total_steps)

    train_loss = _get_loss(train_stats)

    print(f'step={total_steps} epoch={epoch:.3f}')
    print(f'sps={sps:.2f} mps={mps:.2f} eph={eph:.2e}')
    print(f'losses: train={train_loss:.4f}')
    if 'awr' in train_stats:
      metrics = train_stats['awr']
      print('AWR ' + ' '.join(f'{key}={np.asarray(metrics[key]).mean():.4f}'
                              for key in ('active', 'ess', 'abs_advantage', 'max_weight', 'capped')))
    print(f'timing:'
          f' data={data_time:.3f}'
          f' step={step_time:.3f}')
    print()

  allowed_characters = data_lib.chars_from_string(
      config.dataset.allowed_characters)
  if allowed_characters is None:
    allowed_characters = list(melee.Character)

  last_train_epoch_evaluated = cursor['last_train_epoch_evaluated'] if cursor is not None else train_epoch
  needs_initial_eval = runtime.eval_at_start and cursor is None

  def maybe_eval():
    nonlocal best_eval_loss, last_train_epoch_evaluated, test_steps
    nonlocal needs_initial_eval

    train_epoch = train_manager.last_epoch
    if (
      (train_epoch - last_train_epoch_evaluated) * runtime.num_evals_per_epoch < 1
      and not needs_initial_eval):
      return
    last_train_epoch_evaluated = train_epoch
    needs_initial_eval = False

    per_step_eval_stats: list[dict] = []
    metas: list[data_lib.ChunkMeta] = []

    def time_mean(x: jax.Array) -> np.ndarray:
      assert x.shape[0] == config.data.batch_size
      return np.mean(np.asarray(x, np.float32), axis=1)

    start_time = time.perf_counter()
    initial_test_epoch = test_manager.last_epoch
    test_stats_jax = None
    eval_steps = 0
    while (
      test_manager.last_epoch - initial_test_epoch < runtime.num_eval_epochs
      and (runtime.max_eval_steps is None or eval_steps < runtime.max_eval_steps)
    ):
      if test_stats_jax is not None:
        test_stats_np = utils.map_single_structure(time_mean, test_stats_jax)
        per_step_eval_stats.append(test_stats_np)

      test_stats_jax, batch = test_manager.step()
      if test_audit is not None:
        _audit_batch(test_audit, batch.meta)
        test_steps += 1

      metas.append(batch.meta)
      eval_steps += 1

    assert test_stats_jax is not None
    test_stats_np = utils.map_single_structure(time_mean, test_stats_jax)
    per_step_eval_stats.append(test_stats_np)

    eval_time = time.perf_counter() - start_time

    eval_stats = utils.batch_nest_nt(per_step_eval_stats)

    data_time = test_manager.data_profiler.mean_time()
    step_time = test_manager.step_profiler.mean_time()

    sps = len(per_step_eval_stats) / eval_time
    frames_per_step = test_data.batch_size * config.data.unroll_length
    mps = sps * frames_per_step / FRAMES_PER_MINUTE

    train_epoch = epoch_tracker.last
    counters = dict(
        total_frames=total_frames,
        train_epoch=train_epoch,
        train_time=train_time,
    )

    timings = dict(
        sps=sps,
        mps=mps,
        data=data_time,
        step=step_time,
        total=eval_time,
        num_batches=len(per_step_eval_stats),
    )

    to_log = dict(
        counters,
        eval=utils.map_nt(mean, eval_stats),
        eval_timings=timings,
    )

    eval_loss = eval_stats['policy']['loss'].mean()

    print(f'EVAL step={step} epoch={train_epoch:.3f} loss={eval_loss:.4f}')
    print(f'sps={sps:.2f} mps={mps:.2f}'
          f' data={data_time:.3f} step={step_time:.3f}'
          f' total={eval_time:.1f}'
          f' num_batches={len(per_step_eval_stats)}')
    print()

    if eval_loss < best_eval_loss:
      logging.info('New best eval loss: %f (previous: %f)', eval_loss, best_eval_loss)
      best_eval_loss = eval_loss
      save(eval_loss=best_eval_loss)

    loss = eval_stats['policy']['loss']
    assert loss.shape == (len(per_step_eval_stats), test_data.batch_size)

    meta = utils.batch_nest_nt(metas)  # [num eval steps, batch size]

    name = meta.meta.p0.name
    encoded_name: np.ndarray = batch_encode_name(name)
    assert encoded_name.dtype == np.uint8
    assert encoded_name.shape == loss.shape

    loss_sums_and_counts = []
    for i in range(num_codes):
      mask = encoded_name == i
      loss_sums_and_counts.append((np.sum(loss * mask), np.sum(mask)))

    losses, counts = zip(*loss_sums_and_counts)
    to_log['eval_names'] = dict(
        losses=np.array(losses, dtype=np.float32),
        counts=np.array(counts, dtype=np.uint32),
    )

    if len(allowed_characters) > 1:
      characters = meta.meta.p0.character
      per_character_loss_sums = {}
      per_character_loss_counts = {}
      per_character_loss_means = {}
      for character in allowed_characters:
        mask = character.value == characters
        name = character.name.lower()
        per_character_loss_sums[name] = np.sum(loss * mask)
        per_character_loss_counts[name] = np.sum(mask)
        if per_character_loss_counts[name] > 0:
          per_character_loss_means[name] = per_character_loss_sums[name] / per_character_loss_counts[name]

      losses, counts = zip(*loss_sums_and_counts)
      to_log['eval_characters'] = dict(
          losses=per_character_loss_sums,
          counts=per_character_loss_counts,
          loss_means=per_character_loss_means,  # for wandb
      )

    log_stats(to_log, step, take_mean=False)

  start_time = time.time()

  train_profiler = utils.Profiler(burnin=0)

  if config.runtime.profile_trace_dir is not None:
    if config.runtime.max_step is None:
      raise ValueError('max_step must be set when profile_trace_dir is set to limit the trace size.')
    jax.profiler.start_trace(config.runtime.profile_trace_dir)

  train_stats = None
  maybe_eval()

  checkpoint_path = os.path.join(expt_dir, 'checkpoint.pkl')
  last_save_time = time.time()

  with StopOnSignal() as stop:
    while (time.time() - start_time < runtime.max_runtime and
           (runtime.max_step is None or step < runtime.max_step)):
      with train_profiler:
        prev_train_stats = train_stats
        train_stats, batch = train_manager.step()

      step += 1
      if audit is not None:
        _audit_batch(audit, batch.meta)
        if step % 1000 == 0 or step == runtime.max_step:
          record = dict(first=audit_start_step + 1, last=step, sha256=audit.hexdigest())
          if reference is not None and reference.get(step) != record:
            raise ValueError(f'Training replay windows differ from the reference at step {step}')
          with open(os.path.join(expt_dir, 'replay_order.jsonl'), 'a') as f:
            print(json.dumps(record), file=f)
      total_frames += FRAMES_PER_STEP
      train_time += train_profiler.last_time

      if prev_train_stats is not None:
        maybe_log(prev_train_stats)

      maybe_eval()

      if (runtime.checkpoint_every_steps and step % runtime.checkpoint_every_steps == 0
          and step != runtime.max_step):
        save(path=os.path.join(expt_dir, f'step_{step:06d}.pkl'))
        last_save_time = time.time()

      if config.runtime.max_step is not None and step >= config.runtime.max_step:
        logging.info('Reached max step %d, stopping training.', step)
        break

      if stop.signal is not None:
        logging.info(
            'Received %s at step %d, stopping training.',
            stop.signal.name, step)
        break

      if (runtime.save_interval is not None
          and time.time() - last_save_time >= runtime.save_interval):
        save(path=checkpoint_path)
        last_save_time = time.time()

    if config.runtime.profile_trace_dir is not None:
      jax.profiler.stop_trace()

    # latest.pkl is only written at a best eval, and evals are noisy, so it
    # can predate the end of the run. Keep the end-of-run weights separately
    # (the restore logic never reads this file).
    save(path=os.path.join(expt_dir, 'final.pkl'))
