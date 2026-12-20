"""Speed benchmark of the tx_like recurrent cores (lstm, mamba2, gdn, attn).

Learner-side fwd+bwd on [T, B] sequences and actor-side 4-frame unroll, for a
stack of `layers` (core + FFW ResBlock) at the given width. Matches what the
RL learner and sim actor do, minus embeddings and the controller head.
"""
import time

from absl import app, flags
import jax
import jax.numpy as jnp
from flax import nnx
import numpy as np

from slippi_ai.jax import networks, jax_utils

flags.DEFINE_list('cores', ['lstm', 'mamba2', 'gdn', 'attn'], '')
flags.DEFINE_integer('hidden', 1024, '')
flags.DEFINE_integer('layers', 3, '')
flags.DEFINE_integer('T', 84, '')
flags.DEFINE_integer('B', 512, '')
flags.DEFINE_integer('iters', 10, '')
flags.DEFINE_string('dtype', 'bfloat16', '')
flags.DEFINE_string('profile_dir', None, 'if set, write a perfetto trace of one learner step')
FLAGS = flags.FLAGS


def count_params(m):
  return sum(int(np.prod(p.shape)) for p in jax.tree.leaves(nnx.state(m, nnx.Param)))


def timeit(f, *args, iters):
  jax.block_until_ready(f(*args))
  t = time.perf_counter()
  for _ in range(iters):
    out = f(*args)
  jax.block_until_ready(out)
  return (time.perf_counter() - t) / iters


def main(_):
  dtype = jnp.dtype(FLAGS.dtype)
  T, B, D = FLAGS.T, FLAGS.B, 1024
  key = jax.random.PRNGKey(0)
  x = jax.random.normal(key, (T, B, D), dtype)
  reset = jnp.zeros((T, B), bool).at[0].set(True)
  for core in FLAGS.cores:
    try:
      net = networks.TransformerLike(
          nnx.Rngs(0), input_size=D, hidden_size=FLAGS.hidden, num_layers=FLAGS.layers,
          ffw_multiplier=4, recurrent_layer=core, activation='gelu', core_window=T)
      graphdef, params = nnx.split(net)

      def loss_fn(params, x, reset):
        m = jax_utils.cast_params_to_dtype(nnx.merge(graphdef, params), dtype=dtype)
        y, _ = m.unroll(x, reset, m.initial_state(x.shape[1], nnx.Rngs(0)))
        return jnp.mean(jnp.square(y.astype(jnp.float32)))

      grad_jit = jax.jit(jax.grad(loss_fn))
      mem = grad_jit.lower(params, x, reset).compile().memory_analysis()
      temp_gb = mem.temp_size_in_bytes / 2**30 if mem else float('nan')
      t_train = timeit(grad_jit, params, x, reset, iters=FLAGS.iters)
      if FLAGS.profile_dir:
        jax.profiler.start_trace(FLAGS.profile_dir, create_perfetto_trace=True)
        jax.block_until_ready(grad_jit(params, x, reset))
        jax.profiler.stop_trace()

      def actor_fn(params, x, reset, state):
        m = jax_utils.cast_params_to_dtype(nnx.merge(graphdef, params), dtype=dtype)
        return m.unroll(x, reset, state)

      actor = jax.jit(actor_fn)
      res = {}
      for ab in (2048, 4096):
        try:
          xa = jax.random.normal(key, (4, ab, D), dtype)
          state = jax_utils.cast_params_to_dtype(net, dtype=dtype).initial_state(ab, nnx.Rngs(0))
          res[ab] = timeit(actor, params, xa, jnp.zeros((4, ab), bool), state, iters=FLAGS.iters)
        except Exception as e:  # typically OOM at the larger probe
          print(f'{core}: actor @{ab} failed: {type(e).__name__}', flush=True)
          res[ab] = float('nan')
      state = net.initial_state(2048, nnx.Rngs(0))
      state_mb = sum(int(np.prod(s.shape)) * 4 for s in jax.tree.leaves(state)) / 2**20
      print(f'{core:7s} params={count_params(net)/1e6:6.1f}M  learner fwd+bwd [{T}x{B}]: '
            f'{t_train*1e3:7.1f} ms ({T*B/t_train/1e3:6.0f}k frames/s)  '
            f'actor 4 frames @2048: {res[2048]*1e3:5.2f} ms  @4096: {res[4096]*1e3:5.2f} ms  '
            f'state@2048: {state_mb:.0f} MB  learner temp mem: {temp_gb:.1f} GB', flush=True)
    except Exception as e:  # keep going so one failure doesn't hide the others
      print(f'{core:7s} FAILED: {type(e).__name__}: {str(e)[:300]}', flush=True)


if __name__ == '__main__':
  app.run(main)
