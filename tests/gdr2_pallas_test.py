"""The fused Gated Delta Rule-2 kernels must match the frame-by-frame reference.

Needs a GPU (the kernels are Triton); skipped elsewhere. Checks outputs, final
state and every gradient, including the decay gradient that the kernel derives
from a conservation law instead of from stored states, with resets, a non-zero
initial state and a cotangent on the final state.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from slippi_ai.jax import networks

pytestmark = pytest.mark.skipif(
    jax.default_backend() != 'gpu', reason='Pallas Triton kernels need a GPU')


def _inputs(value_read, B=3, T=37, H=2, K=16, V=64, seed=0, resets=True):
  ks = jax.random.split(jax.random.PRNGKey(seed), 10)
  norm = lambda a: a / jnp.linalg.norm(a, axis=-1, keepdims=True)
  k = norm(jax.random.normal(ks[0], (B, T, H, K)))
  e = jax.random.uniform(ks[1], (B, T, H, K)) * k
  z = jax.random.normal(ks[2], (B, T, H, V))
  g = -0.3 * jax.nn.softplus(jax.random.normal(ks[3], (B, T, H, K)))
  x = jax.random.normal(ks[4], (B, T, H, V if value_read else K))
  S0 = 0.5 * jax.random.normal(ks[5], (B, H, K, V))
  reset = jax.random.bernoulli(ks[6], 0.08, (B, T)) if resets else jnp.zeros((B, T), bool)
  wy = jax.random.normal(ks[7], (B, T, H, K if value_read else V))
  wS = jax.random.normal(ks[8], (B, H, K, V))
  return (x, k, e, z, g, S0), reset, wy, wS


def _check(value_read, **kwargs):
  from slippi_ai.jax import gdr2_pallas
  args, reset, wy, wS = _inputs(value_read, **kwargs)

  def run(fn):
    def loss(*a):
      y, S = fn(*a, reset=reset, value_read=value_read)
      return jnp.sum(y * wy) + jnp.sum(S * wS), (y, S)
    return jax.jit(jax.value_and_grad(loss, argnums=tuple(range(6)), has_aux=True))(*args)

  (_, (y_k, S_k)), grads_k = run(gdr2_pallas.gated_delta_rule2)
  (_, (y_r, S_r)), grads_r = run(networks.gated_delta_rule2_scan)
  np.testing.assert_allclose(np.asarray(y_k), np.asarray(y_r), rtol=2e-4, atol=2e-4)
  np.testing.assert_allclose(np.asarray(S_k), np.asarray(S_r), rtol=2e-4, atol=2e-4)
  for name, a, b in zip(['x', 'k', 'e', 'z', 'g', 'S0'], grads_k, grads_r):
    scale = float(jnp.max(jnp.abs(b))) + 1e-6
    err = float(jnp.max(jnp.abs(a - b))) / scale
    assert err < 2e-4, (name, err)


def test_key_read():
  _check(False)


def test_value_read():
  _check(True)


def test_key_read_no_reset_long():
  _check(False, T=160, resets=False, seed=1)


def test_value_read_single_block():
  _check(True, V=16, seed=2)


def test_layers_match_stepping_on_gpu():
  # Same check as cores_test, but here unroll() runs the fused kernels.
  from flax import nnx
  for net in [
      networks.GatedDeltaNet2(nnx.Rngs(0), input_size=16, hidden_size=32, head_dim=16),
      networks.GatedSlotAttention2(nnx.Rngs(0), input_size=16, hidden_size=32, head_dim=16,
                                   slots=8),
  ]:
    T, B = 19, 3
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    x = jax.random.normal(k1, (T, B, 16))
    reset = jax.random.bernoulli(k2, 0.15, (T, B)).at[0].set(True)
    state = net.initial_state(B, nnx.Rngs(0))
    y_k, s_k = net.unroll(x, reset, state)
    y_r, states = networks.Network.scan(net, x, reset, state)
    np.testing.assert_allclose(np.asarray(y_k), np.asarray(y_r), rtol=1e-3, atol=1e-3)
    for a, b in zip(jax.tree.leaves(s_k), jax.tree.leaves(jax.tree.map(lambda v: v[-1], states))):
      np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-3, atol=1e-3)
