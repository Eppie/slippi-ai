"""fp8 matmul (slippi_ai.jax.fp8): values and gradients near the exact product."""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from slippi_ai.jax import fp8


def _rel(a, b):
  a = np.asarray(a, np.float32)
  b = np.asarray(b, np.float32)
  return np.abs(a - b).max() / np.abs(b).max()


def test_quantize_power_of_two_and_range():
  x = jax.random.normal(jax.random.PRNGKey(0), (64, 32)) * 37.
  for dtype in (fp8.E4M3, fp8.E5M2):
    q, s = fp8.quantize(x, dtype)
    assert q.dtype == dtype
    assert float(np.log2(float(s))) == round(float(np.log2(float(s))))
    assert np.isfinite(np.asarray(q, np.float32)).all()
    assert np.abs(np.asarray(q, np.float32)).max() > float(jnp.finfo(dtype).max) / 2
  q, s = fp8.quantize(jnp.zeros((4, 4)), fp8.E4M3)
  assert np.isfinite(float(s)) and not np.asarray(q, np.float32).any()


@pytest.mark.parametrize('dtype', [jnp.float32, jnp.bfloat16])
def test_matmul_and_grads(dtype):
  k1, k2, k3 = jax.random.split(jax.random.PRNGKey(1), 3)
  x = (jax.random.normal(k1, (3, 50, 64)) * 3).astype(dtype)
  w = (jax.random.normal(k2, (64, 96)) * 0.1).astype(dtype)
  g = jax.random.normal(k3, (3, 50, 96)).astype(dtype)

  def loss(f, x, w):
    return jnp.sum(f(x, w).astype(jnp.float32) * g.astype(jnp.float32))

  exact = lambda x, w: jnp.einsum('tbk,kn->tbn', x.astype(jnp.float32), w.astype(jnp.float32))
  y = jax.jit(fp8.matmul)(x, w)
  assert y.dtype == dtype and y.shape == (3, 50, 96)
  assert _rel(y, exact(x, w)) < 0.06  # e4m3: 3 mantissa bits per operand
  dx, dw = jax.jit(jax.grad(lambda x, w: loss(fp8.matmul, x, w), argnums=(0, 1)))(x, w)
  ex, ew = jax.grad(lambda x, w: loss(exact, x, w), argnums=(0, 1))(
      x.astype(jnp.float32), w.astype(jnp.float32))
  assert dx.dtype == dtype and dw.dtype == dtype
  assert _rel(dx, ex) < 0.15  # e5m2 gradients: 2 mantissa bits
  assert _rel(dw, ew) < 0.15
  # Errors are noise, not bias: the gradient direction is preserved.
  cos = np.dot(np.ravel(dw), np.ravel(ew)) / np.linalg.norm(dw) / np.linalg.norm(ew)
  assert cos > 0.99


def test_lstm_unroll_uses_fp8():
  from flax import nnx
  from slippi_ai.jax import networks
  lstm = networks.LSTM(nnx.Rngs(0), 32, 16)
  T, B = 6, 4
  x = jax.random.normal(jax.random.PRNGKey(2), (T, B, 32))
  reset = jnp.zeros((T, B), bool)
  state = lstm.initial_state(B, nnx.Rngs(0))
  outs = []
  for on in (False, True):
    os.environ['SLIPPI_FP8'] = '1' if on else '0'
    try:
      jaxpr = str(jax.make_jaxpr(lambda x: lstm.unroll(x, reset, state)[0])(x))
      assert ('f8_e4m3fn' in jaxpr) == on
      outs.append(lstm.unroll(x, reset, state)[0])
    finally:
      os.environ.pop('SLIPPI_FP8')
  a, b = np.asarray(outs[1]), np.asarray(outs[0])
  # e4m3 rounds each input to ~3%: about 4.5% RMS error, correlation 0.999.
  assert np.linalg.norm(a - b) / np.linalg.norm(b) < 0.08
  assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.99
