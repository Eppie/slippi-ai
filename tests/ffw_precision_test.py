"""The fused residual feed-forward block must match the plain XLA path.

Needs a GPU (the kernels are Triton); skipped elsewhere. Compares a bf16 or
float16 ResBlock (LayerNorm, Linear, GELU, Linear, residual) with and without
the fused path: output and every gradient.
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

needs_gpu = pytest.mark.skipif(
    jax.default_backend() != 'gpu', reason='Pallas Triton kernels need a GPU')


def test_layernorm_dispatch_width(monkeypatch):
  from slippi_ai.jax import ffw_pallas
  monkeypatch.setattr(jax, 'default_backend', lambda: 'gpu')
  monkeypatch.setenv('SLIPPI_FFW_PALLAS', '1')
  assert ffw_pallas.supported(512, 1024, 4096, jnp.bfloat16)
  assert not ffw_pallas.supported(512, 1536, 6144, jnp.bfloat16)


@needs_gpu
@pytest.mark.parametrize('dtype', [jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize('lead,D,F', [
    ((84, 64), 1024, 4096),  # the trainer's widths, fewer rows
    ((8, 128), 256, 512),
])
def test_resblock_matches_xla(lead, D, F, dtype):
  from slippi_ai.jax import ffw_pallas, networks
  assert ffw_pallas.supported(int(np.prod(lead)), D, F, dtype)
  block = networks.ResBlock(
      nnx.Rngs(0), D, F, activation=lambda x: nnx.gelu(x, approximate=True),
      fused_gelu=True)
  # Non-zero output projection (it initialises to zero) and half-precision
  # params.
  block.linear2.kernel[...] = jax.random.normal(jax.random.PRNGKey(1), (F, D)) / np.sqrt(F)
  block.linear1.bias[...] = jax.random.normal(jax.random.PRNGKey(2), (F,)) * 0.1
  block.linear2.bias[...] = jax.random.normal(jax.random.PRNGKey(5), (D,)) * 0.1
  block.layernorm.scale[...] = 1 + jax.random.normal(jax.random.PRNGKey(6), (D,)) * 0.2
  block.layernorm.bias[...] = jax.random.normal(jax.random.PRNGKey(7), (D,)) * 0.2
  graphdef, state = nnx.split(block)
  state = jax.tree.map(lambda p: p.astype(dtype), state)
  x = (jax.random.normal(jax.random.PRNGKey(3), (*lead, D)) * 2 + 0.5).astype(dtype)
  g = jax.random.normal(jax.random.PRNGKey(4), (*lead, D)).astype(jnp.float32)

  def run(fused):
    os.environ['SLIPPI_FFW_PALLAS'] = '1' if fused else '0'
    try:
      def loss(state, x):
        return jnp.sum(nnx.merge(graphdef, state)(x).astype(jnp.float32) * g)
      fwd = lambda s, x: nnx.merge(graphdef, s)(x)
      assert ('pallas_call' in str(jax.make_jaxpr(fwd)(state, x))) == fused
      y = jax.jit(fwd)(state, x)
      dstate, dx = jax.jit(jax.grad(loss, argnums=(0, 1)))(state, x)
      # The block's own contribution to the input gradient, without the
      # identity path's g, which would otherwise dominate the comparison.
      return [y, *jax.tree.leaves(dstate), dx.astype(jnp.float32) - g]
    finally:
      os.environ.pop('SLIPPI_FFW_PALLAS')

  for i, (want, got) in enumerate(zip(run(False), run(True))):
    want = np.asarray(want, np.float32)
    got = np.asarray(got, np.float32)
    rel = np.abs(want - got).max() / max(np.abs(want).max(), 1e-6)
    assert rel < 3e-2, f'output {i}: relative error {rel:.2e}'


@needs_gpu
def test_resblock_fp8_close_to_xla():
  """SLIPPI_FP8=1 (e5m2 dh, e4m3 x and W1 in the dx/dW1 matmuls) stays close."""
  from slippi_ai.jax import networks
  lead, D, F = (84, 64), 1024, 4096
  block = networks.ResBlock(
      nnx.Rngs(0), D, F, activation=lambda x: nnx.gelu(x, approximate=True),
      fused_gelu=True)
  block.linear2.kernel[...] = jax.random.normal(jax.random.PRNGKey(1), (F, D)) / np.sqrt(F)
  graphdef, state = nnx.split(block)
  state = jax.tree.map(lambda p: p.astype(jnp.bfloat16), state)
  x = (jax.random.normal(jax.random.PRNGKey(3), (*lead, D)) * 2 + 0.5).astype(jnp.bfloat16)
  g = jax.random.normal(jax.random.PRNGKey(4), (*lead, D)).astype(jnp.float32)

  def run(fused, fp8):
    os.environ['SLIPPI_FFW_PALLAS'] = '1' if fused else '0'
    os.environ['SLIPPI_FP8'] = '1' if fp8 else '0'
    try:
      def loss(state, x):
        return jnp.sum(nnx.merge(graphdef, state)(x).astype(jnp.float32) * g)
      dstate, dx = jax.jit(jax.grad(loss, argnums=(0, 1)))(state, x)
      if fp8:
        assert 'f8_e5m2' in str(jax.make_jaxpr(jax.grad(loss, argnums=(0, 1)))(state, x))
      return [*jax.tree.leaves(dstate), dx.astype(jnp.float32) - g]
    finally:
      os.environ.pop('SLIPPI_FFW_PALLAS')
      os.environ.pop('SLIPPI_FP8')

  for i, (want, got) in enumerate(zip(run(False, False), run(True, True))):
    want = np.asarray(want, np.float32).ravel()
    got = np.asarray(got, np.float32).ravel()
    rms = np.linalg.norm(want - got) / max(np.linalg.norm(want), 1e-6)
    cos = np.dot(want, got) / max(np.linalg.norm(want) * np.linalg.norm(got), 1e-12)
    assert rms < 0.15 and cos > 0.99, f'grad {i}: rms {rms:.3f} cos {cos:.4f}'
