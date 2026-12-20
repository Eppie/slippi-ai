"""Chunked unroll of the alternative recurrent cores must match stepping."""
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai.jax import networks


def _reference_scan(net, inputs, reset, state):
  # Base-class scan: sequential step_with_reset over time.
  outputs, states = networks.Network.scan(net, inputs, reset, state)
  final = jax.tree.map(lambda x: x[-1], states)
  return outputs, final


def test_value_blocks_cover_the_full_head():
  from slippi_ai.jax import pallas_utils
  for width, block in [(8, 8), (16, 16), (24, 8), (32, 32), (48, 16), (64, 32)]:
    assert pallas_utils.value_block(width, 32) == block


# Avoid TF32 rounding differences between batched and per-frame projections
# when comparing the recurrence algorithms at float32 tolerances.
@jax.default_matmul_precision('highest')
def _check(net, T=19, B=3, D=16, seed=0):
  key = jax.random.PRNGKey(seed)
  k1, k2 = jax.random.split(key)
  x = jax.random.normal(k1, (T, B, D))
  reset = jax.random.bernoulli(k2, 0.15, (T, B))
  reset = reset.at[0].set(True)
  state0 = net.initial_state(B, nnx.Rngs(0))
  # Warm the state with a few steps so the carried state is non-trivial.
  _, state = _reference_scan(net, x[:5], jnp.zeros((5, B), bool), state0)
  y_chunk, s_chunk = net.unroll(x, reset, state)
  y_ref, s_ref = _reference_scan(net, x, reset, state)
  np.testing.assert_allclose(np.asarray(y_chunk), np.asarray(y_ref), rtol=1e-4, atol=1e-4)
  for a, b in zip(jax.tree.leaves(s_chunk), jax.tree.leaves(s_ref)):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-4)


def test_mamba2():
  net = networks.Mamba2(nnx.Rngs(0), input_size=16, hidden_size=16,
                        d_state=8, headdim=8, expand=2.0, chunk=4)
  _check(net)


def test_mamba3():
  net = networks.Mamba3(nnx.Rngs(0), input_size=16, hidden_size=16,
                        d_state=8, headdim=8, expand=2.0, chunk=4)
  _check(net)


def test_gdn():
  net = networks.GatedDeltaNet(nnx.Rngs(0), input_size=16, hidden_size=16,
                               head_dim=8, expand_v=2.0, chunk=4)
  _check(net)


def test_gdn2():
  net = networks.GatedDeltaNet2(nnx.Rngs(0), input_size=16, hidden_size=16,
                                head_dim=8, expand_v=2.0)
  _check(net)


def test_gsa2():
  net = networks.GatedSlotAttention2(nnx.Rngs(0), input_size=16, hidden_size=16,
                                     head_dim=8, expand_v=2.0, slots=4)
  _check(net)


def test_attn():
  net = networks.WindowAttention(nnx.Rngs(0), input_size=16, hidden_size=16,
                                 num_heads=2, window=6)
  _check(net)


def test_memattn():
  net = networks.MemoryAttention(nnx.Rngs(0), input_size=16, hidden_size=16,
                                 num_heads=2, stride=3, slots=4)
  _check(net, T=23)


def test_tx_like_variants():
  for layer in ['mamba2', 'mamba3', 'gdn', 'gdn2', 'gsa2', 'attn', 'lstm', 'lstm,attn',
                'lstm,memattn']:
    net = networks.TransformerLike(
        nnx.Rngs(0), input_size=16, hidden_size=16, num_layers=2,
        ffw_multiplier=2, recurrent_layer=layer, activation='gelu',
        core_state=8, core_head_dim=8, core_chunk=4, core_window=6,
        core_mem_stride=3, core_mem_slots=4)
    _check(net, T=9)


def test_bf16_state_dtype():
  from slippi_ai.jax import jax_utils
  for layer in ['mamba2', 'mamba3', 'gdn', 'gdn2', 'gsa2', 'attn']:
    net = networks.TransformerLike(
        nnx.Rngs(0), input_size=16, hidden_size=16, num_layers=1,
        ffw_multiplier=2, recurrent_layer=layer, activation='gelu',
        core_state=8, core_head_dim=8, core_chunk=4, core_window=6,
        core_mem_stride=3, core_mem_slots=4)
    net = jax_utils.cast_params_to_dtype(net, dtype=jnp.bfloat16)
    state = net.initial_state(3, nnx.Rngs(0))
    x = jnp.zeros((9, 3, 16), jnp.bfloat16)
    reset = jnp.zeros((9, 3), bool)
    _, s1 = net.unroll(x, reset, state)
    _, s2 = net.step_with_reset(x[0], reset[0], state)
    for a, b in zip(jax.tree.leaves(s1), jax.tree.leaves(s2)):
      assert a.dtype == b.dtype, (layer, a.dtype, b.dtype)
    assert jax_utils.struct_dtype(s1) == jnp.bfloat16, layer
