"""fp8 matmuls (e4m3 forward, e5m2 gradients) with per-tensor scaling.

Each operand is scaled by a power of two chosen from its current absolute
maximum, cast to fp8, and multiplied with fp8 tensor cores. XLA lowers a
`dot_general` of two fp8 arrays with a bf16 output, times a scalar, to one
cuBLASLt fp8 call with the scalar folded in (no extra pass over the output).
Power-of-two scales make that scalar, and the bf16 rounding of it, exact.

Opt-in: `SLIPPI_FP8=1` (read at trace time).
"""

import os

import jax
import jax.numpy as jnp

Array = jax.Array
E4M3 = jnp.float8_e4m3fn
E5M2 = jnp.float8_e5m2
F32 = jnp.float32


def enabled() -> bool:
  return os.environ.get('SLIPPI_FP8', '0') == '1'


def quantize(x: Array, dtype) -> tuple[Array, Array]:
  """x ~= q * scale with q in `dtype`; scale is a power of two (f32 scalar)."""
  fmax = float(jnp.finfo(dtype).max)
  amax = jnp.max(jnp.abs(x)).astype(F32)
  # Smallest power of two with amax / scale <= fmax.
  scale = jnp.exp2(jnp.ceil(jnp.log2(jnp.maximum(amax, 1e-30) / fmax)))
  q = jnp.clip(x.astype(F32) / scale, -fmax, fmax).astype(dtype)
  return q, scale


def mm(a, sa, b, sb, dims, out_dtype):
  """(a * sa) . (b * sb) for fp8 a, b and f32 scalar scales."""
  y = jax.lax.dot_general(a, b, (dims, ((), ())), preferred_element_type=out_dtype)
  return y * (sa * sb).astype(out_dtype)


def _psum_varying(x):
  # Under shard_map the weight is replicated while activations vary over the
  # data axis: the cotangent of that implicit broadcast is a psum.
  varying = tuple(sorted(jax.typeof(x).mat.varying))
  return jax.lax.psum(x, varying) if varying else x


@jax.custom_vjp
def matmul(x: Array, w: Array) -> Array:
  """x @ w for x [..., K] and w [K, N], in fp8; output in x's dtype.

  For training at one dtype (x, w and the output share it).
  """
  return _matmul_fwd(x, w)[0]


def _matmul_fwd(x, w):
  K = x.shape[-1]
  x8, sx = quantize(x.reshape(-1, K), E4M3)
  w8, sw = quantize(w, E4M3)
  y = mm(x8, sx, w8, sw, ((1,), (0,)), x.dtype)
  return y.reshape(*x.shape[:-1], w.shape[1]), (x8, sx, w8, sw)


def _matmul_bwd(res, g):
  x8, sx, w8, sw = res
  N = g.shape[-1]
  g8, sg = quantize(g.reshape(-1, N), E5M2)
  dx = mm(g8, sg, w8, sw, ((1,), (1,)), g.dtype)  # [M, N] x [K, N] -> [M, K]
  dw = mm(x8, sx, g8, sg, ((0,), (0,)), g.dtype)  # [M, K] x [M, N] -> [K, N]
  return dx.reshape(*g.shape[:-1], -1), _psum_varying(dw)


matmul.defvjp(_matmul_fwd, _matmul_bwd)
