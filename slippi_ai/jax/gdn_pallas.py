"""Fused Pallas (Triton) kernels for the gated delta rule.

Recurrent form.  One program per (batch, head, V-block); the state block
S[:, v0:v0+VB] (fp32, [K, VB]) lives in registers across the T frames:

  a_t  = exp(g_t)            (0 at a reset frame)
  Sh_t = a_t S_{t-1}
  kS_t = Sh_t^T k_t                      [V]
  vn_t = beta_t (v_t - kS_t)             [V]   (pseudo value)
  S_t  = Sh_t + k_t vn_t^T
  o_t  = S_t^T q_t                       [V]

Every state column follows an independent recurrence, so splitting V across
programs only costs re-reading q and k (L2-resident).  The XLA chunked version
in networks.py is bandwidth-bound (dozens of passes over [B, T, H, V]
temporaries); this reads each input once.

Backward = two sweeps with only per-frame vectors as residuals:
  reverse sweep (dS):   dv, dbeta, the dS-part of dk, kdS_t = dS_t^T k_t, dS_0
  forward sweep (S):    dq_t = S_t dO_t, dk_t = dk_part_t - beta_t Sh_t kdS_t,
                        dg_t = <Sh_t, dSh_t>
using the identity  <Sh_t, dSh_t> = <S_0, dS_0> + sum_{s<t} (<v_s, dv_s> - <q_s, dq_s>)
(restarting at resets), which follows from S_t = Sh_t + k_t vn_t^T and
dSh_t = dS_t - k_t dv_t^T.  Quantities summed over V (dq, dk, dbeta, dg) are
written per V-block and reduced in XLA.
"""
from __future__ import annotations

import functools
import os

import jax
from slippi_ai.jax import pallas_utils
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

Array = jax.Array
F32 = jnp.float32

VB_DEFAULT = int(os.environ.get('GDN_PALLAS_VB', 32))
# Measured 2026-11-08: VB=32 is fastest at every batch size tried (32..512);
# the kernel's cost is per frame and does not depend on the B/T split.
MIN_PROGRAMS = int(os.environ.get('GDN_PALLAS_MIN_PROGRAMS', 0))


def _choose_vb(B, H, V):
  """V-block: 32 normally; halve it (more, smaller programs) when the grid
  would otherwise be too small to occupy the GPU (small learner batches)."""
  vb = pallas_utils.value_block(V, VB_DEFAULT)
  while vb > 16 and B * H * (V // vb) < MIN_PROGRAMS and V % (vb // 2) == 0:
    vb //= 2
  return vb
NUM_WARPS = int(os.environ.get('GDN_PALLAS_WARPS', 2))


def _fwd_kernel(q_ref, k_ref, v_ref, g_ref, beta_ref, reset_ref, s0_ref,
                o_ref, sT_ref, kS_ref, *, T: int, VB: int):
  b = pl.program_id(0)
  h = pl.program_id(1)
  vs = pl.ds(pl.program_id(2) * VB, VB)
  S0 = s0_ref[b, h, :, vs].astype(F32)

  def body(t, S):
    q = q_ref[b, t, h, :].astype(F32)
    k = k_ref[b, t, h, :].astype(F32)
    v = v_ref[b, t, h, vs].astype(F32)
    g = g_ref[b, t, h]
    beta = beta_ref[b, t, h]
    a = jnp.where(reset_ref[b, t] != 0, 0.0, jnp.exp(g))
    kS = a * jnp.sum(S * k[:, None], axis=0)
    kS_ref[b, t, h, vs] = kS
    vn = beta * (v - kS)
    S = S * a + k[:, None] * vn[None, :]
    o_ref[b, t, h, vs] = jnp.sum(S * q[:, None], axis=0).astype(o_ref.dtype)
    return S

  S = lax.fori_loop(0, T, body, S0)
  sT_ref[b, h, :, vs] = S


def _bwd_rev_kernel(q_ref, k_ref, v_ref, g_ref, beta_ref, reset_ref, kS_ref,
                    do_ref, dsT_ref,
                    dv_ref, dbeta_ref, dkp_ref, kdS_ref, ds0_ref, *, T: int, VB: int):
  b = pl.program_id(0)
  h = pl.program_id(1)
  nb = pl.program_id(2)
  vs = pl.ds(nb * VB, VB)
  dS_T = dsT_ref[b, h, :, vs].astype(F32)

  def body(i, dS):
    t = T - 1 - i
    q = q_ref[b, t, h, :].astype(F32)
    k = k_ref[b, t, h, :].astype(F32)
    v = v_ref[b, t, h, vs].astype(F32)
    dO = do_ref[b, t, h, vs].astype(F32)
    kS = kS_ref[b, t, h, vs]
    g = g_ref[b, t, h]
    beta = beta_ref[b, t, h]
    a = jnp.where(reset_ref[b, t] != 0, 0.0, jnp.exp(g))
    dS = dS + q[:, None] * dO[None, :]
    kdS = jnp.sum(dS * k[:, None], axis=0)                # [VB]
    kdS_ref[b, t, h, vs] = kdS
    vr = v - kS
    dv = beta * kdS
    dv_ref[b, t, h, vs] = dv
    dbeta_ref[nb, b, t, h] = jnp.sum(kdS * vr)
    dkp_ref[nb, b, t, h, :] = beta * jnp.sum(dS * vr[None, :], axis=1)  # [K]
    return (dS - k[:, None] * dv[None, :]) * a

  ds0_ref[b, h, :, vs] = lax.fori_loop(0, T, body, dS_T)


def _bwd_fwd_kernel(q_ref, k_ref, v_ref, g_ref, beta_ref, reset_ref, s0_ref,
                    do_ref, dv_ref, dkp_ref, kdS_ref, ds0_ref,
                    dq_ref, dk_ref, dg_ref, *, T: int, VB: int):
  b = pl.program_id(0)
  h = pl.program_id(1)
  nb = pl.program_id(2)
  vs = pl.ds(nb * VB, VB)
  S0 = s0_ref[b, h, :, vs].astype(F32)
  G0 = jnp.sum(S0 * ds0_ref[b, h, :, vs].astype(F32))

  def body(t, carry):
    S, G = carry
    q = q_ref[b, t, h, :].astype(F32)
    k = k_ref[b, t, h, :].astype(F32)
    v = v_ref[b, t, h, vs].astype(F32)
    dO = do_ref[b, t, h, vs].astype(F32)
    dv = dv_ref[b, t, h, vs]
    kdS = kdS_ref[b, t, h, vs]
    g = g_ref[b, t, h]
    beta = beta_ref[b, t, h]
    rst = reset_ref[b, t] != 0
    a = jnp.where(rst, 0.0, jnp.exp(g))
    G = jnp.where(rst, 0.0, G)
    dg_ref[nb, b, t, h] = G
    kS = a * jnp.sum(S * k[:, None], axis=0)
    Sh_kdS = a * jnp.sum(S * kdS[None, :], axis=1)        # [K]
    vn = beta * (v - kS)
    S = S * a + k[:, None] * vn[None, :]
    dq = jnp.sum(S * dO[None, :], axis=1)                 # [K]
    dq_ref[nb, b, t, h, :] = dq
    dk_ref[nb, b, t, h, :] = dkp_ref[nb, b, t, h, :] - beta * Sh_kdS
    G = G + jnp.sum(v * dv) - jnp.sum(q * dq)
    return S, G

  lax.fori_loop(0, T, body, (S0, G0))


def _call(kernel, args, out_shapes, grid):
  # Under shard_map(check_vma=True) outputs must declare how they vary across
  # mesh axes; they vary exactly like the inputs.
  mat = jax.typeof(args[0]).mat
  out_shapes = tuple(
      jax.ShapeDtypeStruct(o.shape, o.dtype, manual_axis_type=mat)
      for o in out_shapes)
  return pl.pallas_call(
      kernel, out_shape=out_shapes, grid=grid,
      compiler_params=plgpu.CompilerParams(num_warps=NUM_WARPS, num_stages=1),
  )(*args)


@jax.custom_vjp
def _gdn(q, k, v, g, beta, reset_i, S0):
  (o, S_T), _ = _gdn_fwd(q, k, v, g, beta, reset_i, S0)
  return o, S_T


def _gdn_fwd(q, k, v, g, beta, reset_i, S0):
  B, T, H, K = q.shape
  V = v.shape[-1]
  VB = _choose_vb(B, H, V)
  S0 = S0.astype(F32)
  o, S_T, kS = _call(
      functools.partial(_fwd_kernel, T=T, VB=VB),
      (q, k, v, g, beta, reset_i, S0),
      (jax.ShapeDtypeStruct((B, T, H, V), q.dtype),
       jax.ShapeDtypeStruct((B, H, K, V), F32),
       jax.ShapeDtypeStruct((B, T, H, V), F32)),
      (B, H, V // VB))
  return (o, S_T), (q, k, v, g, beta, reset_i, S0, kS)


def _gdn_bwd(res, cts):
  q, k, v, g, beta, reset_i, S0, kS = res
  dO, dS_T = cts
  B, T, H, K = q.shape
  V = v.shape[-1]
  VB = _choose_vb(B, H, V)
  NB = V // VB
  grid = (B, H, NB)
  dO = dO.astype(q.dtype)
  dS_T = dS_T.astype(F32)
  sd = lambda shape: jax.ShapeDtypeStruct(shape, F32)
  dv, dbeta_p, dkp_p, kdS, dS0 = _call(
      functools.partial(_bwd_rev_kernel, T=T, VB=VB),
      (q, k, v, g, beta, reset_i, kS, dO, dS_T),
      (sd((B, T, H, V)), sd((NB, B, T, H)), sd((NB, B, T, H, K)),
       sd((B, T, H, V)), sd((B, H, K, V))), grid)
  dq_p, dk_p, dg_p = _call(
      functools.partial(_bwd_fwd_kernel, T=T, VB=VB),
      (q, k, v, g, beta, reset_i, S0, dO, dv, dkp_p, kdS, dS0),
      (sd((NB, B, T, H, K)), sd((NB, B, T, H, K)), sd((NB, B, T, H))), grid)
  dq = jnp.sum(dq_p, axis=0).astype(q.dtype)
  dk = jnp.sum(dk_p, axis=0).astype(k.dtype)
  dg = jnp.sum(dg_p, axis=0).astype(g.dtype)
  dbeta = jnp.sum(dbeta_p, axis=0).astype(beta.dtype)
  return dq, dk, dv.astype(v.dtype), dg, dbeta, None, dS0


_gdn.defvjp(_gdn_fwd, _gdn_bwd)


def gated_delta_rule_chunked(q, k, v, g, beta, chunk: int, initial_state,
                             reset=None):
  """Drop-in for networks.gated_delta_rule_chunked (chunk is ignored)."""
  del chunk
  B, T = q.shape[:2]
  if reset is None:
    reset_i = jnp.zeros((B, T), jnp.int32)
  else:
    reset_i = reset.astype(jnp.int32)
  return _gdn(q, k, v, g.astype(F32), beta.astype(F32), reset_i, initial_state)
