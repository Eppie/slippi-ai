"""Fused Pallas (Triton) kernels for Gated Delta Rule-2 memories.

One recurrence serves Gated DeltaNet-2 (arXiv 2605.22791) and both stages of
Gated Slot Attention-2 (arXiv 2610.02816).  With state S in R^{K x V}:

  a_t  = exp(g_t)  in (0, 1]^K          (0 at a reset frame)
  Sh_t = Diag(a_t) S_{t-1}              channel-wise decay on the key axis
  u_t  = z_t - Sh_t^T e_t               [V]
  S_t  = Sh_t + k_t u_t^T

i.e. S_t = (I - k_t e_t^T) Diag(a_t) S_{t-1} + k_t z_t^T.  The caller folds the
erase gate into e_t = b_t * k_t and the write gate into z_t = w_t * v_t, so the
kernel sees only per-frame vectors.  Two readouts:

  key read     o_t = S_t^T q_t    q in R^K -> o in R^V    (GDN-2, GSA-2 stage 2)
  value read   h_t = S_t p_t      p in R^V -> h in R^K    (GSA-2 stage 1, Oja)

Layout follows gdn_pallas: recurrent form, one program per (batch, head,
V-block), the fp32 state block S[:, v0:v0+VB] in registers across the T frames.
Every state column is an independent recurrence, so splitting V only costs
re-reading the K-vectors.

Backward = two sweeps with only per-frame vectors as residuals (u_t is saved
by the forward):
  reverse sweep (dS):  A_t = dS_t + readout term,  du_t = A_t^T k_t (= dz_t),
                       dk_t = A_t u_t,  dS_{t-1} = Diag(a_t)(A_t - e_t du_t^T)
  forward sweep (S):   de_t = -Sh_t du_t,  and dq_t = S_t dO_t (key read) or
                       dp_t = S_t^T dH_t (value read)

The channel-wise decay gradient dg_t[i] = <Sh_t[i, :], dSh_t[i, :]> would need
the state and its cotangent at the same time.  It follows instead from a
per-row conservation law (scale row i of S by c, k[i] by c, e[i] and q[i] by
1/c: the loss is unchanged), which telescopes over time:

  dg_{t+1}[i] = dg_t[i] + k_t[i] dk_t[i] - e_t[i] de_t[i] - r_t[i]
  r_t = q_t * dq_t (key read)   or   h_t * dH_t (value read)
  dg_1[i] = <S_0[i, :], dS_0[i, :]>,  and dg restarts from 0 at a reset frame.

So dg is a segment-wise cumulative sum of per-frame K-vectors, done in XLA.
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

VB_DEFAULT = int(os.environ.get('GDR2_PALLAS_VB', 32))
NUM_WARPS = int(os.environ.get('GDR2_PALLAS_WARPS', 2))


def _choose_vb(V: int) -> int:
  return pallas_utils.value_block(V, VB_DEFAULT)


def _fwd_kernel(x_ref, k_ref, e_ref, z_ref, a_ref, s0_ref,
                y_ref, sT_ref, u_ref, *, T: int, VB: int, vread: bool):
  b = pl.program_id(0)
  h = pl.program_id(1)
  nb = pl.program_id(2)
  vs = pl.ds(nb * VB, VB)
  S0 = s0_ref[b, h, :, vs].astype(F32)

  def body(t, S):
    k = k_ref[b, t, h, :].astype(F32)
    e = e_ref[b, t, h, :].astype(F32)
    a = a_ref[b, t, h, :]
    z = z_ref[b, t, h, vs].astype(F32)
    S = S * a[:, None]
    u = z - jnp.sum(S * e[:, None], axis=0)               # [VB]
    u_ref[b, t, h, vs] = u
    S = S + k[:, None] * u[None, :]
    if vread:
      p = x_ref[b, t, h, vs].astype(F32)
      y_ref[nb, b, t, h, :] = jnp.sum(S * p[None, :], axis=1)   # [K], partial over V
    else:
      q = x_ref[b, t, h, :].astype(F32)
      y_ref[b, t, h, vs] = jnp.sum(S * q[:, None], axis=0).astype(y_ref.dtype)
    return S

  sT_ref[b, h, :, vs] = lax.fori_loop(0, T, body, S0)


def _bwd_rev_kernel(x_ref, k_ref, e_ref, a_ref, u_ref, dy_ref, dsT_ref,
                    du_ref, dkp_ref, ds0_ref, *, T: int, VB: int, vread: bool):
  b = pl.program_id(0)
  h = pl.program_id(1)
  nb = pl.program_id(2)
  vs = pl.ds(nb * VB, VB)
  dS_T = dsT_ref[b, h, :, vs].astype(F32)

  def body(i, dS):
    t = T - 1 - i
    k = k_ref[b, t, h, :].astype(F32)
    e = e_ref[b, t, h, :].astype(F32)
    a = a_ref[b, t, h, :]
    u = u_ref[b, t, h, vs]
    if vread:
      p = x_ref[b, t, h, vs].astype(F32)
      dH = dy_ref[b, t, h, :].astype(F32)
      dS = dS + dH[:, None] * p[None, :]
    else:
      q = x_ref[b, t, h, :].astype(F32)
      dO = dy_ref[b, t, h, vs].astype(F32)
      dS = dS + q[:, None] * dO[None, :]
    du = jnp.sum(dS * k[:, None], axis=0)                 # [VB]
    du_ref[b, t, h, vs] = du
    dkp_ref[nb, b, t, h, :] = jnp.sum(dS * u[None, :], axis=1)  # [K]
    return (dS - e[:, None] * du[None, :]) * a[:, None]

  ds0_ref[b, h, :, vs] = lax.fori_loop(0, T, body, dS_T)


def _bwd_fwd_kernel(k_ref, a_ref, u_ref, s0_ref, dy_ref, du_ref,
                    dx_ref, dep_ref, *, T: int, VB: int, vread: bool):
  b = pl.program_id(0)
  h = pl.program_id(1)
  nb = pl.program_id(2)
  vs = pl.ds(nb * VB, VB)
  S0 = s0_ref[b, h, :, vs].astype(F32)

  def body(t, S):
    k = k_ref[b, t, h, :].astype(F32)
    a = a_ref[b, t, h, :]
    u = u_ref[b, t, h, vs]
    du = du_ref[b, t, h, vs]
    S = S * a[:, None]
    dep_ref[nb, b, t, h, :] = -jnp.sum(S * du[None, :], axis=1)   # de, [K]
    S = S + k[:, None] * u[None, :]
    if vread:
      dH = dy_ref[b, t, h, :].astype(F32)
      dx_ref[b, t, h, vs] = jnp.sum(S * dH[:, None], axis=0)      # dp, [VB]
    else:
      dO = dy_ref[b, t, h, vs].astype(F32)
      dx_ref[nb, b, t, h, :] = jnp.sum(S * dO[None, :], axis=1)   # dq, [K]
    return S

  lax.fori_loop(0, T, body, S0)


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


def decay_grad(c: Array, G0: Array, reset_i: Array) -> Array:
  """dg from the per-row conservation law (module docstring).

  c: [B, T, H, K] per-frame increments, G0: [B, H, K] = <S_0, dS_0> per row,
  reset_i: [B, T].  Returns sum of c over [last reset <= t, t), plus G0 for
  frames before the first reset.
  """
  T = c.shape[1]
  before = jnp.cumsum(c, axis=1) - c                      # sum_{s<t} c_s
  t_idx = jnp.arange(T, dtype=jnp.int32)
  last = lax.cummax(jnp.where(reset_i != 0, t_idx[None, :], -1), axis=1)  # [B, T]
  base = jnp.take_along_axis(before, jnp.maximum(last, 0)[:, :, None, None], axis=1)
  fresh = (last < 0)[:, :, None, None]
  return before - jnp.where(fresh, 0.0, base) + jnp.where(fresh, G0[:, None], 0.0)


def _fwd(vread, x, k, e, z, g, reset_i, S0):
  B, T, H, K = k.shape
  V = z.shape[-1]
  VB = _choose_vb(V)
  NB = V // VB
  S0 = S0.astype(F32)
  a = jnp.where((reset_i != 0)[:, :, None, None], 0.0, jnp.exp(g.astype(F32)))
  if vread:
    y_shape = jax.ShapeDtypeStruct((NB, B, T, H, K), F32)
  else:
    y_shape = jax.ShapeDtypeStruct((B, T, H, V), x.dtype)
  y, S_T, u = _call(
      functools.partial(_fwd_kernel, T=T, VB=VB, vread=vread),
      (x, k, e, z, a, S0),
      (y_shape,
       jax.ShapeDtypeStruct((B, H, K, V), F32),
       jax.ShapeDtypeStruct((B, T, H, V), F32)),
      (B, H, NB))
  if vread:
    y32 = jnp.sum(y, axis=0)                              # [B, T, H, K] fp32
    out = y32.astype(k.dtype)
  else:
    y32 = None
    out = y
  return (out, S_T), (x, k, e, z, g, a, reset_i, S0, u, y32)


def _bwd(vread, res, cts):
  x, k, e, z, g, a, reset_i, S0, u, y32 = res
  dy, dS_T = cts
  B, T, H, K = k.shape
  V = z.shape[-1]
  VB = _choose_vb(V)
  NB = V // VB
  grid = (B, H, NB)
  dS_T = dS_T.astype(F32)
  sd = lambda shape: jax.ShapeDtypeStruct(shape, F32)
  du, dkp, dS0 = _call(
      functools.partial(_bwd_rev_kernel, T=T, VB=VB, vread=vread),
      (x, k, e, a, u, dy, dS_T),
      (sd((B, T, H, V)), sd((NB, B, T, H, K)), sd((B, H, K, V))), grid)
  dx_shape = sd((B, T, H, V)) if vread else sd((NB, B, T, H, K))
  dx, dep = _call(
      functools.partial(_bwd_fwd_kernel, T=T, VB=VB, vread=vread),
      (k, a, u, S0, dy, du),
      (dx_shape, sd((NB, B, T, H, K))), grid)
  dk = jnp.sum(dkp, axis=0)
  de = jnp.sum(dep, axis=0)
  if vread:
    read = y32 * dy.astype(F32)                           # h_t * dH_t
  else:
    dx = jnp.sum(dx, axis=0)
    read = x.astype(F32) * dx                             # q_t * dq_t
  c = k.astype(F32) * dk - e.astype(F32) * de - read
  dg = decay_grad(c, jnp.sum(S0 * dS0, axis=-1), reset_i)
  return (dx.astype(x.dtype), dk.astype(k.dtype), de.astype(e.dtype),
          du.astype(z.dtype), dg.astype(g.dtype), None, dS0)


@jax.custom_vjp
def _key_read(x, k, e, z, g, reset_i, S0):
  return _fwd(False, x, k, e, z, g, reset_i, S0)[0]


@jax.custom_vjp
def _value_read(x, k, e, z, g, reset_i, S0):
  return _fwd(True, x, k, e, z, g, reset_i, S0)[0]


_key_read.defvjp(functools.partial(_fwd, False), functools.partial(_bwd, False))
_value_read.defvjp(functools.partial(_fwd, True), functools.partial(_bwd, True))


def gated_delta_rule2(x, k, e, z, g, initial_state, reset=None,
                      value_read: bool = False):
  """Drop-in for networks.gated_delta_rule2_scan.

  x: query [B, T, H, K] (key read) or probe [B, T, H, V] (value read);
  k, e: [B, T, H, K]; z: [B, T, H, V]; g: [B, T, H, K] log-decay (<= 0, fp32);
  initial_state: [B, H, K, V] fp32; reset: optional [B, T] bool.
  Returns (o [B, T, H, V] or h [B, T, H, K], final state).
  """
  B, T = k.shape[:2]
  if reset is None:
    reset_i = jnp.zeros((B, T), jnp.int32)
  else:
    reset_i = reset.astype(jnp.int32)
  fn = _value_read if value_read else _key_read
  return fn(x, k, e, z, g.astype(F32), reset_i, initial_state)
