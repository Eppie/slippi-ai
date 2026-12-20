import abc
import copy
import functools
import logging
import math
import os
from typing import Any, Callable, Optional, Tuple
import typing as tp

from melee.stages import EDGE_GROUND_POSITION
import jax
import jax.numpy as jnp
from flax import nnx
import tree

from slippi_ai.jax import jax_utils
from slippi_ai.jax import embed as embed_lib
from slippi_ai.jax import embed_lookup
from slippi_ai.jax import fp8, item_sum
from slippi_ai.types import (
  Controller, Game, Player, Nana, Item, S,
  Action, StateAction, Frames,
)

Array = jax.Array

Rank = tuple[int, ...]

RecurrentState = Any
ArrayTree = tree.StructureKV[str, Array]
Inputs = ArrayTree
Outputs = ArrayTree

def where_pytree(cond: Array, x, y):
  """Like jnp.where but broadcasts cond over pytree leaves."""
  return jax.tree.map(lambda a, b: jax_utils.where(cond, a, b), x, y)

InputTree = tp.TypeVar('InputTree', bound=Inputs)
OutputTree = tp.TypeVar('OutputTree', bound=Outputs)
OutputTree2 = tp.TypeVar('OutputTree2', bound=Outputs)

Shape = int | tp.Sequence[int]

class Network(nnx.Module, abc.ABC, tp.Generic[InputTree, OutputTree]):

  def enable_remat(self):
    logging.warning('Remat is not supported for %s', self.__class__.__name__)

  @property
  @abc.abstractmethod
  def output_size(self) -> int:
    '''Returns the output size of the network.'''

  @abc.abstractmethod
  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs) -> RecurrentState:
    '''Returns the initial state for a batch of size batch_size.'''

  def step(
      self,
      inputs: InputTree,
      prev_state: RecurrentState,
  ) -> Tuple[OutputTree, RecurrentState]:
    '''Step without reset.

    Arguments:
      inputs: (batch_size, x_dim)
      prev_state: (batch, state_dim)

    Returns a tuple (outputs, final_state)
      outputs: (batch, out_dim)
      final_state: (batch, state_dim)
    '''
    raise NotImplementedError()

  def step_with_reset(
      self,
      inputs: InputTree,
      reset: Array,
      prev_state: RecurrentState,
  ) -> Tuple[OutputTree, RecurrentState]:
    batch_size = reset.shape
    rngs = nnx.Rngs(0)  # TODO: pass rngs properly
    fresh_state = self.initial_state(batch_size, rngs)
    assert jax_utils.struct_dtype(fresh_state) == jax_utils.struct_dtype(prev_state)
    # Cast fresh_state to match prev_state dtype to avoid fp32 promotion in where
    # fresh_state = jax.tree.map(
    #     lambda f, p: f.astype(p.dtype) if hasattr(p, 'dtype') else f,
    #     fresh_state, prev_state)
    initial_state = where_pytree(reset, fresh_state, prev_state)
    return self.step(inputs, initial_state)

  def _step_with_reset(
      self,
      inputs_and_reset: tuple[InputTree, Array],
      prev_state: RecurrentState,
  ) -> Tuple[OutputTree, RecurrentState]:
    """Used for unroll/scan."""
    inputs, reset = inputs_and_reset
    return self.step_with_reset(inputs, reset, prev_state)

  def unroll(
      self,
      inputs: InputTree,
      reset: Array,
      initial_state: RecurrentState,
  ) -> Tuple[OutputTree, RecurrentState]:
    '''
    Arguments:
      inputs: (time, batch, x_dim)
      reset: (time, batch)
      initial_state: (batch, state_dim)

    Returns a tuple (outputs, final_state)
      outputs: (time, batch, out_dim)
      final_state: (batch, state_dim)
    '''
    return jax_utils.dynamic_rnn(
        self._step_with_reset, (inputs, reset), initial_state)

  def scan(
      self,
      inputs: InputTree,
      reset: Array,
      initial_state: RecurrentState,
  ) -> Tuple[OutputTree, RecurrentState]:
    '''Like unroll but also returns intermediate hidden states.

    Arguments:
      inputs: (time, batch, x_dim)
      reset: (time, batch)
      initial_state: (batch, state_dim)

    Returns a tuple (outputs, hidden_states)
      outputs: (time, batch, out_dim)
      hidden_states: (time, batch, state_dim)
    '''
    return jax_utils.scan_rnn(
        self._step_with_reset, (inputs, reset), initial_state)

  def append(self, other: 'Network[OutputTree, OutputTree2]') -> 'Network[InputTree, OutputTree2]':
    """Appends another network to this one."""
    return Compose(self, other)


class BuildableNetwork(Network[InputTree, OutputTree], abc.ABC):
  """A Network that can be constructed from a config dict."""

  @classmethod
  def name(cls) -> str:
    return cls.__name__

  @classmethod
  def from_config(
      cls,
      rngs: nnx.Rngs,
      input_size: int,
      **config,
  ) -> tp.Self:
    '''Constructs the Network from the given config.'''
    return cls(rngs=rngs, input_size=input_size, **config)

  @classmethod
  @abc.abstractmethod
  def default_config(cls) -> dict[str, tp.Any]:
    '''Returns the default config for this Network.'''

class MLP(BuildableNetwork[Array, Array]):

  @classmethod
  def name(cls) -> str:
    return 'mlp'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(
      depth=2,
      width=128,
    )

  def __init__(
      self,
      rngs: nnx.Rngs,
      input_size: int,
      depth: int,
      width: int,
      activation: tp.Callable[[Array], Array] = nnx.relu,
      activation_final: bool = False,
  ):
    self._width = width
    self._mlp = jax_utils.MLP(
        rngs=rngs,
        input_size=input_size,
        features=[width] * depth,
        activation=activation,
        activate_final=activation_final,
    )
    self._output_size = width if depth > 0 else input_size

  @property
  def output_size(self) -> int:
    return self._output_size

  def initial_state(self, batch_size, rngs):
    return ()

  def step(self, inputs, prev_state):
    del prev_state
    return self._mlp(inputs), ()

  def unroll(self, inputs, reset, initial_state):
    del reset, initial_state
    return self._mlp(inputs), ()

class RecurrentWrapper(Network[Array, Array]):
  """Wraps an RNN cell as a Network."""

  def __init__(
      self,
      core: nnx.RNNCellBase,
      input_size: int,
      output_size: int,
      remat: bool = False,
  ):
    self._core = core
    self.input_size = input_size
    self._output_size = output_size
    self._remat = remat

  @property
  def output_size(self) -> int:
    return self._output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    if isinstance(batch_size, int):
      batch_shape = (batch_size,)
    else:
      batch_shape = tuple(batch_size)
    input_shape = batch_shape + (self.input_size,)
    state = self._core.initialize_carry(input_shape, rngs)
    dtype = jax_utils.module_dtype(self._core)
    return jax_utils.cast_floats_to_dtype(state, dtype)

  def step(self, inputs, prev_state):
    # flax's RNNCells have the arguments reversed
    core = self._core
    if self._remat:
      # core = jax_utils.remat_method(self._core.__call__, prevent_cse=False)
      core = nnx.remat(self._core, prevent_cse=False)
    next_state, output = core(prev_state, inputs)
    return output, next_state


class EmbedLinear(nnx.Linear):  # pylint: disable=too-few-public-methods
  """nnx.Linear that also takes a SparseEmbedded (one-hot leaves as indices).

  tx_like's first layer. Same parameters as nnx.Linear; see embed_lookup.
  """

  def __call__(self, inputs):
    if isinstance(inputs, embed_lookup.SparseEmbedded):
      bias = None if self.bias is None else self.bias[...]
      return embed_lookup.linear(inputs, self.kernel[...], bias)
    return super().__call__(inputs)


class FFWWrapper(Network[InputTree, OutputTree]):
  """Wraps a feedforward module as a Network.

  Assumes that the module can handle multiple batch dimensions.
  """

  def __init__(self, module: tp.Callable[[InputTree], OutputTree], output_size: int):
    self._module = module
    self._output_size = output_size

  @property
  def output_size(self) -> int:
    return self._output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    del batch_size, rngs
    return ()

  def step(self, inputs, prev_state):
    del prev_state
    return self._module(inputs), ()

  def unroll(self, inputs, reset, initial_state):
    del reset, initial_state
    return self._module(inputs), ()

  def scan(self, inputs, reset, initial_state):
    del reset, initial_state
    return self._module(inputs), ()

class Linear(FFWWrapper[Array, Array]):
  """Linear layer as a Network."""

  def __init__(self, rngs: nnx.Rngs, in_features: int, out_features: int):
    linear = nnx.Linear(in_features, out_features, rngs=rngs)
    super().__init__(linear, output_size=out_features)

class Identity(Network[InputTree, InputTree]):
  """Identity network."""

  def __init__(
      self,
      output_size: Optional[int] = None,
      io_type: Optional[type[InputTree]] = None,
  ) -> None:
    del io_type
    self._output_size = output_size

  @property
  def output_size(self) -> int:
    if self._output_size is not None:
      return self._output_size

    raise NotImplementedError('Identity network has no fixed output size.')

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    del batch_size, rngs
    return ()

  def step(self, inputs, prev_state):
    del prev_state
    return inputs, ()

  def unroll(self, inputs, reset, initial_state):
    del reset, initial_state
    return inputs, ()

  def scan(self, inputs, reset, initial_state):
    del reset, initial_state
    return inputs, ()

MidTree = tp.TypeVar('MidTree', bound=ArrayTree)

class Compose(Network[InputTree, OutputTree]):

  def __init__(
      self,
      first: Network[InputTree, MidTree],
      second: Network[MidTree, OutputTree],
  ):
    self._first = first
    self._second = second

  @property
  def output_size(self) -> int:
    return self._second.output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    first_state = self._first.initial_state(batch_size, rngs)
    second_state = self._second.initial_state(batch_size, rngs)
    return (first_state, second_state)

  def step(
      self,
      inputs: InputTree,
      prev_state: Tuple[RecurrentState, RecurrentState],
  ) -> Tuple[OutputTree, Tuple[RecurrentState, RecurrentState]]:
    first_state, second_state = prev_state
    mid_outputs, next_first_state = self._first.step(inputs, first_state)
    outputs, next_second_state = self._second.step(mid_outputs, second_state)
    return outputs, (next_first_state, next_second_state)

  def unroll(
      self,
      inputs: InputTree,
      reset: Array,
      initial_state: Tuple[RecurrentState, RecurrentState],
  ) -> Tuple[OutputTree, Tuple[RecurrentState, RecurrentState]]:
    first_state, second_state = initial_state
    mid_outputs, final_first_state = self._first.unroll(inputs, reset, first_state)
    outputs, final_second_state = self._second.unroll(mid_outputs, reset, second_state)
    return outputs, (final_first_state, final_second_state)

  def scan(
      self,
      inputs: InputTree,
      reset: Array,
      initial_state: Tuple[RecurrentState, RecurrentState],
  ) -> Tuple[OutputTree, Tuple[RecurrentState, RecurrentState]]:
    first_state, second_state = initial_state
    mid_outputs, hidden_first_state = self._first.scan(inputs, reset, first_state)
    outputs, hidden_second_state = self._second.scan(mid_outputs, reset, second_state)
    return outputs, (hidden_first_state, hidden_second_state)

class Sequential(Network[InputTree, InputTree]):

  def __init__(
      self,
      layers: tp.Sequence[Network[InputTree, InputTree]],
      remat: bool = False,
  ):
    self._layers = nnx.List(layers)
    self.remat = remat

  def enable_remat(self):
    # TODO: enable remat for all layers? that might be excessive
    self.remat = True

  @property
  def output_size(self) -> int:
    return self._layers[-1].output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    return [layer.initial_state(batch_size, rngs) for layer in self._layers]

  def step(self, inputs, prev_state):
    next_states: list[RecurrentState] = []
    for layer, state in zip(self._layers, prev_state):
      step_fn = layer.step
      if self.remat:
        step_fn = jax_utils.remat_method(layer.step)
      inputs, next_state = step_fn(inputs, state)
      next_states.append(next_state)
    return inputs, next_states

  def unroll(self, inputs, reset, initial_state):
    final_states: list[RecurrentState] = []
    for layer, state in zip(self._layers, initial_state):
      unroll_fn = layer.unroll
      if self.remat:
        unroll_fn = jax_utils.remat_method(layer.unroll)
      inputs, final_state = unroll_fn(inputs, reset, state)
      final_states.append(final_state)
    return inputs, final_states

  def scan(self, inputs, reset, initial_state):
    hidden_states: list[RecurrentState] = []
    for layer, state in zip(self._layers, initial_state):
      scan_fn = layer.scan
      if self.remat:
        scan_fn = jax_utils.remat_method(layer.scan)
      inputs, hidden_state = scan_fn(inputs, reset, state)
      hidden_states.append(hidden_state)
    return inputs, hidden_states


class ResidualWrapper(Network[InputTree, InputTree]):

  def __init__(self, net: Network[InputTree, InputTree]):
    self._net = net

  @property
  def output_size(self) -> int:
    return self._net.output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    return self._net.initial_state(batch_size, rngs)

  def _combine(self, inputs: InputTree, outputs: InputTree) -> InputTree:
    return jax.tree.map(jnp.add, inputs, outputs)

  def step(self, inputs, prev_state):
    outputs, next_state = self._net.step(inputs, prev_state)
    return self._combine(inputs, outputs), next_state

  def unroll(self, inputs, reset, initial_state):
    # Some layers can produce inputs + outputs themselves (LSTM's GPU kernel).
    unroll_residual = getattr(self._net, 'unroll_residual', None)
    if unroll_residual is not None:
      return unroll_residual(inputs, reset, initial_state)
    outputs, final_state = self._net.unroll(inputs, reset, initial_state)
    return self._combine(inputs, outputs), final_state

  def scan(self, inputs, reset, initial_state):
    outputs, final_state = self._net.scan(inputs, reset, initial_state)
    return self._combine(inputs, outputs), final_state

class GRU(RecurrentWrapper, BuildableNetwork[Array, Array]):

  @classmethod
  def name(cls) -> str:
    return 'gru'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(
      hidden_size=128,
    )

  def __init__(self, rngs: nnx.Rngs, input_size: int, hidden_size: int, remat: bool = False):
    super().__init__(
        nnx.GRUCell(
            in_features=input_size,
            hidden_features=hidden_size,
            rngs=rngs,
        ),
        input_size=input_size,
        output_size=hidden_size,
        remat=remat)

def _use_lstm_pallas(batch: int, hidden: int) -> bool:
  """Whether LSTM unrolls use lstm_pallas's kernels: on GPU (or in Pallas
  interpret mode) for shapes they support. SLIPPI_LSTM_PALLAS=0 disables."""
  if os.environ.get('SLIPPI_LSTM_PALLAS', '1') == '0':
    return False
  from slippi_ai.jax import lstm_pallas, pallas_utils  # pylint: disable=g-import-not-at-top
  if not pallas_utils.enabled():
    return False
  return lstm_pallas.supported(batch, hidden)


class LSTM(RecurrentWrapper, BuildableNetwork[Array, Array]):
  @classmethod
  def name(cls) -> str:
    return 'lstm'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(
      hidden_size=128,
    )

  def __init__(self, rngs: nnx.Rngs, input_size: int, hidden_size: int, remat: bool = False):
    super().__init__(
        nnx.LSTMCell(
            in_features=input_size,
            hidden_features=hidden_size,
            rngs=rngs,
        ),
        input_size=input_size,
        output_size=hidden_size,
        remat=remat)

  def _fused_params(self, input_dtype):
    """The cell's eight Linears as [D, 4H] and [H, 4H] kernels and a [4H] bias
    (gate order i, f, g, o), in the dtype the cell would compute in."""
    cell = self._core
    Wi = jnp.concatenate(
        [cell.ii.kernel[...], cell.if_.kernel[...], cell.ig.kernel[...], cell.io.kernel[...]], axis=1)
    Wh = jnp.concatenate(
        [cell.hi.kernel[...], cell.hf.kernel[...], cell.hg.kernel[...], cell.ho.kernel[...]], axis=1)
    b = jnp.concatenate(
        [cell.hi.bias[...], cell.hf.bias[...], cell.hg.bias[...], cell.ho.bias[...]])
    dtype = jnp.result_type(input_dtype, Wi.dtype)
    return Wi.astype(dtype), Wh.astype(dtype), b.astype(dtype), dtype

  def unroll(self, inputs: Array, reset: Array, initial_state):
    """Fused unroll: one input projection for the whole sequence, hoisted out
    of the recurrence, then on GPU lstm_pallas's persistent kernels and
    elsewhere a scan with a single [B, H] x [H, 4H] matmul per step instead of
    nnx.LSTMCell's eight small ones. Same parameters and math as stepping the
    cell with resets."""
    return self._unroll(inputs, reset, initial_state, residual=False)

  def unroll_residual(self, inputs: Array, reset: Array, initial_state):
    """inputs + unroll(inputs); on GPU the kernel writes the sum itself."""
    return self._unroll(inputs, reset, initial_state, residual=True)

  def _unroll(self, inputs: Array, reset: Array, initial_state, residual: bool):
    if inputs.shape[0] == 0:
      hidden = initial_state[1]
      outputs = jnp.empty((0, *hidden.shape), hidden.dtype)
      return (inputs + outputs if residual else outputs), initial_state
    batch_shape = inputs.shape[1:-1]
    if len(batch_shape) != 1:
      # One batch dim for the kernels and the scan below, e.g. for the
      # Q-function's action net, which unrolls [FS, T, B] inputs.
      n = math.prod(batch_shape)
      outputs, final_state = self._unroll(
          inputs.reshape(inputs.shape[0], n, inputs.shape[-1]),
          reset.reshape(reset.shape[0], n),
          jax.tree.map(lambda s: s.reshape(n, s.shape[-1]), initial_state),
          residual)
      return (outputs.reshape(*inputs.shape[:-1], outputs.shape[-1]),
              jax.tree.map(lambda s: s.reshape(*batch_shape, s.shape[-1]), final_state))

    cell = self._core
    Wi, Wh, b, dtype = self._fused_params(inputs.dtype)
    if fp8.enabled():
      xw = fp8.matmul(inputs.astype(dtype), Wi)
    else:
      xw = jnp.einsum('tbd,dg->tbg', inputs.astype(dtype), Wi)  # [T, B, 4H]

    if _use_lstm_pallas(inputs.shape[1], Wh.shape[0]):
      from slippi_ai.jax import lstm_pallas  # pylint: disable=g-import-not-at-top
      c0, h0 = initial_state
      # The kernel adds the bias itself, so XLA can hand it the projection
      # straight from the matmul instead of a separate bias-add pass.
      reset_i = reset.astype(jnp.int32)
      if residual and inputs.dtype == dtype:
        return lstm_pallas.lstm_recurrence_residual(xw, Wh, b, h0, c0, reset_i, inputs)
      ys, (cT, hT) = lstm_pallas.lstm_recurrence(xw, Wh, b, h0, c0, reset_i)
      return (inputs + ys if residual else ys), (cT, hT)

    gx = xw + b
    gate_fn, act_fn = cell.gate_fn, cell.activation_fn

    def step(carry, xs):
      c, h = carry
      gx_t, r_t = xs
      c = jnp.where(r_t[:, None], 0, c)
      h = jnp.where(r_t[:, None], 0, h)
      i, f, g, o = jnp.split(gx_t + jnp.dot(h.astype(dtype), Wh), 4, axis=-1)
      new_c = gate_fn(f) * c + gate_fn(i) * act_fn(g)
      new_h = gate_fn(o) * act_fn(new_c)
      return (new_c.astype(c.dtype), new_h.astype(h.dtype)), new_h.astype(h.dtype)

    if self._remat:
      step = jax.checkpoint(step, prevent_cse=False)
    # Workaround for scan under shard_map, as in jax_utils.dynamic_rnn.
    state_shape, _ = jax.eval_shape(step, initial_state, (gx[0], reset[0]))
    initial_state = jax.tree.map(jax_utils.as_vma, initial_state, state_shape)
    final_state, ys = jax.lax.scan(step, initial_state, (gx, reset))
    return (inputs + ys if residual else ys), final_state


# This deliberately does not use `nnx.LayerNorm`.
#
# Legacy TensorFlow policies used a last-axis layer norm equivalent to:
#
#   centered = x - mean(x)
#   normalized = centered / sqrt(mean(centered ** 2))
#   y = normalized * scale + bias
#
# Flax/NNX LayerNorm includes its own epsilon/stabilization behavior in the
# denominator. That is the default for JAX-native `tx_like` models, but it is
# not algebraically identical to the TensorFlow checkpoint computation.
# Converted recurrent policies are sensitive to this: small activation/logit
# differences can compound over many frames and noticeably change gameplay.
#
# Use this only when checkpoint config explicitly sets `layer_norm =
# "tensorflow"` for legacy checkpoint parity. Converted checkpoints also set
# `gelu_approximate = False` for the same reason: TensorFlow used the exact GELU
# formula, while JAX-native configs default to the faster approximate GELU.
class TensorFlowLayerNorm(nnx.Module):
  """TensorFlow-policy-compatible last-axis layer norm."""

  def __init__(self, residual_size: int, rngs: nnx.Rngs):
    del rngs
    self.scale = nnx.Param(jnp.ones((residual_size,), dtype=jnp.float32))
    self.bias = nnx.Param(jnp.zeros((residual_size,), dtype=jnp.float32))

  def __call__(self, inputs: Array) -> Array:
    centered = inputs - jnp.mean(inputs, axis=-1, keepdims=True)
    stddev = jnp.sqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True))
    return centered / stddev * self.scale + self.bias


def _fused_resblock(residual: Array, block: 'ResBlock') -> Optional[Array]:
  """The whole block via ffw_pallas.resblock when it computes the same thing in
  the same dtype (nnx.LayerNorm with fast variance, bf16 or float16 everywhere,
  default precision), else None."""
  from slippi_ai.jax import ffw_pallas  # pylint: disable=g-import-not-at-top
  ln = block.layernorm
  if not isinstance(ln, nnx.LayerNorm) or not ln.use_fast_variance:
    return None
  if ln.scale is None or ln.bias is None or ln.reduction_axes != -1 or ln.feature_axes != -1:
    return None
  act = jnp.dtype(residual.dtype)
  if act not in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16)):
    return None
  for module in (ln, block.linear1, block.linear2):
    if module.dtype is not None and jnp.dtype(module.dtype) != act:
      return None
  for linear in (block.linear1, block.linear2):
    if linear.bias is None or linear.precision is not None:
      return None
  params = (ln.scale[...], ln.bias[...], block.linear1.kernel[...], block.linear1.bias[...],
            block.linear2.kernel[...], block.linear2.bias[...])
  if any(a.dtype != act for a in (residual, *params)):
    return None
  lead, D = residual.shape[:-1], residual.shape[-1]
  M = math.prod(lead)
  if not ffw_pallas.supported(M, D, params[2].shape[1], residual.dtype):
    return None
  out = ffw_pallas.resblock(residual.reshape(M, D), *params, ln.epsilon)
  return out.reshape(residual.shape)


class ResBlock(nnx.Module):

  def __init__(
      self,
      rngs: nnx.Rngs,
      residual_size: int,
      hidden_size: Optional[int] = None,
      activation: Callable[[Array], Array] = nnx.relu,
      layer_norm: str = 'nnx',
      fused_gelu: bool = False,
      swiglu: bool = False,
  ):
    # Set only when `activation` is jax.nn.gelu(approximate=True): the block
    # may then run as fused GPU kernels (ffw_pallas.resblock).
    self._fused_gelu = fused_gelu
    if layer_norm == 'nnx':
      self.layernorm = nnx.LayerNorm(residual_size, rngs=rngs)
    elif layer_norm == 'tensorflow':
      self.layernorm = TensorFlowLayerNorm(residual_size, rngs=rngs)
    else:
      raise ValueError(f'Unknown layer norm type: {layer_norm}')
    hidden_size = hidden_size or residual_size
    self._swiglu = swiglu
    self.linear1 = nnx.Linear(residual_size, hidden_size * (2 if swiglu else 1), rngs=rngs)
    self.activation = activation
    # Initialize the output projection to zero so resnet starts as identity
    self.linear2 = nnx.Linear(
        hidden_size or residual_size, residual_size,
        kernel_init=nnx.initializers.zeros_init(),
        rngs=rngs)

  def __call__(self, residual: Array) -> Array:
    if self._fused_gelu:
      out = _fused_resblock(residual, self)
      if out is not None:
        return out
    x = self.layernorm(residual)
    x = self.linear1(x)
    if self._swiglu:
      gate, value = jnp.split(x, 2, axis=-1)
      x = jax.nn.silu(gate) * value
    else:
      x = self.activation(x)
    x = self.linear2(x)
    return residual + x


class TransformerLike(Sequential, BuildableNetwork[Array, Array]):
  """Alternates recurrent and FFW layers."""

  @classmethod
  def name(cls) -> str:
    return 'tx_like'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(
        hidden_size=128,
        num_layers=1,
        ffw_multiplier=4,
        ffw_width=0,  # Use an explicit inner width for a parameter-matched experiment.
        recurrent_layer='lstm',
        activation='gelu',
        gelu_approximate=True,
        layer_norm='nnx',
        # Hyperparameters for the non-RNN recurrent layers (mamba2, mamba3, gdn, attn).
        core_state=64,  # mamba2 d_state / gsa2 slots per head
        core_head_dim=64,  # mamba2 headdim / gdn, gdn2, gsa2 head_dim / attn head_dim
        core_expand=2.0,  # mamba2 expand / gdn, gdn2, gsa2 expand_v
        core_chunk=28,  # mamba2 and gdn chunk length
        core_window=84,  # attn window
        core_mem_stride=30,  # memattn: frames per memory token
        core_mem_slots=480,  # memattn: cached memory tokens
    )

  def __init__(
      self,
      rngs: nnx.Rngs,
      input_size: int,
      hidden_size: int,
      num_layers: int,
      ffw_multiplier: int,
      recurrent_layer: str,
      activation: str,
      gelu_approximate: bool = True,
      layer_norm: str = 'nnx',
      remat: bool = False,
      core_state: int = 64,
      core_head_dim: int = 64,
      core_expand: float = 2.0,
      core_chunk: int = 28,
      core_window: int = 84,
      core_mem_stride: int = 30,
      core_mem_slots: int = 480,
      ffw_width: Optional[int] = None,
  ):
    self._hidden_size = hidden_size
    self._num_layers = num_layers
    self._ffw_multiplier = ffw_multiplier

    # recurrent_layer may be a comma-separated pattern cycled over the layers,
    # e.g. 'lstm,lstm,attn' for a hybrid with attention every third layer.
    recurrent_pattern = [name.strip() for name in recurrent_layer.split(',')]
    recurrent_constructors = dict(
        lstm=LSTM,
        gru=GRU,
        mamba2=functools.partial(
            Mamba2, d_state=core_state, headdim=core_head_dim,
            expand=core_expand, chunk=core_chunk),
        mamba3=functools.partial(
            Mamba3, d_state=core_state, headdim=core_head_dim,
            expand=core_expand, chunk=core_chunk),
        gdn=functools.partial(
            GatedDeltaNet, head_dim=core_head_dim, expand_v=core_expand,
            chunk=core_chunk),
        gdn2=functools.partial(
            GatedDeltaNet2, head_dim=core_head_dim, expand_v=core_expand),
        gsa2=functools.partial(
            GatedSlotAttention2, head_dim=core_head_dim, expand_v=core_expand,
            slots=core_state),
        attn=functools.partial(
            WindowAttention, num_heads=max(1, hidden_size // core_head_dim),
            window=core_window),
        memattn=functools.partial(
            MemoryAttention, num_heads=max(1, hidden_size // core_head_dim),
            stride=core_mem_stride, slots=core_mem_slots),
    )
    for name in recurrent_pattern:
      if name not in recurrent_constructors:
        raise ValueError(f'unknown recurrent layer {name!r}')

    activation_fn = dict(
        relu=nnx.relu,
        gelu=lambda x: nnx.gelu(x, approximate=gelu_approximate),
        tanh=nnx.tanh,
        swiglu=jax.nn.silu,
    )[activation]

    layers: list[Network[Array, Array]] = []

    # We need to encode for the first residual
    encoder = EmbedLinear(input_size, hidden_size, rngs=rngs)
    layers.append(FFWWrapper(encoder, output_size=hidden_size))

    for i in range(num_layers):
      recurrent_constructor = recurrent_constructors[recurrent_pattern[i % len(recurrent_pattern)]]
      recurrent = ResidualWrapper(
          recurrent_constructor(rngs, hidden_size, hidden_size, remat=remat))
      layers.append(recurrent)

      ffw_layer = ResBlock(
          rngs, hidden_size, ffw_width or hidden_size * ffw_multiplier,
          activation=activation_fn,
          layer_norm=layer_norm,
          fused_gelu=activation == 'gelu' and gelu_approximate,
          swiglu=activation == 'swiglu')
      layers.append(FFWWrapper(ffw_layer, output_size=hidden_size))

    # Don't use RematWrapper as it changes the network state structure which
    # prevents loading form checkpoints.

    super().__init__(layers, remat=remat)


class StateActionNetwork(nnx.Module, abc.ABC, tp.Generic[Action]):
  """Like a network, but takes StateAction as input."""

  @property
  @abc.abstractmethod
  def output_size(self) -> int:
    """Returns the output size of the network."""

  def enable_remat(self):
    logging.warning('Remat is not supported for %s', self.__class__.__name__)

  @abc.abstractmethod
  def dummy(self, shape: S) -> StateAction[S, Action]:
    """Returns a dummy input of the given shape."""

  @abc.abstractmethod
  def encode(self, state_action: StateAction[S, Controller]) -> StateAction[S, Action]:
    """Encodes the state and action into a form suitable for the network."""

  @abc.abstractmethod
  def encode_game(self, game: Game[S]) -> Game[S]:
    """Like encode but only the gamestate.

    Useful for agents who already have encoded actions.
    Assumes that the controller_head's encoding matches that of the network.
    """

  @abc.abstractmethod
  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs) -> RecurrentState:
    pass

  @abc.abstractmethod
  def step(
      self,
      state_action: StateAction[S, Action],
      prev_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    pass

  def step_with_reset(
      self,
      state_action: StateAction[S, Action],
      reset: Array,
      prev_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    batch_size = reset.shape
    rngs = nnx.Rngs(0)  # TODO: pass rngs properly
    initial_state = where_pytree(
        reset, self.initial_state(batch_size, rngs), prev_state)
    return self.step(state_action, initial_state)

  def _step_with_reset(
      self,
      inputs: tuple[StateAction[S, Action], Array],
      prev_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    """Used for unroll/scan."""
    state_action, reset = inputs
    return self.step_with_reset(state_action, reset, prev_state)

  def unroll(
      self,
      state_action: StateAction[S, Action],
      reset: Array,
      initial_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    return jax_utils.dynamic_rnn(
        self._step_with_reset, (state_action, reset), initial_state)

  def scan(
      self,
      state_action: StateAction[S, Action],
      reset: Array,
      initial_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    return jax_utils.scan_rnn(
        self._step_with_reset, (state_action, reset), initial_state)

class EmbedModule(abc.ABC, tp.Generic[Action]):

  @property
  @abc.abstractmethod
  def output_size(self) -> int:
    """Returns the output size of the network."""

  @abc.abstractmethod
  def dummy(self, shape: S) -> StateAction[S, Action]:
    """Returns a dummy input of the given shape."""

  @abc.abstractmethod
  def encode(self, state_action: StateAction[S, Controller]) -> StateAction[S, Action]:
    """Encodes the state and action into a form suitable for the network."""

  @abc.abstractmethod
  def encode_game(self, game: Game[S]) -> Game[S]:
    """Like encode but only the gamestate.

    Useful for agents who already have encoded actions.
    Assumes that the controller_head's encoding matches that of the network.
    """

  @abc.abstractmethod
  def __call__(self, state_action: StateAction[S, Action], remat: bool = False) -> Array:
    """Embeds the state and action into an Array suitable for the network."""

class Embeddings(tp.NamedTuple, tp.Generic[Action]):
  config: embed_lib.EmbedConfig[Action]
  num_names: int
  frame_skip: int
  embed_game: embed_lib.Embedding[Game, Game]
  embed_action: embed_lib.Embedding[Controller, Action]
  embed_state_action: embed_lib.StateActionEmbedding[Action]

  @classmethod
  def init(
    cls,
    config: embed_lib.EmbedConfig[Action],
    frame_skip: int,
    num_names: int,
    embed_action: tp.Optional[embed_lib.Embedding[Controller, Action]] = None,
  ) -> tp.Self:
    embed_game = config.make_game_embedding()
    embed_action = config.make_controller_embedding() if embed_action is None else embed_action
    embed_state_action = embed_lib.get_state_action_embedding(
        embed_game=embed_game,
        embed_action=embed_action,
        frame_skip=frame_skip,
        num_names=num_names,
        with_rating=config.with_rating,
    )
    return cls(
        config=config,
        num_names=num_names,
        frame_skip=frame_skip,
        embed_game=embed_game,
        embed_action=embed_action,
        embed_state_action=embed_state_action,
    )

class SimpleEmbedModule(EmbedModule[Action]):

  def __init__(
      self,
      embeddings: Embeddings[Action],
  ):
    self._embed_game = embeddings.embed_game
    self._embed_state_action = embeddings.embed_state_action

  @property
  def output_size(self) -> int:
    return self._embed_state_action.size

  def dummy(self, shape: S) -> StateAction[S, Action]:
    return self._embed_state_action.dummy(shape)

  def encode(self, state_action: StateAction[S, Controller]) -> StateAction[S, Action]:
    return self._embed_state_action.from_state(state_action)

  def encode_game(self, game: Game[S]) -> Game[S]:
    return self._embed_game.from_state(game)

  def __call__(self, state_action: StateAction[S, Action], remat: bool = False) -> Array:
    del remat  # unused
    return self._embed_state_action(state_action)

class MatchupAdapter(nnx.Module):
  """A low-rank correction to the shared recurrent output for selected characters."""

  def __init__(self, width, rank, characters, rngs):
    self.characters = tuple(characters)
    if not self.characters or len(set(self.characters)) != len(self.characters) or rank <= 0:
      raise ValueError('Matchup adapters require a positive rank and unique character IDs.')
    self.down = nnx.Linear(width, rank, rngs=rngs)
    self.up = nnx.Linear(len(characters) * rank, width, use_bias=False,
                         kernel_init=nnx.initializers.zeros_init(), rngs=rngs)

  def __call__(self, output, character):
    channels = jax.nn.silu(self.down(output))
    mask = character[..., None] == jnp.asarray(self.characters)
    channels = channels[..., None, :] * mask[..., :, None]
    return output + self.up(channels.reshape((*output.shape[:-1], len(self.characters) * channels.shape[-1])))


class SimpleEmbedNetwork(StateActionNetwork[Action]):
  """Embeds the state and action using provided embedding module."""

  def __init__(
      self,
      embed_module: EmbedModule[Action],
      network: Network[Array, Array],
      remat: bool = False,
      matchup_adapter: MatchupAdapter | None = None,
  ):
    self._embed_module = embed_module
    self._network = network
    self._remat = remat
    self.matchup_adapter = matchup_adapter

  def _adapt(self, output, state_action):
    if self.matchup_adapter is None:
      return output
    return self.matchup_adapter(output, state_action.state.p1.character)

  @property
  def output_size(self) -> int:
    return self._network.output_size

  def enable_remat(self):
    self._remat = True
    self._network.enable_remat()

  def dummy(self, shape: S) -> StateAction[S, Action]:
    return self._embed_module.dummy(shape)

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs) -> RecurrentState:
    return self._check_state_dtype(self._network.initial_state(batch_size, rngs))

  def encode(self, state_action: StateAction[S, Controller]) -> StateAction[S, Action]:
    return self._embed_module.encode(state_action)

  def encode_game(self, game: Game[S]) -> Game[S]:
    return self._embed_module.encode_game(game)

  def _embed(self, state_action: StateAction[S, Action]) -> Array:
    # if self._remat:
    #   if isinstance(self._embed_module, nnx.Module):
    #     x = nnx.remat(apply)(self._embed_module, state_action, remat=True)
    #   else:
    #     x = nnx.remat(self._embed_module)(state_action)
    # else:
    x = self._embed_module(state_action, remat=self._remat)
    x = x.astype(jax_utils.module_dtype(self))
    return x

  def _embed_for_unroll(self, state_action: StateAction[S, Action]):
    """Like _embed, but keeps one-hot leaves as indices when the first layer
    can look up their kernel rows (embed_lookup), and runs the enhanced
    embed's item MLP on occupied item slots only (item_sum)."""
    dtype = jax_utils.module_dtype(self)
    first = getattr(self._network, '_layers', [None])[0]
    lookup = (isinstance(first, FFWWrapper)
              and isinstance(first._module, EmbedLinear)  # pylint: disable=protected-access
              and embed_lookup.supported(first._module.out_features, dtype))  # pylint: disable=protected-access
    if isinstance(self._embed_module, EnhancedEmbedModule):
      compact = item_sum.enabled()
      if lookup:
        parts = self._embed_module.parts(
            state_action, remat=self._remat, compact_items=compact)
        return embed_lookup.from_parts(parts).astype(dtype)
      x = self._embed_module(state_action, remat=self._remat, compact_items=compact)
      return x.astype(dtype)
    if lookup and isinstance(self._embed_module, SimpleEmbedModule):
      embedding = self._embed_module._embed_state_action  # pylint: disable=protected-access
      return embed_lookup.embed(embedding, state_action).astype(dtype)
    return self._embed(state_action)

  def _check_state_dtype(self, state: RecurrentState) -> RecurrentState:
    # Initial state might come from an fp32 version of the network,
    # so we need to cast it to make sure it's in bf16.
    # return jax_utils.cast_floats_to_dtype(
    #     state, jax_utils.module_dtype(self._network))
    dtype = jax_utils.module_dtype(self)
    state_dtype = jax_utils.struct_dtype(state)
    assert state_dtype in (dtype, None), f"State dtype {state_dtype} does not match module dtype {dtype}"
    return state

  def step(
      self,
      state_action: StateAction[S, Action],
      prev_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    embedded = self._embed(state_action)
    output, next_state = self._network.step(embedded, self._check_state_dtype(prev_state))
    assert isinstance(output, Array)
    return self._adapt(output, state_action), next_state

  def unroll(
      self,
      state_action: StateAction[S, Action],
      reset: Array,
      initial_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    embedded = self._embed_for_unroll(state_action)
    output, final_state = self._network.unroll(embedded, reset, self._check_state_dtype(initial_state))
    assert isinstance(output, Array)
    return self._adapt(output, state_action), final_state

  def scan(
      self,
      state_action: StateAction[S, Action],
      reset: Array,
      initial_state: RecurrentState,
  ) -> Tuple[Array, RecurrentState]:
    embedded = self._embed(state_action)
    output, final_state = self._network.scan(embedded, reset, self._check_state_dtype(initial_state))
    assert isinstance(output, Array)
    return self._adapt(output, state_action), final_state

class MotionEmbedNetwork(SimpleEmbedNetwork):
  """Adds spacing and finite differences from the same observations the agent sees."""

  num_features = 8
  _ledges = tuple(next((x for stage, x in EDGE_GROUND_POSITION.items() if stage.value == i),
                       0.) for i in range(embed_lib.embed_stage.size))

  def initial_state(self, batch_size, rngs):
    shape = (batch_size,) if isinstance(batch_size, int) else tuple(batch_size)
    history = jnp.zeros((*shape, 5), jax_utils.module_dtype(self))
    return super().initial_state(batch_size, rngs), history

  @staticmethod
  def _positions(game, dtype):
    return jnp.stack((game.p0.x, game.p0.y, game.p1.x, game.p1.y,
                      jnp.ones_like(game.p0.x)), axis=-1).astype(dtype)

  @classmethod
  def _features(cls, positions, previous, stage, reset):
    # Calculate in fp32 after storing history at the actor's precision. Suppress
    # discontinuities at resets and respawns independently for the two players.
    xy = positions[..., :4].astype(jnp.float32)
    delta = (xy - previous[..., :4]).reshape((*xy.shape[:-1], 2, 2))
    valid = (previous[..., 4] != 0) & ~reset
    vel = jnp.where((valid[..., None] & (abs(delta).max(-1) < 25))[..., None], delta, 0.)
    separation = (xy[..., 2:] - xy[..., :2]) * .05
    ledge = jnp.take(jnp.asarray(cls._ledges), stage, mode='clip')
    clearance = jnp.where(ledge[..., None] > 0,
                          (ledge[..., None] - abs(xy[..., ::2])) * .05, 0.)
    return jnp.concatenate((separation, vel[..., 0, :] * .5,
                            (vel[..., 1, :] - vel[..., 0, :]) * .5, clearance), -1)

  def step(self, state_action, prev_state):
    recurrent, previous = prev_state
    embedded = self._embed(state_action)
    positions = self._positions(state_action.state, embedded.dtype)
    features = self._features(positions, previous, state_action.state.stage, jnp.asarray(False))
    x = jnp.concatenate((embedded, features.astype(embedded.dtype)), -1)
    output, recurrent = self._network.step(x, recurrent)
    return self._adapt(output, state_action), (recurrent, positions)

  def unroll(self, state_action, reset, initial_state):
    recurrent, previous = initial_state
    embedded = self._embed(state_action)
    positions = self._positions(state_action.state, embedded.dtype)
    history = jnp.concatenate((previous[None], positions), axis=0)
    features = self._features(positions, history[:-1], state_action.state.stage, reset)
    x = jnp.concatenate((embedded, features.astype(embedded.dtype)), -1)
    output, recurrent = self._network.unroll(x, reset, recurrent)
    return self._adapt(output, state_action), (recurrent, history[-1])

  def scan(self, state_action, reset, initial_state):
    return StateActionNetwork.scan(self, state_action, reset, initial_state)

# TODO: unify with controller_heads
class ControllerRNN(nnx.Module, tp.Generic[Action]):
  """Embed controller using an RNN over its components."""

  def __init__(
      self,
      rngs: nnx.Rngs,
      embed_controller: embed_lib.Embedding[Controller, Action],
      hidden_size: int,
      rnn_cell: str = 'lstm',
  ):
    self._embed_controller = embed_controller
    embed_struct = embed_controller.map(lambda e: e)
    self._embed_flat: list[embed_lib.Embedding] = list(embed_controller.flatten(embed_struct))
    if len(self._embed_flat) == 0:
      raise ValueError('ControllerRNN requires at least one embedded component.')

    rnn_constructor = dict(
        lstm=nnx.LSTMCell,
        gru=nnx.GRUCell,
    )[rnn_cell]

    cells: list[nnx.RNNCellBase] = []

    for e in self._embed_flat:
      cells.append(rnn_constructor(
          in_features=e.size,
          hidden_features=hidden_size,
          rngs=rngs,
      ))

    self._initial_state_fn = cells[0].initialize_carry
    self._cells = nnx.List(cells)

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    if isinstance(batch_size, int):
      batch_shape = (batch_size,)
    else:
      batch_shape = tuple(batch_size)
    input_shape = batch_shape + (self._embed_flat[0].size,)
    state = self._initial_state_fn(input_shape, rngs)
    dtype = jax_utils.module_dtype(self)
    return jax_utils.cast_floats_to_dtype(state, dtype)

  def __call__(
      self,
      controller: Action,
      prev_state: RecurrentState,
  ) -> tuple[Array, RecurrentState]:
    dtype = jax_utils.module_dtype(self)

    hidden_state = prev_state

    for cell, embed, component in zip(
        self._cells, self._embed_flat,
        self._embed_controller.flatten(controller)):

      hidden_state, output = cell(hidden_state, embed(component).astype(dtype))

    return output, hidden_state  # type: ignore

  def unroll(
      self,
      controllers: list[Action],
      remat: bool = False,
  ) -> Array:
    batch_shape = next(self._embed_controller.flatten(controllers[0])).shape
    initial_state = self.initial_state(batch_shape, nnx.Rngs(0))

    inputs = self._embed_controller.map(
        lambda _, *xs: jnp.stack(xs), *controllers)  # type: ignore

    cell_fn = ControllerRNN.__call__
    if remat:
      cell_fn = nnx.remat(cell_fn)

    outputs, _ = jax_utils.dynamic_rnn_module(cell_fn, self, inputs, initial_state)
    return outputs[-1]


P = tp.ParamSpec('P')
T = tp.TypeVar('T')

def apply(f: tp.Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
  return f(*args, **kwargs)

class StackedSequential(Network[InputTree, InputTree]):
  """Maintains a stack of networks, applied sequentially with scan."""

  def __init__(
      self,
      builder: tp.Callable[[nnx.Rngs], Network[InputTree, InputTree]],
      depth: int,
      rngs: nnx.Rngs,
  ):
    self.depth = depth

    stacked_builder = nnx.vmap(builder, in_axes=0, out_axes=0)
    split_rngs = rngs.fork(split=depth)
    self._networks = stacked_builder(split_rngs)

  @property
  def output_size(self) -> int:
    return self._networks.output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs) -> RecurrentState:

    @nnx.vmap(in_axes=(0, 0), out_axes=1, axis_size=self.depth)
    def init_single(net: Network, r: nnx.Rngs) -> RecurrentState:
      return net.initial_state(batch_size, r)

    return init_single(self._networks, rngs.fork(split=self.depth))

  def step(
      self,
      inputs: InputTree,
      prev_state: RecurrentState,  # [B, depth, ...]
  ) -> tuple[InputTree, RecurrentState]:

    @nnx.scan(
        in_axes=(0, nnx.Carry, 1),
        out_axes=(nnx.Carry, 1),
        length=self.depth,
    )
    def step_single(
        net: Network[InputTree, InputTree],
        inp: InputTree,
        state: RecurrentState,
    ) -> tuple[InputTree, RecurrentState]:
      return net.step(inp, state)

    return step_single(self._networks, inputs, prev_state)

  def unroll(
      self,
      inputs: InputTree,
      reset: jax.Array,
      initial_state: RecurrentState,
  ) -> tuple[InputTree, RecurrentState]:

    @nnx.scan(
        in_axes=(0, nnx.Carry, 1),
        out_axes=(nnx.Carry, 1),
        length=self.depth,
    )
    def unroll_single(
        net: Network[InputTree, InputTree],
        inp: InputTree,
        state: RecurrentState,
    ) -> tuple[InputTree, RecurrentState]:
      return net.unroll(inp, reset, state)

    return unroll_single(self._networks, inputs, initial_state)

  def scan(
      self,
      inputs: InputTree,
      reset: jax.Array,
      initial_state: RecurrentState,
  ) -> tuple[InputTree, RecurrentState]:

    @nnx.scan(
        in_axes=(0, nnx.Carry, 1),
        out_axes=(nnx.Carry, 2),
        length=self.depth,
    )
    def scan_single(
        net: Network[InputTree, InputTree],
        inp: InputTree,
        state: RecurrentState,
    ) -> tuple[InputTree, RecurrentState]:
      return net.scan(inp, reset, state)

    return scan_single(self._networks, inputs, initial_state)

class MultiEmbed(nnx.Module):

  def __init__(
      self,
      sizes: tuple[int, ...],
      features: int,
      rngs: nnx.Rngs,
      embedding_init: tp.Optional[nnx.Initializer] = None,
  ):
    self._sizes = sizes
    total_size = math.prod(sizes)
    kwargs = {}
    if embedding_init is not None:
      kwargs['embedding_init'] = embedding_init
    self._embed = nnx.Embed(
        num_embeddings=total_size,
        features=features,
        rngs=rngs,
        **kwargs,
    )

  def __call__(self, *inputs: Array) -> Array:
    assert len(inputs) == len(self._sizes)

    # The index used to be computed in the inputs' dtypes, so it wraps around
    # in small integer types (e.g. uint8 characters times the number of
    # actions), and trained models depend on that. Compute in int32, which
    # exports to ONNX with widened ints, wrapping as the original dtypes did.
    dtype = inputs[0].dtype
    # Not jnp.zeros(shape), which jax2onnx can't export with a dynamic batch
    # size.
    index = jnp.zeros_like(inputs[0], dtype=jnp.int32)
    valid = jnp.ones_like(index, dtype=bool)
    for size, inp in zip(self._sizes, inputs):
      # Compare in int32, since onnxruntime's CUDA comparisons lack kernels
      # for small unsigned types.
      inp_int32 = inp.astype(jnp.int32)
      valid &= (inp_int32 >= 0) & (inp_int32 < size)
      index = _wrap_int(index * size, dtype)
      dtype = jnp.promote_types(dtype, inp.dtype)
      index = _wrap_int(index + inp_int32, dtype)

    embed = jnp.where(valid[..., None], self._embed(index), 0)
    return embed


def _wrap_int(x: Array, dtype: jnp.dtype) -> Array:
  """Wraps int32 values around as integers of `dtype` would overflow."""
  info = jnp.iinfo(dtype)
  if info.bits >= 32:
    return x
  x = x & ((1 << info.bits) - 1)
  if info.min < 0:
    x = jnp.where(x > info.max, x - (1 << info.bits), x)
  return x

PlayerOrNana = tp.TypeVar('PlayerOrNana', Player, Nana)
EmbedPart = tp.Union[Array, embed_lookup.LazyEmbed]

class EnhancedEmbedModule(nnx.Module, EmbedModule[Action]):

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(
        hidden_size=128,
        item_mlp_layers=2,
        rnn_cell='lstm',
        use_self_nana=True,
        use_controller_rnn=False,
        share_crnn=True,
        use_learned_char=True,
        use_learned_action=True,
        use_char_action_joint=True,
        use_item_sum=True,
        use_items=True,
        hybrid_embed=False,
    )

  def __init__(
      self,
      rngs: nnx.Rngs,
      embeddings: Embeddings[Action],
      hidden_size: int,
      item_mlp_layers: int,
      rnn_cell: str = 'lstm',
      use_self_nana: bool = True,
      use_controller_rnn: bool = False,
      share_crnn: bool = True,
      use_learned_char: bool = True,
      use_learned_action: bool = True,
      use_char_action_joint: bool = True,
      use_item_sum: bool = True,
      use_items: bool = True,
      hybrid_embed: bool = False,
  ):
    self._use_self_nana = use_self_nana
    self._use_learned_char = use_learned_char
    self._hybrid_embed = hybrid_embed
    self._use_learned_action = use_learned_action
    self._use_char_action_joint = use_char_action_joint
    self._use_item_sum = use_item_sum
    self._use_items = use_items

    self._embed_game = embeddings.embed_game
    self._embed_controller = embeddings.embed_action
    self._embed_state_action = embeddings.embed_state_action

    # Embed all items using the same Linear layer
    self._item_embedding = embeddings.config.make_item_embedding()
    self._item_mlp = jax_utils.MLP(
        rngs=rngs,
        input_size=self._item_embedding.size,
        features=[hidden_size] * item_mlp_layers,
    )

    self._use_controller_rnn = use_controller_rnn
    if use_controller_rnn:
      if not share_crnn:
        raise NotImplementedError('Separate CRNNs not supported anymore.')

      controller_rnn = ControllerRNN(
          rngs=rngs,
          embed_controller=self._embed_controller,
          hidden_size=hidden_size,
          rnn_cell=rnn_cell,
      )

      # Wrap in List for backwards compatibility with the old non-share_crnn path.
      self._controller_rnns = nnx.List([controller_rnn])

    # Assumes that p0 and p1 have the same embedding structure
    embed_char = embed_lib.embed_char
    embed_char.size

    self._embed_char = nnx.Embed(
        num_embeddings=embed_char.size,
        features=hidden_size,
        rngs=rngs,
    )

    # This refers to the character's action state in-game, not the controller.
    self._embed_action = nnx.Embed(
        num_embeddings=embed_lib.embed_action.size,
        features=hidden_size,
        rngs=rngs,
    )

    self._embed_char_action = MultiEmbed(
        sizes=(embed_char.size, embed_lib.embed_action.size),
        features=hidden_size,
        rngs=rngs,
        embedding_init=nnx.initializers.zeros,
    )

    output_shape = jax_utils.eval_shape_method(self.__call__, self.dummy(()))
    assert output_shape.ndim == 1
    self._output_size = output_shape.shape[0]

  @property
  def output_size(self) -> int:
    return self._output_size

  def dummy(self, shape: S) -> StateAction[S, Action]:
    return self._embed_state_action.dummy(shape)

  def encode(self, state_action: StateAction[S, Controller]):
    return self._embed_state_action.from_state(state_action)

  def encode_game(self, game: Game[S]) -> Game[S]:
    return self._embed_game.from_state(game)

  def _player_or_nana_parts(self, raw: PlayerOrNana, leaf: PlayerOrNana) -> list[EmbedPart]:
    """`leaf` holds embed_lookup.LazyEmbed leaves of the default embedding."""
    dtype = jax_utils.module_dtype(self)

    if self._use_learned_action:
      action = self._embed_action(raw.action).astype(dtype)
      if self._use_char_action_joint:
        action = action + self._embed_char_action(raw.character, raw.action)
      action_parts = [action, leaf.action] if self._hybrid_embed else [action]
    else:
      action_parts = [leaf.action]

    if self._use_learned_char:
      char = self._embed_char(raw.character).astype(dtype)
      char_parts = [char, leaf.character] if self._hybrid_embed else [char]
    else:
      char_parts = [leaf.character]

    parts = [
        leaf.percent,
        leaf.facing,
        leaf.x, leaf.y,
        *action_parts,
        leaf.invulnerable,
        *char_parts,
        leaf.jumps_left,
        leaf.shield_strength,
        leaf.on_ground,
    ]

    if isinstance(leaf, Nana):
      parts.append(leaf.exists)

    return parts

  def _player_parts(self, raw: Player, leaf: Player, with_nana: bool) -> list[EmbedPart]:
    parts = self._player_or_nana_parts(raw, leaf)
    if with_nana:
      parts.extend(self._player_or_nana_parts(raw.nana, leaf.nana))
    return parts

  def parts(
      self,
      state_action: StateAction[tp.Any, Action],
      remat: bool = False,
      compact_items: bool = False,
  ) -> list[EmbedPart]:
    """The embedding as an ordered list of parts: Arrays (learned parts) and
    embed_lookup.LazyEmbed leaves of the default embedding. Concatenated, they
    are __call__'s output; embed_lookup.from_parts keeps their one-hots as
    indices.

    compact_items: run the item MLP on occupied item slots only
    (item_sum.mlp_sum); same function, for unrolls.
    """
    dtype = jax_utils.module_dtype(self)

    raw_game = state_action.state
    leaves = self._embed_state_action.map(embed_lookup.LazyEmbed, state_action)
    game = leaves.state

    parts = [
        *self._player_parts(raw_game.p0, game.p0, with_nana=self._use_self_nana),
        *self._player_parts(raw_game.p1, game.p1, with_nana=True),
        game.stage,
        *game.randall,
        *game.fod_platforms,
    ]

    if self._use_items:
      # Process items as a batch
      stacked_items: Item = jax.tree.map(
        lambda *args: jnp.stack(args, axis=-1), *raw_game.items)
      if self._use_item_sum and compact_items:
        parts.append(item_sum.mlp_sum(
            self._item_mlp, self._item_embedding, stacked_items,
            stacked_items.exists, dtype))
      elif self._use_item_sum:
        item_embed = self._item_embedding(stacked_items).astype(dtype)
        assert item_embed.shape[-2:] == (len(raw_game.items), self._item_embedding.size)
        item_embed = self._item_mlp(item_embed)
        item_embed = jnp.where(stacked_items.exists[..., None], item_embed, 0)
        parts.append(jnp.sum(item_embed, axis=-2))
      else:
        # The items' embeddings, concatenated.
        parts.extend(embed_lookup.LazyEmbed(self._item_embedding, item)
                     for item in raw_game.items)

    if isinstance(leaves.name, embed_lookup.LazyEmbed):
      parts.append(leaves.name)

    if isinstance(leaves.rating, embed_lookup.LazyEmbed):
      parts.append(leaves.rating)

    if self._use_controller_rnn:
      parts.append(self._controller_rnns[0].unroll(state_action.action, remat=remat))
    else:
      parts.extend(embed_lookup.LazyEmbed(self._embed_controller, action, cast=False)
                   for action in state_action.action)

    return parts

  def __call__(
      self,
      state_action: StateAction[tp.Any, Action],
      remat: bool = False,
      compact_items: bool = False,
  ) -> Array:
    """compact_items: see `parts`."""
    dtype = jax_utils.module_dtype(self)
    parts = self.parts(state_action, remat=remat, compact_items=compact_items)
    return jnp.concatenate(
        [p(dtype) if isinstance(p, embed_lookup.LazyEmbed) else p for p in parts],
        axis=-1)


# ---------------------------------------------------------------------------
# Alternative recurrent cores.
#
# Each takes time-major [T, B, D] inputs, honors per-frame resets, provides an
# O(1)-per-frame `step` for the actor (the base class derives `scan` from it),
# and overrides `unroll` with a chunked, matmul-form algorithm so training is
# not a launch-bound scan over time like the LSTM. State is kept in fp32.

def _pad_time(x: Array, multiple: int) -> tuple[Array, int]:
  t = x.shape[0]
  pad = (-t) % multiple
  if pad:
    x = jnp.concatenate([x, jnp.zeros((pad,) + x.shape[1:], x.dtype)], axis=0)
  return x, pad


def _segsum(x: Array) -> Array:
  """x: [..., L] -> [..., L, L]; out[..., i, j] = sum_{j<k<=i} x[..., k]; -inf above diagonal."""
  L = x.shape[-1]
  x = jnp.broadcast_to(x[..., None], x.shape + (L,))
  x = jnp.where(jnp.tril(jnp.ones((L, L), bool), -1), x, 0)
  x_segsum = jnp.cumsum(x, axis=-2)
  return jnp.where(jnp.tril(jnp.ones((L, L), bool), 0), x_segsum, -jnp.inf)


def ssd_chunked(X, A, Bm, Cm, chunk: int, initial_state, reset=None):
  """Mamba-2 structured state space duality, chunked form.

  X: [B, T, H, P] (already scaled by dt); A: [B, T, H] log-decay (<= 0);
  Bm, Cm: [B, T, N] (shared across heads) or [B, T, H, N] (per head);
  initial_state: [B, H, P, N] fp32; reset: optional [B, T] bool.
  X/Bm/Cm may be bf16; matmuls accumulate in fp32 and the state stays fp32.
  Episode resets are handled exactly by masking every decay term that would
  cross a reset (rather than pushing a huge negative into the cumsums, which
  loses fp32 precision). Returns (Y [B, T, H, P], final state).
  """
  b, t, h, p = X.shape
  n = Bm.shape[-1]
  c = t // chunk
  act = X.dtype
  f32 = jnp.float32
  mm = functools.partial(jnp.einsum, preferred_element_type=f32)
  if reset is None:
    reset = jnp.zeros((b, t), bool)
  seg = jnp.cumsum(reset.astype(jnp.int32), axis=1).reshape(b, c, chunk)  # [b, c, l]
  A = jnp.where(reset[..., None], 0, A)
  X = X.reshape(b, c, chunk, h, p)
  A = A.reshape(b, c, chunk, h).transpose(0, 3, 1, 2)  # [b, h, c, l]
  per_head = Bm.ndim == 4
  A_cumsum = jnp.cumsum(A, axis=-1)
  same = (seg[..., :, None] == seg[..., None, :])[:, None]  # [b, 1, c, l, s]
  L = jnp.where(same, jnp.exp(_segsum(A)), 0)  # [b, h, c, l, s]
  if per_head:
    Bm = Bm.reshape(b, c, chunk, h, n)
    Cm = Cm.reshape(b, c, chunk, h, n)
    G = mm('bclhn,bcshn->bhcls', Cm, Bm)  # [b, h, c, l, s]
    M = (G * L).astype(act)
  else:
    Bm = Bm.reshape(b, c, chunk, n)
    Cm = Cm.reshape(b, c, chunk, n)
    G = mm('bcln,bcsn->bcls', Cm, Bm)  # [b, c, l, s], shared across heads
    M = (G[:, None] * L).astype(act)  # [b, h, c, l, s]
  Y_diag = mm('bhcls,bcshp->bclhp', M, X)
  seg_end = seg[..., -1]  # [b, c]
  seg_start = jnp.concatenate([jnp.zeros((b, 1), jnp.int32), seg_end[:, :-1]], axis=1)
  to_end = (seg == seg_end[..., None])[:, None]  # [b, 1, c, l]
  decay_states = jnp.where(to_end, jnp.exp(A_cumsum[..., -1:] - A_cumsum), 0)
  X_dec = (X.astype(f32) * jnp.moveaxis(decay_states, 1, 3)[..., None]).astype(act)  # [b,c,l,h,p]
  states = (mm('bclhn,bclhp->bchpn', Bm, X_dec) if per_head
            else mm('bcln,bclhp->bchpn', Bm, X_dec))
  # Inter-chunk recurrence as a scan over chunks: S_c = keep_c * S_{c-1} + states_c,
  # where keep_c is the chunk's total decay, zeroed if the chunk has a reset.
  # (A closed form over all chunk pairs would hold c+1 copies of the state.)
  from_start = (seg == seg_start[..., None])[:, None]  # [b, 1, c, l]
  state_decay_out = jnp.where(from_start, jnp.exp(A_cumsum), 0)  # [b, h, c, l]
  keep = jnp.where((seg_end == seg_start)[:, None], jnp.exp(A_cumsum[..., -1]), 0)  # [b, h, c]

  # A Python loop rather than lax.scan: c is tiny (3 in training, 1 in the
  # actor) and differentiating a scan made XLA keep ~5 full state histories.
  S = initial_state
  Y_offs = []
  for i in range(c):
    CS = (mm('blhn,bhpn->blhp', Cm[:, i], S.astype(act)) if per_head
          else mm('bln,bhpn->blhp', Cm[:, i], S.astype(act)))  # [b, l, h, p]
    Y_offs.append(CS * jnp.moveaxis(state_decay_out[:, :, i], 1, 2)[..., None])
    S = keep[:, :, i][..., None, None] * S + states[:, i]
  final_state = S
  Y_off = jnp.stack(Y_offs, axis=1)
  return (Y_diag + Y_off).reshape(b, t, h, p), final_state




def _conv_carry(x_pad: Array, seg_pad: Array, seg: Array, T: int, d_conv: int) -> Array:
  """The conv window to carry: the last d_conv-1 real frames, zeroed before a reset.

  x_pad: [B, d_conv-1+T', C] is the cached window followed by this call's
  inputs, so index i holds frame i-(d_conv-1). Zeroing entries from an earlier
  episode segment makes the carried state identical to a fresh reset state.
  """
  last = x_pad[:, T:T + d_conv - 1]
  same = seg_pad[:, T:T + d_conv - 1] == seg[:, T - 1][:, None]
  return jnp.where(same[..., None], last, 0)


class _BatchedCore(BuildableNetwork[Array, Array]):
  """Run single-batch kernels with the network API's arbitrary batch shape."""

  def step(self, inputs, prev_state):
    return self._run(inputs, prev_state, None)

  def unroll(self, inputs, reset, initial_state):
    if inputs.shape[0] == 0:
      return jnp.empty((*inputs.shape[:-1], self.output_size), inputs.dtype), initial_state
    return self._run(inputs, initial_state, reset)

  def _run(self, inputs, state, reset):
    time_dims = () if reset is None else inputs.shape[:1]
    batch = inputs.shape[len(time_dims):-1]
    if len(batch) != 1:
      # State leaves start with the batch axes, including scalar positions
      # and segment counters in the attention caches.
      size = math.prod(batch)
      inputs = inputs.reshape(*time_dims, size, inputs.shape[-1])
      state = jax.tree.map(lambda x: x.reshape(size, *x.shape[len(batch):]), state)
      if reset is not None:
        reset = reset.reshape(*time_dims, size)
    if reset is None:
      outputs, state = self._step(inputs, state)
    else:
      outputs, state = self._unroll(inputs, reset, state)
    if len(batch) != 1:
      outputs = outputs.reshape(*time_dims, *batch, outputs.shape[-1])
      state = jax.tree.map(lambda x: x.reshape(batch + x.shape[1:]), state)
    return outputs, state


class Mamba2(_BatchedCore):
  """Mamba-2 mixer (Dao & Gu 2024), ngroups=1, gated RMSNorm, causal conv."""

  @classmethod
  def name(cls) -> str:
    return 'mamba2'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(hidden_size=128, d_state=64, headdim=64, expand=2.0, d_conv=4, chunk=28)

  def __init__(
      self, rngs: nnx.Rngs, input_size: int, hidden_size: int,
      d_state: int = 64, headdim: int = 64, expand: float = 2.0,
      d_conv: int = 4, chunk: int = 28, remat: bool = False,
  ):
    del remat
    self._output_size = hidden_size
    self.d_inner = int(expand * hidden_size)
    self.d_state = d_state
    self.headdim = headdim
    self.nheads = self.d_inner // headdim
    if self.nheads * headdim != self.d_inner:
      raise ValueError('expand * hidden_size must be a multiple of headdim')
    self.chunk = chunk
    self.d_conv = d_conv
    self.conv_dim = self.d_inner + 2 * d_state
    self.in_proj = nnx.Linear(
        input_size, 2 * self.d_inner + 2 * d_state + self.nheads, use_bias=False, rngs=rngs)
    self.conv_w = nnx.Param(
        jax.random.normal(rngs.params(), (d_conv, self.conv_dim)) / math.sqrt(d_conv))
    self.conv_b = nnx.Param(jnp.zeros((self.conv_dim,)))
    dt = jnp.exp(jax.random.uniform(rngs.params(), (self.nheads,))
                 * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
    self.dt_bias = nnx.Param(dt + jnp.log(-jnp.expm1(-dt)))  # inverse softplus
    self.A_log = nnx.Param(jnp.log(jax.random.uniform(rngs.params(), (self.nheads,), minval=1, maxval=16)))
    self.D = nnx.Param(jnp.ones((self.nheads,)))
    self.norm = nnx.RMSNorm(self.d_inner, rngs=rngs)
    self.out_proj = nnx.Linear(self.d_inner, hidden_size, use_bias=False, rngs=rngs)

  @property
  def output_size(self) -> int:
    return self._output_size

  def _state_dtype(self):
    # The trainer and actor carry recurrent state in the module's param dtype
    # (see EmbedNetwork._check_state_dtype); compute stays fp32 internally.
    return jax_utils.module_dtype(self)

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    del rngs
    shape = (batch_size,) if isinstance(batch_size, int) else tuple(batch_size)
    dt = self._state_dtype()
    return (
        jnp.zeros(shape + (self.nheads, self.headdim, self.d_state), dt),
        jnp.zeros(shape + (self.d_conv - 1, self.conv_dim), dt),
    )

  def _split(self, x: Array):
    zxbcdt = self.in_proj(x)
    return jnp.split(zxbcdt, [self.d_inner, 2 * self.d_inner + 2 * self.d_state], axis=-1)

  def _finish(self, Y: Array, xs: Array, z: Array) -> Array:
    dtype = z.dtype
    Y = Y.astype(dtype) + xs * self.D[...].astype(dtype)[:, None]
    y = Y.reshape(Y.shape[:-2] + (self.d_inner,))
    return self.out_proj(self.norm(y * jax.nn.silu(z)))

  def _dt_and_decay(self, dt_raw: Array):
    dt = jax.nn.softplus(dt_raw + self.dt_bias[...].astype(dt_raw.dtype)).astype(jnp.float32)
    A = -jnp.exp(self.A_log[...].astype(jnp.float32))
    return dt, dt * A

  def _step(self, inputs: Array, prev_state):
    ssm, conv_state = prev_state
    dtype = inputs.dtype
    z, xBC, dt_raw = self._split(inputs)
    window = jnp.concatenate([conv_state.astype(dtype), xBC[:, None]], axis=1)  # [B, d_conv, C]
    w = self.conv_w[...].astype(dtype)
    xBC = jax.nn.silu(jnp.einsum('bkc,kc->bc', window, w) + self.conv_b[...].astype(dtype))
    xs, Bm, Cm = jnp.split(xBC, [self.d_inner, self.d_inner + self.d_state], axis=-1)
    dt, dA = self._dt_and_decay(dt_raw)
    xs = xs.reshape(xs.shape[0], self.nheads, self.headdim)
    X = (xs.astype(jnp.float32) * dt[..., None])
    ssm = (jnp.exp(dA)[..., None, None] * ssm.astype(jnp.float32)
           + X[..., None] * Bm.astype(jnp.float32)[:, None, None, :])
    Y = jnp.einsum('bhpn,bn->bhp', ssm, Cm.astype(jnp.float32))
    sd = self._state_dtype()
    return self._finish(Y, xs, z), (ssm.astype(sd), window[:, 1:].astype(sd))

  def _unroll(self, inputs: Array, reset: Array, initial_state):
    ssm, conv_state = initial_state
    dtype = inputs.dtype
    T = inputs.shape[0]
    chunk = min(self.chunk, T)  # short actor calls must not pad up to a full chunk
    x, pad = _pad_time(inputs, chunk)
    reset, _ = _pad_time(reset, chunk)
    x = jnp.swapaxes(x, 0, 1)  # [B, T', D]
    reset = jnp.swapaxes(reset, 0, 1)
    B, Tp, _ = x.shape
    z, xBC, dt_raw = self._split(x)
    # Causal depthwise conv with the carried window. Inputs from before a reset
    # are zeroed so the conv does not leak across episodes.
    seg = jnp.cumsum(reset.astype(jnp.int32), axis=1)  # [B, T']
    xBC_pad = jnp.concatenate([conv_state.astype(dtype), xBC], axis=1)
    seg_pad = jnp.concatenate(
        [jnp.zeros((B, self.d_conv - 1), jnp.int32), seg], axis=1)
    w = self.conv_w[...].astype(dtype)
    conv = self.conv_b[...].astype(dtype)
    for k in range(self.d_conv):
      tap = xBC_pad[:, k:k + Tp]
      same = (seg_pad[:, k:k + Tp] == seg)[..., None]
      conv = conv + jnp.where(same, tap, 0) * w[k]
    xBC = jax.nn.silu(conv)
    new_conv_state = _conv_carry(xBC_pad, seg_pad, seg, T, self.d_conv)
    xs, Bm, Cm = jnp.split(xBC, [self.d_inner, self.d_inner + self.d_state], axis=-1)
    dt, dA = self._dt_and_decay(dt_raw)
    xs = xs.reshape(B, Tp, self.nheads, self.headdim)
    X = (xs.astype(jnp.float32) * dt[..., None]).astype(dtype)
    if pad:
      # Padded frames must leave the SSM state untouched: no decay, no input.
      valid = (jnp.arange(Tp) < T)[None, :, None]
      dA = jnp.where(valid, dA, 0)
      X = jnp.where(valid[..., None], X, 0)
    Y, final_ssm = ssd_chunked(X, dA, Bm, Cm, chunk, ssm.astype(jnp.float32), reset=reset)
    y = self._finish(Y, xs, z)  # [B, T', D]
    y = jnp.swapaxes(y, 0, 1)[:T]
    sd = self._state_dtype()
    return y, (final_ssm.astype(sd), new_conv_state.astype(sd))


def _rotate_pairs(v: Array, ang: Array) -> Array:
  """Rotate consecutive pairs of the last axis of v by angles ang (fp32).

  v: [..., N], ang: [..., N/2] (broadcastable to v's leading dims).
  """
  v2 = v.astype(jnp.float32).reshape(v.shape[:-1] + (-1, 2))
  cos, sin = jnp.cos(ang), jnp.sin(ang)
  x, y = v2[..., 0], v2[..., 1]
  out = jnp.stack([x * cos - y * sin, x * sin + y * cos], axis=-1)
  return out.reshape(v.shape)


def _rms_normalize(x: Array, eps: float = 1e-6) -> Array:
  xf = x.astype(jnp.float32)
  return xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)


class Mamba3(_BatchedCore):
  """Mamba-3 mixer (arXiv 2603.15569), SISO variant.

  Relative to Mamba2: no short conv; B/C are RMS-normalized with per-head
  biases (so they become per-head); the state is complex (a data-dependent
  rotation of each pair of state dims per step, alongside the real decay);
  and the input is discretized with the generalized trapezoidal rule
    h_t = a_t R_t (h_{t-1} + (1-l_t) dt_t B_{t-1} x_{t-1}) + l_t dt_t B_t x_t,
  l_t = sigmoid(u_t). In chunked form this is the Mamba-2 SSD on the rotated
  B/C with per-frame input weight w_t = l_t dt_t + (1-l_{t+1}) dt_{t+1} (the
  share of x_t that only becomes visible at t+1), minus a diagonal correction
  on y_t for that deferred share. The carried state is (h in the current
  frame, x_T, B_T) so the next unroll can add the deferred share of frame T.
  """

  @classmethod
  def name(cls) -> str:
    return 'mamba3'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(hidden_size=128, d_state=64, headdim=64, expand=2.0, chunk=28)

  def __init__(
      self, rngs: nnx.Rngs, input_size: int, hidden_size: int,
      d_state: int = 64, headdim: int = 64, expand: float = 2.0,
      chunk: int = 28, remat: bool = False, d_conv: int = 0,
  ):
    del remat, d_conv
    if d_state % 2:
      raise ValueError('d_state must be even (rotations act on pairs)')
    self._output_size = hidden_size
    self.d_inner = int(expand * hidden_size)
    self.d_state = d_state
    self.headdim = headdim
    self.nheads = self.d_inner // headdim
    if self.nheads * headdim != self.d_inner:
      raise ValueError('expand * hidden_size must be a multiple of headdim')
    self.chunk = chunk
    # z, x, B, C, dt, lambda-logit, rotation frequencies (shared across heads,
    # scaled per head by dt like the decay).
    self.in_proj = nnx.Linear(
        input_size, 2 * self.d_inner + 2 * d_state + 2 * self.nheads + d_state // 2,
        use_bias=False, rngs=rngs)
    dt = jnp.exp(jax.random.uniform(rngs.params(), (self.nheads,))
                 * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
    self.dt_bias = nnx.Param(dt + jnp.log(-jnp.expm1(-dt)))  # inverse softplus
    self.A_log = nnx.Param(jnp.log(jax.random.uniform(rngs.params(), (self.nheads,), minval=1, maxval=16)))
    # Rotation frequency bias: log-spaced so that dt * theta spans slow to fast
    # rotations (dt ~ 1e-3..1e-1 at init).
    self.theta_bias = nnx.Param(jnp.logspace(-1, 1, d_state // 2))
    self.lambda_bias = nnx.Param(jnp.zeros((self.nheads,)))  # lambda = 0.5 at init
    self.B_bias = nnx.Param(jnp.ones((self.nheads, d_state)))
    self.C_bias = nnx.Param(jnp.ones((self.nheads, d_state)))
    self.D = nnx.Param(jnp.ones((self.nheads,)))
    self.norm = nnx.RMSNorm(self.d_inner, rngs=rngs)
    self.out_proj = nnx.Linear(self.d_inner, hidden_size, use_bias=False, rngs=rngs)

  @property
  def output_size(self) -> int:
    return self._output_size

  def _state_dtype(self):
    return jax_utils.module_dtype(self)

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    del rngs
    shape = (batch_size,) if isinstance(batch_size, int) else tuple(batch_size)
    dt = self._state_dtype()
    return dict(
        h=jnp.zeros(shape + (self.nheads, self.headdim, self.d_state), dt),
        x_last=jnp.zeros(shape + (self.nheads, self.headdim), dt),
        B_last=jnp.zeros(shape + (self.nheads, self.d_state), dt),
    )

  def _project(self, x: Array):
    """x: [..., D] -> z, xs [..., H, P], B, C [..., H, N] (fp32), dt, lam, theta
    [..., H], [..., H], [..., N/2] (fp32)."""
    H, N, P = self.nheads, self.d_state, self.headdim
    parts = jnp.split(self.in_proj(x), [
        self.d_inner, 2 * self.d_inner, 2 * self.d_inner + N, 2 * self.d_inner + 2 * N,
        2 * self.d_inner + 2 * N + H, 2 * self.d_inner + 2 * N + 2 * H], axis=-1)
    z, xs, Bm, Cm, dt_raw, lam_raw, th_raw = parts
    f32 = jnp.float32
    xs = xs.reshape(xs.shape[:-1] + (H, P))
    Bm = _rms_normalize(Bm)[..., None, :] + self.B_bias[...].astype(f32)
    Cm = _rms_normalize(Cm)[..., None, :] + self.C_bias[...].astype(f32)
    dt = jax.nn.softplus(dt_raw.astype(f32) + self.dt_bias[...].astype(f32))
    lam = jax.nn.sigmoid(lam_raw.astype(f32) + self.lambda_bias[...].astype(f32))
    theta = th_raw.astype(f32) + self.theta_bias[...].astype(f32)
    return z, xs, Bm, Cm, dt, lam, theta

  def _decay(self, dt: Array) -> Array:
    return dt * -jnp.exp(self.A_log[...].astype(jnp.float32))

  def _finish(self, Y: Array, xs: Array, z: Array) -> Array:
    dtype = z.dtype
    Y = Y.astype(dtype) + xs * self.D[...].astype(dtype)[:, None]
    y = Y.reshape(Y.shape[:-2] + (self.d_inner,))
    return self.out_proj(self.norm(y * jax.nn.silu(z)))

  def _step(self, inputs: Array, prev_state):
    f32 = jnp.float32
    h = prev_state['h'].astype(f32)
    x_last = prev_state['x_last'].astype(f32)
    B_last = prev_state['B_last'].astype(f32)
    z, xs, Bm, Cm, dt, lam, theta = self._project(inputs)
    dA = self._decay(dt)  # [b, h]
    ang = dt[..., None] * theta[..., None, :]  # [b, h, n/2]
    deferred = ((1 - lam) * dt)[..., None, None] * x_last[..., None] * B_last[:, :, None, :]
    h = jnp.exp(dA)[..., None, None] * _rotate_pairs(h + deferred, ang[..., None, :])
    h = h + (lam * dt)[..., None, None] * xs.astype(f32)[..., None] * Bm[:, :, None, :]
    Y = jnp.einsum('bhpn,bhn->bhp', h, Cm)
    sd = self._state_dtype()
    state = dict(h=h.astype(sd), x_last=xs.astype(sd), B_last=Bm.astype(sd))
    return self._finish(Y, xs, z), state

  def _unroll(self, inputs: Array, reset: Array, initial_state):
    f32 = jnp.float32
    dtype = inputs.dtype
    T = inputs.shape[0]
    chunk = min(self.chunk, T)
    x, pad = _pad_time(inputs, chunk)
    reset, _ = _pad_time(reset, chunk)
    x = jnp.swapaxes(x, 0, 1)  # [B, T', D]
    reset = jnp.swapaxes(reset, 0, 1)
    Bsz, Tp, _ = x.shape
    z, xs, Bm, Cm, dt, lam, theta = self._project(x)
    if pad:
      # Padded frames: no decay, no rotation, no input, nothing deferred.
      valid = (jnp.arange(Tp) < T)[None, :, None]
      dt = jnp.where(valid, dt, 0)
    dA = self._decay(dt)  # [B, T', H]
    not_reset = 1 - reset.astype(f32)
    # Share of x_t deferred to t+1 (zero across a reset and after the last
    # real frame, whose deferred share is handed to the next unroll).
    d_next = ((1 - lam) * dt * not_reset[..., None])  # [B, T', H]: weight x_{t-1} gets at t
    d_t = jnp.concatenate([d_next[:, 1:], jnp.zeros_like(d_next[:, :1])], axis=1)
    w = lam * dt + d_t
    X = (xs.astype(f32) * w[..., None]).astype(dtype)
    # Rotations: work in the frame of time 0 (B/C rotated back by the
    # cumulative angle), so the SSD is real; rotate the final state forward.
    # Cumulative angle over time as a triangular matmul: XLA's cumsum along a
    # non-minor axis of this [B, T, H, N/2] tensor hung the GPU compiler.
    inc = dt[..., None] * theta[:, :, None, :]  # [B, T', H, N/2]
    tri = jnp.tril(jnp.ones((Tp, Tp), f32))
    ang = jnp.einsum('ts,bshk->bthk', tri, inc)  # [B, T', H, N/2]
    Bt = _rotate_pairs(Bm, -ang).astype(dtype)
    Ct = _rotate_pairs(Cm, -ang).astype(dtype)
    # Initial state: previous h plus the deferred share of the previous frame.
    h0 = initial_state['h'].astype(f32)
    x_last = initial_state['x_last'].astype(f32)
    B_last = initial_state['B_last'].astype(f32)
    h0 = h0 + d_next[:, 0][..., None, None] * x_last[..., None] * B_last[:, :, None, :]
    Y, hT = ssd_chunked(X, dA, Bt, Ct, chunk, h0, reset=reset)
    # Diagonal correction: the deferred share of x_t is not yet visible at t.
    CB = jnp.einsum('bthn,bthn->bth', Cm, Bm)  # rotation cancels on the diagonal
    Y = Y - (d_t * CB)[..., None] * xs.astype(f32)
    hT = _rotate_pairs(hT, ang[:, T - 1][..., None, :])
    y = self._finish(Y, xs, z)
    y = jnp.swapaxes(y, 0, 1)[:T]
    sd = self._state_dtype()
    state = dict(h=hT.astype(sd), x_last=xs[:, T - 1].astype(sd), B_last=Bm[:, T - 1].astype(sd))
    return y, state


def gated_delta_rule_chunked(q, k, v, g, beta, chunk: int, initial_state, reset=None):
  """Gated DeltaNet (Yang et al. 2024) in chunked WY form.

  q, k: [B, T, H, K] (k assumed L2-normalized), v: [B, T, H, V], g: [B, T, H]
  log-decay (<= 0), beta: [B, T, H] in (0, 1), initial_state S: [B, H, K, V]
  (fp32), reset: optional [B, T] bool (handled by masking, see ssd_chunked).
  q/k/v may be bf16; matmuls accumulate in fp32 and the state stays fp32.
  Recurrence: S_t = exp(g_t) S_{t-1} (I - beta_t k_t k_t^T) + beta_t k_t v_t^T,
  o_t = S_t^T q_t.
  """
  b, t, h, dk = q.shape
  dv = v.shape[-1]
  c = t // chunk
  act = q.dtype
  f32 = jnp.float32
  mm = functools.partial(jnp.einsum, preferred_element_type=f32)
  if reset is None:
    reset = jnp.zeros((b, t), bool)
  g = jnp.where(reset[..., None], 0, g)
  seg = jnp.cumsum(reset.astype(jnp.int32), axis=1).reshape(b, c, chunk)[:, :, None]  # [b,c,1,l]
  rs = lambda x: x.reshape(b, c, chunk, h, *x.shape[3:]).swapaxes(2, 3)  # [b, c, h, l, ...]
  q, k, v, g, beta = rs(q), rs(k), rs(v), rs(g), rs(beta)
  g_cum = jnp.cumsum(g, axis=-1)  # [b, c, h, l]
  same = seg[..., :, None] == seg[..., None, :]  # [b, c, 1, l, s]
  seg_end = seg[..., -1:]  # [b, c, 1, 1]
  seg_start = jnp.concatenate(
      [jnp.zeros((b, 1, 1, 1), jnp.int32), seg_end[:, :-1]], axis=1)
  from_start = seg == seg_start  # [b, c, 1, l]: no reset at or before l in chunk
  to_end = seg == seg_end  # [b, c, 1, l]: no reset after l in chunk
  mask_strict = jnp.tril(jnp.ones((chunk, chunk), bool), -1)
  # Only l >= s entries are used (diff <= 0); clamp the rest so exp() can't
  # overflow to inf and leak NaNs through the masks' gradients.
  g_diff = jnp.minimum(g_cum[..., :, None] - g_cum[..., None, :], 0.0)
  decay = jnp.where(same, jnp.exp(g_diff), 0)
  k_beta = (k.astype(f32) * beta[..., None]).astype(act)
  # inv = (I + tril(diag(beta) K K^T decay, -1))^{-1}: one batched triangular
  # solve (a single cuBLAS trsm) instead of a 27-step forward substitution,
  # which showed up as hundreds of tiny kernels per layer.
  lower = jnp.where(mask_strict, mm('bchlk,bchsk->bchls', k_beta, k) * decay, 0) + jnp.eye(chunk)
  eye = jnp.broadcast_to(jnp.eye(chunk, dtype=f32), lower.shape)
  inv = jax.scipy.linalg.solve_triangular(lower, eye, lower=True, unit_diagonal=True)
  u = jnp.einsum('bchls,bchsv->bchlv', inv, v.astype(f32) * beta[..., None]).astype(act)
  exp_g_from_start = jnp.where(from_start, jnp.exp(g_cum), 0)  # [b, c, h, l]
  w = jnp.einsum('bchls,bchsk->bchlk', inv,
                 k_beta.astype(f32) * exp_g_from_start[..., None]).astype(act)
  exp_g_to_end = jnp.where(to_end, jnp.exp(g_cum[..., -1:] - g_cum), 0)
  chunk_keep = jnp.where(seg_end == seg_start, jnp.exp(g_cum[..., -1:]), 0)[..., 0]  # [b, c, h]
  causal_decay = jnp.where(jnp.tril(jnp.ones((chunk, chunk), bool)), decay, 0)

  # Python loop over the (few) chunks; see ssd_chunked for why not lax.scan.
  S = initial_state
  outs = []
  for i in range(c):
    q_i, k_i, u_i, w_i = q[:, i], k[:, i], u[:, i], w[:, i]
    S_act = S.astype(act)
    v_new = u_i.astype(f32) - mm('bhlk,bhkv->bhlv', w_i, S_act)  # [b, h, l, v] fp32
    q_dec = (q_i.astype(f32) * exp_g_from_start[:, i][..., None]).astype(act)
    o_inter = mm('bhlk,bhkv->bhlv', q_dec, S_act)
    a = mm('bhlk,bhsk->bhls', q_i, k_i) * causal_decay[:, i]
    outs.append((o_inter + mm('bhls,bhsv->bhlv', a.astype(act), v_new.astype(act))).astype(act))
    k_dec = (k_i.astype(f32) * exp_g_to_end[:, i][..., None]).astype(act)
    S = S * chunk_keep[:, i][..., None, None] + mm('bhlk,bhlv->bhkv', k_dec, v_new.astype(act))
  o = jnp.stack(outs, axis=1).swapaxes(2, 3).reshape(b, t, h, dv)
  return o, S


def _gdn_core():
  """Fused Pallas kernel on GPU (SLIPPI_GDN_PALLAS=0 disables), XLA elsewhere."""
  from slippi_ai.jax import pallas_utils
  if (pallas_utils.enabled() and os.environ.get('SLIPPI_GDN_PALLAS', '1') != '0'
      and jax.default_backend() == 'gpu'):
    from slippi_ai.jax import gdn_pallas  # pylint: disable=g-import-not-at-top
    return gdn_pallas.gated_delta_rule_chunked
  return gated_delta_rule_chunked


class GatedDeltaNet(_BatchedCore):
  """Gated DeltaNet layer (Yang, Kautz & Hatamizadeh 2024)."""

  @classmethod
  def name(cls) -> str:
    return 'gdn'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(hidden_size=128, head_dim=64, expand_v=2.0, d_conv=4, chunk=28)

  def __init__(
      self, rngs: nnx.Rngs, input_size: int, hidden_size: int,
      head_dim: int = 64, expand_v: float = 2.0, d_conv: int = 4,
      chunk: int = 28, remat: bool = False,
  ):
    del remat
    self._output_size = hidden_size
    self.head_dim = head_dim
    self.nheads = hidden_size // head_dim
    if self.nheads * head_dim != hidden_size:
      raise ValueError('hidden_size must be a multiple of head_dim')
    self.v_dim = int(expand_v * head_dim)
    self.d_conv = d_conv
    self.chunk = chunk
    qk = hidden_size
    vd = self.nheads * self.v_dim
    self.conv_dim = 2 * qk + vd
    # q, k, v, gate z, decay a, beta b
    self.in_proj = nnx.Linear(
        input_size, 2 * qk + 2 * vd + 2 * self.nheads, use_bias=False, rngs=rngs)
    self.conv_w = nnx.Param(
        jax.random.normal(rngs.params(), (d_conv, self.conv_dim)) / math.sqrt(d_conv))
    self.conv_b = nnx.Param(jnp.zeros((self.conv_dim,)))
    dt = jnp.exp(jax.random.uniform(rngs.params(), (self.nheads,))
                 * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
    self.dt_bias = nnx.Param(dt + jnp.log(-jnp.expm1(-dt)))
    self.A_log = nnx.Param(jnp.log(jax.random.uniform(rngs.params(), (self.nheads,), minval=1, maxval=16)))
    self.norm = nnx.RMSNorm(vd, rngs=rngs)
    self.out_proj = nnx.Linear(vd, hidden_size, use_bias=False, rngs=rngs)

  @property
  def output_size(self) -> int:
    return self._output_size

  def _state_dtype(self):
    return jax_utils.module_dtype(self)

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    del rngs
    shape = (batch_size,) if isinstance(batch_size, int) else tuple(batch_size)
    dt = self._state_dtype()
    return (
        jnp.zeros(shape + (self.nheads, self.head_dim, self.v_dim), dt),
        jnp.zeros(shape + (self.d_conv - 1, self.conv_dim), dt),
    )

  def _split(self, x: Array):
    qk = self.nheads * self.head_dim
    vd = self.nheads * self.v_dim
    parts = jnp.split(self.in_proj(x), [2 * qk + vd, 2 * qk + 2 * vd, 2 * qk + 2 * vd + self.nheads], axis=-1)
    qkv, z, a_raw, b_raw = parts
    return qkv, z, a_raw, b_raw

  def _heads(self, qkv: Array):
    qk = self.nheads * self.head_dim
    q, k, v = jnp.split(qkv, [qk, 2 * qk], axis=-1)
    hd = lambda x, d: x.reshape(x.shape[:-1] + (self.nheads, d))
    q, k, v = hd(q, self.head_dim), hd(k, self.head_dim), hd(v, self.v_dim)
    # Normalize in fp32, but hand back the activation dtype: the per-frame head
    # tensors are the bulk of the learner's memory. S accumulates in fp32.
    def norm(x):
      x32 = x.astype(jnp.float32)
      return (x32 / jnp.maximum(jnp.linalg.norm(x32, axis=-1, keepdims=True), 1e-6)).astype(x.dtype)
    return norm(q), norm(k), v

  def _gates(self, a_raw: Array, b_raw: Array):
    dt = jax.nn.softplus(a_raw.astype(jnp.float32) + self.dt_bias[...])
    g = -dt * jnp.exp(self.A_log[...])  # log decay
    beta = jax.nn.sigmoid(b_raw.astype(jnp.float32))
    return g, beta

  def _finish(self, o: Array, z: Array) -> Array:
    o = o.reshape(o.shape[:-2] + (self.nheads * self.v_dim,)).astype(z.dtype)
    return self.out_proj(self.norm(o * jax.nn.silu(z)))

  def _step(self, inputs: Array, prev_state):
    S, conv_state = prev_state
    dtype = inputs.dtype
    qkv, z, a_raw, b_raw = self._split(inputs)
    window = jnp.concatenate([conv_state.astype(dtype), qkv[:, None]], axis=1)
    qkv = jax.nn.silu(jnp.einsum('bkc,kc->bc', window, self.conv_w[...].astype(dtype))
                      + self.conv_b[...].astype(dtype))
    q, k, v = self._heads(qkv)
    g, beta = self._gates(a_raw, b_raw)
    q, k, v = (x.astype(jnp.float32) for x in (q, k, v))
    S = S.astype(jnp.float32) * jnp.exp(g)[..., None, None]
    kS = jnp.einsum('bhk,bhkv->bhv', k, S)
    S = S + jnp.einsum('bhk,bhv->bhkv', k, beta[..., None] * (v - kS))
    o = jnp.einsum('bhk,bhkv->bhv', q, S)
    sd = self._state_dtype()
    return self._finish(o, z), (S.astype(sd), window[:, 1:].astype(sd))

  def _unroll(self, inputs: Array, reset: Array, initial_state):
    S, conv_state = initial_state
    dtype = inputs.dtype
    T = inputs.shape[0]
    chunk = min(self.chunk, T)
    x, pad = _pad_time(inputs, chunk)
    reset, _ = _pad_time(reset, chunk)
    x = jnp.swapaxes(x, 0, 1)
    reset = jnp.swapaxes(reset, 0, 1)
    B, Tp, _ = x.shape
    qkv, z, a_raw, b_raw = self._split(x)
    seg = jnp.cumsum(reset.astype(jnp.int32), axis=1)
    qkv_pad = jnp.concatenate([conv_state.astype(dtype), qkv], axis=1)
    seg_pad = jnp.concatenate([jnp.zeros((B, self.d_conv - 1), jnp.int32), seg], axis=1)
    w = self.conv_w[...].astype(dtype)
    conv = self.conv_b[...].astype(dtype)
    for kk in range(self.d_conv):
      same = (seg_pad[:, kk:kk + Tp] == seg)[..., None]
      conv = conv + jnp.where(same, qkv_pad[:, kk:kk + Tp], 0) * w[kk]
    qkv = jax.nn.silu(conv)
    new_conv_state = _conv_carry(qkv_pad, seg_pad, seg, T, self.d_conv)
    q, k, v = self._heads(qkv)
    g, beta = self._gates(a_raw, b_raw)
    # Padded frames: beta=0 and g=0 leave the state untouched.
    if pad:
      valid = (jnp.arange(Tp) < T)[None, :, None]
      beta = jnp.where(valid, beta, 0)
      g = jnp.where(valid, g, 0)
    o, S = _gdn_core()(
        q, k, v, g, beta, chunk, S.astype(jnp.float32), reset=reset)
    y = jnp.swapaxes(self._finish(o, z), 0, 1)[:T]
    sd = self._state_dtype()
    return y, (S.astype(sd), new_conv_state.astype(sd))


# ---------------------------------------------------------------------------
# Gated Delta Rule-2 memories: Gated DeltaNet-2 (arXiv 2605.22791) and Gated
# Slot Attention-2 (arXiv 2610.02816). Both are built on one recurrence over a
# state S in R^{K x V} with a channel-wise decay, an erase direction e_t and a
# write target z_t (see gdr2_pallas for the fused kernels and their backward).

def gated_delta_rule2_scan(x, k, e, z, g, initial_state, reset=None,
                           value_read: bool = False):
  """Frame-by-frame reference for gdr2_pallas.gated_delta_rule2 (same contract).

  S_t = (I - k_t e_t^T) Diag(exp(g_t)) S_{t-1} + k_t z_t^T, with S zeroed at a
  reset frame before the update. Reads o_t = S_t^T x_t (x in R^K) by default, or
  h_t = S_t x_t (x in R^V) when value_read. k, e, g: [B, T, H, K]; z: [B, T, H, V];
  initial_state: [B, H, K, V]. A scan over time: correct everywhere, but only
  meant for tests, CPU and short unrolls (its backward stores every state).
  """
  f32 = jnp.float32
  B, T = k.shape[:2]
  if reset is None:
    reset = jnp.zeros((B, T), bool)
  tm = lambda a: jnp.swapaxes(a, 0, 1)

  def body(S, inp):
    x_t, k_t, e_t, z_t, g_t, r_t = inp
    a = jnp.where(r_t[:, None, None], 0.0, jnp.exp(g_t.astype(f32)))
    S = S * a[..., None]
    u = z_t.astype(f32) - jnp.einsum('bhkv,bhk->bhv', S, e_t.astype(f32))
    S = S + k_t.astype(f32)[..., None] * u[..., None, :]
    if value_read:
      y = jnp.einsum('bhkv,bhv->bhk', S, x_t.astype(f32))
    else:
      y = jnp.einsum('bhkv,bhk->bhv', S, x_t.astype(f32))
    return S, y

  S, y = jax.lax.scan(
      body, initial_state.astype(f32),
      (tm(x), tm(k), tm(e), tm(z), tm(g), tm(reset)))
  return tm(y).astype(k.dtype if value_read else x.dtype), S


def _gdr2_core():
  """Fused Pallas kernels on GPU (SLIPPI_GDR2_PALLAS=0 disables), scan elsewhere."""
  from slippi_ai.jax import pallas_utils
  if (pallas_utils.enabled() and os.environ.get('SLIPPI_GDR2_PALLAS', '1') != '0'
      and jax.default_backend() == 'gpu'):
    from slippi_ai.jax import gdr2_pallas  # pylint: disable=g-import-not-at-top
    return gdr2_pallas.gated_delta_rule2
  return gated_delta_rule2_scan


def _gdr2_step(S, x, k, e, z, g, value_read: bool = False):
  """One frame of the recurrence above. S: [B, H, K, V] fp32; vectors [B, H, *]."""
  S = S * jnp.exp(g)[..., None]
  u = z - jnp.einsum('bhkv,bhk->bhv', S, e)
  S = S + k[..., None] * u[..., None, :]
  if value_read:
    return jnp.einsum('bhkv,bhv->bhk', S, x), S
  return jnp.einsum('bhkv,bhk->bhv', S, x), S


def _xavier(gain: float = 2 ** -2.5):
  """Xavier-uniform with the small gain both papers use for every projection."""
  return jax.nn.initializers.variance_scaling(gain ** 2, 'fan_avg', 'uniform')


def _l2_normalize(x: Array) -> Array:
  # Normalize in fp32 but hand back the activation dtype (see GatedDeltaNet._heads).
  x32 = x.astype(jnp.float32)
  return (x32 / jnp.maximum(jnp.linalg.norm(x32, axis=-1, keepdims=True), 1e-6)).astype(x.dtype)


def _log_decay(raw: Array, dt_bias: Array, A_log: Array, nheads: int) -> Array:
  """g = -exp(A_log)[head] * softplus(raw + dt_bias) in fp32; [..., H, K]."""
  f32 = jnp.float32
  dt = jax.nn.softplus(raw.astype(f32) + dt_bias.astype(f32))
  dt = dt.reshape(dt.shape[:-1] + (nheads, -1))
  return -dt * jnp.exp(A_log.astype(f32))[:, None]


def _decay_params(rngs: nnx.Rngs, nheads: int, channels: int):
  """(dt_bias per channel, A_log per head), initialized as in Gated DeltaNet-2."""
  dt = jnp.exp(jax.random.uniform(rngs.params(), (channels,))
               * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
  dt_bias = nnx.Param(dt + jnp.log(-jnp.expm1(-dt)))
  A_log = nnx.Param(jnp.log(jax.random.uniform(rngs.params(), (nheads,), minval=1, maxval=16)))
  return dt_bias, A_log


def _short_conv_unroll(pre: Array, conv_state: Array, reset: Array,
                       w: Array, bias: Array, d_conv: int):
  """Depthwise causal conv + SiLU over [B, T, C] that never looks across a reset.

  Returns the activations and the window to carry (pre-activation inputs).
  """
  B, T, _ = pre.shape
  seg = jnp.cumsum(reset.astype(jnp.int32), axis=1)
  pad = jnp.concatenate([conv_state.astype(pre.dtype), pre], axis=1)
  seg_pad = jnp.concatenate([jnp.zeros((B, d_conv - 1), jnp.int32), seg], axis=1)
  acc = bias
  for kk in range(d_conv):
    same = (seg_pad[:, kk:kk + T] == seg)[..., None]
    acc = acc + jnp.where(same, pad[:, kk:kk + T], 0) * w[kk]
  return jax.nn.silu(acc), _conv_carry(pad, seg_pad, seg, T, d_conv)


def _rms_gate(o: Array, weight: Array, gate: Array, eps: float = 1e-5) -> Array:
  """Per-head RMS norm of o [..., H, V], scaled by weight [V] and an output gate."""
  o32 = o.astype(jnp.float32)
  o32 = o32 * jax.lax.rsqrt(jnp.mean(jnp.square(o32), axis=-1, keepdims=True) + eps)
  return o32.astype(gate.dtype) * weight.astype(gate.dtype) * gate


class GatedDeltaNet2(_BatchedCore):
  """Gated DeltaNet-2 layer (Hatamizadeh, Choi & Kautz 2026, arXiv 2605.22791).

    S_t = (I - k_t (b_t * k_t)^T) Diag(alpha_t) S_{t-1} + k_t (w_t * v_t)^T
    o_t = S_t^T q_t

  Gated DeltaNet's scalar decay and scalar beta become a channel-wise decay
  alpha_t and erase gate b_t on the key axis and a channel-wise write gate w_t
  on the value axis. Block design follows the paper: q/k/v through a short
  causal conv and SiLU (q, k L2-normalized), a low-rank decay branch, and a
  per-head RMS norm with a SiLU output gate before the output projection.
  """

  @classmethod
  def name(cls) -> str:
    return 'gdn2'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(hidden_size=128, head_dim=64, expand_v=2.0, d_conv=4)

  def __init__(
      self, rngs: nnx.Rngs, input_size: int, hidden_size: int,
      head_dim: int = 64, expand_v: float = 2.0, d_conv: int = 4,
      neg_eigval: bool = False, remat: bool = False,
  ):
    del remat
    self._output_size = hidden_size
    self.head_dim = head_dim
    self.nheads = hidden_size // head_dim
    if self.nheads * head_dim != hidden_size:
      raise ValueError('hidden_size must be a multiple of head_dim')
    self.v_dim = int(expand_v * head_dim)
    self.d_conv = d_conv
    self.neg_eigval = neg_eigval
    qk = hidden_size
    vd = self.nheads * self.v_dim
    rank = self.v_dim  # low-rank decay and output-gate branches
    self.conv_dim = 2 * qk + vd
    # in_proj: [q, k, v | erase b | write w | decay (low rank) | output gate (low rank)]
    self.splits = (self.conv_dim, self.conv_dim + qk, self.conv_dim + qk + vd,
                   self.conv_dim + qk + vd + rank)
    init = _xavier()
    self.in_proj = nnx.Linear(
        input_size, self.conv_dim + qk + vd + 2 * rank, use_bias=False,
        kernel_init=init, rngs=rngs)
    self.decay_up = nnx.Linear(rank, qk, use_bias=False, kernel_init=init, rngs=rngs)
    self.gate_up = nnx.Linear(rank, vd, kernel_init=init, rngs=rngs)
    self.conv_w = nnx.Param(
        jax.random.normal(rngs.params(), (d_conv, self.conv_dim)) / math.sqrt(d_conv))
    self.conv_b = nnx.Param(jnp.zeros((self.conv_dim,)))
    self.dt_bias, self.A_log = _decay_params(rngs, self.nheads, qk)
    self.norm_w = nnx.Param(jnp.ones((self.v_dim,)))
    self.out_proj = nnx.Linear(vd, hidden_size, use_bias=False, kernel_init=init, rngs=rngs)

  @property
  def output_size(self) -> int:
    return self._output_size

  def _state_dtype(self):
    return jax_utils.module_dtype(self)

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    del rngs
    shape = (batch_size,) if isinstance(batch_size, int) else tuple(batch_size)
    dt = self._state_dtype()
    return (
        jnp.zeros(shape + (self.nheads, self.head_dim, self.v_dim), dt),
        jnp.zeros(shape + (self.d_conv - 1, self.conv_dim), dt),
    )

  def _heads(self, qkv: Array):
    qk = self.nheads * self.head_dim
    q, k, v = jnp.split(qkv, [qk, 2 * qk], axis=-1)
    hd = lambda x, d: x.reshape(x.shape[:-1] + (self.nheads, d))
    return (_l2_normalize(hd(q, self.head_dim)), _l2_normalize(hd(k, self.head_dim)),
            hd(v, self.v_dim))

  def _gates(self, b_raw: Array, w_raw: Array, f_lo: Array):
    f32 = jnp.float32
    g = _log_decay(self.decay_up(f_lo), self.dt_bias[...], self.A_log[...], self.nheads)
    hd = lambda x, d: x.reshape(x.shape[:-1] + (self.nheads, d))
    b = hd(jax.nn.sigmoid(b_raw.astype(f32)), self.head_dim)
    if self.neg_eigval:
      b = 2 * b
    w = hd(jax.nn.sigmoid(w_raw.astype(f32)), self.v_dim)
    return g, b, w

  def _finish(self, o: Array, gate_lo: Array) -> Array:
    gate = jax.nn.silu(self.gate_up(gate_lo)).reshape(o.shape)
    y = _rms_gate(o, self.norm_w[...], gate)
    return self.out_proj(y.reshape(y.shape[:-2] + (self.nheads * self.v_dim,)))

  def _step(self, inputs: Array, prev_state):
    S, conv_state = prev_state
    dtype = inputs.dtype
    f32 = jnp.float32
    qkv, b_raw, w_raw, f_lo, gate_lo = jnp.split(self.in_proj(inputs), self.splits, axis=-1)
    window = jnp.concatenate([conv_state.astype(dtype), qkv[:, None]], axis=1)
    qkv = jax.nn.silu(jnp.einsum('bkc,kc->bc', window, self.conv_w[...].astype(dtype))
                      + self.conv_b[...].astype(dtype))
    q, k, v = (x.astype(f32) for x in self._heads(qkv))
    g, b, w = self._gates(b_raw, w_raw, f_lo)
    o, S = _gdr2_step(S.astype(f32), q, k, b * k, w * v, g)
    sd = self._state_dtype()
    return self._finish(o.astype(dtype), gate_lo), (S.astype(sd), window[:, 1:].astype(sd))

  def _unroll(self, inputs: Array, reset: Array, initial_state):
    S, conv_state = initial_state
    dtype = inputs.dtype
    f32 = jnp.float32
    x = jnp.swapaxes(inputs, 0, 1)
    reset = jnp.swapaxes(reset, 0, 1)
    qkv, b_raw, w_raw, f_lo, gate_lo = jnp.split(self.in_proj(x), self.splits, axis=-1)
    qkv, new_conv_state = _short_conv_unroll(
        qkv, conv_state, reset, self.conv_w[...].astype(dtype),
        self.conv_b[...].astype(dtype), self.d_conv)
    q, k, v = self._heads(qkv)
    g, b, w = self._gates(b_raw, w_raw, f_lo)
    e = (b * k.astype(f32)).astype(dtype)
    z = (w * v.astype(f32)).astype(dtype)
    o, S = _gdr2_core()(q, k, e, z, g, S.astype(f32), reset=reset)
    y = jnp.swapaxes(self._finish(o, gate_lo), 0, 1)
    sd = self._state_dtype()
    return y, (S.astype(sd), new_conv_state.astype(sd))


class GatedSlotAttention2(_BatchedCore):
  """Gated Slot Attention-2 layer (Li et al. 2026, arXiv 2610.02816).

  Two Gated Delta Rule-2 memories per head share a slot vector s_t in R^M (the
  paper's w_t). In this file's [key axis, value axis] state orientation:

    S1 in R^{M x Dk}:  S1_t = (I - s (b1 * s)^T) Diag(a1) S1_{t-1} + s (c1 * k)^T
    S2 in R^{M x Dv}:  S2_t = (I - s (b2 * s)^T) Diag(a2) S2_{t-1} + s (c2 * v)^T
    h_t = silu(S1_t q_t / sqrt(Dk)),    o_t = S2_t^T h_t

  S1 is the paper's Gated Oja Rule-2 memory (it corrects the key stored for a
  slot and is read from the key side, giving slot activations); S2 is its Gated
  Delta Rule-2 memory, transposed. Decay and erase gates are slot-wise, write
  gates act on the key (c1) and value (c2) channels. The paper does not say
  where its 1/sqrt(d) scale goes; it is applied to the query here, which is
  where the reference Gated DeltaNet-2 kernels apply theirs.
  """

  @classmethod
  def name(cls) -> str:
    return 'gsa2'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(hidden_size=128, head_dim=64, expand_v=2.0, slots=64, d_conv=4)

  def __init__(
      self, rngs: nnx.Rngs, input_size: int, hidden_size: int,
      head_dim: int = 64, expand_v: float = 2.0, slots: int = 64,
      d_conv: int = 4, remat: bool = False,
  ):
    del remat
    self._output_size = hidden_size
    self.head_dim = head_dim
    self.nheads = hidden_size // head_dim
    if self.nheads * head_dim != hidden_size:
      raise ValueError('hidden_size must be a multiple of head_dim')
    self.v_dim = int(expand_v * head_dim)
    self.slots = slots
    self.d_conv = d_conv
    qk = hidden_size
    vd = self.nheads * self.v_dim
    sd = self.nheads * slots
    rank = self.v_dim
    self.qkv_dim = 2 * qk + vd
    self.conv_dim = self.qkv_dim + sd
    # in_proj: [q, k, v | slot (low rank) | erase b1, b2 | write c1 (keys), c2 (values)
    #           | decay 1, decay 2 (low rank) | output gate (low rank)]
    sizes = [self.qkv_dim, rank, sd, sd, qk, vd, rank, rank, rank]
    self.splits = tuple(sum(sizes[:i + 1]) for i in range(len(sizes) - 1))
    init = _xavier()
    self.in_proj = nnx.Linear(
        input_size, sum(sizes), use_bias=False, kernel_init=init, rngs=rngs)
    self.slot_up = nnx.Linear(rank, sd, use_bias=False, kernel_init=init, rngs=rngs)
    self.decay1_up = nnx.Linear(rank, sd, use_bias=False, kernel_init=init, rngs=rngs)
    self.decay2_up = nnx.Linear(rank, sd, use_bias=False, kernel_init=init, rngs=rngs)
    self.gate_up = nnx.Linear(rank, vd, kernel_init=init, rngs=rngs)
    self.conv_w = nnx.Param(
        jax.random.normal(rngs.params(), (d_conv, self.conv_dim)) / math.sqrt(d_conv))
    self.conv_b = nnx.Param(jnp.zeros((self.conv_dim,)))
    self.dt_bias1, self.A_log1 = _decay_params(rngs, self.nheads, sd)
    self.dt_bias2, self.A_log2 = _decay_params(rngs, self.nheads, sd)
    self.norm_w = nnx.Param(jnp.ones((self.v_dim,)))
    self.out_proj = nnx.Linear(vd, hidden_size, use_bias=False, kernel_init=init, rngs=rngs)

  @property
  def output_size(self) -> int:
    return self._output_size

  def _state_dtype(self):
    return jax_utils.module_dtype(self)

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    del rngs
    shape = (batch_size,) if isinstance(batch_size, int) else tuple(batch_size)
    dt = self._state_dtype()
    return (
        jnp.zeros(shape + (self.nheads, self.slots, self.head_dim), dt),
        jnp.zeros(shape + (self.nheads, self.slots, self.v_dim), dt),
        jnp.zeros(shape + (self.d_conv - 1, self.conv_dim), dt),
    )

  def _pre_conv(self, x: Array):
    qkv, slot_lo, b1, b2, c1, c2, f1_lo, f2_lo, gate_lo = jnp.split(
        self.in_proj(x), self.splits, axis=-1)
    pre = jnp.concatenate([qkv, self.slot_up(slot_lo)], axis=-1)
    return pre, (b1, b2, c1, c2, f1_lo, f2_lo), gate_lo

  def _heads(self, conv: Array):
    qk = self.nheads * self.head_dim
    q, k, v, s = jnp.split(conv, [qk, 2 * qk, self.qkv_dim], axis=-1)
    hd = lambda x, d: x.reshape(x.shape[:-1] + (self.nheads, d))
    return (_l2_normalize(hd(q, self.head_dim)), _l2_normalize(hd(k, self.head_dim)),
            hd(v, self.v_dim), _l2_normalize(hd(s, self.slots)))

  def _gates(self, raw):
    b1, b2, c1, c2, f1_lo, f2_lo = raw
    f32 = jnp.float32
    sig = lambda x, d: jax.nn.sigmoid(x.astype(f32)).reshape(x.shape[:-1] + (self.nheads, d))
    g1 = _log_decay(self.decay1_up(f1_lo), self.dt_bias1[...], self.A_log1[...], self.nheads)
    g2 = _log_decay(self.decay2_up(f2_lo), self.dt_bias2[...], self.A_log2[...], self.nheads)
    return (g1, g2, sig(b1, self.slots), sig(b2, self.slots),
            sig(c1, self.head_dim), sig(c2, self.v_dim))

  def _finish(self, o: Array, gate_lo: Array) -> Array:
    gate = jax.nn.sigmoid(self.gate_up(gate_lo)).reshape(o.shape)
    y = _rms_gate(o, self.norm_w[...], gate)
    return self.out_proj(y.reshape(y.shape[:-2] + (self.nheads * self.v_dim,)))

  def _step(self, inputs: Array, prev_state):
    S1, S2, conv_state = prev_state
    dtype = inputs.dtype
    f32 = jnp.float32
    pre, raw, gate_lo = self._pre_conv(inputs)
    window = jnp.concatenate([conv_state.astype(dtype), pre[:, None]], axis=1)
    conv = jax.nn.silu(jnp.einsum('bkc,kc->bc', window, self.conv_w[...].astype(dtype))
                       + self.conv_b[...].astype(dtype))
    q, k, v, s = (x.astype(f32) for x in self._heads(conv))
    g1, g2, b1, b2, c1, c2 = self._gates(raw)
    h, S1 = _gdr2_step(S1.astype(f32), q * self.head_dim ** -0.5, s, b1 * s, c1 * k, g1,
                       value_read=True)
    o, S2 = _gdr2_step(S2.astype(f32), jax.nn.silu(h), s, b2 * s, c2 * v, g2)
    sd = self._state_dtype()
    return self._finish(o.astype(dtype), gate_lo), (
        S1.astype(sd), S2.astype(sd), window[:, 1:].astype(sd))

  def _unroll(self, inputs: Array, reset: Array, initial_state):
    S1, S2, conv_state = initial_state
    dtype = inputs.dtype
    f32 = jnp.float32
    x = jnp.swapaxes(inputs, 0, 1)
    reset = jnp.swapaxes(reset, 0, 1)
    pre, raw, gate_lo = self._pre_conv(x)
    conv, new_conv_state = _short_conv_unroll(
        pre, conv_state, reset, self.conv_w[...].astype(dtype),
        self.conv_b[...].astype(dtype), self.d_conv)
    q, k, v, s = self._heads(conv)
    g1, g2, b1, b2, c1, c2 = self._gates(raw)
    s32 = s.astype(f32)
    cast = lambda a: a.astype(dtype)
    core = _gdr2_core()
    p = cast(q.astype(f32) * self.head_dim ** -0.5)
    h, S1 = core(p, s, cast(b1 * s32), cast(c1 * k.astype(f32)), g1,
                 S1.astype(f32), reset=reset, value_read=True)
    o, S2 = core(jax.nn.silu(h), s, cast(b2 * s32), cast(c2 * v.astype(f32)), g2,
                 S2.astype(f32), reset=reset)
    y = jnp.swapaxes(self._finish(o, gate_lo), 0, 1)
    sd = self._state_dtype()
    return y, (S1.astype(sd), S2.astype(sd), new_conv_state.astype(sd))


def _rope(x: Array, pos: Array) -> Array:
  """Rotary embedding. x: [..., T, H, D] (D even), pos: [..., T]."""
  d = x.shape[-1]
  inv_freq = 1.0 / (10000 ** (jnp.arange(0, d, 2, dtype=jnp.float32) / d))
  ang = pos[..., None].astype(jnp.float32) * inv_freq  # [..., T, D/2]
  ang = ang[..., None, :]  # heads axis
  cos, sin = jnp.cos(ang).astype(x.dtype), jnp.sin(ang).astype(x.dtype)
  x1, x2 = x[..., 0::2], x[..., 1::2]
  out = jnp.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
  return out.reshape(x.shape)


class WindowAttention(_BatchedCore):
  """Causal multi-head attention over a sliding window of recent frames.

  The recurrent state is a KV cache of the last `window` frames (plus their
  episode segment ids and positions), so the actor can step frame by frame.
  Keys from before the most recent reset are masked out.
  """

  @classmethod
  def name(cls) -> str:
    return 'attn'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(hidden_size=128, num_heads=2, window=84)

  def __init__(
      self, rngs: nnx.Rngs, input_size: int, hidden_size: int,
      num_heads: int = 2, window: int = 84, remat: bool = False,
  ):
    del remat
    self._output_size = hidden_size
    self.num_heads = num_heads
    self.head_dim = hidden_size // num_heads
    if self.head_dim * num_heads != hidden_size or self.head_dim % 2:
      raise ValueError('hidden_size must be num_heads * even head_dim')
    self.window = window
    self.norm = nnx.LayerNorm(input_size, rngs=rngs)
    self.qkv = nnx.Linear(input_size, 3 * hidden_size, use_bias=False, rngs=rngs)
    self.out_proj = nnx.Linear(hidden_size, hidden_size, use_bias=False, rngs=rngs)

  @property
  def output_size(self) -> int:
    return self._output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    del rngs
    shape = (batch_size,) if isinstance(batch_size, int) else tuple(batch_size)
    W, H, D = self.window, self.num_heads, self.head_dim
    dt = jax_utils.module_dtype(self)  # state is carried in the module dtype
    return dict(
        k=jnp.zeros(shape + (W, H, D), dt),
        v=jnp.zeros(shape + (W, H, D), dt),
        # segment id per cached frame; -1 marks an empty slot.
        seg=jnp.full(shape + (W,), -1, jnp.int32),
        pos=jnp.zeros(shape + (W,), jnp.int32),
        # segment id and position of the most recent frame.
        cur_seg=jnp.zeros(shape, jnp.int32),
        cur_pos=jnp.zeros(shape, jnp.int32),
    )

  def _qkv(self, x: Array):
    h = self.qkv(self.norm(x))
    q, k, v = jnp.split(h, 3, axis=-1)
    split = lambda a: a.reshape(a.shape[:-1] + (self.num_heads, self.head_dim))
    return split(q), split(k), split(v)

  def _attend(self, q, k, v, mask):
    """q: [B, Tq, H, D], k/v: [B, Tk, H, D], mask: [B, Tq, Tk] -> [B, Tq, H*D]."""
    scale = 1.0 / math.sqrt(self.head_dim)
    logits = jnp.einsum('bqhd,bkhd->bhqk', q, k).astype(jnp.float32) * scale
    logits = jnp.where(mask[:, None], logits, -1e30)
    probs = jax.nn.softmax(logits, axis=-1).astype(q.dtype)
    out = jnp.einsum('bhqk,bkhd->bqhd', probs, v)
    return out.reshape(out.shape[:-2] + (self.num_heads * self.head_dim,))

  def _unroll(self, inputs: Array, reset: Array, initial_state):
    st = initial_state
    dtype = inputs.dtype
    x = jnp.swapaxes(inputs, 0, 1)  # [B, T, D]
    reset = jnp.swapaxes(reset, 0, 1)
    B, T, _ = x.shape
    W = self.window
    # Segment ids continue from the cached state; a reset starts a new segment.
    seg = st['cur_seg'][:, None] + jnp.cumsum(reset.astype(jnp.int32), axis=1)
    pos = st['cur_pos'][:, None] + jnp.arange(1, T + 1)[None]
    q, k, v = self._qkv(x)
    k_all = jnp.concatenate([st['k'].astype(dtype), k], axis=1)
    v_all = jnp.concatenate([st['v'].astype(dtype), v], axis=1)
    seg_all = jnp.concatenate([st['seg'], seg], axis=1)
    pos_all = jnp.concatenate([st['pos'], pos], axis=1)
    # key j visible to query i iff same segment, not in the future, within window.
    dist = pos[:, :, None] - pos_all[:, None, :]
    mask = (seg_all[:, None, :] == seg[:, :, None]) & (dist >= 0) & (dist < W)
    out = self._attend(_rope(q, pos), _rope(k_all, pos_all), v_all, mask)
    y = jnp.swapaxes(self.out_proj(out), 0, 1)
    # Canonicalize the carried cache so it equals what frame-by-frame stepping
    # with a fresh state at each reset would produce: drop entries from older
    # episodes, renumber the segment to 0, and (only if a reset happened in
    # this call) restart positions at 1 from the reset frame.
    final_seg = seg[:, -1:]
    keep = seg_all == final_seg  # [B, W+T]
    any_reset = jnp.any(reset, axis=1, keepdims=True)
    first_pos = jnp.min(jnp.where(keep, pos_all, jnp.iinfo(jnp.int32).max), axis=1, keepdims=True)
    pos_canon = jnp.where(any_reset, pos_all - first_pos + 1, pos_all)
    pos_canon = jnp.where(keep, pos_canon, 0)
    k_keep = jnp.where(keep[..., None, None], k_all, 0)
    v_keep = jnp.where(keep[..., None, None], v_all, 0)
    new_state = dict(
        k=k_keep[:, -W:].astype(st['k'].dtype), v=v_keep[:, -W:].astype(st['v'].dtype),
        seg=jnp.where(keep, 0, -1)[:, -W:], pos=pos_canon[:, -W:],
        cur_seg=jnp.zeros_like(seg[:, -1]), cur_pos=pos_canon[:, -1])
    return y, new_state

  def _step(self, inputs: Array, prev_state):
    y, new_state = self.unroll(
        inputs[None], jnp.zeros((1,) + inputs.shape[:1], bool), prev_state)
    return y[0], new_state


class MemoryAttention(_BatchedCore):
  """Attention over a match-long cache of strided memory tokens.

  Every `stride`-th frame of an episode (counting from its first frame) is a
  memory token; the recurrent state holds the K/V of the most recent `slots`
  tokens of the current episode (Transformer-XL style: cached entries are
  constants for the gradient, so the token writer is trained only by reads
  within the same unroll).  Each frame attends to the tokens at or before it
  plus to itself, so the softmax is never empty.  At stride 30 and 480 slots the
  cache spans 4 minutes at 60 Hz for about 2 MB per env per layer (bf16).
  """

  @classmethod
  def name(cls) -> str:
    return 'memattn'

  @classmethod
  def default_config(cls) -> dict[str, tp.Any]:
    return dict(hidden_size=128, num_heads=2, stride=30, slots=480)

  def __init__(
      self, rngs: nnx.Rngs, input_size: int, hidden_size: int,
      num_heads: int = 2, stride: int = 30, slots: int = 480,
      remat: bool = False,
  ):
    del remat
    self._output_size = hidden_size
    self.num_heads = num_heads
    self.head_dim = hidden_size // num_heads
    if self.head_dim * num_heads != hidden_size or self.head_dim % 2:
      raise ValueError('hidden_size must be num_heads * even head_dim')
    self.stride = stride
    self.slots = slots
    self.norm = nnx.LayerNorm(input_size, rngs=rngs)
    self.qkv = nnx.Linear(input_size, 3 * hidden_size, use_bias=False, rngs=rngs)
    self.out_proj = nnx.Linear(hidden_size, hidden_size, use_bias=False, rngs=rngs)

  @property
  def output_size(self) -> int:
    return self._output_size

  def initial_state(self, batch_size: Shape, rngs: nnx.Rngs):
    del rngs
    shape = (batch_size,) if isinstance(batch_size, int) else tuple(batch_size)
    M, H, D = self.slots, self.num_heads, self.head_dim
    dt = jax_utils.module_dtype(self)
    return dict(
        k=jnp.zeros(shape + (M, H, D), dt),
        v=jnp.zeros(shape + (M, H, D), dt),
        seg=jnp.full(shape + (M,), -1, jnp.int32),  # -1 marks an empty slot
        pos=jnp.zeros(shape + (M,), jnp.int32),
        cur_seg=jnp.zeros(shape, jnp.int32),
        # position (1-based, within the episode) of the most recent frame.
        cur_pos=jnp.zeros(shape, jnp.int32),
    )

  _qkv = WindowAttention._qkv
  _attend = WindowAttention._attend

  def _unroll(self, inputs: Array, reset: Array, initial_state):
    st = initial_state
    dtype = inputs.dtype
    x = jnp.swapaxes(inputs, 0, 1)  # [B, T, D]
    reset = jnp.swapaxes(reset, 0, 1)
    B, T, _ = x.shape
    M = self.slots
    t_idx = jnp.arange(T)[None]
    last_reset = jax.lax.cummax(jnp.where(reset, t_idx, -1), axis=1)
    pos = jnp.where(last_reset >= 0, t_idx - last_reset + 1,
                    st['cur_pos'][:, None] + t_idx + 1)  # [B, T], 1-based
    seg = st['cur_seg'][:, None] + jnp.cumsum(reset.astype(jnp.int32), axis=1)
    is_mem = (pos - 1) % self.stride == 0
    q, k, v = self._qkv(x)
    k_all = jnp.concatenate([st['k'].astype(dtype), k], axis=1)
    v_all = jnp.concatenate([st['v'].astype(dtype), v], axis=1)
    seg_all = jnp.concatenate([st['seg'], seg], axis=1)
    pos_all = jnp.concatenate([st['pos'], pos], axis=1)
    mem_all = jnp.concatenate([jnp.ones((B, M), bool), is_mem], axis=1)
    same = seg_all[:, None, :] == seg[:, :, None]
    causal = pos_all[:, None, :] <= pos[:, :, None]
    self_key = jnp.concatenate(
        [jnp.zeros((T, M), bool), jnp.eye(T, dtype=bool)], axis=1)[None]
    mask = same & ((causal & mem_all[:, None, :]) | self_key)
    out = self._attend(_rope(q, pos), _rope(k_all, pos_all), v_all, mask)
    y = jnp.swapaxes(self.out_proj(out), 0, 1)
    # New cache: the most recent M memory tokens of the final segment, most
    # recent first (a canonical order, so chunked and stepped states agree).
    keep = (seg_all == seg[:, -1:]) & mem_all
    order = jnp.argsort(-jnp.where(keep, pos_all, -1), axis=1)[:, :M]
    def take(a):
      idx = order.reshape(order.shape + (1,) * (a.ndim - 2))
      return jnp.take_along_axis(a, idx, axis=1)
    kept = take(keep)
    k_new = jnp.where(kept[..., None, None], take(k_all), 0)
    v_new = jnp.where(kept[..., None, None], take(v_all), 0)
    new_state = dict(
        k=k_new.astype(st['k'].dtype), v=v_new.astype(st['v'].dtype),
        seg=jnp.where(kept, 0, -1), pos=jnp.where(kept, take(pos_all), 0),
        cur_seg=jnp.zeros_like(seg[:, -1]), cur_pos=pos[:, -1])
    return y, new_state

  def _step(self, inputs: Array, prev_state):
    y, new_state = self.unroll(
        inputs[None], jnp.zeros((1,) + inputs.shape[:1], bool), prev_state)
    return y[0], new_state


# Factory functions for network construction

_simple_networks: list[type[BuildableNetwork[Array, Array]]] = [
    MLP, LSTM, GRU, TransformerLike, Mamba2, Mamba3, GatedDeltaNet,
    GatedDeltaNet2, GatedSlotAttention2, WindowAttention, MemoryAttention,
]
SIMPLE_CONSTRUCTORS = {
    cls.name(): cls for cls in _simple_networks
}

DEFAULT_CONFIG: dict[str, Any] = dict(
    name='mlp',
    motion_features=False,
    matchup_adapter_rank=0,
    matchup_adapter_characters=(),
    **{name: cls.default_config() for name, cls in SIMPLE_CONSTRUCTORS.items()},
)

DEFAULT_CONFIG['embed'] = dict(
    name='simple',
    simple={},
    enhanced=EnhancedEmbedModule.default_config(),
)


def default_config() -> dict[str, Any]:
  """Returns a fresh copy of the default config.

  Use this method when using as a dataclass field default value.
  """
  return copy.deepcopy(DEFAULT_CONFIG)


# Alias for train_lib compatibility
default_network_config = default_config


def construct_network(
    rngs: nnx.Rngs,
    input_size: int,
    name: str,
    **config,
) -> Network[Array, Array]:
  """Construct a network from config.

  Args:
    rngs: Random number generators for initialization.
    input_size: Size of the input features.
    name: Name of the network type (e.g., 'mlp', 'lstm', 'tx_like').
    **config: Network-specific config dicts keyed by network name.

  Returns:
    Constructed network.
  """
  constructor = SIMPLE_CONSTRUCTORS[name]
  return constructor.from_config(rngs=rngs, input_size=input_size, **config[name])

def build_embed_module(
    rngs: nnx.Rngs,
    config: dict,
    embed_config: embed_lib.EmbedConfig[Action],
    frame_skip: int,
    num_names: int,
    embed_action: tp.Optional[embed_lib.Embedding[Controller, Action]] = None,
):
  embeddings: Embeddings[Action] = Embeddings.init(
      config=embed_config,
      frame_skip=frame_skip,
      num_names=num_names,
      embed_action=embed_action,
  )

  name = config['name']
  logging.info('Using embed module: %s', name)

  if name == 'simple':
    return SimpleEmbedModule(embeddings)

  if name == 'enhanced':
    return EnhancedEmbedModule(
        rngs=rngs,
        embeddings=embeddings,
        **config['enhanced'],
    )

  raise ValueError(f'Unknown embed module name: {name}')

def build_embed_network(
    rngs: nnx.Rngs,
    embed_config: embed_lib.EmbedConfig[Action],
    num_names: int,
    network_config: dict,
    frame_skip: int,
    embed_action: tp.Optional[embed_lib.Embedding[Controller, Action]] = None,
    remat: bool = False,
) -> StateActionNetwork[Action]:
  """Build a SimpleEmbedNetwork from config.

  Args:
    rngs: Random number generators for initialization.
    embed_config: Configuration for embeddings.
    num_names: Number of player names for the name embedding.
    network_config: Network configuration dict.
    frame_skip: Number of frames to skip for the action embedding.
  Returns:
    Constructed SimpleEmbedNetwork.
  """
  name = network_config['name']
  assert name in SIMPLE_CONSTRUCTORS, f'Unknown network name: {name}'

  embed_module = build_embed_module(
      rngs=rngs,
      config=network_config['embed'],
      embed_config=embed_config,
      frame_skip=frame_skip,
      num_names=num_names,
      embed_action=embed_action,
  )

  motion = network_config.get('motion_features', False)
  network = construct_network(
      rngs=rngs,
      input_size=embed_module.output_size + (MotionEmbedNetwork.num_features if motion else 0),
      **network_config,
  )

  wrapper = MotionEmbedNetwork if motion else SimpleEmbedNetwork
  rank = network_config.get('matchup_adapter_rank', 0)
  adapter = MatchupAdapter(network.output_size, rank, network_config['matchup_adapter_characters'], rngs) if rank else None
  return wrapper(
      embed_module=embed_module,
      network=network,
      remat=remat,
      matchup_adapter=adapter,
  )
