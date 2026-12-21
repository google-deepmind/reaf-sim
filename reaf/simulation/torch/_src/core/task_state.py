# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Task state: the arrays that the task side keeps between control steps.

A component that keeps state declares it in `state_spec()`, the way it
declares its features in `produced_features_spec()`, and reads and writes it
only through `self.state`, in place. The task layer allocates every declared
array once, in one `TaskState` keyed `"<component>/<name>"`. The environment
can then read the state, set it, reset it and swap its storage without knowing
the components: to start a rollout mid-episode, to keep it in a checkpoint, or
to export the task as graphs that take the state in and give it back.

Follows Isaac Lab MDP2's `State` and `MDPState`.
"""

from collections.abc import Iterator
from collections.abc import Mapping
import dataclasses
from typing import Any

import torch

Value = float | int | bool | torch.Tensor


@dataclasses.dataclass(frozen=True)
class StateSpec:
  """One array that a component keeps between control steps.

  Attributes:
    shape: Shape of one world's value; of the whole array if not `per_world`.
    dtype: Element type.
    initial: Value at creation, and of a world after its reset: a scalar, or an
      array that broadcasts to the array's shape.
    persistent: Whether it outlives episodes, so that resets leave it as it is,
      such as a counter of episodes or a curriculum level.
    checkpoint: Whether checkpoints keep it, as training progress that a
      resumed run continues.
    per_world: False for one array that every world shares. Such an array
      outlives episodes.
    scratch: True for an output buffer that the component writes before it
      reads it, kept only so that its storage stays put (CUDA graphs). It
      carries nothing across steps: `snapshot()`, `set()` and `reset()` skip it,
      and an exporter gives each call a fresh one. (MDP2: scratch arrays.)
  """

  shape: tuple[int, ...] = ()
  dtype: torch.dtype = torch.float32
  initial: Value = 0
  persistent: bool = False
  checkpoint: bool = False
  per_world: bool = True
  scratch: bool = False

  def __post_init__(self) -> None:
    object.__setattr__(self, "shape", tuple(int(n) for n in self.shape))
    if self.scratch and (self.persistent or self.checkpoint):
      raise ValueError("A scratch array carries nothing to persist or keep.")
    if not self.per_world and not self.persistent:
      raise ValueError(
          "A state array that the worlds share outlives episodes: set"
          " persistent=True."
      )

  def array_shape(self, nworld: int) -> tuple[int, ...]:
    return ((nworld,) if self.per_world else ()) + self.shape


def _fill(
    buf: torch.Tensor, env_mask: torch.Tensor | None, value: Value
) -> None:
  """Writes `value` into the `env_mask` worlds of `buf`, in place.

  Detaches `buf` first on full or no-grad writes, which drops an old autograd
  graph and keeps the storage, so CUDA graphs stay valid.
  """
  if buf.requires_grad and (env_mask is None or not torch.is_grad_enabled()):
    buf.detach_()
  if isinstance(value, torch.Tensor):
    value = value.to(device=buf.device, dtype=buf.dtype)
  if env_mask is None:
    if isinstance(value, torch.Tensor):
      buf.copy_(value.expand_as(buf))
    else:
      buf.fill_(value)
    return
  mask = env_mask.to(buf.device).reshape(-1, *([1] * (buf.ndim - 1)))
  buf.copy_(torch.where(mask, value, buf))


class TaskState(Mapping[str, torch.Tensor]):
  """Every state array of a task, keyed `"<component>/<name>"`.

  The arrays are allocated once. Components write them in place, so their
  storage stays put; `bind()` is the one way to replace it.
  """

  def __init__(self, nworld: int, xpu_device: str | torch.device = "cpu"):
    self._nworld = nworld
    self._device = torch.device(xpu_device)
    self._specs: dict[str, StateSpec] = {}
    self._arrays: dict[str, torch.Tensor] = {}

  @property
  def nworld(self) -> int:
    return self._nworld

  @property
  def specs(self) -> Mapping[str, StateSpec]:
    return dict(self._specs)

  def carried(self) -> tuple[str, ...]:
    """The keys of the arrays that carry something from one step to the next."""
    return tuple(k for k, s in self._specs.items() if not s.scratch)

  def scratch(self) -> tuple[str, ...]:
    """The keys of the scratch arrays."""
    return tuple(k for k, s in self._specs.items() if s.scratch)

  def declare(
      self,
      prefix: str,
      specs: Mapping[str, StateSpec],
      values: Mapping[str, torch.Tensor] | None = None,
  ) -> "StateView":
    """Allocates the arrays of one component and returns its view of them.

    Args:
      prefix: The component's name, unique within the task.
      specs: The component's state, by name.
      values: Values to start from instead of `initial`, by name.

    Returns:
      The component's view of its arrays.
    """
    for name, spec in specs.items():
      key = f"{prefix}/{name}"
      if key in self._specs:
        raise ValueError(f"State {key!r} is declared twice.")
      array = torch.empty(
          spec.array_shape(self._nworld), dtype=spec.dtype, device=self._device
      )
      _fill(array, None, spec.initial)
      if values is not None and name in values:
        array.copy_(values[name])
      self._specs[key] = spec
      self._arrays[key] = array
    return StateView(self, prefix, tuple(specs))

  def adopt(self, component: Any, name: str | None = None) -> None:
    """Moves a `Stateful` component's state into this one."""
    specs = component.state_spec()
    if not specs:
      return
    prefix = name or state_name(component)
    own = component.state_view()
    values = {n: own[n] for n in own} if own is not None else None
    component.bind_state(self.declare(prefix, specs, values))

  def reset(
      self,
      env_mask: torch.Tensor | None = None,
      keys: tuple[str, ...] | None = None,
  ) -> None:
    """Sets the `env_mask` worlds of the non-persistent arrays to `initial`."""
    for key in keys if keys is not None else tuple(self._specs):
      spec = self._specs[key]
      if not spec.persistent and not spec.scratch:
        _fill(self._arrays[key], env_mask, spec.initial)

  def snapshot(self) -> dict[str, torch.Tensor]:
    """Returns a copy of every array but the scratch ones."""
    return {k: self._arrays[k].clone() for k in self.carried()}

  def set(
      self,
      values: Mapping[str, torch.Tensor],
      env_mask: torch.Tensor | None = None,
  ) -> None:
    """Writes `values` into the `env_mask` worlds, in place.

    Arrays that the worlds share take the value as it is, whatever the mask.

    Args:
      values: New values, keyed like this state. Keys left out keep theirs.
      env_mask: Optional boolean mask of shape `(nworld,)`.
    """
    unknown = set(values) - set(self.carried())
    if unknown:
      raise KeyError(f"Unknown state keys {sorted(unknown)}.")
    for key, value in values.items():
      if self._specs[key].per_world:
        _fill(self._arrays[key], env_mask, value)
      else:
        self._arrays[key].copy_(value)

  def bind(self, arrays: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Replaces the storage of some arrays, and returns the arrays it replaced.

    For callers that own the state elsewhere, such as an exporter that passes
    it as graph inputs. Components see the new arrays at their next read.
    """
    old = {}
    for key, array in arrays.items():
      spec = self._specs[key]
      shape = spec.array_shape(self._nworld)
      if tuple(array.shape) != shape or array.dtype != spec.dtype:
        raise ValueError(
            f"State {key!r} is {shape} {spec.dtype}, got"
            f" {tuple(array.shape)} {array.dtype}."
        )
      old[key] = self._arrays[key]
      self._arrays[key] = array
    return old

  def __getitem__(self, key: str) -> torch.Tensor:
    return self._arrays[key]

  def __iter__(self) -> Iterator[str]:
    return iter(self._arrays)

  def __len__(self) -> int:
    return len(self._arrays)


class StateView(Mapping[str, torch.Tensor]):
  """One component's arrays, by the names it declared them under."""

  def __init__(self, state: TaskState, prefix: str, names: tuple[str, ...]):
    self._state = state
    self._prefix = prefix
    self._names = names

  @property
  def prefix(self) -> str:
    return self._prefix

  def __getitem__(self, name: str) -> torch.Tensor:
    return self._state[f"{self._prefix}/{name}"]

  def __setitem__(self, name: str, value: Value) -> None:
    """Writes `value` into the array, in place: a view never rebinds it."""
    _fill(self[name], None, value)

  def fill(
      self, name: str, value: Value, env_mask: torch.Tensor | None = None
  ) -> None:
    """Writes `value` into the `env_mask` worlds of one array, in place."""
    _fill(self[name], env_mask, value)

  def reset(self, env_mask: torch.Tensor | None = None) -> None:
    """Sets this component's non-persistent arrays to `initial`."""
    self._state.reset(
        env_mask, tuple(f"{self._prefix}/{n}" for n in self._names)
    )

  def __iter__(self) -> Iterator[str]:
    return iter(self._names)

  def __len__(self) -> int:
    return len(self._names)


def state_name(component: Any) -> str:
  name = getattr(component, "name", None)
  if callable(name):
    name = name()
  return name or type(component).__name__


class Stateful:
  """Mixin of a component that keeps state between control steps.

  A component lists its state in `state_spec()`, calls `init_state()` at the
  end of its `__init__`, and then reads and writes the state only through
  `self.state`, in place, never keeping its own references to the arrays. Its
  `produce_features()` and observation reads must not write the state. On its
  own, the component keeps its state itself; in a task layer, the task layer
  moves it into the task's `TaskState`.
  """

  _state_view: StateView | None = None

  def state_spec(self) -> Mapping[str, StateSpec]:
    """Returns the arrays that this component keeps, by name."""
    return {}

  def init_state(self, nworld: int, xpu_device: str | torch.device) -> None:
    """Allocates the state on its own, for use outside a task layer."""
    self._state_view = TaskState(nworld, xpu_device).declare(
        state_name(self), self.state_spec()
    )

  def bind_state(self, view: StateView) -> None:
    self._state_view = view

  def state_view(self) -> StateView | None:
    return self._state_view

  @property
  def state(self) -> StateView:
    if self._state_view is None:
      raise RuntimeError(
          f"{type(self).__name__} reads its state before allocating it: call"
          " init_state() at the end of __init__."
      )
    return self._state_view
