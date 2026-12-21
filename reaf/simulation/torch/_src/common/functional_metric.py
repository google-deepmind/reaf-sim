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

"""Functional metric provider with per-episode reductions."""

from collections.abc import Callable
from collections.abc import Mapping
from typing import get_args

from reaf.simulation.torch._src.core import metric_provider
from reaf.simulation.torch._src.core import task_state
from reaf.simulation.torch._src.core.types import MetricReduceMode
from reaf.simulation.torch._src.core.types import MetricTerm
import torch


class FunctionalMetricProvider(
    metric_provider.MetricProvider, task_state.Stateful
):
  """Computes per-step metrics and accumulates episodic reductions."""

  def __init__(
      self,
      terms: Mapping[str, MetricTerm],
      *,
      nworld: int = 1,
      xpu_device: str | torch.device = "cpu",
      dtype: torch.dtype = torch.float32,
  ):
    by_mode: dict[
        MetricReduceMode,
        list[tuple[str, Callable[..., torch.Tensor], dict[str, object]]],
    ] = {"mean": [], "sum": [], "max": [], "last": []}
    for k, term in terms.items():
      params = dict(term.params) if term.params else {}
      reduce_mode = term.reduce
      if reduce_mode not in by_mode:
        raise ValueError(
            f"Unsupported metric reduce mode {reduce_mode!r} for metric {k!r}."
            f" Must be one of {get_args(MetricReduceMode)}."
        )
      by_mode[reduce_mode].append((k, term.func, params))

    self._key_order: tuple[str, ...] = tuple(terms.keys())
    self._mean_names: tuple[str, ...] = tuple(k for k, _, _ in by_mode["mean"])
    self._sum_names: tuple[str, ...] = tuple(k for k, _, _ in by_mode["sum"])
    self._max_names: tuple[str, ...] = tuple(k for k, _, _ in by_mode["max"])
    self._last_names: tuple[str, ...] = tuple(k for k, _, _ in by_mode["last"])
    self._ordered_items: tuple[
        tuple[str, Callable[..., torch.Tensor], dict[str, object]], ...
    ] = tuple(
        by_mode["mean"] + by_mode["sum"] + by_mode["max"] + by_mode["last"]
    )

    self._n_mean: int = len(self._mean_names)
    self._n_sum: int = len(self._sum_names)
    self._n_max: int = len(self._max_names)
    self._n_last: int = len(self._last_names)

    self._nworld: int = nworld
    self._device: torch.device = torch.device(xpu_device)
    self._dtype: torch.dtype = dtype
    self._all_env_mask: torch.Tensor = torch.ones(
        nworld, device=self._device, dtype=torch.bool
    )
    self.init_state(nworld, self._device)

  def state_spec(self) -> Mapping[str, task_state.StateSpec]:
    """Per world: the steps of the episode so far, and one column per metric."""
    if not self._ordered_items:
      return {}
    spec = {"step_count": task_state.StateSpec((), torch.long)}
    for key, n, initial in (
        ("mean_sum", self._n_mean, 0.0),
        ("sum", self._n_sum, 0.0),
        ("max", self._n_max, -torch.inf),
        ("last", self._n_last, 0.0),
    ):
      if n:
        spec[key] = task_state.StateSpec((n,), self._dtype, initial=initial)
    return spec

  def _column(self, key: str) -> torch.Tensor | None:
    return self.state[key] if key in self.state else None

  def _eval_term(
      self,
      features: Mapping[str, torch.Tensor],
      name: str,
      func: Callable[..., torch.Tensor],
      params: dict[str, object],
  ) -> torch.Tensor:
    val = func(features, **params).to(device=self._device, dtype=self._dtype)
    if val.shape != (self._nworld,):
      raise ValueError(
          f"Metric {name!r} returned shape {tuple(val.shape)}, expected"
          f" ({self._nworld},)."
      )
    return val

  def update_metrics(
      self,
      features: Mapping[str, torch.Tensor],
  ) -> None:
    """Evaluates step metrics and updates internal episode accumulators.

    Modifies the state (`step_count`, `mean_sum`, `sum`, `max`, `last`);
    should only be called once per control step by
    `TaskLayer.update_metrics` (via `Environment.step`).
    """
    if not self._ordered_items:
      return
    vals = torch.stack(
        [
            self._eval_term(features, name, func, params)
            for name, func, params in self._ordered_items
        ],
        dim=1,
    )
    self.state["step_count"].add_(1)
    vals.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    idx = 0
    if (mean_sum := self._column("mean_sum")) is not None:
      mean_sum.add_(vals[:, idx : idx + self._n_mean])
      idx += self._n_mean
    if (total := self._column("sum")) is not None:
      total.add_(vals[:, idx : idx + self._n_sum])
      idx += self._n_sum
    if (peak := self._column("max")) is not None:
      torch.maximum(peak, vals[:, idx : idx + self._n_max], out=peak)
      idx += self._n_max
    if (last := self._column("last")) is not None:
      last.copy_(vals[:, idx:])

  def get_episode_metrics(
      self,
      env_mask: torch.Tensor | None = None,
      *,
      reduce: bool = True,
  ) -> dict[str, torch.Tensor]:
    """Returns episode metrics as 0-D means or `(nworld,)` per-world tensors.

    Read-only; does not modify internal state.

    Args:
      env_mask: Optional `(nworld,)` boolean mask of worlds to average when
        `reduce=True`. Defaults to all worlds. Must be `None` when
        `reduce=False`.
      reduce: If `True`, returns 0-D scalar means across `env_mask` worlds. If
        `False`, returns unreduced `(nworld,)` per-world tensors.
    """
    if not reduce and env_mask is not None:
      raise ValueError("env_mask cannot be set when reduce=False.")
    if not self._ordered_items:
      return {}

    per_world: list[tuple[tuple[str, ...], torch.Tensor]] = []
    step_count = self.state["step_count"][:, None]
    if (mean_sum := self._column("mean_sum")) is not None:
      safe_counts = step_count.clamp(min=1).to(self._dtype)
      per_world.append((self._mean_names, mean_sum / safe_counts))
    if (total := self._column("sum")) is not None:
      per_world.append((self._sum_names, total))
    if (peak := self._column("max")) is not None:
      per_world.append(
          (self._max_names, torch.where(step_count > 0, peak, 0.0))
      )
    if (last := self._column("last")) is not None:
      per_world.append((self._last_names, last))

    if not reduce:
      by_name: dict[str, torch.Tensor] = {}
      for names, vals in per_world:
        by_name.update(zip(names, vals.clone().unbind(1), strict=True))
      return {k: by_name[k] for k in self._key_order}

    mask = (
        self._all_env_mask
        if env_mask is None
        else env_mask.to(device=self._device, dtype=torch.bool)
    )
    if mask.shape != (self._nworld,):
      raise ValueError(
          f"Expected env_mask of shape ({self._nworld},), got"
          f" {tuple(mask.shape)}."
      )
    n_env = mask.sum().clamp(min=1).to(self._dtype)
    by_name = {}
    for names, vals in per_world:
      reduced = torch.where(mask[:, None], vals, 0.0).sum(dim=0) / n_env
      by_name.update(zip(names, reduced.unbind(0), strict=True))
    return {k: by_name[k] for k in self._key_order}

  def reset(self, env_mask: torch.Tensor | None = None) -> None:
    if not self._ordered_items:
      return
    if env_mask is not None and env_mask.shape != (self._nworld,):
      raise ValueError(
          f"Expected env_mask of shape ({self._nworld},), got"
          f" {tuple(env_mask.shape)}."
      )
    self.state.reset(env_mask)
