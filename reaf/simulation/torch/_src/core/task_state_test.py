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
"""Tests for task_state."""

from collections.abc import Mapping

from absl.testing import absltest
from reaf.simulation.torch._src.core import task_layer as task_layer_module
from reaf.simulation.torch._src.core import task_state
import torch


class _Counter(task_state.Stateful):
  """Counts steps per world, and episodes over all worlds."""

  def __init__(self, nworld: int = 3):
    self.name = "counter"
    self.init_state(nworld, "cpu")

  def state_spec(self) -> Mapping[str, task_state.StateSpec]:
    return {
        "steps": task_state.StateSpec((), torch.int32),
        "start": task_state.StateSpec((2,), initial=torch.tensor([1.0, 2.0])),
        "episodes": task_state.StateSpec(
            (1,), torch.int32, persistent=True, per_world=False
        ),
        "out": task_state.StateSpec((), scratch=True),
    }

  def step(self) -> torch.Tensor:
    self.state["steps"].add_(1)
    out = self.state["out"]
    out.copy_(self.state["steps"].float())
    return out

  def reset(self, env_mask: torch.Tensor | None = None) -> None:
    self.state["episodes"].add_(1)


class TaskStateTest(absltest.TestCase):

  def test_initial_reset_and_persistent(self):
    c = _Counter()
    torch.testing.assert_close(c.state["start"], torch.tensor([[1.0, 2.0]] * 3))
    c.step()
    c.step()
    c.state["start"].fill_(9.0)
    c.state["episodes"].fill_(4)
    mask = torch.tensor([True, False, True])
    c.state.reset(mask)
    torch.testing.assert_close(
        c.state["steps"], torch.tensor([0, 2, 0], dtype=torch.int32)
    )
    torch.testing.assert_close(c.state["start"][1], torch.tensor([9.0, 9.0]))
    torch.testing.assert_close(c.state["start"][0], torch.tensor([1.0, 2.0]))
    self.assertEqual(int(c.state["episodes"]), 4)  # persistent

  def test_get_set_skip_scratch_and_mask(self):
    c = _Counter()
    c.step()
    snap = c.state._state.snapshot()  # pylint: disable=protected-access
    self.assertNotIn("counter/out", snap)
    c.step()
    c.step()
    c.state._state.set(  # pylint: disable=protected-access
        snap, env_mask=torch.tensor([True, False, False])
    )
    torch.testing.assert_close(
        c.state["steps"], torch.tensor([1, 3, 3], dtype=torch.int32)
    )
    with self.assertRaises(KeyError):
      c.state._state.set({"counter/out": torch.zeros(3)})  # pylint: disable=protected-access

  def test_writes_keep_storage(self):
    c = _Counter()
    ptr = c.state["steps"].data_ptr()
    c.step()
    c.state["steps"] = 5
    c.state.fill("steps", 7, torch.tensor([True, False, False]))
    c.state.reset()
    self.assertEqual(c.state["steps"].data_ptr(), ptr)

  def test_bind_replaces_storage(self):
    c = _Counter()
    state = c.state._state  # pylint: disable=protected-access
    new = torch.full((3,), 10, dtype=torch.int32)
    old = state.bind({"counter/steps": new})
    c.step()
    self.assertIs(c.state["steps"], new)
    torch.testing.assert_close(new, torch.full((3,), 11, dtype=torch.int32))
    torch.testing.assert_close(
        old["counter/steps"], torch.zeros(3, dtype=torch.int32)
    )
    with self.assertRaises(ValueError):
      state.bind({"counter/steps": torch.zeros(3)})  # wrong dtype

  def test_spec_checks(self):
    with self.assertRaises(ValueError):
      task_state.StateSpec((1,), per_world=False)  # shared must persist
    with self.assertRaises(ValueError):
      task_state.StateSpec(scratch=True, persistent=True)
    state = task_state.TaskState(2)
    state.declare("a", {"x": task_state.StateSpec()})
    with self.assertRaises(ValueError):
      state.declare("a", {"x": task_state.StateSpec()})

  def test_task_layer_adopts_and_resets(self):
    c = _Counter()
    c.step()
    layer = task_layer_module.TaskLayer(
        commands_processors=(),
        features_producers=(),
        termination_checkers=(),
        xpu_device="cpu",
        nworld=3,
    )
    self.assertNotIn("counter/steps", layer.state)
    layer.state.adopt(c)
    # Adopting keeps the values the component had.
    torch.testing.assert_close(
        layer.state["counter/steps"], torch.ones(3, dtype=torch.int32)
    )
    c.step()
    torch.testing.assert_close(
        layer.get_state()["counter/steps"],
        torch.full((3,), 2, dtype=torch.int32),
    )
    layer.set_state({"counter/steps": torch.full((3,), 5, dtype=torch.int32)})
    self.assertEqual(int(c.state["steps"][0]), 5)
    self.assertLessEqual(
        {"task_layer/termination", "counter/out"}, set(layer.state.scratch())
    )


if __name__ == "__main__":
  absltest.main()
