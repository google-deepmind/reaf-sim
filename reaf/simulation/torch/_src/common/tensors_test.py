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

"""Tests for tensor utility functions."""

from absl.testing import absltest
from reaf.simulation.torch._src.common import tensors
import torch


class TensorsTest(absltest.TestCase):

  def test_masked_fill_with_none_mask_scalar(self):
    target = torch.zeros((4, 3))
    tensors.masked_fill(target, None, 5.0)
    self.assertTrue(torch.all(target == 5.0))

  def test_masked_fill_with_boolean_mask_scalar(self):
    target = torch.zeros((4, 3))
    env_mask = torch.tensor([True, False, True, False])
    tensors.masked_fill(target, env_mask, 2.5)
    expected = torch.tensor([
        [2.5, 2.5, 2.5],
        [0.0, 0.0, 0.0],
        [2.5, 2.5, 2.5],
        [0.0, 0.0, 0.0],
    ])
    torch.testing.assert_close(target, expected)

  def test_masked_fill_1d_target(self):
    target = torch.zeros(4, dtype=torch.long)
    env_mask = torch.tensor([False, True, True, False])
    tensors.masked_fill(target, env_mask, 10)
    expected = torch.tensor([0, 10, 10, 0], dtype=torch.long)
    torch.testing.assert_close(target, expected)

  def test_masked_fill_tensor_val(self):
    target = torch.zeros((4, 3))
    env_mask = torch.tensor([True, False, False, True])
    val = torch.tensor([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
        [10.0, 11.0, 12.0],
    ])
    tensors.masked_fill(target, env_mask, val)
    expected = torch.tensor([
        [1.0, 2.0, 3.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [10.0, 11.0, 12.0],
    ])
    torch.testing.assert_close(target, expected)

  def test_masked_fill_multidimensional(self):
    target = torch.zeros((4, 2, 3))
    env_mask = torch.tensor([True, False, True, False])
    tensors.masked_fill(target, env_mask, 7.0)
    self.assertTrue(torch.all(target[0] == 7.0))
    self.assertTrue(torch.all(target[1] == 0.0))
    self.assertTrue(torch.all(target[2] == 7.0))
    self.assertTrue(torch.all(target[3] == 0.0))

  def test_masked_fill_slice_view(self):
    target = torch.zeros((4, 6))
    env_mask = torch.tensor([True, False, True, False])
    tensors.masked_fill(target[:, 2:5], env_mask, 3.0)
    self.assertTrue(torch.all(target[0, 2:5] == 3.0))
    self.assertTrue(torch.all(target[0, :2] == 0.0))
    self.assertTrue(torch.all(target[1, :] == 0.0))

  def test_masked_where(self):
    val = torch.ones((2, 3))
    other = torch.zeros((2, 3), requires_grad=True)
    self.assertIs(tensors.masked_where(None, val, other), val)
    torch.testing.assert_close(
        tensors.masked_where(None, 2.5, other), torch.full((2, 3), 2.5)
    )

    env_mask = torch.tensor([True, False])
    torch.testing.assert_close(
        tensors.masked_where(env_mask, 2.5, other),
        torch.tensor([[2.5, 2.5, 2.5], [0.0, 0.0, 0.0]]),
    )
    out = tensors.masked_where(env_mask, val, other)
    torch.testing.assert_close(
        out, torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    )
    out.sum().backward()
    torch.testing.assert_close(
        other.grad, torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    )

  def test_masked_where_mapping(self):
    env_mask = torch.tensor([True, False])
    val = {"x": torch.ones((2, 2)), "unbatched": torch.tensor([1.0, 2.0, 3.0])}
    other = {
        "x": torch.zeros((2, 2)),
        "unbatched": torch.tensor([4.0, 5.0, 6.0]),
    }
    self.assertEqual(
        tensors.masked_where(env_mask, val, {})["x"].tolist(),
        [[1.0, 1.0], [1.0, 1.0]],
    )
    out = tensors.masked_where(env_mask, val, other)
    torch.testing.assert_close(out["x"], torch.tensor([[1.0, 1.0], [0.0, 0.0]]))
    torch.testing.assert_close(out["unbatched"], val["unbatched"])


  def test_no_inference_mode(self):
    @tensors.no_inference_mode()
    def make_state() -> tuple[torch.Tensor, bool, bool]:
      return (
          torch.zeros(2),
          torch.is_inference_mode_enabled(),
          torch.is_grad_enabled(),
      )

    _, is_inf, is_grad = make_state()
    self.assertFalse(is_inf)
    self.assertTrue(is_grad)

    with torch.no_grad():
      _, is_inf_ng, is_grad_ng = make_state()
      self.assertFalse(is_inf_ng)
      self.assertFalse(is_grad_ng)

    with torch.inference_mode():
      buf, is_inf_im, is_grad_im = make_state()
      with tensors.no_inference_mode():
        ctx_buf = torch.ones(2)
      self.assertFalse(is_inf_im)
      self.assertFalse(is_grad_im)

    buf.add_(1.0)
    ctx_buf.add_(1.0)
    torch.testing.assert_close(buf, torch.ones(2))
    torch.testing.assert_close(ctx_buf, torch.full((2,), 2.0))


if __name__ == "__main__":
  absltest.main()
