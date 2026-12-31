# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for updating MuJoCo viewer line plots."""

from absl.testing import absltest
import numpy as np
from reaf.simulation.viewer import line_plots


class MultiLinePlotTest(absltest.TestCase):

  def test_missing_series_keeps_the_lines_aligned(self):
    plot = line_plots.MultiLinePlot('positions', 'time', ['left', 'right'])
    plot.add_points(0, {'left': 1, 'right': 2})
    with self.assertRaisesRegex(ValueError, 'right'):
      plot.add_points(1, {'left': 3})
    plot.add_points(2, {'left': 4, 'right': 5})

    np.testing.assert_array_equal(plot.figure.linepnt[:2], [2, 2])
    np.testing.assert_array_equal(plot.figure.linedata[0, :4], [0, 1, 2, 4])
    np.testing.assert_array_equal(plot.figure.linedata[1, :4], [0, 2, 2, 5])


if __name__ == '__main__':
  absltest.main()
