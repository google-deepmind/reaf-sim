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
"""Legend validation for the MuJoCo viewer."""

from absl.testing import absltest
import mujoco
from reaf.simulation.viewer import line_plots


class MultiLineLegendTest(absltest.TestCase):

  def test_rejects_duplicate_names_before_plotting(self):
    with self.assertRaisesRegex(ValueError, 'unique'):
      line_plots.MultiLinePlot('reward', 'time', ['left', 'left', 'right'])

  def test_rejects_unsupported_line_counts(self):
    for count in (0, mujoco.mjMAXLINE + 1):
      with self.subTest(count=count):
        with self.assertRaisesRegex(ValueError, 'legends'):
          line_plots.MultiLinePlot('reward', 'time', [str(i) for i in range(count)])

  def test_accepts_the_full_figure_capacity(self):
    names = [str(i) for i in range(mujoco.mjMAXLINE)]
    plot = line_plots.MultiLinePlot('reward', 'time', names)
    plot.add_points(0.0, {name: float(name) for name in names})
    self.assertEqual(plot.figure.linepnt[-1], 1)
    self.assertEqual(plot.figure.linedata[-1, 1], float(names[-1]))


if __name__ == '__main__':
  absltest.main()
