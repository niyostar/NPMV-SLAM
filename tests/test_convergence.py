"""Run from the project root with python -m unittest discover -s tests -p test_convergence.py."""
import math
import unittest

import torch

from npmvslam.tracking.convergence import stable_pose


class TestStablePose(unittest.TestCase):
    def setUp(self):
        self.pred = torch.tensor([1., 0., 0., 0., 0., 0., 0.])
        self.samples = self.pred.repeat(10, 1)

    def test_mean_and_sign(self):
        self.samples[::2, :4] *= -1
        self.samples[5:, 4] = .002
        result = stable_pose(self.pred, self.samples)
        self.assertAlmostEqual(result[4].item(), .001)
        self.assertEqual(result[0].item(), 1.)

    def test_continue(self):
        for window, shift in [(slice(5, None), .003), (slice(None), .006)]:
            samples = self.samples.clone()
            samples[window, 4] = shift
            self.assertIsNone(stable_pose(self.pred, samples))
        for window, deg in [(slice(5, None), .08), (slice(None), .17)]:
            a = math.radians(deg) / 2
            samples = self.samples.clone()
            samples[window, :2] = torch.tensor([math.cos(a), math.sin(a)])
            self.assertIsNone(stable_pose(self.pred, samples))

    def test_nonfinite(self):
        self.samples[0, 4] = float('nan')
        self.assertIsNone(stable_pose(self.pred, self.samples))
