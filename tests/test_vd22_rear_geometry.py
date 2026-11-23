import importlib.util
from pathlib import Path
import unittest

import torch

src = Path(__file__).resolve().parents[1] / "source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/commands/vd22_rear_geometry.py"
spec = importlib.util.spec_from_file_location("rear_geometry", src)
rear = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rear)


class RearGeometryTest(unittest.TestCase):
    def test_only_contiguous_visible_support_can_supply_work_point(self):
        x = torch.linspace(-2., 0., 301, dtype=torch.double)
        path = torch.stack((x, x*0, x*0-.5), -1)[None]
        samples, seen = rear.observe(path)
        base = path.new_tensor([[0., 0., -.5]])
        target, valid = rear.direct_target(samples, seen, base, .95)
        self.assertTrue(valid.item())
        torch.testing.assert_close(target, path.new_tensor([[-.95,0.,-.5]]), atol=2.e-6, rtol=0.)
        for mask in [seen & ((x< -1.) | (x>-.9)), torch.zeros_like(seen)]:
            _, valid = rear.direct_target(samples, mask, base, .95)
            self.assertFalse(valid.item())

    def test_behind_camera_and_outside_image(self):
        _, seen = rear.observe(torch.tensor([[[1.,0.,-.5],[-.95,2.,-.5],[-.95,0.,-.5]]]))
        self.assertEqual(seen.tolist(), [[False,False,True]])
