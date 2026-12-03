import unittest
import numpy as np
from types import SimpleNamespace

from camera_processing.online_skills import MotionSkills
from camera_processing.online_roads import RoadView


class RowBankEvidenceTests(unittest.TestCase):
    def test_occluded_pose_scores_below_reachable_side_view(self):
        grid = np.zeros((120,120), np.int8)
        grid[54:67,72:74] = 100
        walk = grid==0
        walk[49:72,67:79] = False
        view = RoadView(grid,walk,(-3.,-3.),.05)
        poses = view.row_views((0.,0.),0.,(0.,0.),0.)
        self.assertTrue(poses)
        self.assertNotEqual(poses[0][1],(0.,0.))
        self.assertTrue(view.path_to((0.,0.),poses[0][1]))

    def test_logged_detections_on_same_bank(self):
        gate = (-5.85, -3.15)
        first = SimpleNamespace(stamp=91.6, point=(-3.2743, -1.9967))
        second = SimpleNamespace(stamp=95.6, point=(-3.9323, -2.0793))
        robot = SimpleNamespace(now=96., images=[first, second])
        self.assertEqual(MotionSkills.confirmed_banks(robot, gate, 0.), {1: second})
        for stamp, point in [(95.6, (-3.93, -4.31)), (91.6, second.point),
                             (95.6, None), (95.6, (-1.2, -2.08))]:
            robot.images = [first, SimpleNamespace(stamp=stamp, point=point)]
            self.assertFalse(MotionSkills.confirmed_banks(robot, gate, 0.))
