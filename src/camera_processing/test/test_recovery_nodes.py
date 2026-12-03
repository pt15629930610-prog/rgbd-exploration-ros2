import math
import unittest
from types import SimpleNamespace

import numpy as np

from camera_processing.online_roads import RoadView
from camera_processing.online_skills import MotionSkills, RouteHistory, Unmet


class ReturnDrive(MotionSkills):
    """A door behind the robot; global planning reconnects only on the inside."""

    def __init__(self, blocked=False):
        self.route_history = RouteHistory()
        for i in range(21):
            self.route_history.observe((i/10, 0.))
        self.route_history.checkpoint()
        self.route_history.begin()
        self.pose = (2., 0., 0.)
        self.path = []
        self.now = 0.
        self.stamps = {'global': 0}
        self.forward_blocked = False
        self.speed_limit = .2
        self.resolution = .05
        self.velocity = 0.
        self.messages = []
        self.view = SimpleNamespace(path_to=self.plan, cell=lambda p:p,
                                    straight_clear=lambda *args: not blocked)

    def plan(self, start, goal):
        return [goal] if start[0] < 1.13 and goal == (0., 0.) else []

    def note(self, message):
        self.messages.append(message)

    def look(self, yaw):
        yield

    def command(self, linear=0., angular=0.):
        self.velocity = linear

    def drive_path(self, path, **kwargs):
        if path:
            self.pose = (*path[-1], 0.)
        yield
        return bool(path)

    def cell(self):
        return self.here

    def run_home(self):
        program = self.travel((0., 0.))
        for _ in range(1000):
            try:
                next(program)
            except StopIteration:
                return
            self.now += .2
            self.stamps['global'] += 1
            self.pose = (self.pose[0]+.2*self.velocity, 0., 0.)
            self.route_history.observe(self.here)
        raise AssertionError('Recovery did not terminate')


def logged_corner():
    """December 2 pose and blocked cell; assume the synthetic rear corridor is observed."""
    robot = MotionSkills()
    robot.pose = (6.5074560244,9.7722128671,.0858103721)
    robot.now = 7.
    robot.stamps = {'local':7.,'global':7.}
    grid = np.zeros((560,320),np.int8)
    grid[469,298] = 100
    robot.walk = grid == 0
    robot.view = RoadView(grid,robot.walk,(-8.,-14.),.05)
    robot.xy = robot.view.xy
    robot.cell = lambda: robot.view.cell(robot.here)
    robot.local_hits = (np.array([]),np.array([]),.05)
    robot.approach_track = [(6.00,9.79),(6.16,9.78),(6.319142,9.776804),(6.412,9.774),robot.here]
    return robot


class RecoveryTests(unittest.TestCase):
    def test_logged_front_cell_allows_only_retreat_on_measured_ground(self):
        robot = logged_corner()
        self.assertFalse(robot.view.straight_clear(robot.here,robot.pose[2],-.12))
        self.assertTrue(robot.can_reverse_out(-.12))
        for value in (-1,100):
            robot.view.grid[robot.view.cell((6.10,9.76))] = value
            self.assertFalse(robot.can_reverse_out(-.12))
        robot.view.grid[robot.view.cell((6.10,9.76))] = 0
        robot.local_hits = np.array([-.36]),np.array([0.]),.05
        self.assertFalse(robot.can_reverse_out(-.12))
        robot.local_hits = np.array([]),np.array([]),.05
        robot.approach_track = [robot.here]
        self.assertFalse(robot.can_reverse_out(-.12))

    def test_reverse_does_not_ignore_an_occupied_physical_corner(self):
        robot = logged_corner()
        robot.view.grid[robot.view.cell((6.80,9.57))] = 100
        self.assertFalse(robot.can_reverse_out(-.12))

    def test_auto_retrace_issues_reverse_at_the_logged_pose(self):
        robot = logged_corner()
        robot.speed_limit = 1.
        robot.note = lambda *_: None
        commands = []
        robot.command = lambda *v: commands.append(v)
        robot.forward_blocked = False
        motion = robot.retrace_to_room(list(robot.approach_track),.65)
        next(motion)
        self.assertEqual(commands[-1],(-.06,))
        for _ in range(120):
            v,*rest = commands[-1]
            w = rest[0] if rest else 0.
            x,y,a = robot.pose
            robot.pose = (x+.1*v*math.cos(a),y+.1*v*math.sin(a),a+.1*w)
            robot.now += .1
            robot.remember_position()
            try:
                next(motion)
            except StopIteration as result:
                self.assertTrue(result.value)
                self.assertGreaterEqual(robot.view.clearance_map[robot.cell()],.65)
                return
        self.fail('未能沿车迹退回宽处')

    def test_fast_tracking_checks_its_stopping_distance(self):
        robot = logged_corner()
        robot.pose = (5.85,9.46,0.)
        self.assertIsNotNone(robot.arc_blocker(1.,0.,tracking=True))
        self.assertIsNone(robot.arc_blocker(.12,0.,tracking=True))

    def test_midpoint_is_on_measured_bend(self):
        history = RouteHistory()
        for point in [(0,0),(1,0),(1,1)]:
            history.observe(point)
        history.checkpoint()
        self.assertEqual(history.candidates((1,1))[0][1], (1,0))

    def test_reverse_to_previous_stage_then_replan_home(self):
        drive = ReturnDrive()
        drive.run_home()
        self.assertLess(math.dist(drive.here, (0.,0.)), .2)
        self.assertTrue(any('已回到节点' in msg for msg in drive.messages))

    def test_obstructed_return_trail_does_not_move(self):
        drive = ReturnDrive(blocked=True)
        with self.assertRaises(Unmet):
            drive.run_home()
        self.assertEqual(drive.here, (2., 0.))
