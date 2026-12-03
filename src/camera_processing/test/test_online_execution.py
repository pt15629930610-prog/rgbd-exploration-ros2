"""Exercise the ROS control tick independently of simulator and network timing."""

import unittest
import time
from unittest.mock import Mock

import numpy as np
from camera_processing.online_navigator import OnlineNavigator
from camera_processing.online_skills import PatrolHint, RouteHistory, SkipTask, Unmet
from camera_processing.online_vision import Evidence
from test_recovery_nodes import logged_corner


class ExecutionTests(unittest.TestCase):
    def test_unseen_aisle_end_is_not_a_skip_after_handoff(self):
        node = self.robot()
        node.has_followup = True
        node.failed_searches = set()
        reason = '补看和探索后仍未观测到通道尽头，无法判断最后或中间的行口；换位后按 R 继续搜索'
        for _ in range(2):
            list(OnlineNavigator.await_operator(node,reason))
        self.assertEqual(node.offer_control.call_count,2)

    def test_startup_shadow_allows_exploration_and_manual_keys(self):
        node = logged_corner()
        node.pose = (-6.019405,.143648,1.625551)
        node.view.grid[274,33] = -1
        node.view.grid[node.view.cell((-5.35,.15))] = 100
        node.approach_track = []
        node.resolution = .05
        node.speed_limit = 1.
        node.forward_blocked = False
        node.search_heading = node.last_manual_block = None
        node.note = Mock()
        node.clearance_image = Mock()
        node.command = Mock()
        node.last_manual_log = 0.
        self.assertIsNotNone(node.arc_blocker(.4,0.,tracking=True))
        self.assertIsNone(node.arc_blocker(.12,0.,tracking=True))
        for key,expected in [('up',(.08,0.)),('down',(-.08,0.)),('right',(0.,-.22)),('left',(0.,.22))]:
            node.manual_key = key
            node.key_time = node.key_start = time.monotonic()
            OnlineNavigator.manual_tick(node)
            node.command.assert_called_with(*expected)
        node.view.grid[274,33] = 100
        self.assertIsNotNone(node.arc_blocker(.12,0.,tracking=True))
        node.view.grid[274,33] = -1
        node.view.grid[274,34] = -1
        node.manual_key = 'down'
        node.key_time = node.key_start = time.monotonic()
        OnlineNavigator.manual_tick(node)
        node.command.assert_called_with(0.,0.)
        self.assertTrue(any('按 ↑' in call.args[0] for call in node.note.call_args_list))
        node.view.grid[node.view.cell((-6.,.55))] = -1
        self.assertIsNotNone(node.arc_blocker(.12,0.,tracking=True))

    def test_down_arrow_releases_front_margin_but_brakes_for_rear_obstacle(self):
        node = logged_corner()
        node.speed_limit = 1.
        node.resolution = .05
        node.search_heading = node.last_manual_block = None
        node.manual_key = 'down'
        node.note = Mock()
        node.clearance_image = Mock()
        node.command = Mock()
        node.last_manual_log = 0.
        for obstacle,expected in [(0,-.06),(100,0.)]:
            node.view.grid[node.view.cell((6.10,9.76))] = obstacle
            node.key_start = node.key_time = time.monotonic()
            OnlineNavigator.manual_tick(node)
            node.command.assert_called_with(expected,0.)

    def test_patrol_glances_at_future_exit_without_interrupting_motion(self):
        node = self.robot()
        node.patrol_hints = []
        node.run_skill.side_effect = lambda step,following: iter([None])
        node.vision_key = None
        point,pose = (1.,-3.),(1.,-1.,-1.57)
        node.vision.poll.return_value = Evidence(12.,pose,'exit',None,None,'',b'',
                                                 panel=(point,-1.57))
        route = [{'do':'patrol'}, {'do':'seek','target':'door','side':'right'}, {'do':'exit'}]
        program = OnlineNavigator.execute(node,route)
        next(program)
        self.assertEqual(node.upcoming_looks,[('exit','')])
        OnlineNavigator.vision_tick(node)
        OnlineNavigator.vision_tick(node)
        self.assertEqual(node.patrol_hints,[PatrolHint(('exit',''),point,pose[:2],-1.57,True)])
        node.vision.poll.assert_called_once_with('exit',12.,'')
        node.command.assert_not_called()
        program.close()

    def test_failed_row_skips_dependent_actions_then_seeks_left_door(self):
        node = self.robot()
        node.independent_goal = OnlineNavigator.independent_goal
        def run(step, following):
            if step.get('target')=='row':
                raise SkipTask('遮挡，无法复核行口')
            yield
        node.run_skill.side_effect = run
        route = [{'do':'seek','target':'row'}, {'do':'enter'}, {'do':'patrol'},
                 {'do':'seek','target':'door','side':'left'}, {'do':'approach'}]
        list(OnlineNavigator.execute(node,route))
        self.assertEqual([c.args[0] for c in node.run_skill.call_args_list], [route[i] for i in (0,3,4)])
        self.assertIn('遮挡',node.skipped[0])
        self.assertIn('3.patrol',node.skipped[0])
    def test_brake_reposition_then_resume_same_program_after_fresh_maps(self):
        node = self.robot()
        node.pose = (0.,0.,0.)
        node.cell.return_value = (15,15)
        node.grid = np.zeros((31,31),np.int8)
        node.resolution = .05
        node.local_obstacle_distance = 1.67
        node.turn_blocked = False
        node.mapped_turn_obstacle.return_value = True
        node.clearance_hold = node.clearance_recovery = None
        node.recovery_sites = []
        node.motion_revision = 0
        node.stamps = {'local':12., 'global':12.}
        node.program = iter(['resume current search'])
        def reposition():
            yield
            return True
        node.retreat_for_turn.side_effect = reposition
        self.assertFalse(OnlineNavigator.clearance_ready(node))
        node.now += 3.2
        self.assertFalse(OnlineNavigator.clearance_ready(node))
        self.assertFalse(OnlineNavigator.clearance_ready(node))
        node.mapped_turn_obstacle.return_value = False
        self.assertFalse(OnlineNavigator.clearance_ready(node))
        self.assertEqual(node.motion_revision, 1)
        self.assertFalse(OnlineNavigator.clearance_ready(node))
        node.stamps = {'local':16., 'global':16.}
        self.assertTrue(OnlineNavigator.clearance_ready(node))
        self.assertEqual(next(node.program),'resume current search')

    def test_clearance_stops_immediately_and_requires_both_fresh_maps(self):
        node = self.robot()
        node.pose = (0., 0., 0.)
        node.cell.return_value = (15, 15)
        node.grid = np.zeros((31, 31), np.int8)
        node.resolution = .05
        node.local_obstacle_distance = .39
        node.mapped_turn_obstacle.return_value = False
        node.turn_blocked = True
        node.clearance_hold = None
        node.clearance_recovery = None
        node.recovery_sites = []
        node.stamps = {'local': 12., 'global': 12.}
        self.assertFalse(OnlineNavigator.clearance_ready(node))
        node.command.assert_called_once_with()
        node.turn_blocked = False
        node.stamps['local'] = 12.4
        self.assertFalse(OnlineNavigator.clearance_ready(node))
        node.stamps['global'] = 12.5
        self.assertTrue(OnlineNavigator.clearance_ready(node))
        node.mapped_turn_obstacle.return_value = True
        self.assertFalse(OnlineNavigator.clearance_ready(node))
        node.now += 3.1
        node.retreat_for_turn.return_value = iter(())
        self.assertFalse(OnlineNavigator.clearance_ready(node))
        node.retreat_for_turn.assert_called_once()
        with self.assertRaisesRegex(Unmet, '未能安全移至宽处'):
            OnlineNavigator.clearance_ready(node)

    def robot(self):
        node = Mock(spec=OnlineNavigator)
        node.here = (0., 0.)
        node.now = 12.
        node.vision = Mock()
        node.manual_gates = []
        node.route_history = RouteHistory()
        node.speed_limit = .16
        node.skipped = []
        node.run_skill.side_effect = lambda step, following: iter(())
        return node

    def test_independent_unsupported_action_does_not_drop_home_or_speed(self):
        node = self.robot()
        route = [{'do': 'advance', 'speed': .12}, {'do': 'unsupported', 'reason': '唱歌', 'dependent': False},
                 {'do': 'home'}]
        list(OnlineNavigator.execute(node, route))
        self.assertEqual([c.args[0]['do'] for c in node.run_skill.call_args_list], ['advance', 'home'])
        self.assertEqual(node.skipped, ['唱歌'])
        self.assertEqual(node.speed_limit, .12)

    def test_unverified_condition_stops_before_dependent_motion(self):
        node = self.robot()
        node.run_skill.side_effect = Unmet('无法判断是否有虫')
        with self.assertRaises(Unmet):
            list(OnlineNavigator.execute(node, [{'do': 'unsupported', 'dependent': True}, {'do': 'exit'}]))
        node.run_skill.assert_called_once()

    def test_stale_data_brakes_without_advancing_program(self):
        node = self.robot()
        node.phase = 'active'
        node.get_clock = Mock()
        node.get_clock.return_value.now.return_value.nanoseconds = 12_000_000_000
        node.pose = (0., 0., 0.)
        node.stamps = {'global': 12., 'odom': 12., 'local': 9.}
        OnlineNavigator.tick(node)
        node.command.assert_called_once_with()
        node.clear_path.assert_called_once()
        node.vision_tick.assert_not_called()

    def test_cancellation_invalidates_pending_plan_and_visual_request(self):
        node = self.robot()
        pending = node.pending = Mock()
        node.program = iter((1, 2))
        OnlineNavigator.stop(node)
        self.assertEqual(node.phase, 'idle')
        self.assertIsNone(node.program)
        self.assertIsNone(node.vision_key)
        self.assertIsNone(node.portal)
        pending.cancel.assert_called_once()
        node.vision.reset.assert_called_once()
        node.command.assert_called_once_with()
