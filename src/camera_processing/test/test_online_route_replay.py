"""Kinematic replay on the greenhouse SDF with a progressively revealed 60° depth fan."""

import math
from types import SimpleNamespace
import unittest

import numpy as np

from camera_processing.online_roads import CROSSING_ARMS, CrossingMemory, Junction, RoadView
from camera_processing.online_language import compile_semantics
from camera_processing.online_skills import (
    Feature, MotionSkills, PatrolHint, SearchExhausted, Unmet, crossed_threshold, wrap,
)
from camera_processing.frontier_planner import obstacle_distance
from camera_processing.online_vision import depth_openings
from test_greenhouse_route import ORIGIN, RESOLUTION, SimulatedRoute, cell


class OnlineReplay(MotionSkills, SimulatedRoute):
    crop_point = (2., 1.56)
    search_turn_slip = .008
    def __init__(self):
        super().__init__()
        self.course = self.entrance[2]
        self.now = 0.
        self.path = []
        self.stamps = {'global': 0.}
        self.responses = 0
        self.feature = self.entered = self.loop_trace = self.vision_key = self.portal = None
        self.vision = SimpleNamespace(reset=lambda: None)
        self.events = []
        self.observed_targets = []

    def note(self, message):
        self.events.append((message, self.here))

    def camera(self):
        self.see(self.now)
        self.view = RoadView(self.grid, self.walk, ORIGIN, RESOLUTION)
        if self.vision_key:
            # Deterministic visual fixture. Only return a crop if its near canopy
            # is within this exposure's field of view; no map landmarks reach the skill.
            exit = self.vision_key[0] == 'exit'
            point = (0., -11.) if exit else self.crop_point
            angle = math.atan2(point[1]-self.pose[1], point[0]-self.pose[0])
            self.responses += 1
            if self.vision_key[0] == 'crop' and getattr(self, 'row_reobserve', False):
                plants = [(x,y) for x in (-4.7,-3.,-1.2,1.2,3.,4.7)
                          for y in (-7.65,-4.65,-1.55,1.55,4.65,7.65)]
                visible = [p for p in plants if abs(wrap(math.atan2(
                    p[1]-self.pose[1], p[0]-self.pose[0])-self.pose[2])) < math.pi/6]
                if not visible:
                    return
                point = min(visible, key=lambda p: math.dist(self.here, p))
                angle = math.atan2(point[1]-self.pose[1], point[0]-self.pose[0])
            if abs(wrap(angle-self.pose[2])) < math.pi/6 and math.dist(point, self.here) < 4.9:
                if exit and any(self.truth[cell(xy)] for xy in np.linspace(self.here, point, 120)):
                    return
                self.images.append(SimpleNamespace(stamp=self.now, point=point, pose=self.pose,
                                                   heading=-math.pi/2 if exit else (
                                                       getattr(self, 'door_normal', 0.)
                                                       if self.vision_key[0]=='door' else None)))

    def exercise(self, step, next_step=None):
        self.vision_key = None  # Production stops the previous vision job between skills.
        self.camera()
        skill = self.run_skill(step, next_step)
        for i in range(2200):
            try:
                next(skill)
            except StopIteration:
                return
            x,y,yaw = self.pose
            dt = .18
            slip = self.search_turn_slip if self.vision_key and self.vision_key[0] == 'exit' else .008
            travel = dt*(self.linear+slip*abs(self.angular))
            self.pose = (x+travel*math.cos(yaw), y+travel*math.sin(yaw), wrap(yaw+dt*self.angular))
            if self.portal and crossed_threshold(self.portal, (x, y), self.here):
                self.crossed = True
            if self.loop_trace:
                self.loop_trace.observe(self.here)
            self.now += dt
            if i % 2 == 0:
                self.camera()
            if self.truth[cell(self.here)] == 100:
                raise AssertionError(('kinematic collision', self.pose, step))
        raise AssertionError(('timed out', self.pose, step, self.events))


class DepthExitReplay(OnlineReplay):
    """Require a two-jamb depth fit for exit observations; model class is a fixture."""

    search_turn_slip = .08

    def camera(self):
        checking_exit = self.portal is not None or self.vision_key and self.vision_key[0] == 'exit'
        if checking_exit and obstacle_distance(self.truth, self.cell(), RESOLUTION, .9) < .42:
            raise AssertionError(('chassis clearance', self.pose))
        if not self.vision_key or self.vision_key[0] != 'exit':
            return super().camera()
        self.see(self.now)
        self.view = RoadView(self.grid, self.walk, ORIGIN, RESOLUTION)
        if self.now-getattr(self, 'last_exposure', -10.) < 1.15:
            return
        self.last_exposure = self.now
        self.responses += 1
        x, y, yaw = self.pose
        width = 200
        fx = width*.5/math.tan(math.pi/6)
        lateral = ((width*.5-np.arange(width))/fx)[:, None]
        ranges = np.arange(.05, 5., .04)[None, :]
        xx = x + ranges*(math.cos(yaw)-lateral*math.sin(yaw))
        yy = y + ranges*(math.sin(yaw)+lateral*math.cos(yaw))
        cols = np.floor((xx-ORIGIN[0])/RESOLUTION).astype(int).clip(0, self.grid.shape[1]-1)
        rows = np.floor((yy-ORIGIN[1])/RESOLUTION).astype(int).clip(0, self.grid.shape[0]-1)
        first_hit = np.where(self.truth[rows, cols] == 100, ranges, np.inf).min(axis=1)
        depth = np.tile(first_hit, (96, 1))
        for _, (point, heading) in depth_openings(depth, fx, width*.5, self.pose):
            if math.dist(point, (0., -11.)) < .4:
                self.images.append(SimpleNamespace(stamp=self.now, point=point, heading=heading, pose=self.pose))


class OnlineRouteReplayTest(unittest.TestCase):
    def test_stalled_odometry_brakes_and_returns_to_planner(self):
        robot = OnlineReplay()
        robot.speed_limit = .8
        robot.grid[:] = 0
        robot.walk[:] = True
        robot.view = RoadView(robot.grid, robot.walk, ORIGIN, RESOLUTION)
        motion = robot.drive_path(robot.view.path_to(robot.here, (-4.,0.)))
        with self.assertRaises(StopIteration) as done:
            for _ in range(20):
                next(motion)
                robot.now += .1  # Wheels commanded, measured pose stays put.
        self.assertFalse(done.exception.value)
        self.assertEqual(robot.linear, 0.)
        self.assertTrue(any('运动复核' in msg for msg,_ in robot.events))

    def test_passed_candidate_returns_to_station_before_confirming(self):
        robot = OnlineReplay()
        # Isolate recovery control while feeding two independently stamped maps.
        station, gate = (-5.6,0.), (-5.,0.)
        robot.pose = (-3.5,0.,0.)
        memory = CrossingMemory()
        memory.observe([Junction(gate, frozenset(('left','forward','back')), frozenset())],
                       station, 0., 1.)
        robot.grid[:] = 0
        robot.walk[:] = True
        robot.view = RoadView(robot.grid, robot.walk, ORIGIN, RESOLUTION)
        robot.view.crossing_at = lambda *_: CROSSING_ARMS
        review = robot.review_crossing(memory, [])
        next(review)
        self.assertLess(math.dist(robot.xy(robot.path[-1]),station), RESOLUTION)
        robot.pose = (*station, 0.)
        next(review)
        robot.stamps['global'] += 1.
        with self.assertRaises(StopIteration) as done:
            next(review)
        self.assertEqual(done.exception.value.point, gate)
        self.assertTrue(any('已驶过=True' in msg for msg,_ in robot.events))

    def test_right_panel_in_front_sector_fails_live_and_recorded_door_checks(self):
        robot = OnlineReplay()
        panel = (1.75, -10.8)
        self.assertTrue(robot.watch_sector(panel, 'front'))
        robot.now = 5.
        def pair(a,b):
            robot.images = [SimpleNamespace(stamp=i+1, point=panel, heading=h)
                            for i,h in enumerate((a,b))]
            return robot.match(lambda p: robot.watch_sector(p, 'front'), outward=0.)
        self.assertIsNone(pair(-math.pi/2, -math.pi/2))
        self.assertIsNone(pair(None, None))
        self.assertIsNone(pair(math.radians(47), math.radians(40)))
        self.assertIsNotNone(pair(.03, .01))
        robot.observed_targets = [(Feature('door', (6.9,0.), 0.), ''),
                                  (Feature('door', panel, -math.pi/2), '')]
        robot.exercise({'do':'seek','target':'door','side':'front'}, 'approach')
        self.assertEqual(robot.feature.point, (6.9,0.))
        self.assertEqual(robot.feature.requested_heading, 0.)

    def test_same_bank_is_not_two_banks_and_axis_rotates_with_lane(self):
        robot = OnlineReplay()
        robot.now = 10.
        robot.images = [SimpleNamespace(stamp=i, point=p) for i,p in enumerate(
            [(-1.,2.), (-1.05,2.1), (-1.2,2.2), (1.,2.1), (1.,-2.)])]
        self.assertEqual(set(robot.confirmed_banks((0.,0.), math.pi/2)), {1})
        robot.images.append(SimpleNamespace(stamp=7.,point=(1.05,2.05)))
        self.assertEqual(set(robot.confirmed_banks((0.,0.), math.pi/2)), {1,-1})

    def test_manual_handover_with_one_bank_counts_two_distinct_left_rows(self):
        robot = OnlineReplay()
        robot.speed_limit = .65
        robot.course = math.pi/2
        for y in np.arange(.3,3.46,.15):
            robot.pose = (-6.33,y,robot.course)
            robot.camera()
        robot.pose = (-6.334,3.46,.332)
        robot.now = 5.
        # Recorded gate and first three detections at the December 4 handoff.
        gate = Junction((-6.334,3.25),frozenset(('right','forward','back')),frozenset(('right',)))
        robot.manual_gates = [gate]
        robot.images = [SimpleNamespace(stamp=t,point=p) for t,p in enumerate(
            [(-4.765,4.426),(-4.231,4.917),(-4.226,4.910)],start=1)]
        self.assertEqual(set(robot.confirmed_banks(gate.point,0.)),{1})
        memory = dict(counted=[],ordered=[],origin=robot.entrance[:2],fresh=True)
        robot.run_skill = lambda step,_: robot._seek_junction(step,None,None,None,memory)
        robot.exercise({'target':'row','ordinal':2,'side':'left','area':True})
        self.assertEqual(len(memory['counted']),2)
        for point,y in zip(memory['counted'],(3.11,6.21)):
            self.assertAlmostEqual(point[1],y,delta=.50)

    def test_narrow_exit_requires_a_known_way_back_to_turning_room(self):
        from camera_processing.frontier_planner import traversable
        robot = OnlineReplay()
        rows,cols = np.indices(robot.grid.shape)
        x=ORIGIN[0]+(cols+.5)*RESOLUTION
        y=ORIGIN[1]+(rows+.5)*RESOLUTION
        for closed in (True,False):
            wall = (abs(y)>.42) & ((x<.65) | closed)
            robot.grid[:] = np.where(wall,100,0)
            robot.walk = traversable(robot.grid,RESOLUTION,clearance=.50)
            road = RoadView(robot.grid,robot.walk,ORIGIN,RESOLUTION)
            route = road.gap_exit((0.,0.),0.,0.)
            if closed:
                self.assertIsNone(route)
            else:
                self.assertIsNotNone(route)
                self.assertGreater(route[0],.65)

    def test_handover_completes_saved_bank_with_only_the_opposite_bank_in_view(self):
        robot = OnlineReplay()
        robot.course = math.pi/2
        robot.pose = (-6.334,3.25,0.)
        robot.now = 5.
        gate = Junction(robot.here,frozenset(('right','forward','back')),frozenset(('right',)))
        robot.manual_gates = [gate]
        robot.images = [SimpleNamespace(stamp=t,point=p) for t,p in enumerate(
            [(-4.231,4.917),(-4.226,4.910)], start=1)]
        saved = dict(gate=gate,angle=0.,axis=robot.course,banks={-1:(-4.5,1.58)},
                     views=[],station=robot.here,attempts=1)
        memory = dict(counted=[],ordered=[],origin=robot.entrance[:2],fresh=True,partial_rows=[saved])
        robot.run_skill = lambda step,_: robot._seek_junction(step,None,None,None,memory)
        robot.exercise({'target':'row','ordinal':1,'side':'left','area':True})
        self.assertEqual(memory['counted'],[gate.point])
        self.assertFalse(memory['partial_rows'])
        self.assertTrue(any('交还后双侧作物已确认' in msg for msg,_ in robot.events))

    def test_single_sided_outer_road_cannot_be_the_last_crop_row(self):
        robot = self.crop_and_door_robot()
        robot.pose = (0.,7.2,math.pi/2)
        robot.course = math.pi/2
        robot.feature = Feature('branch', (0.,6.21), robot.course)
        with self.assertRaises(SearchExhausted):
            robot.exercise({'do':'seek','target':'row','search_axis':'front','order':'last'})
        self.assertTrue(any('不计入作物行' in msg for msg,_ in robot.events))
        self.assertFalse(any('现场确认 row' in msg for msg,_ in robot.events))

    def test_exit_revisits_matching_patrol_hint_and_confirms_with_fresh_frames(self):
        robot = OnlineReplay()
        robot.truth[:] = robot.grid[:] = 0
        robot.pose = (-4.,-8.,0.)
        robot.patrol_hints = [PatrolHint(('exit',''),(0.,10.),(-4.,-7.),0.),
                              PatrolHint(('exit',''),(.4,-10.8),(0.,-8.),-math.pi/2,True)]
        robot.exercise({'do':'seek','target':'door','side':'right'},'exit')
        visits = [m for m,_ in robot.events if '采用巡检线索' in m]
        self.assertEqual(len(visits),1)
        self.assertIn('(0.0, -8.0)',visits[0])
        self.assertEqual(robot.feature.point,(0.,-11.))
        self.assertGreaterEqual(robot.responses,2)

    def test_offset_post_requires_a_lane_change_before_the_straight_pass(self):
        from camera_processing.frontier_planner import traversable
        robot = OnlineReplay()
        robot.pose = (0.,0.,0.)
        rows,cols = np.indices(robot.grid.shape)
        x,y = ORIGIN[0]+(cols+.5)*RESOLUTION, ORIGIN[1]+(rows+.5)*RESOLUTION
        post = (x-1.7)**2+(y-.11)**2 <= .20**2
        robot.grid[:] = np.where(post | (abs(y)>.99),100,0)
        robot.walk = traversable(robot.grid,RESOLUTION,robot.cell(),clearance=.50)
        robot.view = RoadView(robot.grid,robot.walk,ORIGIN,RESOLUTION)
        flanks = robot.view.gap_flanks(robot.here,0.)
        self.assertIsNotNone(flanks)
        motion = robot.pass_flank(0.,[])
        for _ in range(1200):
            try:
                next(motion)
            except StopIteration as done:
                self.assertTrue(done.value,robot.events)
                break
            x,y,heading = robot.pose
            if 1.55 < x < 1.9:
                self.assertLess(y,-.38)
                self.assertAlmostEqual(robot.angular,0.)
            dt = .1
            robot.pose = (x+dt*robot.linear*math.cos(heading),y+dt*robot.linear*math.sin(heading),
                          wrap(heading+dt*robot.angular))
            robot.now += dt
            self.assertTrue(robot.view.footprint_clear(robot.here,robot.pose[2],known=True))
        else:
            self.fail('绕柱超时')
        self.assertGreater(robot.here[0],2.3)

    def test_straight_gap_requires_known_swept_width_and_exits_before_looking(self):
        from camera_processing.frontier_planner import traversable
        for gap,fill,passes in ((.82,100,True),(.60,100,False),(.60,-1,False)):
            with self.subTest(gap=gap,fill=fill):
                robot = OnlineReplay()
                robot.pose = (0.,0.,0.)
                rows,cols = np.indices(robot.grid.shape)
                x = ORIGIN[0]+(cols+.5)*RESOLUTION
                y = ORIGIN[1]+(rows+.5)*RESOLUTION
                robot.grid[:] = np.where((x>.55)&(x<1.35)&(abs(y)>gap/2),fill,0)
                robot.walk = traversable(robot.grid,RESOLUTION,robot.cell(),clearance=.50)
                robot.view = RoadView(robot.grid,robot.walk,ORIGIN,RESOLUTION)
                action = robot.pass_row_gap(0.,robot.here,[])
                for _ in range(340):
                    try:
                        next(action)
                    except StopIteration as result:
                        self.assertEqual(result.value,passes)
                        break
                    self.assertEqual(robot.angular,0.)
                    robot.pose = (robot.pose[0]+.1*robot.linear,0.,0.)
                    robot.now += .1
                    self.assertTrue(robot.view.footprint_clear(robot.here,0.,known=True))
                else:
                    self.fail('直穿未结束')
                if passes:
                    self.assertGreater(robot.here[0],1.35)
                    self.assertTrue(robot.walk[robot.cell()])
                else:
                    self.assertEqual(robot.pose,(0.,0.,0.))

    def test_stalled_camera_turn_moves_to_free_ground_for_exit_and_crop(self):
        from camera_processing.frontier_planner import traversable
        for kind in ('exit','crop'):
            with self.subTest(kind=kind):
                robot = OnlineReplay()
                robot.pose = (0.,0.,0.)
                robot.grid[:] = 0
                robot.grid[cell((0.,.65))] = 100
                robot.walk = traversable(robot.grid,RESOLUTION,robot.cell())
                robot.view = RoadView(robot.grid,robot.walk,ORIGIN,RESOLUTION)
                robot.vision_start(kind)
                action = robot.observe_heading(math.pi/2,relocate=True)
                for _ in range(600):
                    try:
                        next(action)
                    except StopIteration as result:
                        self.assertTrue(result.value)
                        break
                    x,y,yaw = robot.pose
                    # Reproduce the reported failure: turning stalls here but
                    # forward motion is possible. Rotation works at a new station.
                    angular = robot.angular if math.hypot(x,y)>.4 else 0.
                    robot.pose = (x+.1*robot.linear*math.cos(yaw), y+.1*robot.linear*math.sin(yaw),
                                  wrap(yaw+.1*angular))
                    robot.now += .1
                    robot.stamps['global'] = robot.now
                    self.assertTrue(robot.view.footprint_clear(robot.here,robot.pose[2],known=True))
                else:
                    self.fail('未从受阻的观察姿态换位')
                self.assertGreater(math.dist(robot.here,(0.,0.)),.4)
                self.assertLess(abs(wrap(robot.pose[2]-math.pi/2)),.07)

    def test_visual_confirmation_during_turn_stops_rotation(self):
        robot = OnlineReplay()
        robot.grid[:] = 0
        robot.walk = robot.grid == 0
        robot.view = RoadView(robot.grid,robot.walk,ORIGIN,RESOLUTION)
        action = robot.observe_heading(math.pi/2,relocate=True,stop=lambda: robot.responses>=2)
        next(action)
        self.assertGreater(robot.angular,0.)
        robot.responses = 2
        next(action)
        self.assertEqual((robot.linear,robot.angular),(0.,0.))
        robot.stamps['global'] += .1
        with self.assertRaises(StopIteration) as finished:
            next(action)
        self.assertTrue(finished.exception.value)

    def test_tracked_detour_past_post_on_observed_ground(self):
        from camera_processing.frontier_planner import traversable
        robot = OnlineReplay()
        robot.pose = (0., 0., 0.)
        rows, cols = np.indices(robot.grid.shape)
        x = ORIGIN[0]+(cols+.5)*RESOLUTION
        y = ORIGIN[1]+(rows+.5)*RESOLUTION
        robot.grid[:] = np.where((x-.9)**2 + y*y < .18**2, 100, 0)
        robot.walk = traversable(robot.grid,RESOLUTION,robot.cell())
        robot.view = RoadView(robot.grid,robot.walk,ORIGIN,RESOLUTION)
        robot.speed_limit = .4
        motion = robot.bypass_obstacle(0., robot.here, set())
        for _ in range(500):
            try:
                next(motion)
            except StopIteration as done:
                self.assertTrue(done.value)
                break
            x,y,yaw = robot.pose
            robot.pose = (x+.1*robot.linear*math.cos(yaw), y+.1*robot.linear*math.sin(yaw),
                          wrap(yaw+.1*robot.angular))
            robot.now += .1
            self.assertTrue(robot.view.footprint_clear(robot.here, robot.pose[2], known=True))
        else:
            self.fail('绕过单柱未到达空闲目标')
        self.assertGreater(robot.here[0], 1.2)

    def test_record_and_stop_on_the_same_sightline(self):
        for effect in ('record', 'stop'):
            with self.subTest(effect=effect):
                robot = OnlineReplay()
                robot.truth[:] = 0
                robot.crop_point = (-1., 0.)
                robot.speed_limit = .35
                robot.exercise({'do':'advance', 'distance':3.,
                                'watch':{'target':'door', 'effect':effect, 'side':'front'}})
                self.assertTrue(any('途中确认 door' in msg for msg, _ in robot.events))
                if effect == 'record':
                    self.assertAlmostEqual(robot.here[0], -3., delta=.22)
                    robot.exercise({'do':'seek','target':'door','side':'front'}, 'approach')
                    self.assertEqual(robot.feature.point, robot.crop_point)
                else:
                    self.assertLess(robot.here[0], -5.)
                    self.assertEqual(robot.linear, 0.)

    def test_watch_crossroad_at_different_locations_and_reject_t(self):
        for at, four_way in [(-3., True), (-1.5, True), (-3., False)]:
            with self.subTest(at=at, four_way=four_way):
                robot = OnlineReplay()
                robot.speed_limit = .45
                rows, cols = np.indices(robot.truth.shape)
                x = ORIGIN[0]+(cols+.5)*RESOLUTION
                y = ORIGIN[1]+(rows+.5)*RESOLUTION
                branch = (abs(x-at)<.93) & ((y>0) | four_way)
                robot.truth[:] = np.where((abs(y)<.93) | branch, 0, 100)
                step = {'do':'advance', 'distance':6.,
                        'watch':{'target':'crossroad','effect':'turn','turn_side':'left'}}
                if four_way:
                    robot.exercise(step)
                    self.assertLess(math.dist(robot.here, (at,0.)), .4)
                    self.assertAlmostEqual(robot.pose[2], math.pi/2, delta=.15)
                else:
                    with self.assertRaisesRegex(Unmet, '0/1'):
                        robot.exercise(step)
                    self.assertFalse(any('途中确认' in s for s,_ in robot.events))

    def test_watch_turns_past_partial_post_into_observed_right_arm(self):
        robot = OnlineReplay()
        robot.speed_limit = .8
        rows,cols = np.indices(robot.truth.shape)
        x,y = ORIGIN[0]+(cols+.5)*RESOLUTION, ORIGIN[1]+(rows+.5)*RESOLUTION
        cross = (abs(y)<.95) | (abs(x+2.7)<1.42)
        post = (abs(x+2.7)<.14) & (abs(y+1.1)<.18)
        robot.truth[:] = np.where(cross & ~post, 0, 100)
        robot.exercise({'do':'advance','distance':5.5,'watch':{
            'target':'crossroad','effect':'turn','turn_side':'right'}}, 'seek')
        self.assertEqual(robot.feature.kind,'branch')
        self.assertLess(robot.here[1],-.65)
        self.assertLess(abs(robot.here[0]+2.7),1.42)

    def test_reverse_along_bent_trail_to_a_distant_wide_point(self):
        from camera_processing.frontier_planner import traversable
        robot = OnlineReplay()
        robot.pose = (0.,0.,0.)
        rows,cols = np.indices(robot.grid.shape)
        x = ORIGIN[0]+(cols+.5)*RESOLUTION
        y = ORIGIN[1]+(rows+.5)*RESOLUTION
        midline = lambda x: .24*np.maximum(0.,-x-.3)
        robot.grid[:] = np.where((abs(y-midline(x)) < .58) | (x < -2.5),0,100)
        robot.walk = traversable(robot.grid,RESOLUTION,robot.cell())
        robot.view = RoadView(robot.grid,robot.walk,ORIGIN,RESOLUTION)
        robot.approach_track = [(s,midline(s)) for s in np.arange(-3.5,.01,.055)]
        recovery = robot.retreat_for_turn()
        for _ in range(420):
            try:
                next(recovery)
            except StopIteration as done:
                self.assertTrue(done.value)
                break
            x,y,yaw = robot.pose
            dt = .18
            robot.pose = (x+dt*robot.linear*math.cos(yaw), y+dt*robot.linear*math.sin(yaw),
                          wrap(yaw+dt*robot.angular))
            robot.now += dt
            self.assertTrue(robot.view.footprint_clear(robot.here,robot.pose[2],known=True))
        else:
            self.fail('recovery timed out')
        self.assertLess(robot.here[0],-2.5)
        self.assertTrue(any('分段找宽处' in msg for msg,_ in robot.events))

    def test_non_exit_turn_recovers_from_inside_planning_margin(self):
        robot = OnlineReplay()
        robot.pose = (0., 0., 0.)
        robot.grid[:] = 0
        # An obstacle beside the front wheel blocks rotation but permits reverse.
        robot.grid[cell((.16, .36))] = 100
        from camera_processing.frontier_planner import traversable
        robot.walk = traversable(robot.grid, RESOLUTION, robot.cell())
        robot.view = RoadView(robot.grid, robot.walk, ORIGIN, RESOLUTION)
        robot.vision_start('door')
        robot.approach_track.append((-.65, 0.))
        self.assertTrue(robot.tight_turn(math.pi/2))
        move = robot.retreat_for_turn()
        next(move)
        self.assertLess(robot.linear, 0.)
        self.assertEqual(robot.angular, 0.)
        robot.pose = (-.62, 0., 0.)
        with self.assertRaises(StopIteration) as finished:
            next(move)
        self.assertTrue(finished.exception.value)

    def crop_and_door_robot(self, door=(0.,11.), normal=math.pi/2):
        class SceneReplay(OnlineReplay):
            def camera(self):
                if self.vision_key and self.vision_key[0] == 'door':
                    self.crop_point = door
                super().camera()
        robot = SceneReplay()
        robot.door_normal = normal
        robot.speed_limit = 1.
        return robot

    def test_two_last_rows_then_front_door_from_december_log(self):
        items = [
            {'原文':'以1米/秒的速度行驶','动作':'调速'},
            {'原文':'先到左边最后一条作物行寻一圈','动作':'巡检','目标':'作物行'},
            {'原文':'再到对面右边最后一条作物行寻一圈','动作':'巡检','目标':'作物行'},
            {'原文':'最后停在对面门前一米处','动作':'靠近','目标':'门','方位':'前'},
        ]
        route = compile_semantics({'动作序列':items},'，'.join(item['原文'] for item in items))
        self.assertEqual([step['do'] for step in route],
                         ['speed','seek','enter','patrol','seek','enter','patrol','seek','approach'])
        robot = self.crop_and_door_robot(door=(6.94,0.),normal=0.)
        robot.speed_limit = route[0]['speed']
        gates = []
        for i,step in enumerate(route[1:],1):
            robot.exercise(step, route[i+1]['do'] if i+1<len(route) else None)
            if step.get('target')=='row':
                gates.append(robot.feature.point)
        self.assertLess(math.dist(gates[0],(-6.,6.21)),.45)
        # The manifold seals the -6.21 mouth on this approach. The outer
        # wall aisle at -9.7 is open but has plants on only one side.
        self.assertLess(math.dist(gates[1],(6.,-3.11)),.45)
        self.assertEqual(sum('本行已完成' in m for m,_ in robot.events), 2)
        self.assertLess(math.dist(robot.here,(5.94,0.)),.15)

    def test_logged_second_row_turn_keeps_outgoing_aisle(self):
        robot = self.crop_and_door_robot()
        robot.exercise({'do':'turn','side':'left'})
        second = {'do':'seek','target':'row','ordinal':2}
        robot.exercise(second)
        robot.exercise({'do':'enter'})
        robot.exercise({'do':'traverse_row','watch':{
            'target':'crossroad','ordinal':1,'effect':'turn','turn_side':'right'}}, 'seek')
        center = robot.feature.point
        self.assertLess(robot.here[1], center[1]-.65)
        robot.exercise(dict(second, search_axis='front'))
        gates = [point for msg,point in robot.events if '现场确认 row 第' in msg][-2:]
        self.assertTrue(all(abs(point[0]-center[0]) < .75 for point in gates))
        self.assertLess(gates[1][1], gates[0][1]-1.)
        self.assertAlmostEqual(wrap(robot.feature.heading), 0., delta=.15)
        robot.exercise({'do':'enter'})
        robot.exercise({'do':'patrol'})
        robot.exercise({'do':'seek','target':'door','side':'left'})
        robot.exercise({'do':'approach','distance':1.})
        self.assertAlmostEqual(math.dist(robot.here,(0.,11.)), 1., delta=.10)

    def test_december_fourth_logged_plan_reaches_requested_row_and_exits(self):
        items = [{'原文':text, '动作':verb} for text,verb in [
            ('以一米/秒的速度行驶','调速'), ('先穿过左边第二条作物行','穿过'),
            ('遇到十字路口右拐','转向'), ('遇到对面第二条作物行去寻一圈','绕行'),
            ('最后从右门出去','穿过')]]
        plan = compile_semantics({'动作序列':items}, '，'.join(i['原文'] for i in items))
        robot = self.crop_and_door_robot()
        for index,step in enumerate(plan):
            if 'speed' in step:
                robot.speed_limit = step['speed']
            robot.exercise(step, plan[index+1]['do'] if index+1 < len(plan) else None)
            if 'watch' in step:
                self.assertEqual(robot.feature.kind,'branch')
                self.assertLess(math.dist(robot.feature.point,(0.,6.21)),.7)
                self.assertLess(robot.here[1],robot.feature.point[1]-.65)
            if step.get('search_axis')=='front':
                self.assertEqual(step.get('ordinal'),2)
                self.assertAlmostEqual(robot.feature.heading,0.,delta=.2)
        self.assertTrue(any('本行已完成' in msg for msg,_ in robot.events))
        self.assertTrue(robot.crossed)

    def test_december_fourth_afternoon_plan_patrols_then_stops_at_front_door(self):
        phrases = [('以1米/秒的速度行驶','调速'),('先穿过左边第二条作物行','穿过'),
                   ('遇到十字路口到右拐','转向'),('遇到第一条作物行进去寻一圈','进入'),
                   ('最后停在对面门前1米','返回入口')]
        items = [{'原文':q,'动作':verb} for q,verb in phrases]
        items[-1].update(目标='门',方位='左')
        plan = compile_semantics({'动作序列':items},'，'.join(q for q,_ in phrases))
        robot = self.crop_and_door_robot(door=(7.,0.),normal=0.)
        # Place a post on the left approach. The planner only receives the
        # camera fan as it moves, not this fixture's world geometry.
        rows,cols = np.indices(robot.truth.shape)
        x,y = ORIGIN[0]+(cols+.5)*RESOLUTION, ORIGIN[1]+(rows+.5)*RESOLUTION
        robot.truth[(x+5.87)**2+(y-1.83)**2 <= .20**2] = 100
        for i,step in enumerate(plan):
            robot.exercise(step,plan[i+1]['do'] if i+1<len(plan) else None)
            if step.get('target')=='row' and step.get('ordinal')==2:
                self.assertAlmostEqual(robot.feature.point[1],6.21,delta=.5)
            elif step.get('target')=='row' and step.get('ordinal')==1:
                self.assertAlmostEqual(robot.feature.point[1],3.11,delta=.5)
        self.assertTrue(any('柱后转向净空已复核' in s for s,_ in robot.events))
        self.assertTrue(any('本行已完成' in s for s,_ in robot.events))
        self.assertAlmostEqual(math.dist(robot.here,(7.,0.)),1.,delta=.12)

    def test_relative_rows_on_measured_aisle(self):
        for order in ('last','middle','first'):
            with self.subTest(order=order):
                robot = self.crop_and_door_robot()
                robot.exercise({'do':'turn','side':'left'})
                robot.exercise({'do':'seek','target':'row','order':order})
                gates = [p for msg,p in robot.events if '现场确认 row 第' in msg]
                if order == 'first':
                    self.assertEqual(len(gates), 1)
                    robot.exercise({'do':'seek','target':'row','order':'other'})
                    self.assertGreater(math.dist(robot.feature.point,gates[0]), 1.)
                else:
                    self.assertGreaterEqual(len(gates), 2)
                    idx = -1 if order=='last' else (len(gates)-1)//2
                    self.assertLess(math.dist(robot.here,gates[idx]), .4)

    def test_after_second_row_only_a_plain_road_remains_then_left_door(self):
        robot = self.crop_and_door_robot()
        route = [{'do':'turn','side':'left'}, {'do':'seek','target':'row','ordinal':2},
                 {'do':'enter'}, {'do':'traverse_row'}, {'do':'seek','target':'crossroad'},
                 {'do':'turn','side':'left'},
                 {'do':'seek','target':'opening','search_axis':'front','order':'last'},
                 {'do':'enter'}, {'do':'patrol'}, {'do':'seek','target':'door','side':'left'},
                 {'do':'approach','distance':1.}]
        for i, step in enumerate(route):
            robot.exercise(step, route[i+1]['do'] if i+1 < len(route) else None)
            if step.get('target') == 'opening':
                self.assertAlmostEqual(robot.feature.point[1], 9.7, delta=.45)
                self.assertIsNone(robot.feature.crop)
                self.assertAlmostEqual(robot.last_confirmed_row.point[1], 6.21, delta=.45)
        self.assertTrue(any('实测通道结束' in msg for msg,_ in robot.events))
        self.assertTrue(any('已巡至道路' in msg for msg,_ in robot.events))
        self.assertAlmostEqual(math.dist(robot.here,(0.,11.)), 1., delta=.10)

    def test_door_search_moves_on_fully_known_map(self):
        robot = OnlineReplay()
        robot.truth[:] = robot.grid[:] = 0
        robot.speed_limit = .5
        robot.crop_point = (.2, 0.)
        robot.exercise({'do':'seek','target':'door','side':'front'})
        self.assertTrue(any('换到观察位' in msg for msg,_ in robot.events))
        self.assertEqual(robot.feature.point, robot.crop_point)

    def test_front_second_row_patrol_then_left_door(self):
        robot = self.crop_and_door_robot()
        robot.exercise({'do':'seek','target':'row','search_axis':'front','ordinal':2})
        gates = [point for msg,point in robot.events if '现场确认 row 第' in msg]
        self.assertEqual(len(gates), 2)
        self.assertGreater(math.dist(*gates), 1.)
        self.assertGreaterEqual(gates[1][0], gates[0][0]-.75)
        robot.exercise({'do':'enter'})
        robot.exercise({'do':'patrol'})
        robot.exercise({'do':'seek','target':'door','side':'left'})
        robot.exercise({'do':'approach','distance':1.})
        self.assertAlmostEqual(math.dist(robot.here,(0.,11.)), 1., delta=.22)

    def test_right_second_row_behind_post_then_patrol_and_exit(self):
        robot = self.crop_and_door_robot()
        rows,cols = np.indices(robot.truth.shape)
        x = ORIGIN[0]+(cols+.5)*RESOLUTION
        y = ORIGIN[1]+(rows+.5)*RESOLUTION
        robot.truth[(x+5.87)**2+(y+1.83)**2 <= .20**2] = 100
        robot.exercise({'do':'turn','side':'right'})
        robot.exercise({'do':'seek','target':'row','ordinal':2})
        gates = [p for message,p in robot.events if '现场确认 row 第' in message]
        self.assertEqual(len(gates),2)
        for point,expected in zip(gates,[(-6.,-3.11),(-6.,-6.22)]):
            self.assertLess(math.dist(point,expected),.85)
        robot.exercise({'do':'enter'})
        robot.exercise({'do':'patrol'})
        self.assertTrue(any('本行已完成 1 趟巡检' in m for m,_ in robot.events))
        robot.exercise({'do':'seek','target':'door','side':'right'},'exit')
        robot.exercise({'do':'exit'})
        self.assertTrue(robot.crossed)

    def test_tight_exit_turn_requires_an_observed_retreat(self):
        robot = OnlineReplay()
        robot.pose = (0., 0., 0.)
        robot.grid[:] = 0
        robot.grid[:, cell((.65, 0.))[1]] = 100
        robot.walk = robot.grid == 0
        robot.view = RoadView(robot.grid, robot.walk, ORIGIN, RESOLUTION)
        robot.vision_start('exit')
        self.assertTrue(robot.tight_turn(math.pi))
        robot.approach_track.append((-.4, 0.))
        robot.walk[cell((-.2, 0.))] = False
        with self.assertRaises(StopIteration) as stopped:
            next(robot.retreat_for_turn())
        self.assertFalse(stopped.exception.value)
        self.assertEqual(robot.linear, 0.)
        robot.walk[cell((-.2, 0.))] = True
        retreat = robot.retreat_for_turn()
        next(retreat)
        self.assertLess(robot.linear, 0.)
        robot.pose = (-.37, 0., 0.)
        with self.assertRaises(StopIteration) as finished:
            next(retreat)
        self.assertTrue(finished.exception.value)
        self.assertEqual(robot.linear, 0.)

    def test_first_row_patrol_returns_from_observed_dead_end_then_exits(self):
        robot = DepthExitReplay()
        robot.speed_limit = .3
        robot.crop_point = (-3.8, 1.9)
        robot.exercise({'do': 'turn', 'side': 'left'})
        robot.exercise({'do': 'seek', 'target': 'row', 'ordinal': 1})
        gate = robot.here
        self.assertLess(math.dist(gate, (-6., 3.11)), .5)
        robot.exercise({'do': 'enter'})
        robot.exercise({'do': 'patrol'})
        self.assertLess(math.dist(robot.here, gate), .3)
        self.assertTrue(any('完成死胡同巡检' in m for m, _ in robot.events))
        robot.exercise({'do': 'seek', 'target': 'door', 'side': 'right'}, next_step='exit')
        robot.exercise({'do': 'exit'})
        self.assertTrue(robot.crossed)

    def test_cross_row_takes_door_branch_only_at_verified_dead_end(self):
        for side, ordinal, plant, dead_end in [('left',1,(-3.8,1.9),True),
                                               ('right',2,(-3.,-4.65),False)]:
            with self.subTest(side=side):
                class DoorReplay(OnlineReplay):
                    def camera(self):
                        if self.vision_key and self.vision_key[0]=='door':
                            self.crop_point = (0.,11.)
                        super().camera()
                robot = DoorReplay()
                robot.door_normal = math.pi/2
                robot.speed_limit = .6
                robot.crop_point = plant
                robot.exercise({'do':'turn','side':side})
                robot.exercise({'do':'seek','target':'row','ordinal':ordinal})
                robot.exercise({'do':'enter'})
                robot.exercise({'do':'traverse_row','if_blocked':[
                    {'do':'seek','target':'door','side':'left'}, {'do':'approach','distance':1.5}]})
                self.assertEqual(any('确认行末封堵' in m for m,_ in robot.events), dead_end)
                if dead_end:
                    self.assertAlmostEqual(math.dist(robot.here,(0.,11.)),1.5,delta=.22)
                else:
                    self.assertTrue(any('完成穿行' in m for m,_ in robot.events))
                    self.assertFalse(any('核实 door' in m for m,_ in robot.events))

    def test_crossroad_at_exit_of_first_right_row(self):
        robot = OnlineReplay()
        robot.speed_limit = 1.
        robot.crop_point = (-3.9, -2.2)
        robot.exercise({'do': 'turn', 'side': 'right'})
        robot.exercise({'do': 'seek', 'target': 'row', 'ordinal': 1})
        robot.exercise({'do': 'enter'})
        robot.exercise({'do': 'traverse_row'})
        gate = robot.here
        self.assertLess(math.dist(gate, (0., -3.1)), .45)
        robot.exercise({'do': 'seek', 'target': 'crossroad'})
        self.assertLess(math.dist(robot.here, gate), .45)
        self.assertEqual(robot.feature.kind, 'crossroad')
        robot.exercise({'do': 'turn', 'side': 'left'})
        self.assertLess(abs(wrap(robot.pose[2] - robot.direction('left'))), .15)

    def test_monitor_during_actual_row_traversal(self):
        robot = OnlineReplay()
        robot.speed_limit = .6
        robot.crop_point = (-3.9, -2.2)
        robot.exercise({'do':'turn','side':'right'})
        robot.exercise({'do':'seek','target':'row','ordinal':1})
        robot.exercise({'do':'enter'})
        robot.exercise({'do':'traverse_row', 'watch':{
            'target':'crossroad','effect':'turn','turn_side':'left'}})
        self.assertLess(math.dist(robot.here, (0., -3.1)), .45)
        self.assertAlmostEqual(robot.pose[2], robot.direction('left'), delta=.15)
        self.assertIsNone(robot.loop_trace)

    def test_first_cross_moves_with_unseen_aisle(self):
        for at in (-1.5, 1.8):
            with self.subTest(at=at):
                robot = OnlineReplay()
                rows, cols = np.indices(robot.truth.shape)
                x = ORIGIN[0] + (cols+.5)*RESOLUTION
                y = ORIGIN[1] + (rows+.5)*RESOLUTION
                robot.truth[:] = np.where((abs(y) < .93) | (abs(x-at) < .93), 0, 100)
                self.assertTrue(np.all(robot.grid == -1))
                robot.exercise({'do': 'seek', 'target': 'crossroad'})
                self.assertLess(math.dist(robot.here, (at, 0.)), .35)

    def test_resumed_patrol_counts_only_finished_trips(self):
        robot = OnlineReplay()
        robot.speed_limit = .3
        robot.crop_point = (-3.8, 1.9)
        robot.exercise({'do':'turn','side':'left'})
        robot.exercise({'do':'seek','target':'row','ordinal':1})
        robot.exercise({'do':'enter'})
        robot.exercise({'do':'patrol'})
        robot.feature = None
        robot.exercise({'do':'resume_row'})
        robot.exercise({'do':'patrol','count':2,'total':True})
        self.assertEqual(robot.row_laps, 2)
        self.assertLess(math.dist(robot.here, robot.last_row.point), .3)
        robot.exercise({'do':'patrol','count':2,'total':True})
        self.assertEqual(robot.row_laps, 2)

    def test_immediate_left_turn_at_entrance(self):
        robot = OnlineReplay()
        robot.exercise({'do': 'turn', 'side': 'left'})
        self.assertLess(math.dist(robot.here, robot.entrance[:2]), .2)
        self.assertLess(abs(wrap(robot.pose[2]-math.pi/2)), .1)

    def test_crossing_uses_observed_gate_normal_and_clear_span(self):
        portal = Feature('exit', (5., -3.), math.pi/2)
        self.assertTrue(crossed_threshold(portal, (5.1, -3.1), (5.1, -2.9)))
        self.assertFalse(crossed_threshold(portal, (5.1, -2.9), (5.1, -3.1)))
        self.assertFalse(crossed_threshold(portal, (5.7, -3.1), (5.7, -2.9)))
        self.assertFalse(crossed_threshold(portal, (5., -4.), (5., -2.9)))

    def test_left_turn_observed_row_and_circuit_in_progressively_observed_world(self):
        robot = OnlineReplay()
        robot.exercise({'do':'seek', 'target':'crossroad'})
        self.assertLess(math.dist(robot.here, (0., 0.)), .55)
        robot.exercise({'do':'turn','side':'left'})
        robot.exercise({'do':'seek','target':'row'})
        self.assertLess(math.dist(robot.here, (0., 3.11)), .6)
        robot.exercise({'do':'enter'})
        robot.exercise({'do':'loop'})
        self.assertLess(math.dist(robot.here, (0., 3.11)), .6)
        robot.exercise({'do':'seek', 'target':'door', 'side':'right'}, next_step='exit')
        robot.exercise({'do':'exit'})
        self.assertTrue(robot.crossed)
        self.assertLess(robot.here[1], -11.55)
