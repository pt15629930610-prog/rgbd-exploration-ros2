"""Observation-driven driving skills. All distances and bearings are measured in odom."""

from collections import deque
from dataclasses import dataclass, replace
import math

from .frontier_planner import astar, clear_segment, inside, observation_path
from .online_roads import ARM_YAWS, CROSSING_ARMS, CrossingMemory, Junction, JunctionTracker


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def offset(point, yaw, distance):
    return point[0]+distance*math.cos(yaw), point[1]+distance*math.sin(yaw)


def components(start, end, yaw):
    x, y = end[0]-start[0], end[1]-start[1]
    return x*math.cos(yaw)+y*math.sin(yaw), -x*math.sin(yaw)+y*math.cos(yaw)


def bearing(start, end):
    return math.atan2(end[1]-start[1], end[0]-start[0])


class RouteHistory:
    """Measured odometry polyline with arc-length addresses for recovery nodes."""

    def __init__(self):
        self.track = deque(maxlen=6000)
        self.nodes = deque(maxlen=256)
        self.stage_start = 0.

    def observe(self, point):
        if not self.track:
            self.track.append((0., point))
            self.nodes.append((0., point))
            return
        arc, last = self.track[-1]
        distance = math.dist(last, point)
        if distance >= .08:
            self.track.append((arc+distance, point))

    def begin(self):
        if self.track:
            self.stage_start = self.track[-1][0]

    def checkpoint(self):
        if not self.track or self.track[-1][0]-self.stage_start < .8:
            return
        mid = (self.stage_start+self.track[-1][0])/2
        if mid < self.track[0][0]:
            return
        node = min(self.track, key=lambda entry: abs(entry[0]-mid))
        if not self.nodes or node[0] > self.nodes[-1][0]+.3:
            self.nodes.append(node)

    def candidates(self, here):
        return [node for node in reversed(self.nodes) if node[0] >= self.track[0][0]
                and math.dist(node[1], here) >= .45] if self.track else []


class Unmet(RuntimeError):
    """A requested action could not be verified from the live observations."""


class SearchExhausted(Unmet):
    """No more reachable candidates along this search course."""


class Reobserve(Exception):
    """Unwind the approach to an old viewpoint after a manual reposition."""


class SkipTask(Exception):
    """A verified environmental failure or explicit operator skip."""


@dataclass
class PatrolHint:
    key: tuple
    point: tuple
    station: tuple
    heading: float | None
    panel_only: bool = False


@dataclass
class Feature:
    kind: str
    point: tuple
    heading: float
    crop: tuple | None = None
    approach_yaw: float | None = None
    row_exit: tuple | None = None
    requested_heading: float | None = None


def faces_direction(heading, requested):
    # Adjacent walls can share a bearing from an off-centre entrance. Compare
    # the measured outward normal with the entrance axes, never the camera yaw.
    return requested is None or (heading is not None and
                                 abs(wrap(heading-requested)) < math.pi/4)


def crossed_threshold(portal, previous, current):
    before, ay = components(portal.point, previous, portal.heading)
    after, by = components(portal.point, current, portal.heading)
    if not before < 0. <= after or math.dist(previous[:2], current[:2]) >= .45:
        return False
    lateral = ay + (by-ay)*(-before)/(after-before)
    return abs(lateral) < .38


class LoopTrace:
    """A genuine circuit winds around the observed plant and returns to its own gate."""

    def __init__(self, gate, plant):
        self.trail = [gate]
        self.gate, self.plant, self.last = gate, plant, gate
        self.angle = self.distance = 0.

    def observe(self, point):
        if math.dist(self.trail[-1], point) >= .45:
            self.trail.append(point)
        step = math.dist(self.last, point)
        if step > .65:
            raise Unmet('绕行时位姿不连续，无法核实闭环')
        self.angle += wrap(bearing(self.plant, point)-bearing(self.plant, self.last))
        self.distance += step
        self.last = point

    def closed(self):
        return (self.distance > 3. and math.dist(self.last, self.gate) <= .30
                and abs(self.angle) > 1.85*math.pi)


class MotionSkills:
    def request_help(self, reason):
        handler = getattr(self, 'await_operator', None)
        if handler is None:
            raise Unmet(reason)
        yield from handler(reason)

    """Generators yield at each control tick so camera, map and stop callbacks keep running."""

    def direction(self, side):
        return wrap(self.entrance[2]+{'front': 0., 'back': math.pi,
                                     'left': math.pi/2, 'right': -math.pi/2}[side])

    def in_region(self, point, directions):
        return all(components(self.entrance, point, self.direction(side))[0] > .35 for side in directions)

    @property
    def here(self):
        return self.pose[:2]

    def clear_path(self):
        if self.path:
            self.set_path([])

    def remember_position(self):
        if not hasattr(self, 'approach_track'):
            self.approach_track = deque(maxlen=240)
        if not self.approach_track or math.dist(self.here, self.approach_track[-1]) >= .055:
            self.approach_track.append(self.here)

    def tight_turn(self, error):
        if abs(error) < .15:
            return False
        clearance = self.view.clearance_map[self.cell()]
        if self.vision_key and self.vision_key[0] == 'exit' and abs(error) >= .5:
            if clearance < .46 + .10*abs(error):
                return True
        if not self.skid_turn_clear(error):
            return True
        if clearance > .62:
            return False
        # Include chassis drift during a significant rotation.
        if clearance < .46+.04*abs(error):
            return True
        count = math.ceil(abs(error)/.10)
        return any(not self.view.footprint_clear(self.here, self.pose[2]+error*i/count, known=False)
                   for i in range(count+1))

    def retreat_for_turn(self):
        """Check the swept chassis on short, fully observed forward and reverse segments."""
        self.command()
        self.clear_path()
        origin, yaw = self.here, self.pose[2]
        history = list(getattr(self, 'approach_track', ()))
        if not inside(self.walk, self.cell()):
            return False
        # Prefer the measured approach, then consider an observed forward pocket.
        distances = []
        for point in reversed(getattr(self, 'approach_track', ())):
            along, lateral = components(origin, point, yaw)
            if -.15 >= along >= -1.6 and abs(lateral) < .12*(-along):
                distances.append(along)
        distances += [.25, -.25, .45, -.45, .65, -.65, .85, -.85, 1.1, -1.1]
        exit_search = self.vision_key is not None and self.vision_key[0] == 'exit'
        minimums = (.78,) if exit_search else (.78, .65)
        for margin, distance in ((m, d) for m in minimums for d in distances):
            point = offset(origin, yaw, distance)
            cell = self.view.cell(point)
            remaining, lateral = components(self.here, point, self.pose[2])
            if abs(lateral) > .09 or remaining*distance <= 0:
                continue
            if (inside(self.walk, cell) and self.walk[cell] and self.view.clearance_map[cell] >= margin
                    and (not self.walk[self.cell()] or clear_segment(self.walk, self.cell(), cell))
                    and self.view.straight_clear(self.here, self.pose[2], remaining)):
                self.note(f'转向前沿已观测直线挪车 {distance:+.2f} m，目标宽处 {point}')
                begin = self.now
                sign = 1 if distance > 0 else -1
                while math.dist(self.here, point) > .08:
                    remaining, lateral = components(self.here, point, self.pose[2])
                    if (self.now-begin > 4.+abs(distance)/min(.09, self.speed_limit)
                            or sign*remaining <= 0 or abs(lateral) > .09
                            or abs(wrap(self.pose[2]-yaw)) > .12
                            or (sign > 0 and self.forward_blocked)
                            or not self.local_translation_clear(remaining)
                            or not self.view.straight_clear(self.here, self.pose[2], remaining)):
                        break
                    self.command(sign*min(.09, self.speed_limit))
                    yield
                self.command()
                if math.dist(self.here, point) <= .08 and self.view.clearance_map[self.cell()] >= margin-.05:
                    return True
        if history and math.dist(origin,self.here) > .2:
            history = list(self.approach_track)
        return (yield from self.retrace_to_room(history, minimums[-1]))

    def slow_turn_clear(self, error, *, probe=False):
        cell = self.cell()
        margin = getattr(self, 'slow_turn_clearance', .48)
        if (not inside(self.walk,cell) or self.view.clearance_map[cell] < margin
                or getattr(self, 'turn_blocked', False) or not self.skid_turn_clear(error)):
            return False
        hits = getattr(self, 'local_hits', None)
        if hits is not None:
            x,y,res = hits
            if ((x*x+y*y) < (margin+.71*res)**2).any():
                return False
        n = max(1, math.ceil(abs(error)/.09))
        return all(self.view.footprint_blocker(self.here,self.pose[2]+error*i/n,known=True,
                                              probe_from=self.pose if probe else None) is None
                   for i in range(n+1))

    def skid_turn_clear(self, angle):
        """Allow longitudinal drift during a skid-steer pivot in either direction."""
        hits = getattr(self,'local_hits',None)
        drift = .24*math.sin(abs(angle)/2.)
        pad = .045+.71*self.view.resolution
        radius = math.hypot(.34+pad,.275+pad)+drift+.71*self.view.resolution
        if (self.view.clearance_map[self.cell()] > radius
                and getattr(self,'local_obstacle_distance',math.inf) > radius):
            return True
        n = max(1,math.ceil(abs(angle)/.10))
        for i in range(n+1):
            delta = angle*i/n
            # Bound the off-centre pivot: integrate ±0.12 m of drift per radian.
            dx,dy = .12*math.sin(delta), .12*(1.-math.cos(delta))
            c,s = math.cos(self.pose[2]),math.sin(self.pose[2])
            for sign in (-1,1):
                center = (self.here[0]+sign*(c*dx-s*dy), self.here[1]+sign*(s*dx+c*dy))
                cell = self.view.cell(center)
                if (not inside(self.walk,cell) or self.view.clearance_map[cell]<.42+.71*self.view.resolution
                        or not self.view.footprint_clear(center,self.pose[2]+delta,known=False)):
                    return False
                if hits is not None:
                    x,y,res = hits
                    x,y = x-sign*dx,y-sign*dy
                    co,si = math.cos(delta),math.sin(delta)
                    pad = .045+.71*res
                    if (((abs(co*x+si*y)<=.34+pad) & (abs(co*y-si*x)<=.275+pad)) |
                            (x*x+y*y < (.42+.71*res)**2)).any():
                        return False
        return True

    def retrace_to_room(self, history, margin, *, goal=None):
        """Follow the recent driven polyline in short verified steps, including bends."""
        near = [i for i,p in enumerate(history) if math.dist(self.here,p) <= .20]
        if not near:
            self.note('车迹恢复未找到与当前位姿相连的起点')
            return False
        points = []
        last = self.here
        for p in reversed(history[:near[-1]+1]):
            length = math.dist(last,p)
            if length < .16:
                continue
            if length > .45:
                break
            points.append(p)
            last = p
        if goal is not None and math.dist(last, goal) > .075 and math.dist(last, goal) <= .45:
            points.append(goal)
        if goal is None:
            self.note(f'直线换位未成功，沿近期车迹分段找宽处，可检查 {len(points)} 段')
        for target in points:
            start = self.now
            announced_release = False
            while math.dist(self.here,target) > .075:
                distance = math.dist(self.here,target)
                error = wrap(bearing(self.here,target)-self.pose[2])
                sign = 1 if abs(error) < math.pi/2 else -1
                if sign < 0:
                    error = wrap(error+math.pi)
                yaw = self.pose[2]
                if abs(error) >= .55 and self.now-start < 10. and self.slow_turn_clear(error):
                    self.command(angular=max(-.22,min(.22,error)))
                    yield
                    continue
                # Look ahead only as far as this control segment. Revalidate
                # both the translation and the incremental change of heading.
                hop = sign*min(distance,.14)
                delta = max(-.12,min(.12,error))
                if abs(error) >= .85 or distance >= .48:
                    reason = '当前位姿无法衔接这段车迹'
                elif self.now-start >= 10.:
                    reason = '本段挪车没有及时到位'
                elif (sign > 0 and self.forward_blocked) or not self.local_translation_clear(hop):
                    reason = '实时局部障碍进入移动包络'
                elif not (self.view.straight_clear(self.here,yaw,hop)
                          and self.view.straight_clear(self.here,yaw+delta,hop)):
                    reason = '全局移动包络含有占据、未知或越界栅格'
                else:
                    reason = None
                if (reason and sign < 0 and abs(error) < .30 and self.now-start < 10.
                        and self.can_reverse_out(hop)):
                    if not announced_release:
                        self.note('车头余量受限，已复核身后车迹和车身轮廓，低速直退')
                        announced_release = True
                    self.command(-min(.06,self.speed_limit))
                    yield
                    continue
                if reason:
                    self.command()
                    self.note(f'分段车迹恢复中止：{reason}，位姿 {self.pose}，'
                              f'目标 {target}，距离 {distance:.2f} m，航向差 {math.degrees(error):.0f}°')
                    return False
                self.command(sign*min(.07,self.speed_limit), max(-.18,min(.18,.9*error)))
                yield
            cell = self.cell()
            reached = (math.dist(self.here,goal) <= .12 if goal is not None else
                       inside(self.walk,cell) and self.walk[cell] and self.view.clearance_map[cell] >= margin)
            if reached:
                self.command()
                self.note(f'沿车迹到达换向点 {self.here}，继续原任务')
                return True
        self.command()
        return False

    def local_translation_clear(self, distance, *, margin=.045):
        hits = getattr(self, 'local_hits', None)
        if hits is None:
            return not getattr(self, 'turn_blocked', False)
        x, y, resolution = hits
        pad = margin+.71*resolution
        return not ((x >= min(0., distance)-.34-pad) & (x <= max(0., distance)+.34+pad)
                    & (abs(y) <= .275+pad)).any()

    def can_reverse_out(self, distance):
        """Release only the front safety margin, along a measured straight retreat."""
        hits = getattr(self,'local_hits',None)
        if hits is None or not -.15 <= distance < 0.:
            return False
        last = self.here
        for point in reversed(getattr(self,'approach_track',())):
            along,lateral = components(self.here,point,self.pose[2])
            if math.dist(last,point) > .18 or abs(lateral) > .06 or along > .18:
                return False
            if along <= distance:
                break
            last = point
        else:
            return False
        if not self.view.straight_clear(self.here,self.pose[2],distance,release_front=True,probe_from=self.pose):
            return False
        x,y,res = hits
        hard = .34+.71*res
        return not ((x >= distance-hard-.045) & (x <= hard)
                    & (abs(y) <= .275+.71*res+.045)).any()

    def aim(self, yaw, *, required=True, stop=None):
        self.clear_path()
        start = self.now
        revision = getattr(self, 'motion_revision', 0)
        slow = False
        retried = False
        while abs(wrap(yaw-self.pose[2])) > .065:
            if stop and stop():
                self.command()
                return True
            if revision != getattr(self, 'motion_revision', 0):
                revision, start = self.motion_revision, self.now
            if self.now-start > 22.:
                self.command()
                self.note(f'转向超时，当前位置 {self.here}，目标 {math.degrees(yaw):.0f}°，'
                          f'实测 {math.degrees(self.pose[2]):.0f}°')
                if not required:
                    return False
                if retried or not (yield from self.retreat_for_turn()):
                    yield from self.request_help('转向超时且换位后仍无法完成要求的朝向')
                    retried = False
                else:
                    retried = True
                start = self.now
                continue
            error = wrap(yaw-self.pose[2])
            tight = self.tight_turn(error)
            if tight and self.slow_turn_clear(error,probe=True):
                if not slow:
                    self.note('保守转向余量不足，已核实转动包络空闲，低速转向并逐帧复核')
                    start = self.now
                slow = True
                self.command(angular=max(-.20,min(.20,1.45*error)))
                yield
                continue
            if tight:
                if not required:
                    self.command()
                    return False
                if not (yield from self.retreat_for_turn()):
                    yield from self.request_help(f'转向空间不足，已检查直线换位和分段车迹恢复，当前位姿 {self.pose}')
                start = self.now
                continue
            slow = False
            self.command(angular=max(-.46, min(.46, 1.45*error)))
            yield
        self.command()
        return True

    def look(self, yaw):
        yield from self.aim(yaw)
        settled = self.stamps['global']
        while self.stamps['global'] <= settled:
            self.command()
            yield

    def observe_heading(self, yaw, *, relocate=False, tried=None, stop=None):
        """A failed camera pose is recoverable. Never hold the mission for one view."""
        if tried is None:
            tried = []
        if not (yield from self.aim(yaw, required=False, stop=stop)):
            if not relocate:
                return False
            tried.append(self.here)
            paths = self.view.observation_paths(self.here,self.pose[2],yaw,tried)
            for path in paths[:4]:
                station = self.xy(path[-1])
                tried.append(station)
                # Tracking a previous candidate may have moved us. Replan from here.
                path = self.view.path_to(self.here,station)
                self.note(f'当前观测朝向不可用，先沿已知通路换至 {station}，再复核视角')
                if not (yield from self.drive_path(path, stop=stop)):
                    continue
                if stop and stop():
                    return True
                if (yield from self.aim(yaw, required=False, stop=stop)):
                    break
            else:
                return False
        stamp = self.stamps['global']
        while self.stamps['global'] <= stamp:
            self.command()
            yield
        return True

    def local_curve(self, point):
        """Select a short forward arc that approaches the path and clears both maps."""
        if self.forward_blocked:
            return None
        x,y,yaw = self.pose
        error = wrap(bearing(self.here,point)-yaw)
        speed = min(.16,self.speed_limit,math.dist(self.here,point))
        if speed <= 0 or abs(error) > 1.05:
            return None
        hits = getattr(self,'local_hits',None)
        best = None
        for omega in (0., .25, -.25, .46, -.46):
            px,py,angle = x,y,yaw
            for _ in range(6):
                px += .2*speed*math.cos(angle+.1*omega)
                py += .2*speed*math.sin(angle+.1*omega)
                angle += .2*omega
                cell = self.view.cell((px,py))
                if not inside(self.walk,cell) or not self.walk[cell] or self.view.clearance_map[cell] < .65 or not self.view.footprint_clear(
                        (px,py),angle,known=True):
                    break
                if hits is not None:
                    hx,hy,res = hits
                    dx,dy = components((x,y),(px,py),yaw)
                    c,s = math.cos(angle-yaw),math.sin(angle-yaw)
                    pad = .045+.71*res
                    if ((abs((hx-dx)*c+(hy-dy)*s)<=.34+pad)
                            & (abs((hy-dy)*c-(hx-dx)*s)<=.275+pad)).any():
                        break
            else:
                remain = math.dist((px,py),point)
                if remain >= math.dist(self.here,point)-.02:
                    continue
                score = remain+.15*abs(wrap(bearing((px,py),point)-angle))-.08*min(.85,self.view.clearance_map[cell])
                if best is None or score < best[0]:
                    best = score, speed, omega
        return best[1:] if best else None

    def drive_path(self, path, stop=None, *, tolerance=.12):
        """Track one observed path; return false if new evidence invalidates it."""
        if not path:
            return False
        self.set_path(path)
        goal = self.xy(path[-1])
        index, last_progress = 0, self.now
        revision = getattr(self, 'motion_revision', 0)
        tight_sites = []
        rejected = []
        best = math.inf
        motion_sample = None
        while math.dist(self.here, goal) > tolerance:
            if stop and stop():
                self.command()
                return True
            start = self.cell()
            if revision != getattr(self, 'motion_revision', 0):
                path = self.view.replan_after_turn(self.here, goal, tight_sites+getattr(self, 'recovery_sites', []))
                if not path:
                    break
                self.set_path(path)
                index, last_progress, best = 0, self.now, math.inf
                revision = self.motion_revision
            if self.now-last_progress > 16.:
                break
            self.remember_position()
            # Check upcoming turns before the steering lookahead crosses them.
            # Re-check from the nearest path cell; index can already be .34 m ahead.
            nearest = min(range(max(0,index-12),min(len(path),index+12)),
                          key=lambda j: math.dist(self.here,self.xy(path[j])))
            horizon = .55 + .2*self.speed_limit + self.speed_limit**2/1.2
            bend = self.view.blocked_bend(path,nearest,horizon)
            if bend is not None:
                self.command()
                self.note(f'入弯预判：{bend} 的进弯、转向或出弯空间不足，当前位置 {self.here}')
                if len(rejected) >= 4 or any(math.dist(bend,p)<.12 for p in rejected):
                    break
                rejected.append(bend)
                alternative = self.view.replan_after_turn(self.here,goal,rejected)
                if not alternative or alternative == path:
                    # A known safe station is preferable to repeatedly probing
                    # the same corner. Let the calling skill pick a new approach.
                    if self.view.clearance_map[start] < .65:
                        yield from self.retrace_to_room(list(self.approach_track),.65)
                    break
                self.note('已在进弯前重选路线')
                path = alternative
                self.set_path(path)
                index = 0
                motion_sample = None
                yield
                continue
            exit_search = self.vision_key is not None and self.vision_key[0] == 'exit'
            targets = []
            for i in range(max(0, index-4), min(len(path), index+24)):
                p = self.xy(path[i])
                if .045 < math.dist(self.here, p) <= .34 and clear_segment(self.walk, start, path[i]):
                    targets.append((i, p))
            if not targets:
                break
            if exit_search and self.view.turning_room[start]:
                roomy = [t for t in targets if clear_segment(self.view.turning_room, start, path[t[0]])]
                targets = roomy or targets[:1]
            i, point = targets[-1]
            dist = math.dist(self.here, goal)
            if i > index or dist < best-.05:
                last_progress, best = self.now, dist
            index = max(i, index)
            error = wrap(bearing(self.here, point)-self.pose[2])
            if .15 < abs(error) <= 1.05 and self.view.clearance_map[start] < .85:
                curve = self.local_curve(point)
                if curve is not None and not self.arc_blocker(*curve,tracking=True):
                    motion_sample = None
                    self.command(*curve)
                    yield
                    continue
            if self.tight_turn(error):
                motion_sample = None
                if self.slow_turn_clear(error):
                    if (yield from self.aim(bearing(self.here, point), required=False, stop=stop)):
                        continue
                if sum(math.dist(self.here, p)<.3 for p in tight_sites) >= 2:
                    break
                tight_sites.append(self.here)
                if not (yield from self.retreat_for_turn()):
                    break
                self.motion_revision = getattr(self, 'motion_revision', 0)+1
                continue
            angular = max(-.46, min(.46, 1.55*error))
            if abs(error) > .15:
                motion_sample = None
                if self.arc_blocker(0.,angular,tracking=True):
                    break
                self.command(angular=angular)
            elif self.forward_blocked:
                break
            else:
                cap = self.speed_limit
                if getattr(self, 'crossing_slow', False):
                    cap = min(cap, .25)
                if exit_search and self.view.clearance_map[start] < .85:
                    cap = min(cap, .12)
                speed = min(cap,.62*dist)
                blocked = self.arc_blocker(speed,angular,tracking=True)
                if blocked and speed > .12:
                    speed = .12
                    blocked = self.arc_blocker(speed,angular,tracking=True)
                if blocked:
                    self.note(f'提前制动：{blocked}，位姿 {self.pose}，重新选择通路')
                    break
                if abs(angular) < .16:
                    # Compare only uninterrupted near-straight commands with
                    # odometry. Turns, manual handoffs and long pauses reset it.
                    if (motion_sample is None or self.now-motion_sample[3] > .6
                            or motion_sample[4] != revision
                            or abs(wrap(self.pose[2]-motion_sample[0][2])) > .18):
                        motion_sample = (self.pose, 0., speed, self.now, revision)
                    origin, expected, previous_speed, last, _ = motion_sample
                    expected += previous_speed*max(0.,self.now-last)
                    motion_sample = (origin, expected, speed, self.now, revision)
                    if expected >= .35:
                        forward, lateral = components(origin,self.here,origin[2])
                        if forward < .15*expected or abs(lateral) > max(.23,forward*.75):
                            self.note(f'运动复核：指令前进 {expected:.2f} m，实测前进 {forward:.2f} m，'
                                      f'侧移 {lateral:.2f} m，制动并重新规划')
                            break
                        motion_sample = None
                else:
                    motion_sample = None
                self.command(speed, angular)
            yield
        self.command()
        self.clear_path()
        return math.dist(self.here, goal) <= tolerance

    def recover_at_node(self, history, nodes, goal):
        for arc, node in nodes:
            self.command()
            self.clear_path()
            self.note(f'前往 {goal} 受阻，尝试退回实测节点 {node}')
            try:
                arrived = yield from self.drive_path(self.view.path_to(self.here, node))
            except Unmet:
                self.command()
                arrived = False
            if not arrived:
                trail = [p for distance,p in history.track if distance >= arc]
                if not trail or trail[0] != node or not (
                        yield from self.retrace_to_room(trail, 0., goal=node)):
                    continue
            self.command()
            settled = self.stamps['global']
            while self.stamps['global'] <= settled:
                yield
            self.note(f'已回到节点 {node}，按最新全局 OCC 重规划至 {goal}')
            return True
        return False

    def bypass_obstacle(self, yaw, origin, tried, *, side_step=True):
        # Try distinct positions before requesting a side look. The costmap and
        # normal tracking interlocks remain active throughout each detour.
        for _ in range(4):
            path = self.view.aisle_bypass(self.here, yaw, origin, tried, side_step=side_step)
            if not path:
                break
            tried.add(path[-1])
            self.note(f'先避障：沿已知空闲通道绕至 {self.xy(path[-1])}，到位后再观测')
            if (yield from self.drive_path(path)):
                return True
            self.command()
            yield
        return False

    def align_gap(self, axis):
        """Align at the entry only while the full measured rotation stays free."""
        start = self.now
        self.footprint_motion = True
        try:
            while abs(wrap(axis-self.pose[2]))>.025:
                yaw = self.pose[2]
                angle = wrap(axis-yaw)
                if self.now-start>24. or not self.view.turn_clear(self.here,yaw,axis,margin=.025):
                    return False
                hits = getattr(self,'local_hits',None)
                if hits is not None:
                    x,y,res = hits
                    pad = .025+.71*res
                    for i in range(1+math.ceil(abs(angle)/.09)):
                        delta = math.copysign(min(i*.09,abs(angle)),angle)
                        c,s = math.cos(delta),math.sin(delta)
                        if ((abs(x*c+y*s)<=.34+pad) & (abs(y*c-x*s)<=.275+pad)).any():
                            return False
                # Four-wheel skid steering has a dead band near zero. Stop on
                # measured heading instead of asymptotically reducing torque.
                self.command(angular=math.copysign(min(.26,max(.16,1.6*abs(angle))),angle))
                yield
            return True
        finally:
            self.command()
            self.footprint_motion = False

    def straight_leg(self, end, axis):
        start, revision = self.here, getattr(self,'motion_revision',0)
        begin = self.now
        limit = math.dist(start,end)
        self.footprint_motion = True
        reached = False
        try:
            while getattr(self,'motion_revision',0) == revision:
                remaining,lateral = components(self.here,end,self.pose[2])
                if remaining <= .045:
                    reached = remaining >= -.10 and abs(lateral)<.09
                    break
                if (abs(lateral)>.13 or abs(wrap(self.pose[2]-axis))>.10 or
                        self.now-begin>6.+limit/min(.08,self.speed_limit)):
                    break
                hop = min(remaining,.20)
                if (self.forward_blocked or not self.local_translation_clear(hop,margin=.025)
                        or not self.view.straight_clear(self.here,self.pose[2],hop,margin=.025)):
                    break
                speed = min(.12,self.speed_limit,.72*remaining)
                # Hold the lane heading against skid. A straight command alone
                # does not guarantee a straight measured trajectory in Gazebo.
                error = wrap(axis-self.pose[2])
                angular = max(-.12,min(.12,1.5*error)) if abs(error)>.025 else 0.
                if angular and self.arc_blocker(speed,angular):
                    break
                self.command(speed,angular)
                self.remember_position()
                yield
        finally:
            self.command()
            self.footprint_motion = False
        return reached

    def arc_blocker(self, speed, angular, *, tracking=False):
        """Check the moving rectangle in both occupancy grids up to the braking horizon."""
        hits = getattr(self,'local_hits',None)
        horizon = .48
        if tracking:
            # Allow for the age of the measurement, command latency and braking
            # at 0.6 m/s². Keep sampling finer than half a cell at maximum speed.
            stamps = self.stamps
            age = max(0., self.now-min(stamps.get(k,self.now) for k in ('local','global')))
            horizon = max(horizon, age+.20+abs(speed)/1.2)
        count = max(3,math.ceil(horizon*(abs(speed)+.5*abs(angular))/(.5*self.view.resolution)))
        for i in range(count+1):
            dt = i*horizon/count
            angle = angular*dt
            dx = speed*dt if abs(angular)<1e-5 else speed*math.sin(angle)/angular
            dy = 0. if abs(angular)<1e-5 else speed*(1.-math.cos(angle))/angular
            c,s = math.cos(self.pose[2]),math.sin(self.pose[2])
            center = self.here[0]+c*dx-s*dy,self.here[1]+s*dx+c*dy
            known = True
            if tracking:
                cell = self.view.cell(center)
                if not inside(self.walk,cell) or self.view.grid[cell] != 0:
                    return '制动范围超出已知道路'
                clearance = self.view.clearance_map[cell]
                if clearance < .42+.71*self.view.resolution:
                    return '预测会触发全局净空制动'
                # Existing open-corridor behaviour for ordinary motion. Near
                # obstacles slow probing verifies the newly swept chassis.
                known = clearance < .85 or abs(speed) > .12
            probe = self.pose if tracking and known and abs(speed)<=.12 else None
            blocker = self.view.footprint_blocker(center,self.pose[2]+angle,known=known,
                                                  margin=.045 if tracking else .025,probe_from=probe)
            if blocker:
                return f'{blocker[0]} {self.xy(blocker[1])}'
            if hits is not None:
                x,y,res = hits
                if tracking and (((x-dx)**2+(y-dy)**2) < (.42+.71*res)**2).any():
                    return '预测会触发局部净空制动'
                c,s = math.cos(angle),math.sin(angle)
                pad = .025+.71*res
                if ((abs((x-dx)*c+(y-dy)*s)<=.34+pad) &
                        (abs((y-dy)*c-(x-dx)*s)<=.275+pad)).any():
                    return '制动范围内有局部占据'
        return None

    def track_lane_offset(self, axis, length, side, *, prealign=True):
        """Track a smooth lateral shift in the approach area using measured odometry."""
        start, begin = self.here, self.now
        preview = min(.22,length*.3)
        fraction = preview/length
        initial = axis+math.atan2(side*fraction**2*(3.-2.*fraction),preview)
        if prealign and not (yield from self.align_gap(initial)):
            return False
        self.footprint_motion = True
        try:
            while self.now-begin < 12.+2.5*length/min(.10,self.speed_limit):
                along, across = components(start, self.here, axis)
                if along >= length-.025:
                    return abs(across-side) < .075
                t = min(1., max(0., (along+preview)/length))
                desired = side*t*t*(3.-2.*t)
                slope = 6.*side*t*(1.-t)/length
                curvature = 6.*side*(1.-2.*t)/(length**2*(1.+slope*slope)**1.5)
                error = wrap(axis+math.atan2(desired-across,preview)-self.pose[2])
                speed = min(.12,self.speed_limit,.19/max(.1,abs(curvature)))/(1.+4.*abs(error))
                target_rate = speed*curvature+2.4*error
                measured_rate = getattr(self,'yaw_rate',target_rate)
                angular = max(-.38, min(.38,target_rate+.55*(target_rate-measured_rate)))
                # Validate the differential-drive arc in both maps up to braking.
                if self.forward_blocked or not self.local_translation_clear(0.,margin=.025):
                    self.note(f'绕障换道中止：局部 OCC 制动，实测位姿 {self.pose}')
                    return False
                blocker = self.arc_blocker(speed,angular)
                if blocker:
                    self.note(f'绕障换道中止：{blocker}，实测位姿 {self.pose}')
                    return False
                self.command(speed,angular)
                self.remember_position()
                yield
        finally:
            self.command()
            self.footprint_motion = False
        return False

    def pass_flank(self, axis, attempted):
        start = self.here
        if not (yield from self.align_gap(axis)):
            return False
        flanks = self.view.gap_flanks(self.here,axis)
        previous = [end for where,end in attempted if math.dist(self.here,where)<.20]
        curve = flanks and self.view.gap_curve(self.here,axis,flanks,previous)
        if not curve:
            return False
        _,length,side,end = curve
        attempted.append((self.here,end))
        self.note(f'绕障入口：从 {self.here} 用 {length:.2f} m 提前侧移 {side:+.2f} m，再直穿至 {end}')
        entry_start = self.here
        if not (yield from self.track_lane_offset(axis,length,side)):
            along, across = components(entry_start,self.here,axis)
            if along < .55*length or abs(across-side) > .085:
                return False
        # Wheel slip can put the chassis a few centimetres off the nominal
        # tangent. Refit a straight lane from the actual pose after settling.
        goals = []
        for i in range(-6,7):
            goal = offset(end,axis+math.pi/2,i*self.resolution*.5)
            heading = bearing(self.here,goal)
            if (abs(wrap(heading-axis)) <= .18 and self.view.turn_clear(self.here,self.pose[2],heading,margin=.025)
                    and self.view.straight_clear(self.here,heading,math.dist(self.here,goal),margin=.025)
                    and self.view.gap_exit(goal,axis,-components(start,goal,axis)[1]) is not None):
                goals.append((abs(i),abs(wrap(heading-axis)),heading,goal))
        if not goals:
            self.note(f'直穿前对齐未通过，实测位姿 {self.pose}')
            return False
        _,_,heading,end = min(goals)
        if not (yield from self.align_gap(heading)):
            return False
        if not (yield from self.straight_leg(end,heading)):
            self.note(f'直穿未到达目标，实测位姿 {self.pose}')
            return False
        return (yield from self.finish_gap(start,axis))

    def finish_gap(self, origin, axis):
        # Recompute on fresh depth before each straight extension. A post may
        # hide the continuation until the camera has passed its far edge.
        for probe in range(6):
            _,lateral = components(origin,self.here,axis)
            exit_path = self.view.gap_exit(self.here,axis,-lateral)
            if exit_path is not None:
                ahead,length,shift = exit_path
                if ahead and not (yield from self.straight_leg(offset(self.here,axis,ahead),axis)):
                    return False
                if length and not (yield from self.track_lane_offset(axis,length,shift,prealign=False)):
                    return False
                if self.walk[self.cell()] and all(self.view.turn_clear(
                        self.here,self.pose[2],axis+sign*math.pi/2) for sign in (-1,1)):
                    self.note(f'直穿实际到达 {self.here}，柱后转向净空已复核')
                    return True
            if probe==5 or not self.view.straight_clear(self.here,axis,.28):
                break
            if not (yield from self.straight_leg(offset(self.here,axis,.28),axis)):
                break
        self.note('柱后实测净空不足，重新选择通路')
        return False

    def pass_row_gap(self, axis, origin, attempted):
        self.command()
        choices = self.view.gap_passages(self.here,self.pose[2],axis,origin,attempted)
        for _,entry,end,path in choices:
            if any(math.dist(entry,p)<.09 for p in attempted):
                continue
            attempted.append(entry)
            if math.dist(self.here,entry)>.055:
                if path:
                    staged = yield from self.drive_path(self.view.path_to(self.here,entry),tolerance=.055)
                else:
                    approach = bearing(self.here,entry)
                    if not (yield from self.align_gap(approach)):
                        continue
                    staged = yield from self.straight_leg(entry,approach)
                if not staged:
                    continue
            if not (yield from self.align_gap(axis)):
                continue
            start = self.here
            self.remember_position()
            entry_sample = self.approach_track[-1]
            self.note(f'准备直穿：实测起点 {start}，已知空闲终点 {end}；通过期间保持车头方向')
            reached = yield from self.straight_leg(end,axis)
            yield
            if reached and (yield from self.finish_gap(origin,axis)):
                return True
            along,lateral = components(start,self.here,axis)
            if along>.15:
                self.note('直穿后未取得转向空间，复核已走直道并倒回换道起点')
                if abs(lateral)>.13 or not self.view.straight_clear(self.here,self.pose[2],-along,margin=.025):
                    return False
                trail = list(self.approach_track)
                entry_index = next((i for i,p in enumerate(trail) if p is entry_sample),None)
                if entry_index is None or not (yield from self.retrace_to_room(
                        [start,*trail[entry_index+1:],self.here],0.,goal=start)):
                    return False
        return False

    def travel(self, point, *, straight=False, explore=False, precise=False, bypass=False):
        """Replan to a measured point. Extend a straight segment as its corridor becomes visible."""
        retries = 0
        nodes = None
        tried = set()
        # Stop within the final grid cell's quantization error plus tracking tolerance.
        arrival = .06 + self.resolution / math.sqrt(2) if precise else .20
        while math.dist(self.here, point) > arrival:
            dist = math.dist(self.here, point)
            yaw = bearing(self.here, point)
            try:
                if straight:
                    yield from self.look(yaw)
                    path = self.view.advance(self.here, yaw, min(1.1, dist))
                else:
                    if retries:
                        yield from self.look(yaw)
                    path = self.view.path_to(self.here, point)
                    if not path and explore:
                        frontier = self.view.frontier_path(self.here, target=point)
                        if frontier and math.dist(self.xy(frontier[-1]), point) < dist-.18:
                            path = frontier[:max(4, round(1.1/self.resolution))]
                final_leg = path and self.view.cell(point) == path[-1]
                progress = yield from self.drive_path(path, tolerance=.06 if precise and final_leg else .12)
            except Unmet as exc:
                self.command()
                self.note(f'当前路径无法跟踪：{exc}')
                retries, progress = 2, False
            if progress and math.dist(self.here, point) < dist-.04:
                retries = 0
            else:
                retries += 1
                if retries >= 3:
                    if bypass and len(tried) < 12 and (yield from self.bypass_obstacle(yaw, self.here, tried)):
                        retries = 0
                        continue
                    history = getattr(self, 'route_history', None)
                    if history is not None and nodes is None:
                        history.checkpoint()
                        nodes = iter(history.candidates(self.here))
                    if not (yield from self.recover_at_node(history, nodes or (), point)):
                        yield from self.request_help('当前目标无安全路线，可用回退节点已检查')
                        nodes = None
                    retries = 0

    def probe(self, travel_yaw, tracker, *, force=False, behind=.40):
        """Merge candidate observations across fresh maps and short, targeted side looks."""
        def collect():
            observations = self.view.junctions(self.here, travel_yaw, behind=behind)
            confirmed = tracker.update(observations, self.stamps['global'])
            events = getattr(self, 'stage_crossings', None)
            if events is not None:
                events.extend((j, travel_yaw) for j in confirmed)
            return confirmed

        seen = list(collect())
        sides = self.view.probe_sides(self.here, travel_yaw)
        if force:
            sides = {'left', 'right'}
        if sides or seen:
            for name, sign in [('left', 1), ('right', -1)]:
                if name in sides:
                    if (yield from self.observe_heading(travel_yaw+sign*math.radians(75))):
                        seen.extend(collect())
            yield from self.look(travel_yaw)
            seen.extend(collect())
        return sorted(seen, key=lambda j: components(self.here, j.point, travel_yaw)[0])

    def branches(self, j, yaw, side):
        for name, sign in [('left', 1), ('right', -1)]:
            if name in j.branches:
                angle = wrap(yaw+sign*math.pi/2)
                if not side or abs(wrap(angle-self.direction(side))) < math.pi/4:
                    yield angle

    def vision_start(self, kind, label=''):
        self.vision.reset()
        self.vision_key = kind, label
        self.images = deque(maxlen=16)
        self.panels = deque(maxlen=12)
        self.remember_position()
        self.snapshot = None
        self.vision_errors = 0

    def match(self, accepts, images=None, outward=None):
        # Two frames of the same target must agree in world coordinates.
        images = self.images if images is None else images
        for i in reversed(range(1, len(images))):
            e = images[i]
            if (self.now-e.stamp > 12. or not accepts(e.point)
                    or not faces_direction(e.heading, outward)):
                continue
            for old in list(images)[:i]:
                if (old.stamp < e.stamp and e.stamp-old.stamp < 12. and accepts(old.point)
                        and faces_direction(old.heading, outward)
                        and math.dist(old.point, e.point) < .55
                        and (e.heading is None or old.heading is not None
                             and abs(wrap(e.heading-old.heading)) < .30)):
                    return e
        return None

    def confirmed_banks(self, gate, yaw, images=None):
        # The referent is a planted bank. The clearest individual plant can change
        # between frames, especially when looking obliquely along the same bank.
        recent, banks = [], {}
        for e in self.images if images is None else images:
            if e.point is None or not 0 <= self.now-e.stamp < 12.:
                continue
            along, lateral = components(gate, e.point, yaw)
            if not (.05 < along < 4.8 and .35 < abs(lateral) < 2.1):
                continue
            for stamp, x, y in recent:
                if (stamp < e.stamp and y*lateral > 0 and
                        abs(y-lateral) <= .35 and abs(x-along) <= 1.25):
                    banks.setdefault(1 if lateral > 0 else -1, e)
                    break
            recent.append((e.stamp, along, lateral))
        return banks

    def confirm_row(self, gate, yaw, label, face=None, banks=None, *, focused=False):
        face = yaw if face is None else face
        # A crop name qualifies at least one bank. The other may be a different
        # species. Only carry confirmed sides across views of this same gate.
        if banks is None:
            banks = {}
        if 1 in banks and -1 in banks:
            self.note(f'合并同一行口 {gate} 的两侧观测，左侧 {banks[1]}，右侧 {banks[-1]}')
            return next(iter(banks.values()))
        try:
            for query in ([label, ''] if label and not banks else ['']):
                self.vision_start('crop', query)
                for side in ((0,) if focused else (0, 1, -1)):
                    if not focused and (side in banks or (not side and banks)):
                        continue
                    if not (yield from self.observe_heading(face+side*.55)):
                        continue
                    start, initial = self.now, self.responses
                    while True:
                        for sign, evidence in self.confirmed_banks(gate, yaw).items():
                            banks.setdefault(sign, evidence.point)
                        if len(banks) == 2:
                            self.note(f'双侧作物已确认，行口 {gate}，左侧 {banks[1]}，右侧 {banks[-1]}')
                            return next(iter(banks.values()))
                        if ((not focused and (side in banks or (not side and banks))) or self.now-start >= 15.
                                or self.responses-initial >= 4):
                            break
                        yield
                    if query and banks:
                        break
                if query and not banks:
                    return None
            return None
        finally:
            self.vision_key = None

    def review_row_banks(self, gate, angle, label, evidence, visited):
        """Use distinct reachable views and aim at the as-yet unconfirmed bank."""
        for _ in range(4):
            missing = -next(iter(evidence)) if len(evidence)==1 else None
            views = self.view.row_views(self.here,self.pose[2],gate,angle,missing)
            for _,station,face in views:
                if not missing and math.dist(station,self.here)<.25:
                    continue
                if any(bank==missing and math.dist(station,p)<.25 for bank,p in visited):
                    continue
                break
            else:
                return None
            visited.append((missing,station))
            self.note(f'选择观察位 {station}，观测行口 {gate}，拍摄朝向 {math.degrees(face):.0f}°'
                      + ({1:'，补看左侧作物',-1:'，补看右侧作物'}.get(missing,'')))
            if math.dist(station,self.here)>.15 and not (
                    yield from self.drive_path(self.view.path_to(self.here,station))):
                continue
            crop = yield from self.confirm_row(gate,angle,label,face,evidence,focused=missing is not None)
            if crop:
                return crop
        return None

    def seek_junction(self, step, seen=None, row_exit=None, branch=None):
        memory = dict(counted=[], ordered=[], origin=None)
        try:
            while True:
                try:
                    yield from self._seek_junction(step, seen, row_exit, branch, memory)
                    return
                except Reobserve:
                    self.row_reobserve = False
                    self.course = self.search_heading
                    self.note('交还后保持车头不动，用当前 RGB-D 复核通道候选')
                    self.vision_start('crop',step.get('label',''))
                    start = self.now
                    initial = self.responses
                    while self.now-start<12. and self.responses-initial<3:
                        self.command()
                        yield
                    self.vision_key = None
                    memory['fresh'] = True
        finally:
            self.search_heading = None
            self.search_station = None
            self.row_reobserve = False

    def _seek_junction(self, step, seen, row_exit, branch, memory):
        target = step['target']
        order = step.get('order')
        rank_all = order in ('last', 'middle')
        reference = None
        if order == 'other' and target == 'opening':
            reference = getattr(self, 'last_opening', None)
        elif order == 'other':
            reference = getattr(self, 'last_confirmed_row', None) or getattr(self, 'last_row', None)
        if order == 'other' and reference is None:
            raise Unmet('“另一条”需要一条已确认的同类通道作为参照')
        side = step.get('side')
        region = step.get('region', [])
        area = side and (target == 'crossroad' or step.get('area'))
        search_axis = step.get('search_axis') if branch is None else None
        yaw = (self.direction(search_axis) if search_axis else
               self.direction(region[0]) if region else self.direction(side) if area else self.course)
        if seen is not None:
            yaw=self.course
        if branch is not None:
            yaw = branch.heading
        elif reference and reference.approach_yaw is not None and not (search_axis or side or region):
            yaw = reference.approach_yaw
        # "Far right, last row" requires reaching the far cross-aisle
        # before counting along it. Keep this phase across manual handoffs.
        two_axes = (target in ('row', 'opening') and rank_all and area and len(region)==2
                    and region[1]==side and branch is None)
        if memory.get('on_cross_aisle'):
            yaw = self.direction(side)
        self.course = yaw
        if memory['origin'] is None:
            memory['origin'] = branch.point if branch is not None else self.here
        origin = memory['origin']
        ordinal = step.get('ordinal', 1)
        counted, excluded, visited = memory['counted'], [], []
        partial_rows = memory.setdefault('partial_rows', [])
        bypass_sites = memory.setdefault('bypass_sites', [])
        ordered_rows = memory['ordered']
        crossings = memory.setdefault('crossings', CrossingMemory()) if target == 'crossroad' else None
        def eligible_crossing(point):
            at_row_exit = row_exit is not None and math.dist(row_exit,point) <= .45
            return (self.in_region(point,region) and
                    (at_row_exit or components(origin,point,yaw)[0] >= .55)
                    and (not area or components(self.entrance,point,yaw)[0] >= .4))
        failed_bypasses = set()
        attempted_gaps, checked_views, scan_sites = [], [], []
        gap_checks, attempted_flanks, retreats = [], [], []
        behind = .40
        reversed_search = False
        detours, tried = [], []
        tracker = JunctionTracker()
        while True:
            self.search_heading = yaw
            self.row_reobserve = target == 'row'
            at_exit = row_exit is not None and math.dist(self.here, row_exit) <= .45
            fresh = memory.pop('fresh',False)
            if fresh:
                manual_images = tuple(self.images)
            if fresh or behind > .4:
                if all(math.dist(self.here,p)>.45 for p in bypass_sites):
                    bypass_sites.append(self.here)
            flanks = None
            if (target=='row' and behind<=.40 and not fresh and not at_exit and not getattr(self,'manual_gates',[])
                    and self.view.clearance(self.here,yaw)<1.65
                    and not any(components(origin,j.point,yaw)[0]>.55 and j.crop_sides
                                for j in self.view.junctions(self.here,yaw))
                    and all(math.dist(self.here,p)>.14 for p in gap_checks)):
                gap_checks.append(self.here)
                flanks = self.view.gap_flanks(self.here,yaw)
                passed = flanks and (yield from self.pass_flank(yaw,attempted_flanks))
                if flanks and not passed:
                    passed = yield from self.pass_row_gap(yaw,origin,attempted_gaps)
                if passed:
                    behind = 1.85
                    continue
            if (behind<=.40 and not fresh and not at_exit and not getattr(self, 'manual_gates', [])
                    and self.view.clearance(self.here, yaw) < .65
                    and self.view.obstacle_ahead(self.here, yaw)
                    and not self.view.junctions(self.here, yaw)
                    and not self.view.observed_dead_end(self.here, yaw)
                    and (yield from self.bypass_obstacle(yaw, origin, failed_bypasses,
                                                        side_step=not rank_all))):
                continue
            if fresh:
                candidates = list(self.view.junctions(self.here,yaw))
                if memory.get('candidate'):
                    candidates.append(memory['candidate'])
            else:
                if behind<=.40:
                    yield from self.aim(yaw)
                forced = self.view.clearance(self.here, yaw) < .65
                candidates = yield from self.probe(yaw, tracker, force=forced or at_exit or behind>.4,behind=behind)
                if behind>.40 and not any(j.crop_sides for j in candidates):
                    view = self.view.occluded_row_view(self.here,yaw,origin,checked_views,
                                                       just_passed=True,heading=self.pose[2])
                    if view:
                        _,path,face = view
                        station = self.xy(path[-1])
                        checked_views.append(station)
                        self.note(f'直穿后选择观察位 {station}，朝向 {math.degrees(face):.0f}°，复核刚露出的行口')
                        if (yield from self.drive_path(path)) and (yield from self.observe_heading(face)):
                            candidates.extend((yield from self.probe(yaw,tracker,force=True,behind=behind)))
                    candidates.sort(key=lambda j: components(origin,j.point,yaw)[0])
                behind = .40
            hints = getattr(self, 'manual_gates', [])
            if crossings is not None:
                crossings.observe(candidates,self.here,yaw,self.stamps['global'])
                reviewed = yield from self.review_crossing(crossings,counted,accepts=eligible_crossing)
                if reviewed:
                    candidates = [Junction(reviewed.point,CROSSING_ARMS,frozenset()), *candidates]
            if hints:
                candidates = sorted([*hints, *candidates], key=lambda j: components(origin, j.point, yaw)[0])
                hints.clear()
            if target == 'row' and partial_rows:
                retry = [r['gate'] for r in partial_rows if r['attempts']<2 and abs(wrap(yaw-r['axis']))<.25
                         and .65 < math.dist(self.here,r['station']) and math.dist(self.here,r['gate'].point)<4.]
                candidates = sorted([*retry,*candidates],key=lambda j: components(origin,j.point,yaw)[0])
            for j in candidates:
                current_exit = at_exit and math.dist(j.point, row_exit) <= .45
                if not current_exit and components(origin, j.point, yaw)[0] < (.55 if seen is None else -.35):
                    continue
                if (search_axis and counted and
                        components(counted[-1], j.point, self.direction(search_axis))[0] < -.75):
                    continue
                if any(math.dist(j.point, p) < .9 for p in counted+excluded):
                    continue
                if branch is not None or order:
                    along, across = components(origin, j.point, yaw)
                    if abs(across) > .75 or along < (1.1 if branch is not None else .55) or (
                            counted and components(counted[-1], j.point, yaw)[0] < .9):
                        continue
                if area and components(self.entrance, j.point, yaw)[0] < .4:
                    continue
                if two_axes and not memory.get('on_cross_aisle'):
                    previous = memory.get('cross_aisle')
                    if (next(self.branches(j,yaw,side),None) is not None
                            and (previous is None or components(previous,j.point,yaw)[0] > 0.)):
                        memory['cross_aisle'] = j.point
                    continue
                crop = None
                angle = yaw
                if target == 'crossroad':
                    if not {'forward', 'back', 'left', 'right'} <= j.branches or not self.in_region(j.point, region):
                        continue
                else:
                    directions = list(self.branches(j, yaw, None if area else side))
                    if reference is not None and math.dist(reference.point, j.point) < .95:
                        continue
                    if reference is not None:
                        # Exclude re-entry at the opposite mouth of the same observed aisle.
                        distance, lateral = components(reference.point, j.point, reference.heading)
                        if (distance > 0 and abs(lateral) < .65 and
                                self.view.clearance(reference.point, reference.heading, distance) >= distance-.15):
                            directions = [a for a in directions if math.cos(a-reference.heading) > -.8]
                    if branch is not None and step.get('search_axis'):
                        target_yaw = self.direction(step['search_axis'])
                        if abs(math.sin(target_yaw-yaw)) > .7:
                            directions = [a for a in directions if math.cos(a-target_yaw) > .7]
                        elif not self.in_region(j.point, [step['search_axis']]):
                            continue
                    if seen is not None:
                        directions = [a for a in directions if not any(
                            math.dist(j.point,f.point)<.95 and math.cos(a-f.heading)>.7 for f in seen)]
                    directions = [angle for angle in directions if self.in_region(offset(j.point, angle, 1.3), region)]
                    if 'parallel_to' in step:
                        directions = [a for a in directions if math.cos(a-step['parallel_to']) > .8]
                    if search_axis and len(directions) > 1:
                        def entry_clearance(angle):
                            cell = self.view.cell(offset(j.point, angle, .65))
                            return self.view.clearance_map[cell] if inside(self.walk, cell) and self.walk[cell] else 0.
                        directions.sort(key=entry_clearance, reverse=True)
                    if search_axis and abs(wrap(yaw-self.direction(search_axis))) < .1:
                        for angle in directions:
                            if not any(math.dist(j.point,p) < .9 and abs(wrap(angle-a)) < .3
                                       for p,a in detours+tried):
                                detours.append((j.point, angle))
                    if not directions:
                        continue
                    angle = directions[0]
                    if target == 'row':
                        def previous_bank(direction):
                            return next((r for r in partial_rows if math.dist(r['gate'].point,j.point)<.65
                                         and abs(wrap(yaw-r['axis']))<.25
                                         and abs(wrap(direction-r['angle']))<.25),None)

                        observations = [(a,previous_bank(a)) for a in directions]
                        observations = [(a,r) for a,r in observations if r is None or fresh or
                                        (r['attempts']<2 and math.dist(self.here,r['station'])>=.65)]
                        if not observations:
                            continue
                        memory['candidate'] = j
                        gate_path = self.view.path_to(self.here,j.point)
                        choose_view = fresh or not gate_path or (
                            len(gate_path)*self.resolution > 1.+1.5*math.dist(self.here,j.point))
                        if not choose_view and not self.view.turning_room[gate_path[-1]]:
                            entry = (bearing(self.view.xy(gate_path[-min(4,len(gate_path))]),
                                             self.view.xy(gate_path[-1])) if len(gate_path)>1 else self.pose[2])
                            turn = wrap(angle-entry)
                            choose_view = not all(self.view.footprint_clear(j.point,entry+turn*k/12,known=True)
                                                  for k in range(13))
                        if not choose_view:
                            choose_view = not (yield from self.drive_path(gate_path))
                        verified_lane = False
                        partial_gate = False
                        initial_gate = j
                        for angle,saved in observations:
                            j = saved['gate'] if saved is not None else initial_gate
                            evidence = saved['banks'] if saved is not None else {}
                            if saved is not None:
                                partial_gate = True
                                saved['attempts'] += 1
                            if fresh:
                                banks = self.confirmed_banks(j.point, angle, manual_images)
                                evidence.update((sign, e.point) for sign, e in banks.items())
                                side_name = 'left' if wrap(angle-yaw)>0 else 'right'
                                if len(evidence)==1 and saved is None and side_name in j.crop_sides:
                                    saved = dict(gate=j,angle=angle,axis=yaw,banks=evidence,views=[],station=self.here,attempts=0)
                                    partial_rows.append(saved)
                                    partial_gate = True
                                if len(evidence) == 2 and side_name in j.crop_sides:
                                    self.note(f'交还后双侧作物已确认，行口 {j.point}，左侧 {evidence[1]}，右侧 {evidence[-1]}')
                                    crop = next(iter(evidence.values()))
                                    break
                            face = angle
                            if choose_view or not (yield from self.observe_heading(face)):
                                alternatives = self.view.row_views(self.here,self.pose[2],j.point,angle)
                                for _,station,face in alternatives:
                                    if not choose_view and math.dist(station,self.here) < .35:
                                        continue
                                    self.note(f'选定观察位 {station}，行口 {j.point}，朝向 {math.degrees(face):.0f}°')
                                    if (yield from self.drive_path(self.view.path_to(self.here,station))) and (
                                            yield from self.observe_heading(face)):
                                        choose_view = True
                                        break
                                else:
                                    continue
                            side_name = 'left' if wrap(angle-yaw) > 0 else 'right'
                            refreshed = self.view.junctions(self.here, yaw)
                            if not (choose_view and side_name in j.crop_sides) and not any(math.dist(k.point, j.point) < .85 and side_name in k.crop_sides
                                       for k in refreshed):
                                # A terminal side lane can lose its junction signature once
                                # the camera faces into it. Recheck the measured branch itself;
                                # still require a clear lane and two agreeing crop observations.
                                # Moving to a measured opening can move it outside
                                # the junction detector's rear window. Verify the
                                # lane from its saved mouth, then require both crops.
                                keep_mouth = rank_all or branch is not None or fresh or saved is not None
                                if not (keep_mouth and self.view.clearance(j.point, angle, 2.) >= 1.8):
                                    continue
                            verified_lane = True
                            crop = yield from self.confirm_row(j.point, angle, step.get('label', ''),face,evidence)
                            visited_views = saved['views'] if saved is not None else []
                            recheck = saved is not None or any(math.dist(j.point,p)<1.85 for p in bypass_sites)
                            if not crop and recheck:
                                crop = yield from self.review_row_banks(j.point,angle,step.get('label',''),
                                                                       evidence,visited_views)
                                if crop:
                                    yield from self.travel(j.point)
                            elif not crop:
                                for _,station,face in self.view.row_views(self.here,self.pose[2],j.point,angle)[:3]:
                                    if math.dist(station,self.here)<.25:
                                        continue
                                    self.note(f'选择观察位 {station}，观测行口 {j.point}，拍摄朝向 {math.degrees(face):.0f}°')
                                    if (yield from self.drive_path(self.view.path_to(self.here,station))):
                                        crop = yield from self.confirm_row(j.point,angle,step.get('label',''),face,evidence)
                                        if crop:
                                            yield from self.travel(j.point)
                                            break
                            if crop:
                                break
                            if recheck and len(evidence)==1:
                                if saved is None:
                                    saved = dict(gate=j,angle=angle,axis=yaw,banks=evidence,views=visited_views,station=self.here,attempts=0)
                                    partial_rows.append(saved)
                                saved['station'] = self.here
                                partial_gate = True
                                missing_name = '右' if 1 in evidence else '左'
                                self.note(f'行口 {j.point} 缺{missing_name}侧作物证据，保留候选，暂不计入作物行')
                        if crop is None:
                            if not verified_lane or partial_gate:
                                continue
                            excluded.append(j.point)
                            self.note(f'通道 {j.point} 未确认两侧作物或指定品种，不计入作物行，继续寻找')
                            continue
                if target == 'row':
                    partial_rows[:] = [r for r in partial_rows if math.dist(r['gate'].point,j.point)>=.65]
                    earlier = next((r for r in partial_rows if abs(wrap(yaw-r['axis']))<.25
                                    and components(r['gate'].point,j.point,yaw)[0]>.9),None)
                    if earlier and ordinal>1 and not rank_all:
                        memory['candidate'] = earlier['gate']
                        yield from self.request_help(f'行口 {earlier["gate"].point} 仍缺单侧证据，后方已看到另一行，需复核前一行才能确定序号')
                        continue
                counted.append(j.point)
                self.note(f'现场确认 {target} 第 {len(counted)} 处，位于 {j.point}')
                found = Feature(target, j.point, angle, crop, approach_yaw=yaw)
                if rank_all:
                    ordered_rows.append(found)
                elif len(counted) == ordinal:
                    self.row_reobserve = False
                    yield from self.travel(j.point)
                    self.feature = found
                    if target == 'row':
                        self.last_confirmed_row = found
                    elif target == 'opening':
                        self.last_opening = found
                    return
                if target == 'row' and math.dist(self.here,j.point) > .25:
                    yield from self.travel(j.point)
            yield from self.aim(yaw)
            # Keep room to align while closing on a visible blocker. A full
            # normal stride can leave the robot against its inflated boundary.
            stride = .30 if target=='row' and self.view.compact_obstacle(self.here,yaw) else .72
            path = self.view.advance(self.here, yaw, stride)
            if (yield from self.drive_path(path)):
                continue
            if target == 'row' and (flanks or not self.view.obstacle_ahead(self.here,yaw,2.1)) and (
                    yield from self.pass_row_gap(yaw,origin,attempted_gaps)):
                behind = 1.85
                continue
            if target == 'row' and (yield from self.bypass_obstacle(yaw, origin, failed_bypasses,
                                                                    side_step=not rank_all)):
                continue
            if rank_all:
                yield from self.look(yaw)
                if not self.view.observed_dead_end(self.here, yaw, banks=False):
                    if all(math.dist(self.here,p)>.55 for p in scan_sites):
                        scan_sites.append(self.here)
                        self.note('尚未看到通道尽头，先补看通道两侧并刷新占据图，保留行口计数')
                        for delta in (.65,-.65):
                            yield from self.observe_heading(yaw+delta)
                        yield from self.look(yaw)
                        continue
                    # Take a short observed prefix, then count again on the
                    # original axis. Do not follow a frontier into another row.
                    moved = False
                    for _ in range(4):
                        frontier = self.view.frontier_path(self.here,direction=yaw,visited=visited)
                        if not frontier:
                            break
                        visited.append(self.xy(frontier[-1]))
                        prefix = []
                        for cell in frontier:
                            along,lateral = components(origin,self.xy(cell),yaw)
                            if along < -.35 or abs(lateral)>.75 or math.dist(self.here,self.xy(cell))>.55:
                                break
                            prefix.append(cell)
                        if len(prefix)<4 or math.dist(self.here,self.xy(prefix[-1]))<.22:
                            continue
                        self.note(f'沿已探明地面前往探索边界方向 {self.xy(prefix[-1])}，继续确认行口')
                        if (yield from self.drive_path(prefix)):
                            moved = True
                            break
                    if moved:
                        continue
                    yield from self.request_help('补看和探索后仍未观测到通道尽头，无法判断最后或中间的行口；换位后按 R 继续搜索')
                    continue
                if two_axes and not memory.get('on_cross_aisle'):
                    gate = memory.get('cross_aisle')
                    if gate is None:
                        yield from self.request_help('尚未核实目标区域方向的横道，请换位复核')
                        continue
                    yield from self.travel(gate)
                    memory['origin'] = gate
                    memory['on_cross_aisle'] = True
                    self.note(f'到达实测横道 {gate}，沿入口参考方向 {side} 搜索目标区域行口')
                    return (yield from self._seek_junction(step,seen,row_exit,branch,memory))
                if not ordered_rows:
                    if seen is None and hasattr(self, 'await_operator'):
                        yield from self.request_help('直到通道尽头仍未确认符合条件的行口')
                        continue
                    raise SearchExhausted('直到通道尽头仍未确认符合条件的行口')
                # In an even set use the first of the two central entrances.
                index = len(ordered_rows)-1 if order == 'last' else (len(ordered_rows)-1)//2
                selected = ordered_rows[index]
                self.note(f'实测通道结束，共确认 {len(ordered_rows)} 个行口；返回第 {index+1} 处 {selected.point}')
                yield from self.travel(selected.point)
                self.feature = selected
                if target == 'row':
                    self.last_confirmed_row = selected
                elif target == 'opening':
                    self.last_opening = selected
                return
            if order == 'other' and not branch and not reversed_search and not (search_axis or region or side):
                yield from self.travel(origin)
                yaw = self.course = wrap(yaw+math.pi)
                tracker = JunctionTracker()
                reversed_search = True
                continue
            if order:
                if seen is None and hasattr(self, 'await_operator'):
                    yield from self.request_help('这条通道上未能确认符合位置约束的作物行')
                    continue
                raise SearchExhausted('这条通道上未能确认符合位置约束的作物行')
            if search_axis and detours:
                # Explore observed side aisles from the far end of the selected
                # direction when the main road has yielded too few crop gates.
                gate, angle = max(detours, key=lambda d: components(
                    self.entrance, d[0], self.direction(search_axis))[0])
                detours.remove((gate, angle))
                tried.append((gate, angle))
                if math.dist(self.here, gate) < .2 or self.view.path_to(self.here, gate):
                    yield from self.travel(gate)
                    yaw, origin, self.course = angle, gate, angle
                    tracker = JunctionTracker()
                    self.note(f'主通道尚未数够行口，回到已观测岔口 {gate} 检查侧道')
                continue
            if seen is None and branch is None and (area or region or search_axis):
                path = self.view.frontier_path(self.here, direction=yaw, visited=visited)
                if path and len(path) > 3 and (not search_axis or
                        components(self.here, self.xy(path[-1]), yaw)[0] > .15):
                    end = self.xy(path[-1])
                    moved = yield from self.drive_path(path[:max(4, round(1.1/self.resolution))])
                    if not moved or math.dist(self.here, end) < .45:
                        visited.append(end)
                    continue
            if target == 'row':
                alternative = self.view.occluded_row_view(self.here,yaw,origin,checked_views)
                if alternative:
                    gain,path,face = alternative
                    station = self.xy(path[-1])
                    checked_views.append(station)
                    self.note(f'尝试遮挡后的观察位 {station}，保持原搜索方向和计数 {len(counted)}/{ordinal}')
                    if (yield from self.drive_path(path)):
                        yield from self.observe_heading(face)
                        behind = 1.85
                    continue
                if all(math.dist(self.here,p)>.55 for p in scan_sites):
                    scan_sites.append(self.here)
                    self.note(f'搜索轴前方不通，位姿 {self.pose}；补看障碍两肩后重新计算通路')
                    for angle in (.72,-.72,1.35,-1.35):
                        yield from self.observe_heading(yaw+angle)
                    failed_bypasses.clear()
                    continue
                if len(retreats)<3:
                    # Move back along the measured approach; the RGB-D camera
                    # can then see an entry line behind the near occluding edge.
                    prior = next((p for p in reversed(getattr(self,'approach_track',()))
                                  if .8<math.dist(self.here,p)<1.6 and
                                  all(math.dist(p,old)>.6 for old in scan_sites+retreats)),None)
                    if prior:
                        retreats.append(prior)
                        trail = list(self.approach_track)
                        trail = trail[trail.index(prior):]
                        self.note(f'从障碍前沿已走车迹回到 {prior}，重新对准侧面通路')
                        if (yield from self.retrace_to_room(trail,0.,goal=prior)):
                            failed_bypasses.clear()
                            continue
            reason = f'沿途已确认 {len(counted)}/{ordinal} 处 {target}，没有再观测到可达的指定路口'
            if crossings is not None:
                reviewed = yield from self.review_crossing(crossings,counted,final=True,accepts=eligible_crossing)
                if reviewed:
                    counted.append(reviewed.point)
                    if len(counted) == ordinal:
                        yield from self.travel(reviewed.point)
                        self.feature = reviewed
                        return
                    continue
            if seen is not None or not hasattr(self, 'await_operator'):
                raise SearchExhausted(reason)
            yield from self.request_help(reason)
            failed_bypasses.clear()
            tracker = JunctionTracker()

    def patrol_rows(self, step):
        seen, finished, visited = [], [], []
        anchor, course = self.here, self.course
        indices = step.get('indices', [])
        search = dict(step['filter'])
        axis = search.pop('search_axis',None)
        if search.pop('area',False):
            side=search.pop('side')
            search['region']=list(dict.fromkeys([*search.get('region',[]),side]))
            axis=axis or side
        if axis:
            course=self.direction(axis)
        def inspect(row):
            self.feature = row
            yield from self.enter()
            yield from self.run_skill({'do':'patrol','count':step['count']},None)
            finished.append(row)
            self.note(f'已完成 {len(finished)} 个现场核实的行口，最近行口 {row.point}')
            self.deadline = self.now + 720.*step['count']
        if step.get('start'):
            yield from self.seek_junction(step['start'])
            yield from inspect(self.feature)
            if not step.get('all'):
                seen.append(self.feature)
            else:
                yield from self.travel(anchor)
        self.course = course
        directions = iter([course+math.pi/2,course-math.pi/2,course+math.pi])
        remaining = list(indices)
        while True:
            while remaining and remaining[0]<=len(seen):
                row=seen[remaining.pop(0)-1]
                if row not in finished:
                    yield from inspect(row)
                    if remaining:
                        yield from self.travel(seen[-1].point)
                        self.course=seen[-1].approach_yaw
            if indices and not remaining:
                return
            try:
                yield from self.seek_junction(search, seen=seen)
            except SearchExhausted:
                yaw = next(directions,None)
                if yaw is not None:
                    yield from self.travel(anchor)
                    self.course = yaw
                    continue
                path = self.view.frontier_path(self.here,visited=visited)
                if path and len(path)>1:
                    end = self.xy(path[-1])
                    visited.append(end)
                    if not (yield from self.drive_path(path)):
                        raise Unmet('剩余探索边界暂时无法安全抵达')
                    self.course=bearing(self.xy(path[0]),end)
                    anchor=self.here
                    directions=iter([self.course+math.pi/2,self.course-math.pi/2,self.course+math.pi])
                    continue
                if remaining or not finished:
                    raise Unmet(f'已观测 {len(seen)} 个不同行口，未找到要求的其余行')
                self.note(f'当前可达探索边界已耗尽，完成 {len(finished)} 个已核实行口')
                return
            row=self.feature
            seen.append(row)
            course=row.approach_yaw
            if step.get('all') and not any(math.dist(row.point,f.point)<.95 and
                                           math.cos(row.heading-f.heading)>.7 for f in finished):
                yield from inspect(row)
            self.course=course

    def inspect_panel(self, panel, verified):
        """Look beside a measured door leaf from reachable, front-facing viewpoints."""
        normal = panel.heading
        if self.view.turning_room[self.cell()] and (
                yield from self.observe_heading(bearing(self.here, panel.point),stop=verified)):
            start, responses = self.now, self.responses
            while self.now-start < 8. and self.responses-responses < 2 and not verified():
                yield
            if verified():
                return
        views = []
        for gap in (-1.25, 0., 1.25):
            aim = offset(panel.point, normal+math.pi/2, gap)
            for standoff in (2.6, 2.1, 3.1):
                point = offset(aim, normal, -standoff)
                cell = self.view.cell(point)
                if not inside(self.walk, cell) or not self.view.turning_room[cell]:
                    continue
                path = astar(self.walk, self.cell(), cell, roomy=self.view.turning_room)
                if path and self.view.turn_clear(point,
                        bearing(self.xy(path[max(0,len(path)-5)]),point) if len(path)>1 else self.pose[2],
                        bearing(point,aim)):
                    views.append((len(path), point, aim))
                    break
        for _, point, aim in sorted(views):
            path = astar(self.walk, self.cell(), self.view.cell(point), roomy=self.view.turning_room)
            if not (yield from self.drive_path(path, stop=verified)):
                continue
            if verified():
                return
            if not (yield from self.observe_heading(bearing(self.here, aim),stop=verified)):
                continue
            start, responses = self.now, self.responses
            while self.now-start < 12. and self.responses-responses < 4 and not verified():
                self.command()
                yield
            if verified():
                return

    def seek_visual(self, step, kind):
        self.vision_start(kind, step.get('label', ''))
        side = step.get('side')
        direction = self.direction(side) if side else None
        region = step.get('region', [])
        if region:
            axial = self.direction(region[0])
            direction = wrap(axial + .5*wrap(self.direction(region[1])-axial))
        counted = []
        visited = []
        failed_looks = 0
        inspected = []
        settled = []
        looked_from = []
        surveyed = []
        attempted_stations = []

        def accepts(p):
            in_sector = direction is None or (math.dist(self.entrance[:2], p) > .45 and
                abs(wrap(bearing(self.entrance, p)-direction)) < math.radians(55))
            return in_sector and self.in_region(p, region) and all(math.dist(p, q) > .9 for q in counted)

        outward = (self.direction(side) if side else direction) if kind in ('exit','door') else None

        def verified():
            return self.match(accepts, outward=outward)

        def pending_gate():
            if kind != 'exit' or not self.images:
                return None
            cue = self.images[-1]
            if (self.now-cue.stamp > 3. or not accepts(cue.point)
                    or not faces_direction(cue.heading, outward)):
                return None
            if any(self.now-t < 10. and math.dist(cue.point, p) < .8 for t, p in settled):
                return None
            return cue

        def new_panel(p):
            return accepts(p) and all(math.dist(p, q) > 1.1 or math.dist(self.here, observer) > 2.5
                                      for q, observer in inspected)

        def panel_hint():
            if kind == 'exit':
                return self.match(new_panel, self.panels, outward=outward)
            return None

        # Revisit the camera pose, never the potentially occupied object cell.
        # Old hints cannot satisfy verified(), which uses this search's fresh frames.
        if step.get('ordinal',1)==1:
            options = []
            for hint in getattr(self,'patrol_hints',[]):
                if hint.key != (kind,step.get('label','')) or not accepts(hint.point):
                    continue
                if not faces_direction(hint.heading, outward):
                    continue
                path = self.view.path_to(self.here,hint.station)
                if path:
                    options.append((hint.panel_only,len(path),hint.point,hint.station))
            def fresh_cue():
                return verified() or pending_gate()
            for _,_,point,station in sorted(options)[:2]:
                if fresh_cue():
                    break
                self.note(f'采用巡检线索：回到观测位 {station}，重新核实疑似 {kind} {point}')
                path = self.view.path_to(self.here,station)
                if not (yield from self.drive_path(path,stop=fresh_cue)):
                    continue
                if fresh_cue():
                    break
                if not (yield from self.observe_heading(bearing(self.here,point),stop=fresh_cue)):
                    continue
                start,responses = self.now,self.responses
                while not fresh_cue() and self.now-start<8. and self.responses-responses<3:
                    self.command()
                    yield
            if options and not fresh_cue():
                self.note('巡检线索未能在当前视角复核，继续按实时地图寻找目标')

        while True:
            m = verified()
            if m:
                counted.append(m.point)
                if len(counted) >= step.get('ordinal', 1):
                    self.feature = Feature(kind, m.point, m.heading if m.heading is not None
                                           else bearing(m.pose, m.point), requested_heading=outward)
                    self.note(f'两帧 RGB-D 核实 {kind}，位置 {m.point}')
                    return
            cue = pending_gate()
            if cue:
                self.command()
                self.clear_path()
                settled.append((self.now, cue.point))
                self.note(f'门洞首帧通过，停车等待第二帧确认 {cue.point}')
                start, responses = self.now, self.responses
                while self.now-start < 8. and self.responses-responses < 4 and not verified():
                    yield
                continue
            panel = panel_hint()
            if panel:
                inspected.append((panel.point, self.here))
                self.note(f'发现候选门板 {panel.point}，寻找能看到两侧门框的安全观察点')
                yield from self.inspect_panel(panel, lambda: verified() or pending_gate())
                continue
            if (kind in ('exit', 'door') and direction is not None and self.view.turning_room[self.cell()]
                    and all(math.dist(self.here, p) > 2.2 for p in looked_from)):
                looked_from.append(self.here)
                if not (yield from self.observe_heading(direction,relocate=True,tried=attempted_stations,stop=verified)):
                    failed_looks += 1
                    continue
                start, responses = self.now, self.responses
                while self.now-start < 6. and self.responses == responses and not pending_gate():
                    yield
                continue
            path = self.view.frontier_path(self.here, direction=direction, visited=visited,
                                           room_to_turn=kind in ('exit', 'door'))
            if path and len(path) > 3:
                end = self.xy(path[-1])
                if kind == 'exit':
                    path = observation_path(path, self.grid, self.resolution)
                prefix = path[:max(4, round(1.15/self.resolution))]
                progress = yield from self.drive_path(prefix, stop=lambda: verified() or pending_gate() or panel_hint())
                if math.dist(self.here, end) < .45 or not progress:
                    visited.append(end)
                if progress:
                    failed_looks = 0
                    continue
            # Observe other directions only when the current observed frontier does not advance.
            yaw = direction if direction is not None else self.course
            if failed_looks >= 4:
                if kind not in ('door', 'exit'):
                    yield from self.request_help('可观测范围内尚未找到符合约束的目标')
                    failed_looks = 0
                    continue
                surveyed.append(self.here)
                alternative = self.view.survey_path(self.here, surveyed, direction)
                if not alternative:
                    yield from self.request_help(f'未核实目标门，可达区域无新观察位，已检查 {len(surveyed)} 个位置记录')
                    failed_looks = 0
                    continue
                station = self.xy(alternative[-1])
                self.note(f'当前视角未确认门，沿已知通路换到观察位 {station}，允许折返')
                moved = yield from self.drive_path(alternative, stop=lambda: verified() or pending_gate() or panel_hint())
                if verified() or pending_gate() or panel_hint():
                    continue
                if not moved:
                    surveyed.append(station)
                    continue
                surveyed.append(self.here)
                for i in range(8):
                    if not (yield from self.observe_heading(yaw+i*math.pi/4,stop=verified)):
                        break
                    start, n = self.now, self.responses
                    while self.now-start < 8. and self.responses-n < 2 and not verified() and not panel_hint():
                        yield
                    if verified() or pending_gate() or panel_hint():
                        break
                # Retry frontiers on the refreshed map before selecting another station.
                continue
            if not (yield from self.observe_heading(yaw+(0., math.pi/2, -math.pi/2, math.pi)[failed_looks],
                                                    relocate=True,tried=attempted_stations,stop=verified)):
                failed_looks = 4
                continue
            start, n = self.now, self.responses
            while self.now-start < 8. and self.responses-n < 2 and not verified() and not panel_hint():
                yield
            failed_looks += 1

    def need(self, kinds):
        if self.feature is None or self.feature.kind not in kinds:
            raise Unmet('缺少上一阶段现场确认的目标')
        return self.feature

    def enter(self):
        f = self.need(('row', 'opening'))
        yield from self.travel(f.point)
        self.course = f.heading
        start = self.here
        self.entered = None
        if f.kind == 'row':
            self.loop_trace = LoopTrace(start, f.crop)
        yield from self.travel(offset(f.point, f.heading, .9), straight=True)
        self.entered = f
        if f.kind == 'row':
            self.last_confirmed_row = f
            if getattr(self, 'last_row', None) is not f:
                self.last_row = f
                self.row_laps = 0

    def patrol_road(self, road):
        # No plant to wind around. Return from the next measured junction or cap.
        yaw = road.heading
        tracker = JunctionTracker()
        while True:
            limited = self.view.clearance(self.here, yaw) < .65
            junctions = yield from self.probe(yaw, tracker, force=limited)
            end = next((j for j in junctions if j.branches & {'left', 'right'}
                        and components(road.point, j.point, yaw)[0] > 1.5), None)
            if end:
                yield from self.travel(end.point)
                break
            if limited and self.view.observed_dead_end(self.here, yaw, banks=False):
                break
            if not (yield from self.drive_path(self.view.advance(self.here, yaw, .72))):
                raise Unmet('道路前方暂时不通，未确认下一个路口或尽头')
        yield from self.travel(road.point)
        self.entered = None
        self.note(f'已巡至道路下一路口或尽头并返回 {road.point}')

    def shoulder_seen(self, yaw):
        # Unknown or out-of-map cells cannot establish that the junction ended.
        for distance in (.55, .70, .85, 1., 1.15, 1.30, 1.45, 1.60, 1.75, 1.90):
            cell = self.view.cell(offset(self.here, yaw, distance))
            if inside(self.grid, cell) and self.grid[cell] >= 50:
                return True
        return False

    def loop(self, patrol=False):
        f = self.need(('row',))
        if self.entered is not f or self.loop_trace is None:
            raise Unmet('需要先进入已确认的作物行，再开始绕行')
        trace = self.loop_trace
        hand = 1 if components(f.point, f.crop, f.heading)[1] > 0 else -1
        yaw = f.heading
        corner = f.point
        tracker = JunctionTracker()
        turns = 0
        checked_at = None
        tried = set()
        try:
            while not trace.closed():
                if turns >= 3:
                    forward, lateral = components(self.here, trace.gate, yaw)
                    if -.1 < forward < 1.5 and abs(lateral) < .50:
                        yield from self.travel(trace.gate, straight=True)
                        if trace.closed():
                            break
                        raise Unmet('回到附近时，车迹未环绕作物一周')
                limited = self.view.clearance(self.here, yaw) < .65
                if (limited and self.view.obstacle_ahead(self.here, yaw)
                        and not self.view.junctions(self.here, yaw)
                        and not self.view.observed_dead_end(self.here, yaw)
                        and (yield from self.bypass_obstacle(yaw, corner, tried))):
                    continue
                candidates = yield from self.probe(yaw, tracker, force=limited)
                side = 'left' if hand == 1 else 'right'
                j = next((j for j in candidates if side in j.branches
                          and components(corner, j.point, yaw)[0] > 1.0), None)
                if j is not None:
                    if turns >= 3 and math.dist(j.point, trace.gate) < .8:
                        yield from self.travel(trace.gate)
                        if trace.closed():
                            break
                    yield from self.travel(j.point)
                    yaw = wrap(yaw+hand*math.pi/2)
                    self.course, corner = yaw, j.point
                    tracker = JunctionTracker()
                    turns += 1
                    self.note(f'绕行现场转角 {turns}，位置 {j.point}')
                    if turns > 6:
                        raise Unmet('已走过多个转角，仍未核实作物闭环')
                    yield from self.look(yaw)
                    continue
                if not (yield from self.drive_path(self.view.advance(self.here, yaw, .72))):
                    if not self.view.observed_dead_end(self.here, yaw) and (
                            yield from self.bypass_obstacle(yaw, corner, tried)):
                        continue
                    if patrol:
                        refreshed = yield from self.probe(yaw, tracker, force=True)
                        side_open = any(j.branches & {'left', 'right'} and
                                        -.35 <= components(self.here, j.point, yaw)[0] <= 1.35
                                        for j in refreshed)
                        if not side_open and self.view.observed_dead_end(self.here, yaw):
                            self.loop_trace = None
                            self.note('补看前方和两侧后确认行末封堵，沿实测车迹退回本行入口')
                            for point in reversed(trace.trail):
                                yield from self.travel(point)
                            self.entered = None
                            self.note(f'已回到本行入口 {trace.gate}，完成死胡同巡检')
                            return
                        if checked_at is None or math.dist(self.here, checked_at) > .35:
                            checked_at = self.here
                            continue
                    raise Unmet('行间前方受阻，未形成闭环')
        except Unmet as exc:
            self.loop_trace = None
            self.note(f'{exc}，尝试沿已观测通路退回行口')
            yield from self.travel(trace.gate)
            if getattr(self, 'has_followup', False):
                raise SkipTask(f'{exc}，已回到行口') from exc
            raise Unmet(f'{exc}，已回到行口') from exc
        self.loop_trace = self.entered = None
        self.note('车迹已环绕观测到的植株一周，并回到同一行口')

    def traverse_row(self, step):
        row = self.need(('row',))
        if self.entered is not row or self.loop_trace is None:
            raise Unmet('需要先驶入已实测的行口')
        trace = self.loop_trace
        tracker = JunctionTracker()
        yaw = row.heading
        tried = set()
        while True:
            near_end = self.view.clearance(self.here, yaw) < .65
            if (near_end and self.view.obstacle_ahead(self.here, yaw)
                    and not self.view.junctions(self.here, yaw)
                    and not self.view.observed_dead_end(self.here, yaw)
                    and (yield from self.bypass_obstacle(yaw, row.point, tried))):
                continue
            junctions = yield from self.probe(yaw, tracker, force=near_end)
            for j in junctions:
                along, lateral = components(row.point, j.point, yaw)
                if along < 1.5 or abs(lateral) > .65:
                    continue
                # A transverse aisle beyond the banks, or a measured T at their end.
                arms = j.branches & {'left', 'right'}
                if len(arms) == 2 or (arms and self.view.observed_dead_end(j.point, yaw, banks=False)):
                    yield from self.travel(j.point)
                    self.entered = self.loop_trace = None
                    row.row_exit = j.point
                    self.note(f'到达作物行另一端实测横道 {j.point}，完成穿行')
                    return
            if (yield from self.drive_path(self.view.advance(self.here, yaw, .72))):
                continue
            if not near_end or not self.view.observed_dead_end(self.here, yaw):
                if (yield from self.bypass_obstacle(yaw, row.point, tried)):
                    continue
                reason = '行内受阻，已检查可达绕行点，仍未确认横道或行末'
                if getattr(self, 'has_followup', False):
                    raise SkipTask(reason)
                yield from self.request_help(reason)
                tried.clear()
                continue
            if not step.get('if_blocked'):
                reason = '实测行末封堵，无法穿过该行'
                if getattr(self, 'has_followup', False):
                    raise SkipTask(reason)
                yield from self.request_help(reason)
                continue
            self.entered = self.loop_trace = None
            self.note('确认行末封堵，沿入行车迹退回后执行条件分支')
            for point in reversed(trace.trail):
                yield from self.travel(point)
            for action in step['if_blocked']:
                self.vision_key = None
                self.vision.reset()
                yield from self.run_skill(action, None)
                self.command()
            return

    def exit_door(self):
        f = self.need(('exit',))
        outer = offset(f.point, f.heading, .85)
        yield from self.travel(offset(f.point, f.heading, -.82), explore=True)
        start = self.here
        inside, _ = components(f.point, start, f.heading)
        if inside > -.35:
            raise Unmet('未确认当前在门洞内侧')
        self.portal = f
        self.crossed = False
        yield from self.travel(outer, straight=True)
        self.portal = None
        if not self.crossed:
            raise Unmet('缺少连续位姿穿越观测门槛的证据')

    def watch_sector(self, point, side):
        if not side:
            return True
        return (math.dist(self.entrance[:2], point) > .45 and
                abs(wrap(bearing(self.entrance, point)-self.direction(side))) < math.radians(55))

    def review_crossing(self, memory, counted, *, final=False, accepts=None):
        candidates = []
        for c in memory.candidates:
            if (accepts and not accepts(c.point)) or any(math.dist(c.point,p) < .9 for p in counted):
                continue
            score = c.score
            if score != c.reported_score:
                self.note(f'路口候选 {c.point}，补看优先分 {score}/100，'
                          f'累计开口 {sorted(c.branches)}，跨帧支持={c.repeated}')
                c.reported_score = score
            along, _ = components(self.here,c.point,c.axis)
            passed = along < -.18
            if score < 35 or (len(c.visits) >= (2 if passed or final else 1)):
                continue
            if score < 50 and not (passed or final):
                continue
            distance = math.dist(self.here,c.point)
            ahead_radius = 1.4 if score >= 70 else 1.05
            if not final and distance > (2.2 if passed else ahead_radius):
                continue
            candidates.append((c, passed, distance))
        for c, passed, distance in sorted(candidates, key=lambda item: item[2]):
            self.command()
            self.clear_path()
            c.visits.append(self.here)
            branches = self.view.crossing_at(c.point,c.axis)
            missing = CROSSING_ARMS - branches
            self.note(f'路口候选 {c.point}，补看优先分 {c.score}/100，'
                      f'当前缺少 {sorted(missing)}，已驶过={passed}，复查第 {len(c.visits)} 次')
            try:
                if distance > 1.1:
                    # Return to the known observation station rather than steering
                    # into a suspected opening. Recompute path on the current map.
                    path = self.view.path_to(self.here,c.station)
                    if not (yield from self.drive_path(path)):
                        continue
                    branches = self.view.crossing_at(c.point,c.axis)
                for arm in ('right','left','forward','back'):
                    if arm in branches:
                        continue
                    yaw = c.axis + ARM_YAWS[arm]
                    views = self.view.row_views(self.here,self.pose[2],c.point,yaw)
                    for _, station, face in views:
                        if len(c.visits)>1 and any(math.dist(station,p)<.28 for p in c.visits):
                            continue
                        if math.dist(self.here,station)>.2:
                            if not (yield from self.drive_path(self.view.path_to(self.here,station))):
                                continue
                        if (yield from self.observe_heading(face)):
                            c.visits[-1] = self.here
                            break
                    branches = self.view.crossing_at(c.point,c.axis)
                    if branches == CROSSING_ARMS:
                        break
                if branches == CROSSING_ARMS:
                    stamp = self.stamps['global']
                    while self.stamps['global'] <= stamp:
                        self.command()
                        yield
                    if self.view.crossing_at(c.point,c.axis) == CROSSING_ARMS:
                        self.note(f'换位复核四向连通 {c.point}')
                        return Feature('crossroad',c.point,c.axis)
            finally:
                # Invalidate paths cached by the suspended movement skill.
                self.motion_revision = getattr(self,'motion_revision',0)+1
            self.note(f'路口 {c.point} 复查后仍缺少 {sorted(CROSSING_ARMS-branches)}，保留候选')
        return None

    def approach_crossing_turn(self, crossing, outgoing):
        def find_pivot():
            return self.view.crossing_turn_point(self.here, crossing.point, crossing.heading, outgoing)

        pivot = find_pivot()
        if pivot is None:
            yield from self.travel(crossing.point)
            yield from self.observe_heading(outgoing)
            pivot = find_pivot()
        while pivot is None:
            yield from self.request_help('已确认十字路口，但转入净空不足，请换位后复核')
            pivot = find_pivot()
        if math.dist(pivot, crossing.point) > .1:
            self.note(f'路口中心转入受阻，改用实测转向点 {pivot}')
        yield from self.travel(pivot, precise=True)
        crossing.point = pivot

    def run_watched(self, step, next_step):
        host = dict(step)
        rule = host.pop('watch')
        if host['do'] not in ('advance', 'traverse_row', 'loop', 'patrol') or 'if_blocked' in host:
            raise Unmet('当前运动阶段不支持该监测范围')
        target, effect = rule['target'], rule['effect']
        motion = self.run_skill(host, next_step)
        tracker = JunctionTracker()
        counted = []
        axis = self.course if host['do'] != 'advance' or not host.get('side') else self.direction(host['side'])
        stamp = -math.inf
        last_peek = None
        memory = CrossingMemory()
        start_point = self.here
        def relevant(point):
            return (self.watch_sector(point, rule.get('side')) and
                    (host['do'] != 'traverse_row' or components(start_point,point,axis)[0] > .55))
        fired = False
        finished = None
        interrupted = None
        if target != 'crossroad':
            self.vision_start(target, rule.get('label', ''))
        else:
            self.stage_crossings = deque(maxlen=32)
        self.note(f'开始途中监测 {rule}')
        try:
            while True:
                features = []
                if not fired and target == 'crossroad' and self.stamps['global'] >= stamp+.15:
                    stamp = self.stamps['global']
                    # Keep the approach axis stable during side looks. A four-way crossing
                    # has the same topology when viewed along either aisle.
                    observed = self.view.junctions(self.here, axis, horizon=1.5)
                    memory.observe(observed,self.here,axis,stamp)
                    self.crossing_slow = any(relevant(c.point) and c.score >= 35
                                             and len(c.visits)<2 and math.dist(self.here,c.point)<1.6
                                             and all(math.dist(c.point,p)>.9 for p in counted)
                                             for c in memory.candidates)
                    confirmed = tracker.update(observed, stamp)
                    if (host['do'] == 'advance' and finished is None and abs(wrap(self.pose[2]-axis)) < .25
                            and (last_peek is None or math.dist(last_peek, self.here) > .55)
                            and self.view.probe_sides(self.here, axis)):
                        last_peek = self.here
                        self.command()
                        confirmed = yield from self.probe(axis, tracker)
                    self.stage_crossings.extend((j, axis) for j in confirmed)
                if not fired and target == 'crossroad':
                    while self.stage_crossings:
                        j, approach = self.stage_crossings.popleft()
                        if (CROSSING_ARMS <= j.branches and relevant(j.point)
                                and math.dist(self.here, j.point) <= 1.5):
                            features.append(Feature(target, j.point, approach))
                    if not features:
                        found = yield from self.review_crossing(memory,counted,final=finished is not None,
                                                               accepts=relevant)
                        if found:
                            features.append(found)
                elif not fired and target != 'crossroad':
                    outward = (self.direction(rule['side']) if target in ('door','exit')
                               and rule.get('side') else None)
                    e = self.match(lambda p: self.watch_sector(p, rule.get('side')) and
                                   all(math.dist(p, old) > .9 for old in counted), outward=outward)
                    if e is not None and (target not in ('door','exit') or e.heading is not None):
                        features.append(Feature(target, e.point, e.heading if e.heading is not None
                                                else bearing(e.pose, e.point), requested_heading=outward))
                for feature in features:
                    if (not self.watch_sector(feature.point, rule.get('side'))
                            or any(math.dist(feature.point, p) < .9 for p in counted)):
                        continue
                    counted.append(feature.point)
                    if len(counted) != rule.get('ordinal', 1):
                        continue
                    fired = True
                    self.note(f'途中确认 {target} 第 {len(counted)} 处 {feature.point}，响应 {effect}')
                    if target != 'crossroad':
                        self.vision_key = None
                        self.vision.reset()
                    if effect == 'record':
                        if target == 'crossroad':
                            self.crossing_slow = False
                        self.observed_targets.append((feature, rule.get('label', '')))
                        break
                    self.command()
                    self.clear_path()
                    motion.close()
                    self.loop_trace = self.entered = None
                    self.feature = feature
                    if effect == 'turn':
                        yield from self.run_skill({'do':'turn', 'side':rule['turn_side']}, next_step)
                    return
                if finished is not None:
                    if interrupted is not None:
                        raise interrupted
                    # Give the last in-scope exposure time to finish; the car is stationary.
                    if (not fired and target != 'crossroad' and self.now < finished+5.
                            and getattr(self.vision, 'pending', None) is not None):
                        yield
                        continue
                    if not fired and effect != 'record':
                        reason = f'运动阶段结束，途中确认 {target} {len(counted)}/{rule.get("ordinal",1)} 处'
                        if target == 'crossroad' and getattr(self,'has_followup',False):
                            raise SkipTask(reason+'，候选已复核，未执行依赖该路口的动作')
                        raise Unmet(reason)
                    if not fired:
                        self.note(f'运动阶段结束，未记录到指定的 {target}')
                    return
                try:
                    next(motion)
                except SkipTask as exc:
                    # The host exhausted its route. Give pending turn candidates
                    # one last review. Operator skips arrive at yield, outside this block.
                    if target != 'crossroad' or effect != 'turn' or fired or not memory.candidates:
                        raise
                    self.command()
                    interrupted = exc
                    finished = self.now
                    self.note(f'{exc}，跳过前复查已记录的疑似路口')
                    continue
                except StopIteration:
                    self.command()
                    finished = self.now
                    if target != 'crossroad' and not fired:
                        self.vision.capture_until = finished
                    continue
                yield
        finally:
            motion.close()
            if target != 'crossroad':
                self.vision_key = None
                self.vision.reset()
            else:
                self.stage_crossings = None
                self.crossing_slow = False

    def run_skill(self, step, next_step):
        if 'watch' in step:
            yield from self.run_watched(step, next_step)
            return
        op = step['do']
        row_exit = self.feature.row_exit if self.feature is not None else None
        if row_exit is not None:
            self.feature.row_exit = None
        if op == 'speed':
            self.command()
        elif op == 'patrol_rows':
            yield from self.patrol_rows(step)
        elif op == 'seek':
            branch = self.feature if self.feature and self.feature.kind == 'branch' else None
            self.feature = self.entered = self.loop_trace = None
            kind = step['target']
            if kind == 'crossroad' and row_exit is not None:
                self.note(f'先复核刚到达的行末横道 {row_exit} 是否四向连通')
                yield from self.seek_junction(step, row_exit=row_exit)
            elif kind in ('crossroad', 'opening', 'row'):
                if branch is not None and kind in ('row', 'opening'):
                    self.note(f'沿刚驶入的支路按经过顺序计数，路口 {branch.point}，入口方位约束 {step.get("search_axis")}')
                    yield from self.seek_junction(step, branch=branch)
                else:
                    yield from self.seek_junction(step)
            else:
                if kind == 'door' and next_step == 'exit':
                    kind = 'exit'
                # A saved observation identifies a particular target in this instruction.
                # The approach skill still rechecks it from its requested stopping pose.
                if (kind in ('door', 'crop') and next_step == 'approach'
                        and step.get('ordinal', 1) == 1 and not step.get('region')):
                    outward = self.direction(step['side']) if kind == 'door' and step.get('side') else None
                    for feature, label in reversed(getattr(self, 'observed_targets', [])):
                        if (feature.kind == kind and label == step.get('label', '')
                                and faces_direction(feature.heading, outward)
                                and self.watch_sector(feature.point, step.get('side'))):
                            self.feature = replace(feature, requested_heading=outward)
                            self.note(f'采用途中实测的 {kind} 位置 {feature.point}')
                            return
                yield from self.seek_visual(step, kind)
        elif op in ('resume_row', 'neighbor'):
            previous = getattr(self, 'last_row', None)
            if previous is None:
                raise Unmet('尚无已进入的作物行可作为参照，请先指定一条作物行')
            if op == 'resume_row':
                self.feature = previous
            else:
                yaw = self.direction(step['side'])
                if abs(math.cos(yaw-previous.heading)) > .5:
                    raise Unmet('指定的入口方位沿着原行，无法在这一侧确认平行的相邻行')
                yield from self.travel(previous.point)
                self.course = yaw
                yield from self.seek_junction({'target': 'row', 'parallel_to': previous.heading})
        elif op == 'turn':
            self.course = self.direction(step['side'])
            if self.feature and self.feature.kind == 'crossroad':
                yield from self.approach_crossing_turn(self.feature, self.course)
            yield from self.aim(self.course)
            if self.feature and self.feature.kind == 'crossroad' and next_step == 'seek':
                center = self.feature.point
                yield from self.travel(offset(center, self.course, .95), straight=True)
                self.feature = Feature('branch', center, self.course)
                self.note(f'已从十字路口驶入支路，实测位置 {self.here}')
        elif op == 'advance':
            if step.get('side'):
                self.course = self.direction(step['side'])
            yield from self.travel(offset(self.here, self.course, step.get('distance', 1.)), straight=True)
        elif op == 'pass':
            f = self.need(('crossroad', 'opening'))
            yield from self.travel(offset(f.point, self.course, .95), straight=True)
            sides = [f.heading] if f.kind == 'opening' else [self.course+math.pi/2, self.course-math.pi/2]
            # Re-observe the banks beyond the mouth before declaring the junction passed.
            for _ in range(5):
                for angle in sides:
                    if not self.shoulder_seen(angle):
                        yield from self.look(angle)
                if all(self.shoulder_seen(a) for a in sides):
                    break
                yield from self.travel(offset(self.here, self.course, .4), straight=True)
            else:
                raise Unmet('尚未观测到路口的远端')
        elif op == 'enter':
            yield from self.enter()
        elif op == 'traverse_row':
            yield from self.traverse_row(step)
        elif op == 'loop':
            yield from self.loop()
        elif op == 'patrol':
            row = self.need(('row', 'opening'))
            count = step.get('count', 1)
            if step.get('total'):
                count = max(0, count-getattr(self, 'row_laps', 0))
            for _ in range(count):
                if self.entered is not row:
                    yield from self.enter()
                if row.kind == 'opening':
                    yield from self.patrol_road(row)
                    continue
                yield from self.loop(patrol=True)
                self.row_laps = getattr(self, 'row_laps', 0)+1
                self.note(f'本行已完成 {self.row_laps} 趟巡检')
        elif op == 'exit':
            if self.feature is not None and self.feature.kind == 'door':
                door = self.feature
                yield from self.travel(offset(door.point, door.heading, -1.5))
                yield from self.look(bearing(self.here, door.point))
                self.vision_start('exit')
                start = self.now
                while self.now-start < 22.:
                    e = self.match(lambda p: math.dist(p, door.point) < 2.0, outward=door.requested_heading)
                    if e is not None:
                        self.feature = Feature('exit', e.point, e.heading)
                        break
                    yield
                self.vision_key = None
            yield from self.exit_door()
        elif op == 'landmark_stop':
            f = self.need(('row', 'opening', 'crossroad'))
            yaw = f.approach_yaw if f.approach_yaw is not None else self.course
            point = offset(f.point, yaw, -step['distance'])
            if not inside(self.grid, self.view.cell(point)):
                raise Unmet('指定的停车点在当前地图边界外')
            yield from self.travel(point, explore=True)
            yield from self.aim(yaw)
            gap, lateral = components(self.here, f.point, yaw)
            if abs(gap-step['distance']) > .22 or abs(lateral) > .25:
                raise Unmet('与实测路口的停车距离仍有偏差')
            self.note(f'相对已观测路口停车，纵向 {gap:.2f} m，横向偏差 {lateral:.2f} m')
        elif op == 'approach':
            f = self.need(('door', 'exit', 'crop', 'object'))
            distance = step.get('distance', 1.)
            near_door = f.kind == 'door' and distance < 4.5
            for _ in range(2):
                point = offset(f.point, f.heading, -distance)
                if not inside(self.grid, self.view.cell(point)):
                    raise Unmet('指定的停车点在当前地图边界外')
                yield from self.travel(point, explore=True, precise=near_door)
                yield from self.look(bearing(self.here, f.point))
                if distance >= 4.5:
                    gap, lateral = components(self.here, f.point, f.heading)
                    if abs(gap-distance) > .22 or abs(lateral) > .25:
                        raise Unmet('相对先前实测目标的位置仍未满足停车距离')
                    self.note(f'远距停车，依据已确认目标与里程计复核 {gap:.2f} m，横向 {lateral:.2f} m')
                    return
                self.vision_start(f.kind, step.get('label', ''))
                start = self.now
                while self.now-start < 22.:
                    e = self.match(lambda p: math.dist(p, f.point) < .65, outward=f.requested_heading)
                    if e is not None:
                        break
                    yield
                else:
                    raise Unmet('到达估计停车点后，新的 RGB-D 帧尚未复核同一目标')
                yaw = e.heading if e.heading is not None else bearing(self.here, e.point)
                self.feature = f = Feature(f.kind, e.point, yaw, requested_heading=f.requested_heading)
                gap, lateral = components(self.here, f.point, yaw)
                if abs(gap-distance) <= (.10 if near_door else .22) and abs(lateral) <= .25:
                    self.note(f'停车复核通过，实测距离 {gap:.2f} m，横向偏差 {lateral:.2f} m')
                    return
            raise Unmet('现场复核仍未满足指令中的停车距离')
        elif op in ('inspect', 'photo'):
            self.command()
            if step.get('face_target') and self.feature and self.feature.kind in ('door', 'exit', 'crop', 'object'):
                yield from self.look(bearing(self.here, self.feature.point))
            elif step.get('face_target') and self.feature and self.feature.crop is not None:
                yield from self.look(bearing(self.here, self.feature.crop))
            self.vision_start(op, step.get('label', ''))
            start = self.now
            while self.snapshot is None:
                if self.now-start > 45.:
                    raise Unmet('未能取得本次观察的新画面')
                yield
            if self.journal is None and op == 'photo':
                raise Unmet('本次日志不可写，照片无法保存')
            stored = self.note(self.snapshot.detail, jpeg=self.snapshot.jpeg)
            if op == 'photo' and not stored:
                raise Unmet('记录画面时写入失败')
        elif op == 'home':
            yield from self.travel(self.entrance[:2], bypass=True)
            yield from self.aim(self.entrance[2])
            self.course = self.entrance[2]
        elif op == 'wait':
            until = self.now+step['seconds']
            self.command()
            while self.now < until:
                yield
        else:
            raise Unmet(step.get('reason', '当前无法执行该动作'))
