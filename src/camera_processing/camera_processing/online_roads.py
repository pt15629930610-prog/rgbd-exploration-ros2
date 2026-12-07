"""Road observations on a growing occupancy grid. All positions are in odom metres."""

from dataclasses import dataclass, field
from functools import cached_property
import math

import cv2
import numpy as np

from .aisle_tracking import observed_path
from .frontier_planner import astar, frontiers, inside, reachable_cells


@dataclass(frozen=True)
class Junction:
    point: tuple
    branches: frozenset
    crop_sides: frozenset  # Parallel boundaries only; crop identity needs visual evidence.


CROSSING_ARMS = frozenset(('forward', 'back', 'left', 'right'))
ARM_YAWS = {'forward': 0., 'back': math.pi, 'left': math.pi/2, 'right': -math.pi/2}


@dataclass
class CrossingCandidate:
    point: tuple
    station: tuple
    axis: float
    branches: frozenset
    stamp: float
    repeated: bool = False
    reported_score: int = -1
    visits: list = field(default_factory=list)

    @property
    def score(self):
        # Observation priority, never permission to turn.
        lateral = len(self.branches & {'left', 'right'})
        longitudinal = len(self.branches & {'forward', 'back'})
        return 15*longitudinal + 20*lateral + 20*(lateral == 2) + 10*self.repeated


class CrossingMemory:
    def __init__(self):
        self.candidates = []

    def observe(self, junctions, station, axis, stamp):
        for j in junctions:
            if not j.branches & {'left', 'right'}:
                continue
            nearby = [c for c in self.candidates if math.dist(c.point,j.point) <= .8
                      and math.cos(axis-c.axis) > .9]
            if nearby:
                c = min(nearby, key=lambda candidate: math.dist(candidate.point,j.point))
                if stamp > c.stamp and (c.branches & j.branches & {'left','right'}):
                    c.repeated = True
                c.stamp = max(stamp, c.stamp)
                c.branches |= j.branches
            else:
                self.candidates.append(CrossingCandidate(j.point, station, axis, j.branches, stamp))
        del self.candidates[:-48]


class JunctionTracker:
    """Confirm each branch on two successive map stamps. Use one tracker per approach axis."""

    def __init__(self):
        self.previous = []
        self.confirmed = []
        self.stamp = None

    def update(self, observations, stamp):
        if stamp == self.stamp:
            return self.confirmed
        self.confirmed = []
        previous = self.previous if self.stamp is None or stamp > self.stamp else []
        for here in observations:
            old = min(previous, key=lambda j: math.dist(j.point, here.point), default=None)
            if old is None or math.dist(old.point, here.point) > .65:
                continue
            common = old.branches & here.branches
            if common & {'left', 'right'}:
                middle = tuple((a+b)/2 for a, b in zip(old.point, here.point))
                self.confirmed.append(Junction(middle, common, old.crop_sides & here.crop_sides))
        self.previous = list(observations)
        self.stamp = stamp
        return self.confirmed


def offset(point, yaw, along, across=0.):
    c, s = math.cos(yaw), math.sin(yaw)
    return point[0]+along*c-across*s, point[1]+along*s+across*c


def runs(mask):
    """Contiguous true intervals, inclusive at both ends."""
    edges = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)-1)


class RoadView:
    def __init__(self, grid, walk, origin, resolution):
        self.grid = grid
        self.walk = walk
        self.origin = origin
        self.resolution = resolution

    def cell(self, point):
        return (math.floor((point[1]-self.origin[1])/self.resolution),
                math.floor((point[0]-self.origin[0])/self.resolution))

    def xy(self, cell):
        return (self.origin[0]+(cell[1]+.5)*self.resolution,
                self.origin[1]+(cell[0]+.5)*self.resolution)

    def _sample(self, point, yaw, along, across):
        """Project samples into the map. Outside the grid has exactly the semantics of unknown."""
        x, y = offset(point, yaw, along, across)
        rows = np.floor((y-self.origin[1])/self.resolution).astype(int)
        cols = np.floor((x-self.origin[0])/self.resolution).astype(int)
        h, w = self.grid.shape
        valid = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        rows, cols = rows.clip(0, h-1), cols.clip(0, w-1)
        return np.where(valid, self.grid[rows, cols], -1), valid & self.walk[rows, cols]

    def clearance(self, point, yaw, limit=2.):
        samples = np.linspace(0., limit, max(2, math.ceil(limit/(self.resolution*.5))+1))
        _, safe = self._sample(point, yaw, samples, 0.)
        stops = np.flatnonzero(~safe)
        return float(samples[max(0, stops[0]-1)]) if stops.size else limit

    def footprint_clear(self, point, yaw, *, known, margin=.045):
        return self.footprint_blocker(point, yaw, known=known, margin=margin) is None

    def turn_clear(self, point, heading, face, *, margin=.045):
        turn = math.atan2(math.sin(face-heading), math.cos(face-heading))
        return all(self.footprint_clear(point, heading+a, known=True, margin=margin)
                   for a in np.linspace(0., turn, 2+int(abs(turn)/.10)))

    def blocked_bend(self, path, index, horizon):
        """Check approach, pivot and first outgoing chassis length before committing."""
        span = max(2, round(.30/self.resolution))
        stop = min(len(path)-1,index+math.ceil(horizon/self.resolution))
        for i in range(max(1,index),stop+1):
            if i == len(path)-1 or self.clearance_map[path[i]] > .85:
                continue
            before = self.xy(path[max(0,i-span)])
            point = self.xy(path[i])
            after = self.xy(path[min(len(path)-1,i+span)])
            incoming = math.atan2(point[1]-before[1],point[0]-before[0])
            outgoing = math.atan2(after[1]-point[1],after[0]-point[0])
            if abs(math.remainder(outgoing-incoming,2*math.pi)) < .65:
                continue
            if not (self.straight_clear(point,incoming,-math.dist(before,point))
                    and self.turn_clear(point,incoming,outgoing)
                    and self.straight_clear(point,outgoing,math.dist(point,after))):
                return point
        return None

    def observation_paths(self, here, heading, face, tried):
        """Nearby transit goals. Require a safe arrival turn, not target visibility."""
        candidates = []
        for forward, side in ((.7,0.), (1.3,0.), (1.9,0.), (.8,.8), (.8,-.8),
                              (1.5,1.), (1.5,-1.), (0.,1.), (0.,-1.), (-.8,0.)):
            cell = self.cell(offset(here, heading, forward, side))
            if not inside(self.walk,cell) or not self.walk[cell]:
                continue
            station = self.xy(cell)
            if any(math.dist(station,p)<.45 for p in tried):
                continue
            path = self.path_to(here,station)
            if len(path)<2 or len(path)*self.resolution > 4.:
                continue
            x,y = self.xy(path[max(0,len(path)-5)])
            entry = math.atan2(station[1]-y,station[0]-x)
            if self.turn_clear(station,entry,face):
                cost = len(path)*self.resolution + 2.*max(0.,.85-self.clearance_map[cell])
                candidates.append((cost,path))
        return [path for _,path in sorted(candidates)]

    def footprint_blocker(self, point, yaw, *, known, sweep=0., margin=.045, receding_front=False,
                          probe_from=None):
        # SDF wheel envelope: 0.34 x 0.275 m half-extents. Pad for cell
        # quantization, sampling between poses and small tracking errors.
        pad = self.resolution*.71 + margin
        length, width = .34+pad+sweep*.5, .275+pad
        r, c = self.cell(point)
        radius = math.ceil(math.hypot(length, width)/self.resolution)+1
        rows = np.arange(r-radius, r+radius+1)
        cols = np.arange(c-radius, c+radius+1)
        x = self.origin[0]+(cols[None, :]+.5)*self.resolution-point[0]
        y = self.origin[1]+(rows[:, None]+.5)*self.resolution-point[1]
        co, si = math.cos(yaw), math.sin(yaw)
        along = co*x+si*y
        body = (abs(along) <= length) & (abs(co*y-si*x) <= width)
        rr, cc = np.nonzero(body)
        if probe_from is not None:
            # Unknown floor is evidence against *new* wheel travel. The larger
            # tracking margin remains mandatory for all occupied cells.
            ax,ay,heading = probe_from
            u,v = x[0,cc]+point[0]-ax, y[rr,0]+point[1]-ay
            c,s = math.cos(heading),math.sin(heading)
            half_length = .34+.71*self.resolution
            half_width = .275+.71*self.resolution
            under_now = (abs(c*u+s*v)<=half_length) & (abs(c*v-s*u)<=half_width)
            enters = ((abs(along[rr,cc])<=half_length+sweep*.5)
                      & (abs(co*y[rr,0]-si*x[0,cc])<=half_width))
        longitudinal = along[rr,cc] if receding_front else None
        rr, cc = rows[rr], cols[cc]
        if rr.min()<0 or cc.min()<0 or rr.max()>=self.grid.shape[0] or cc.max()>=self.grid.shape[1]:
            k = np.flatnonzero((rr<0)|(cc<0)|(rr>=self.grid.shape[0])|(cc>=self.grid.shape[1]))[0]
            return '车身轮廓超出全局地图', (rr[k],cc[k])
        cells = self.grid[rr, cc]
        blocked = cells != 0 if known else cells >= 50
        if probe_from is not None:
            blocked = (cells >= 50) | ((cells != 0) & enters & ~under_now)
        if receding_front:
            # The sweep centre is halfway through a straight reverse. Only
            # occupied cells strictly beyond the original physical nose (with
            # cell-quantization padding) get farther away throughout the move.
            blocked &= ~((cells >= 50) & (longitudinal > .5*sweep+.34+.71*self.resolution))
        bad = np.flatnonzero(blocked)
        if bad.size:
            k = bad[0]
            return ('全局未知格' if cells[k]<0 else '全局占据格'), (rr[k],cc[k])
        return None

    def row_views(self, here, heading, gate, lane, missing_side=None):
        """Rank reachable camera poses by sight of the two shoulders and arrival turn."""
        offsets = (-.65,.65) if missing_side is None else (missing_side*.95,)
        shoulders = [offset(gate,lane,depth,side) for depth in (1.,2.) for side in offsets]
        poses = [here,gate]+[offset(gate,lane,x,y) for x in (-.45,.45,.9) for y in (-.55,0.,.55)]
        ranked = []
        for station in poses:
            path = self.path_to(here,station)
            if not path:
                continue
            entry = heading
            if len(path)>1:
                start,end = self.xy(path[max(0,len(path)-4)]),self.xy(path[-1])
                entry = math.atan2(end[1]-start[1],end[0]-start[0])
            center = offset(gate,lane,1.5,missing_side*.95 if missing_side else 0.)
            face = math.atan2(center[1]-station[1],center[0]-station[0])
            turn = math.atan2(math.sin(face-entry),math.cos(face-entry))
            if not self.turn_clear(station,entry,face):
                continue
            visible = 0.
            for target in shoulders:
                dx,dy = target[0]-station[0],target[1]-station[1]
                distance = math.hypot(dx,dy)
                if not .25 < distance < 4.8 or dx*math.cos(face)+dy*math.sin(face)<.866*distance:
                    continue
                rays = [self.cell((station[0]+f*dx,station[1]+f*dy))
                        for f in np.linspace(0.,1.,max(3,math.ceil(distance/self.resolution)),endpoint=False)]
                if all(inside(self.grid,p) and self.grid[p]<50 for p in rays):
                    visible += sum(self.grid[p]==0 for p in rays)/len(rays)
            if visible:
                score = visible-.28*len(path)*self.resolution-.25*abs(turn)
                ranked.append((score,station,face))
        return sorted(ranked, key=lambda item:item[0],reverse=True)

    def straight_clear(self, point, yaw, distance, *, margin=.045, release_front=False, probe_from=None):
        middle = offset(point,yaw,distance*.5)
        return self.footprint_blocker(middle,yaw,known=True,sweep=abs(distance),margin=margin,
                                      receding_front=release_front and distance < 0.,probe_from=probe_from) is None

    def observed_dead_end(self, point, yaw, *, banks=True):
        """Require a measured cap across the chassis and banks on both sides."""
        def bank(angle, limit, offsets):
            distances = np.arange(.10, limit, self.resolution/2)
            raw, _ = self._sample(point, angle, distances[:, None], np.array(offsets)[None, :])
            return (raw >= 50).any(axis=0).all()
        return (bank(yaw, 1.35, [-.25, 0., .25])
                and (not banks or all(bank(yaw+sign*math.pi/2, 1.95, [-.25, 0., .25]) for sign in (-1, 1))))

    def _profile(self, point, yaw, horizon, sign):
        # Examine both road shoulders, including a short stretch behind the robot.
        step = max(.07, self.resolution)
        along = np.arange(-2.8, horizon+2.8+step/2, step)
        across = np.arange(0., 3.3, self.resolution*.65)
        raw, safe = self._sample(point, yaw, along[:, None], sign*across[None, :])
        shoulder = (raw >= 50) & (across >= .28)
        wall_distance = np.where(shoulder, across, np.inf).min(axis=1)
        reach = np.where(~safe, across, np.inf).min(axis=1)
        return along, wall_distance, reach

    @staticmethod
    def _opening_mask(along, wall_distance, reach):
        # An open room or an unseen shoulder alone does not establish a branch.
        # Require an observed transition from a bounded aisle to a deeper side opening.
        reference = np.full(along.shape, np.inf)
        for i, at in enumerate(along):
            separation = abs(along-at)
            nearby = wall_distance[(separation > .35) & (separation <= 2.7)]
            if nearby.size:
                reference[i] = nearby.min()
        depth = np.maximum(1.30, reference+.55)
        return reference, np.isfinite(reference) & (reach >= depth)

    def _paired_edges(self, point, yaw):
        # Search for two observed banks bounding the *outgoing* lane. Two samples
        # spaced along its length distinguish a flanked passage from a single jamb.
        ranges = np.arange(.28, 1.90, max(.045, self.resolution))
        depths = np.arange(1.3, 2.71, .25)
        edges = []
        for sign in (1, -1):
            raw, _ = self._sample(point, yaw, depths[:, None], sign*ranges[None, :])
            edges.append(np.where(raw >= 50, ranges, np.inf).min(axis=1))
        a, b = edges
        paired = np.flatnonzero(np.isfinite(a+b) & (a+b >= 1.12) & (a+b <= 3.3))
        for i in paired:
            later = paired[depths[paired]-depths[i] >= .48]
            if np.any((abs(a[later]-a[i]) < .35) & (abs(b[later]-b[i]) < .35)):
                return True
        return False

    def junctions(self, point, yaw, horizon=3., *, behind=.40):
        """Detect branches along an observed aisle, sorted along the approach direction."""
        sides = []
        for name, sign in [('left', 1), ('right', -1)]:
            along, walls, reach = self._profile(point, yaw, horizon, sign)
            _, openings = self._opening_mask(along, walls, reach)
            for lo, hi in runs(openings):
                if along[hi]-along[lo] < .12:
                    continue
                middle = (along[hi]+along[lo])/2
                if -behind <= middle <= horizon:
                    sides.append((middle, name, sign))
        grouped = []
        for at, name, sign in sorted(sides):
            if not grouped or at-grouped[-1][0][0] > .6:
                grouped.append([])
            grouped[-1].append((at, name, sign))
        found = []
        for group in grouped:
            at = sum(d for d, _, _ in group)/len(group)
            center = offset(point, yaw, at)
            # A disconnected corridor beyond a wall is not the next junction on this road.
            direction = yaw if at >= 0 else yaw+math.pi
            if self.clearance(point, direction, abs(at)) < abs(at)-self.resolution:
                continue
            branches = {name for _, name, _ in group}
            for name, angle in [('forward', yaw), ('back', yaw+math.pi)]:
                if self.clearance(center, angle, 1.25) >= 1.14:
                    branches.add(name)
            crops = {name for _, name, sign in group if self._paired_edges(center, yaw+sign*math.pi/2)}
            found.append(Junction(center, frozenset(branches), frozenset(crops)))
        return found

    def crossing_at(self, point, axis):
        # A post can split the left/right mouths into offset openings. Only
        # combine mouths connected by the observed, inflated centre corridor.
        branches = set()
        for j in self.junctions(point, axis, horizon=.8, behind=.8):
            branches.update(j.branches & {'left', 'right'})
        for name in ('forward', 'back'):
            if self.clearance(point, axis + ARM_YAWS[name], 1.25) >= 1.14:
                branches.add(name)
        return frozenset(branches)

    def crossing_turn_point(self, here, point, axis, outgoing):
        # Shift the pivot along the measured crossing if a post blocks the
        # centre ray. Keep enough known floor for the first chassis length.
        for shift in (0., .22, -.22, .44, -.44, .66, -.66):
            pivot = offset(point, axis, shift)
            path = self.path_to(here, pivot)
            if path and self.turn_clear(pivot,axis,outgoing) and self.straight_clear(pivot,outgoing,.95):
                return pivot
        return None

    def probe_sides(self, point, yaw):
        """Suggest a side view when a previously observed near shoulder disappears nearby."""
        result = set()
        for name, sign in [('left', 1), ('right', -1)]:
            along, walls, reach = self._profile(point, yaw, .8, sign)
            reference, open_mask = self._opening_mask(along, walls, reach)
            near = (along >= -.12) & (along <= .48)
            missing = (reference <= 1.8) & (walls > reference+.45)
            if np.count_nonzero(missing & near) >= 2 and not np.any(near & open_mask):
                result.add(name)
        return frozenset(result)

    def advance(self, point, yaw, distance=1.1):
        """Select a reachable prefix which makes forward progress within the local road."""
        if distance <= .01:
            return []
        distance = min(1.15, distance)
        target = offset(point, yaw, distance)
        return observed_path(self.walk, self.origin, self.resolution, point, point, target)

    def path_to(self, point, goal):
        return astar(self.walk, self.cell(point), self.cell(goal))

    def obstacle_ahead(self, point, yaw, distance=1.2):
        raw, _ = self._sample(point, yaw, np.arange(.2, distance, self.resolution)[:, None],
                              np.array([-.22, 0., .22])[None, :])
        return bool((raw >= 50).any())

    def row_view_gain(self, point, yaw):
        """Score first unknown cells visible within the camera fan, stopping at occluders."""
        ranges = np.arange(.15, 3.2, .12)[:,None]
        angles = np.linspace(-.49,.49,17)[None,:]
        raw,_ = self._sample(point,yaw,ranges*np.cos(angles),ranges*np.sin(angles))
        first = (raw != 0).argmax(axis=0)
        return float(np.mean((raw[first,np.arange(raw.shape[1])] < 0) / (1.+.2*ranges[first,0])))

    def gap_flanks(self, point, axis):
        """Find known, body-wide lanes beside an actually observed obstruction."""
        ahead = np.arange(.25, 2.36, self.resolution)
        raw, _ = self._sample(point, axis, ahead[:, None], np.array([-.22, 0., .22])[None, :])
        hits = ahead[(raw >= 50).any(axis=1)]
        if not len(hits):
            return None
        near = hits[0]
        sides = np.arange(-1.3, 1.301, self.resolution/2)
        # Test the narrow part before spending time looking for an approach.
        lanes = [s for s in sides if abs(s) > .20 and
                 self.straight_clear(offset(point, axis, near, s), axis, .50)]
        return (near, lanes) if lanes else None

    def compact_obstacle(self, point, axis):
        """A depth return in our track with measured free floor beside its front face."""
        ranges = np.arange(.25,2.36,self.resolution)
        raw,_ = self._sample(point,axis,ranges[:,None],np.array([-.22,0.,.22])[None,:])
        hit = ranges[(raw>=50).any(axis=1)]
        if not len(hit):
            return False
        sides = np.arange(-1.30,1.31,self.resolution)
        cross,_ = self._sample(point,axis,hit[0]+np.array([-.10,0.,.10])[:,None],sides[None,:])
        return any(sides[hi]-sides[lo] >= .68 for lo,hi in runs((cross==0).all(axis=0)))

    def gap_exit(self, point, axis, back_to_aisle):
        """Known swept path from the far side of a post to a usable turning pose."""
        for advance in (0., .35, .70, 1.05):
            if advance and not self.straight_clear(point, axis, advance):
                break
            start = offset(point,axis,advance)
            for lateral in (0., back_to_aisle*.5, back_to_aisle):
                length = max(.85,2.3*abs(lateral)) if lateral else 0.
                end = offset(start,axis,length,lateral)
                cell = self.cell(end)
                if not inside(self.walk,cell) or not self.walk[cell]:
                    continue
                if not all(self.turn_clear(end,axis,axis+sign*math.pi/2) for sign in (-1,1)):
                    continue
                if length:
                    for t in np.linspace(0.,1.,2+math.ceil(length/(self.resolution*.65))):
                        center = offset(start,axis,length*t,lateral*t*t*(3.-2.*t))
                        heading = axis+math.atan2(6*lateral*t*(1-t),length)
                        if not self.footprint_clear(center,heading,known=True):
                            break
                    else:
                        return advance,length,lateral
                else:
                    return advance,0.,0.
        return None

    def gap_curve(self, point, axis, flanks, tried):
        """Shift laterally in open ground, with zero curvature requested in the gap."""
        near, lanes = flanks
        best = None
        for side in lanes:
            end = offset(point, axis, near+.9, side)
            if any(math.dist(end, old) < .10 for old in tried):
                continue
            if self.gap_exit(end, axis, -side) is None:
                continue
            for length in (near-.48, near-.30, near-.12, near):
                if length < max(.50, 1.25*abs(side)):
                    continue
                entry = offset(point, axis, length, side)
                if not self.straight_clear(entry, axis, near+.9-length):
                    continue
                margins = []
                for t in np.linspace(0., 1., 2+math.ceil(length/(self.resolution*.65))):
                    center = offset(point, axis, length*t, side*t*t*(3.-2.*t))
                    heading = axis + math.atan2(6.*side*t*(1.-t),length)
                    if not self.footprint_clear(center, heading, known=True):
                        break
                    margins.append(self.clearance_map[self.cell(center)])
                else:
                    score = min(min(margins), self.clearance_map[self.cell(offset(point,axis,near,side))])
                    # Straighten before the nose reaches the obstruction. Steering
                    # to the very edge leaves no room to absorb four-wheel skid.
                    score -= .65*max(0.,length+.42-near) + .035*abs(side)/length
                    if best is None or score > best[0]:
                        best = score, length, side, end
        return best

    def gap_passages(self, here, heading, axis, origin, attempted):
        """Stage on traversable ground, then use the aligned rectangular footprint."""
        choices = []
        lateral = -(here[0]-origin[0])*math.sin(axis)+(here[1]-origin[1])*math.cos(axis)
        forward = np.arange(.3,2.01,.10)
        raw,_ = self._sample(here,axis,forward[:,None],np.array([-.27,0.,.27])[None,:])
        hits = forward[(raw>=50).any(axis=1)]
        # An endpoint immediately in front of the post makes the next turn harder.
        min_progress = hits[0]+.18 if len(hits) else .45
        for back in (.9,1.2,.55,0., -.55,-1.):
            for side in np.arange(-1.25,1.26,self.resolution):
                if abs(side+lateral)>1.65:
                    continue
                entry = offset(here,axis,back,side)
                if any(math.dist(entry,p)<.09 for p in attempted):
                    continue
                if not self.straight_clear(entry,axis,.45):
                    continue
                if math.dist(entry,here)<.025:
                    path = [self.cell(here)]
                    arrival = heading
                else:
                    dx,dy = entry[0]-here[0],entry[1]-here[1]
                    arrival = math.atan2(dy,dx)
                    if self.turn_clear(here,heading,arrival) and self.straight_clear(here,arrival,math.hypot(dx,dy)):
                        path = []
                    else:
                        path = self.path_to(here,entry)
                        if not path or len(path)*self.resolution>2.6:
                            continue
                        a,b = self.xy(path[max(0,len(path)-5)]), self.xy(path[-1])
                        arrival = math.atan2(b[1]-a[1],b[0]-a[0])
                if not self.turn_clear(entry,arrival,axis):
                    continue
                narrow = False
                best = None
                for d in np.arange(.10,2.11,.10):
                    end = offset(entry,axis,d)
                    if not self.straight_clear(offset(entry,axis,d-.10),axis,.10):
                        break
                    narrow |= not self.walk[self.cell(end)]
                    if not narrow or d+back < min_progress:
                        continue
                    roomy = self.walk[self.cell(end)] and self.turn_clear(end,axis,axis+math.pi/2)
                    score = 2.*roomy + d+back-.5*max(math.dist(here,entry),len(path)*self.resolution)
                    # A blind exit can be revealed in stages if we can reverse
                    # straight to the observed staging pose without turning.
                    reversible = not roomy and self.straight_clear(end,axis,-d)
                    if (roomy or reversible) and (best is None or score>best[0]):
                        best = score,entry,end,path
                    if roomy:
                        break
                if best is not None:
                    choices.append(best)
        return sorted(choices,key=lambda c:c[0],reverse=True)

    def aisle_bypass(self, point, yaw, origin, tried, *, side_step=True):
        """Seek forward progress within the observed strip around the search aisle."""
        yy, xx = np.ogrid[:self.walk.shape[0], :self.walk.shape[1]]
        x = self.origin[0]+(xx+.5)*self.resolution-point[0]
        y = self.origin[1]+(yy+.5)*self.resolution-point[1]
        c, s = math.cos(yaw), math.sin(yaw)
        along = x*c+y*s
        lateral = -(x+point[0]-origin[0])*s+(y+point[1]-origin[1])*c
        walk = self.walk & (along >= -.6) & (along <= 1.7) & (abs(lateral) <= 1.45)
        paths = []
        # A lateral-only move is useful beside a post, but not along a solid
        # end wall spanning the whole search strip.
        cap, _ = self._sample(point, yaw, np.arange(.1, 1.35, self.resolution/2)[:, None],
                              np.linspace(-1.15, 1.15, 13)[None, :])
        forward_offsets = (1.35, .75, .15) if side_step and not (cap >= 50).any(axis=0).all() else (1.35, .75)
        for forward in forward_offsets:
            for side in (0., -.6, .6, -1.15, 1.15):
                goal = self.cell(offset(point, yaw, forward, side))
                if goal not in tried and math.hypot(forward, side) > .5:
                    path = astar(walk, self.cell(point), goal)
                    if path and self.footprint_clear(self.xy(goal), yaw, known=True):
                        paths.append(path)
            if paths:
                return min(paths, key=lambda p: len(p)*self.resolution
                           - .6*min(1.1,self.clearance_map[p[-1]]))
        return []

    def occluded_row_view(self, here, axis, origin, visited, *, just_passed=False, heading=None):
        """Reach a shoulder of the same search aisle and look into its occlusion."""
        options = []
        # Immediately after passing, stay close enough to check the first exposed mouth.
        forwards = (0.,.35,.65) if just_passed else (.65,1.3,1.9)
        for forward in forwards:
            for side in (-1.3,-.65,0.,.65,1.3):
                end = offset(here,axis,forward,side)
                across = -(end[0]-origin[0])*math.sin(axis)+(end[1]-origin[1])*math.cos(axis)
                if abs(across)>1.8 or any(math.dist(end,p)<.55 for p in visited):
                    continue
                path = self.path_to(here,end)
                if not path or len(path)*self.resolution>(1.25 if just_passed else 4.5):
                    continue
                # A route through a different parallel aisle changes encounter order.
                if any(abs(-(x-origin[0])*math.sin(axis)+(y-origin[1])*math.cos(axis))>1.9
                       for x,y in map(self.xy,path)):
                    continue
                a,b = self.xy(path[max(0,len(path)-5)]),self.xy(path[-1])
                arrival = (heading if len(path)==1 and heading is not None else
                           math.atan2(b[1]-a[1],b[0]-a[0]))
                for sign in (-1,1):
                    face = axis+sign*math.radians(68)
                    gain = self.row_view_gain(end,face)
                    if gain>.05 and self.turn_clear(end,arrival,face):
                        options.append((gain-.08*len(path)*self.resolution,path,face))
        return max(options,key=lambda c:c[0]) if options else None

    def replan_after_turn(self, point, goal, failed):
        start, end = self.cell(point), self.cell(goal)
        walk = self.walk.copy()
        radius = math.ceil(.25/self.resolution)
        for site in failed:
            r, c = self.cell(site)
            if math.dist((r,c), start) <= radius or math.dist((r,c), end) <= radius:
                continue
            cv2.circle(walk.view(np.uint8), (c,r), radius, 0, -1)
        return (astar(walk, start, end, roomy=self.turning_room)
                or astar(self.walk, start, end, roomy=self.turning_room))

    @cached_property
    def clearance_map(self):
        free = np.pad(self.grid < 50, 1).astype(np.uint8)
        return cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]*self.resolution

    @cached_property
    def turning_room(self):
        return self.walk & (self.clearance_map >= .78)

    def frontier_path(self, point, direction=None, visited=(), target=None, *, room_to_turn=False):
        """Rank reachable frontier groups by proximity, direction and optional observed target."""
        start = self.cell(point)
        if not inside(self.walk, start) or not self.walk[start]:
            return []
        frontier = frontiers(self.grid) & reachable_cells(self.walk, start)
        for pose in visited:
            r, c = self.cell(pose)
            radius = math.ceil(.65/self.resolution)
            top, left = max(0, r-radius), max(0, c-radius)
            chunk = frontier[top:r+radius+1, left:c+radius+1]
            rr, cc = np.ogrid[:chunk.shape[0], :chunk.shape[1]]
            chunk[(rr+top-r)**2+(cc+left-c)**2 <= radius*radius] = False
        remaining = set(zip(*np.nonzero(frontier)))
        candidates = []
        while remaining:
            group = [remaining.pop()]
            for r, c in group:
                for neighbour in ((r+1,c), (r-1,c), (r,c+1), (r,c-1)):
                    if neighbour in remaining:
                        remaining.remove(neighbour)
                        group.append(neighbour)
            if len(group)*self.resolution < .18:
                continue
            # Long FOV frontiers can span many metres. Rank actual accessible
            # cells rather than discarding the requested side of a long group.
            for cell in group:
                x, y = self.xy(cell)
                dx, dy = x-point[0], y-point[1]
                distance = math.hypot(dx, dy)
                if distance < .22:
                    continue
                score = distance
                if direction is not None:
                    progress = dx*math.cos(direction)+dy*math.sin(direction)
                    alignment = progress/distance
                    score += 3.5*(1-alignment)
                    if room_to_turn:
                        # A nearby frontier behind the robot should not repeatedly
                        # outrank a reachable frontier farther into the requested side.
                        score -= 1.35*progress
                if target is not None:
                    score += 1.6*math.dist((x, y), target)
                if room_to_turn:
                    score += 12.*max(0., .85-self.clearance_map[cell])
                candidates.append((score, cell))
        for _, goal in sorted(candidates):
            path = astar(self.walk, start, goal, roomy=self.turning_room if room_to_turn else None)
            if len(path) > 3:
                return path
        return []

    def survey_path(self, point, surveyed, direction=None):
        """Choose a new camera station in reachable known space, even on a complete map."""
        start = self.cell(point)
        walk = reachable_cells(self.walk, start)
        rows, cols = np.nonzero(walk & (self.clearance_map >= .52))
        if not rows.size:
            return []
        xs = self.origin[0]+(cols+.5)*self.resolution
        ys = self.origin[1]+(rows+.5)*self.resolution
        dx, dy = xs-point[0], ys-point[1]
        eligible = np.hypot(dx,dy) >= 1.35
        for x,y in surveyed:
            eligible &= (xs-x)**2+(ys-y)**2 >= 1.35**2
        if not eligible.any():
            return []
        cost = np.hypot(dx,dy) + 5.*np.maximum(0., .85-self.clearance_map[rows,cols])
        if direction is not None:
            cost -= .75*(dx*math.cos(direction)+dy*math.sin(direction))
        i = np.argmin(np.where(eligible,cost,np.inf))
        return astar(self.walk, start, (rows[i],cols[i]), roomy=self.turning_room)
