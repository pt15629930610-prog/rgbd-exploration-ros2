"""ROS adapter for language-directed navigation on an initially unknown occupancy map."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import math
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from .door_log_sync import windows_log_server
from .door_run_log import DoorRunLog, RUN_LOG_DIRECTORY
from .frontier_explorer import FrontierExplorer, seconds
from .frontier_planner import obstacle_distance
from .online_language import interpret_online
from .online_roads import JunctionTracker, RoadView, offset
from .online_skills import MotionSkills, PatrolHint, Reobserve, RouteHistory, SkipTask, Unmet, crossed_threshold
from .online_vision import LiveVision


class OnlineNavigator(MotionSkills, FrontierExplorer):
    planning_clearance = .50
    slow_turn_clearance = .46

    def __init__(self):
        super().__init__()
        self.server = self.declare_parameter('vlm_server', 'http://127.0.0.1:18080').value
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.vision = LiveVision(self, self.server)
        self.feedback = self.create_publisher(String, '/greenhouse/feedback', 10)
        self.create_subscription(String, '/greenhouse/manual', self.operator_key, 10)
        self.speed_limit = .16
        self.step_running = False
        self.manual_gates = []
        self.manual_key = ''
        self.assisted = False
        self.search_heading = None
        self.search_station = None
        self.create_subscription(String, '/greenhouse/instruction', self.instruction, 5)
        self.phase = 'idle'
        self.program = self.pending = self.entrance = None
        self.feature = self.entered = self.loop_trace = self.portal = None
        self.last_opening = self.last_confirmed_row = self.last_row = None
        self.row_laps = 0
        self.vision_key = None
        self.responses = 0
        self.clearance_hold = None
        self.clearance_recovery = None
        self.motion_revision = 0
        self.recovery_sites = []
        self.route_history = RouteHistory()
        self.last_image_log = -math.inf
        self.journal = None
        try:
            self.journal = DoorRunLog(RUN_LOG_DIRECTORY, windows_log_server(self.server))
            self.get_logger().info(f'在线探索日志 {self.journal.path}')
        except OSError as exc:
            self.get_logger().warning(f'日志创建失败 {exc}')
        self.note('在线探索已启动，等待入口位姿和自然语言指令', 'Waiting for instruction.')

    def note(self, message, status=None, jpeg=None):
        if status is not None:
            self.report(status)
        self.get_logger().info(message)
        self.feedback.publish(String(data=message))
        if self.journal:
            try:
                self.journal.event(message, jpeg)
                return True
            except OSError as exc:
                self.get_logger().warning(f'日志写入失败 {exc}')
        return False

    def global_map(self, msg):
        if msg.header.frame_id != 'odom':
            return
        super().global_map(msg)
        self.view = RoadView(self.grid, self.walk, (self.origin.x, self.origin.y), self.resolution)

    def local_map(self, msg):
        super().local_map(msg)
        if msg.header.frame_id != 'camera_aligned':
            return
        info = msg.info
        rows, cols = np.where(np.asarray(msg.data).reshape(info.height, info.width) >= 50)
        self.local_hits = (info.origin.position.x+(cols+.5)*info.resolution,
                           info.origin.position.y+(rows+.5)*info.resolution, info.resolution)

    def odometry(self, msg):
        if msg.header.frame_id != 'odom' or msg.child_frame_id != 'base_link':
            return
        stamp = seconds(msg.header)
        previous = self.pose
        if stamp < self.stamps['odom']-.5:
            self.stop()
            self.route_history = RouteHistory()
            self.entrance = self.feature = self.last_opening = self.last_confirmed_row = self.last_row = None
            self.entered = self.loop_trace = None
            if hasattr(self, 'approach_track'):
                self.approach_track.clear()
            self.stamps['local'] = self.stamps['global'] = -math.inf
            previous = None
        elif stamp < self.stamps['odom']:
            return
        super().odometry(msg)
        if self.entrance is None:
            self.entrance = self.pose
            self.course = self.pose[2]
            self.note(f'入口参考取自首帧实测位姿 {self.entrance}')
        self.vision.pose(stamp, self.pose)
        if previous is not None and math.dist(previous[:2], self.here) > .65:
            self.stop()
            self.route_history = RouteHistory()
            self.feature = self.last_opening = self.last_confirmed_row = self.last_row = None
            self.approach_track.clear()
            self.note('位姿出现跳变，任务已停止，先核对定位', 'Stopped: odometry jumped.')
            return
        self.remember_position()
        self.route_history.observe(self.here)
        if self.portal and previous is not None and crossed_threshold(self.portal, previous, self.here):
            self.crossed = True
        if self.loop_trace is not None:
            self.loop_trace.observe(self.here)

    def stop(self, *, keep_row=False):
        self.command()
        self.clearance_hold = None
        self.clearance_recovery = None
        self.clear_path()
        if self.pending is not None:
            self.pending.cancel()
        self.pending = None
        close_program = getattr(self.program, 'close', None)
        if close_program is not None:
            close_program()
        self.program = None
        self.phase = 'idle'
        self.manual_key = ''
        self.manual_gates.clear()
        self.vision.reset()
        self.vision_key = self.portal = None
        if not keep_row:
            self.loop_trace = self.entered = None

    def instruction(self, msg):
        text = msg.data.strip()
        if not text:
            return
        cancel = text in ('停车', '取消', '停止', '结束', '急停')
        self.stop(keep_row=self.phase == 'idle' and not cancel)
        if cancel:
            self.feature = None
            self.note('已停车并取消当前指令', 'Stopped.')
            return
        if self.pose:
            # A new command starts at the current robot; cardinal language still refers to entrance.
            self.course = self.pose[2]
        self.speed_limit = .16
        self.assisted = False
        self.observed_targets = []
        self.patrol_hints = []
        self.skipped = []
        self.trace = []
        self.pending = self.worker.submit(interpret_online, self.server, text, self.trace)
        self.phase = 'reading'
        self.note(f'收到指令 {text}', 'Interpreting with Qwen.')

    def execute(self, steps):
        resume_at = 0
        for i, step in enumerate(steps):
            if i < resume_at:
                if step['do']=='speed':
                    self.speed_limit = step['speed']
                continue
            self.next_independent = next((j for j in range(i+1,len(steps))
                                          if self.independent_goal(steps[j])),len(steps))
            self.has_followup = self.next_independent < len(steps)
            self.failed_searches = set()
            self.search_heading = None
            self.search_station = None
            self.manual_gates.clear()
            self.step_index = i
            self.recovery_sites = []
            self.started = self.now
            self.deadline = self.now + max(720.*step.get('count', 1), step.get('seconds', 0.)+30.)
            if step['do'] == 'seek' and step.get('target') == 'door':
                self.deadline = self.now + 3600.
            self.vision_key = None
            self.vision.reset()
            self.upcoming_looks = []
            self.next_glance = self.now
            if step['do'] in ('patrol','loop','patrol_rows','traverse_row'):
                for j in range(i+1,len(steps)):
                    future = steps[j]
                    kind = future.get('target')
                    if (future['do'] != 'seek' or kind not in ('door','exit','object','crop')
                            or future.get('ordinal',1) != 1):
                        continue
                    if kind == 'door' and j+1<len(steps) and steps[j+1]['do']=='exit':
                        kind = 'exit'
                    key = kind,future.get('label','')
                    if key not in self.upcoming_looks:
                        self.upcoming_looks.append(key)
            self.clear_path()
            if step['do'] == 'unsupported' and not step.get('dependent', True):
                self.command()
                self.feature = self.loop_trace = self.entered = None
                self.skipped.append(step['reason'])
                self.note(f'第 {i+1} 步已跳过：{step["reason"]}')
                continue
            if 'speed' in step:
                self.speed_limit = step['speed']
            if step['do'] not in ('enter', 'loop', 'patrol', 'traverse_row', 'wait', 'photo', 'inspect', 'speed'):
                self.entered = self.loop_trace = None
            self.note(f'开始第 {i+1}/{len(steps)} 步 {step}，速度上限 {self.speed_limit:.2f} m/s',
                      f'Online {i+1}/{len(steps)}: {step["do"]}')
            following = steps[i+1]['do'] if i+1 < len(steps) else None
            self.route_history.begin()
            self.step_running = True
            try:
                yield from self.run_skill(step, following)
            except SkipTask as exc:
                self.command()
                self.clear_path()
                self.vision_key = self.portal = self.feature = self.entered = self.loop_trace = None
                self.last_opening = self.last_confirmed_row = self.last_row = None
                self.clearance_recovery = self.clearance_hold = None
                resume_at = self.next_independent
                reason = f'第 {i+1} 步 {step} 未完成：{exc}'
                if resume_at > i+1:
                    reason += '；连带跳过 '+', '.join(f'{j+1}.{steps[j]["do"]}' for j in range(i+1,resume_at))
                self.skipped.append(reason)
                self.note(reason)
                yield
                continue
            finally:
                self.upcoming_looks = []
                self.step_running = False
                self.route_history.checkpoint()
            self.command()
            self.clear_path()
            self.vision_key = None
            self.note(f'完成第 {i+1} 步 {step["do"]}，实测位置 {self.here}')
            yield

    @staticmethod
    def independent_goal(step):
        # These goals can be located from the entrance frame without the
        # failed row, outgoing branch or accumulated lap count.
        return step['do']=='home' or (
            step['do']=='seek' and step.get('target')=='row' and step.get('order')!='other'
            and (step.get('area') or step.get('region'))) or (
            step['do']=='seek' and step.get('target') in ('door','exit','crop','object')
            and step.get('side') in ('left','right','front','back') and not step.get('ordinal'))

    def operator_frame(self):
        pair = self.vision.pair
        if pair:
            try:
                rgb = self.vision.bridge.imgmsg_to_cv2(pair[1], 'bgr8')
                ok, jpg = cv2.imencode('.jpg', rgb)
                if ok:
                    return jpg.tobytes()
            except (ValueError, RuntimeError, cv2.error):
                pass
        return None

    def offer_control(self, reason):
        self.command()
        self.clear_path()
        self.vision.reset()
        self.phase = 'help'
        self.help_started = self.now
        self.search_station = None
        self.manual_key = ''
        self.help_reason = reason
        self.note(f'等待人工接管：第 {self.step_index+1} 步，{reason}；位置 {self.pose}。Y 接管，S 跳过，N 取消',
                  'Waiting for operator.', jpeg=self.operator_frame())

    def await_operator(self, reason):
        # A blocked approach before the end of the aisle does not prove that
        # the requested row is missing, even on a second operator handoff.
        environmental = ('未确认','未核实','没有再观测到','未能确认','无安全路线')
        if getattr(self,'has_followup',False) and any(word in reason for word in environmental):
            if reason in self.failed_searches or any(s in reason for s in (
                    '直到通道尽头','没有再观测到可达','可达区域无新观察位','疑似行口作物未确认')):
                raise SkipTask(reason)
            self.failed_searches.add(reason)
        self.offer_control(reason)
        yield

    def operator_key(self, msg):
        key = msg.data.lower()
        if key == 'y':
            self.command()
            self.manual_key = ''
            if self.phase == 'manual':
                self.note('已进入人工驾驶：方向键移动，R 交还')
                return
            self.manual_origin = self.phase
            if self.phase != 'help':
                self.help_started = self.get_clock().now().nanoseconds*1e-9
                self.help_reason = '操作员主动接管'
            if self.phase == 'idle':
                self.search_heading = None
            self.clear_path()
            self.vision.reset()
            self.search_station = None
            self.phase = 'manual'
            self.assisted = True
            self.manual_tracker = JunctionTracker()
            self.last_manual_block = None
            self.last_manual_log = -math.inf
            self.manual_key = ''
            self.note('已进入人工驾驶：方向键移动，空格停车，R 交还，S 跳过，F 确认已人工完成，N 取消')
        elif self.phase in ('help','manual') and key == 's':
            self.command()
            if getattr(self,'step_running',False):
                self.phase = 'skip'
            else:
                self.stop()
                self.note('已停车：步骤尚未开始，无法跳过')
        elif self.phase in ('help', 'manual') and key == 'n':
            self.stop()
            self.note('已取消接管与任务')
        elif self.phase == 'manual':
            if key == 'f':
                standalone = self.manual_origin == 'idle'
                self.stop()
                if standalone:
                    self.note('已停车：结束独立人工驾驶')
                else:
                    self.note('任务结果：操作员确认已人工完成'+('；先前未完成：'+'、'.join(self.skipped) if self.skipped else ''))
            elif key == 'r':
                self.command()
                self.manual_key = ''
                self.vision.reset()
                self.clearance_hold = self.clearance_recovery = None
                self.recovery_sites.clear()
                self.motion_revision += 1
                if self.manual_origin in ('idle', 'reading', 'skip'):
                    self.phase = self.manual_origin
                    self.note('人工交还：'+{'idle':'小车停车，等待新指令','reading':'继续等待指令解析','skip':'继续跳过当前步骤'}[self.phase])
                    return
                self.deadline += max(0., self.get_clock().now().nanoseconds*1e-9-self.help_started)
                self.resume_stamps = self.stamps.copy()
                self.phase = 'refresh'
                self.note(f'人工交还：位姿 {self.pose}，{len(self.manual_gates)} 处通道候选待复核',
                          jpeg=self.operator_frame())
            elif key in ('up','down','left','right','stop'):
                now = time.monotonic()
                if key != self.manual_key:
                    self.note(f'人工按键 {key}，位姿 {self.pose}')
                if self.manual_key != key or now-self.key_time > .25:
                    self.key_start = now
                self.manual_key, self.key_time = key, now
                if key == 'stop':
                    self.command()

    def manual_tick(self):
        now = time.monotonic()
        key = self.manual_key
        linear = angular = 0.
        blocker = None
        if key and now-self.key_time <= .25:
            if key in ('up','down'):
                speed = min(self.speed_limit, .1+.45*(now-self.key_start))
                sign = 1 if key == 'up' else -1
                hop = sign*(.10+.35*speed)
                if (self.local_translation_clear(hop) and self.view.straight_clear(self.here,self.pose[2],hop)
                        and not (sign > 0 and self.forward_blocked)):
                    linear = sign*speed
                elif sign < 0 and self.can_reverse_out(-.12):
                    linear = -min(speed,.06)
                else:
                    for reach,cap in ((.12,.08),(.06,.04)):
                        probe = sign*reach
                        blocker = self.view.footprint_blocker(offset(self.here,self.pose[2],probe/2),
                            self.pose[2],known=True,sweep=reach,probe_from=self.pose)
                        if blocker is None and self.local_translation_clear(probe) and not (
                                sign > 0 and self.forward_blocked):
                            linear = sign*min(speed,cap)
                            break
                    if not linear:
                        blocker = blocker or self.local_blocker(probe)
            elif key in ('left','right'):
                angle = .22 if key == 'left' else -.22
                if self.slow_turn_clear(angle,probe=True):
                    angular = angle
                elif self.slow_turn_clear(angle*.5,probe=True):
                    angular = angle*.5
                else:
                    for a in np.linspace(0.,angle*.5,3):
                        blocker = self.view.footprint_blocker(self.here,self.pose[2]+a,known=True,probe_from=self.pose)
                        if blocker:
                            break
                    if not blocker:
                        margin = self.view.clearance_map[self.cell()]
                        blocker = ((f'全局最近障碍 {margin:.2f} m，要求 {self.slow_turn_clearance:.2f} m',
                                    self.cell()) if margin < self.slow_turn_clearance else self.local_blocker())
        self.command(linear, angular)
        if blocker and (key,blocker) != self.last_manual_block:
            reason,cell = blocker
            if (key != 'up' and reason == '全局未知格' and not self.forward_blocked
                    and self.local_translation_clear(.12)
                    and self.view.straight_clear(self.here,self.pose[2],.12,probe_from=self.pose)):
                reason += '；前方已核实可短移，按 ↑ 挪出盲区后再转向'
            self.note(f'人工 {key} 已制动：{reason}'+(f'，栅格 {cell}' if cell else ''),
                      jpeg=self.clearance_image(cell))
        self.last_manual_block = (key,blocker) if blocker else None
        if self.search_heading is not None:
            gates = self.view.junctions(self.here,self.search_heading)
            for gate in self.manual_tracker.update(gates,self.stamps['global']):
                if not any(math.dist(gate.point,g.point)<.75 for g in self.manual_gates):
                    self.manual_gates.append(gate)
        if key and (now-self.key_time <= .25 or getattr(self, 'last_manual_motion', False)) and (
                now-self.last_manual_log >= .5 or not (linear or angular) and getattr(self, 'last_manual_motion', False)):
            self.note(f'人工驾驶 {key}，实际指令 v={linear:.3f} w={angular:.3f}，位姿 {self.pose}')
            self.last_manual_log = now
        self.last_manual_motion = bool(linear or angular)

    def local_blocker(self, hop=None):
        hits = getattr(self,'local_hits',None)
        if hits is not None:
            x,y,res = hits
            if hop is None:
                mask = x*x+y*y < (self.slow_turn_clearance+.71*res)**2
            else:
                pad = .045+.71*res
                mask = ((x>=min(0.,hop)-.34-pad) & (x<=max(0.,hop)+.34+pad)
                        & (abs(y)<=.275+pad))
                if hop>0 and self.forward_blocked:
                    mask |= (x<.46) & (abs(y)<.30)
            idx = np.flatnonzero(mask)
            if idx.size:
                k = idx[np.argmin(x[idx]**2+y[idx]**2)]
                return (f'局部深度障碍（车体坐标 {x[k]:.2f}, {y[k]:.2f} m）',
                        self.view.cell(offset(self.here,self.pose[2],x[k],y[k])))
        return '局部深度净空保护',None

    def vision_tick(self):
        if not self.vision_key:
            if getattr(self,'upcoming_looks',None) and self.now >= self.next_glance:
                kind,label = self.upcoming_looks[0]
                e = self.vision.poll(kind,self.now,label)
                if e is not None:
                    self.upcoming_looks.append(self.upcoming_looks.pop(0))
                    self.next_glance = self.now+3.
                    if not e.error and (e.point is not None or e.panel is not None):
                        panel_only = e.point is None
                        point,normal = e.panel if panel_only else (e.point,e.heading)
                        hint = PatrolHint((kind,label),point,e.pose[:2],normal,panel_only)
                        old = next((h for h in self.patrol_hints if h.key==hint.key and
                                    math.dist(h.point,point)<.75 and math.dist(h.station,hint.station)<1.5),None)
                        if old is None or (old.panel_only and not panel_only):
                            if old is not None:
                                self.patrol_hints.remove(old)
                            self.patrol_hints.append(hint)
                            del self.patrol_hints[:-32]
                            self.note(f'巡检途中顺带记录疑似 {label or kind} {point}，观测位 {e.pose[:2]}')
            return
        kind, label = self.vision_key
        evidence = self.vision.poll(kind, self.now, label)
        if evidence is not None:
            self.responses += 1
            if evidence.error:
                self.vision_errors += 1
                if self.vision_errors >= 2:
                    raise Unmet(evidence.detail)
            else:
                self.vision_errors = 0
            if kind in ('photo', 'inspect') and not evidence.error:
                self.snapshot = evidence
                return
            if evidence.point is not None:
                self.images.append(evidence)
                if kind == 'door' and evidence.heading is not None and self.entrance is not None:
                    delta = evidence.heading - self.entrance[2]
                    relative = math.degrees(math.atan2(math.sin(delta), math.cos(delta)))
                    evidence.detail += f'，相对入口航向 {relative:+.1f}°'
            elif evidence.panel is not None:
                point, normal = evidence.panel
                self.panels.append(replace(evidence, point=point, heading=normal, jpeg=b''))
            if evidence.point is not None or self.now-self.last_image_log > 3.:
                self.note(f'帧 {evidence.stamp:.2f} 拍摄位姿 {evidence.pose} {evidence.detail}', jpeg=evidence.jpeg)
                self.last_image_log = self.now

    def clearance_image(self, blocked_cell=None):
        row, col = self.cell()
        radius = math.ceil(2./self.resolution)
        top, left = max(0, row-radius), max(0, col-radius)
        cells = self.grid[top:row+radius+1, left:col+radius+1]
        if not cells.size:
            return None
        # Row indices increase along +Y; flip for the same orientation as the global window.
        grey = np.where(cells < 0, 105, np.where(cells >= 50, 15, 235)).astype(np.uint8)
        scale = 4
        image = cv2.resize(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR), None,
                           fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        def pixel(cell):
            return ((cell[1]-left)*scale+scale//2, (cell[0]-top)*scale+scale//2)
        if len(self.path) >= 2:
            cv2.polylines(image, [np.array([pixel(c) for c in self.path], np.int32)], False, (0,170,0), 2)
        center = pixel((row,col))
        cv2.circle(image, center, round(.42*scale/self.resolution), (0,0,235), 2)
        cv2.circle(image, center, 3, (255,0,0), -1)
        if blocked_cell is not None:
            cv2.drawMarker(image,pixel(blocked_cell),(0,140,255),cv2.MARKER_TILTED_CROSS,13,2)
        ok, encoded = cv2.imencode('.jpg', cv2.flip(image, 0))
        return encoded.tobytes() if ok else None

    def clearance_ready(self):
        # Gap movements validate the current and swept rectangular footprint
        # on both maps before each command, including the turn at the entry.
        if getattr(self,'footprint_motion',False) is True and self.clearance_recovery is None:
            return True
        if self.clearance_recovery is not None:
            try:
                next(self.clearance_recovery)
            except StopIteration as done:
                self.clearance_recovery = None
                self.command()
                if not done.value:
                    raise Unmet('净空不足，已检查近期车迹和前方空间，未能安全移至宽处')
                self.motion_revision += 1
                self.clearance_stamp = self.stamps['local'], self.stamps['global']
                self.note('已移至宽处，等待地图更新，再继续原步骤并重算路径')
            return False
        mapped = self.mapped_turn_obstacle()
        if self.turn_blocked or mapped:
            self.command()
            detail = (f'位姿 {self.pose}；局部触发={self.turn_blocked}，'
                      f'最近 {self.local_obstacle_distance:.2f} m；全局触发={mapped}，'
                      f'最近格距约 {obstacle_distance(self.grid, self.cell(), self.resolution, 3.):.2f} m')
            if self.clearance_hold is None:
                self.clearance_hold = self.now
                self.note('底盘净空保护制动，原地复测。'+detail+
                          '。附全局 OCC 局部截图：蓝点车位，红圈净空，绿线当前路径，黑色障碍。',
                          jpeg=self.clearance_image())
                self.clear_path()
            elif self.now-self.clearance_hold >= 3.:
                if sum(math.dist(self.here, p) < .35 for p in self.recovery_sites) >= 2:
                    raise Unmet('同一位置反复触发净空保护，已尝试换向和重规划。'+detail)
                self.recovery_sites.append(self.here)
                self.clearance_recovery = self.retreat_for_turn()
                self.note('净空持续不足，保留当前任务并检查前后脱困通路。'+detail)
            self.clearance_stamp = (self.stamps['local'], self.stamps['global'])
            return False
        if self.clearance_hold is not None:
            if any(self.stamps[k] <= stamp for k, stamp in zip(('local','global'), self.clearance_stamp)):
                self.command()
                return False
            self.clearance_hold = None
            self.note('局部与全局地图已刷新，净空恢复，继续当前步骤')
        return True

    def tick(self):
        if self.phase == 'idle':
            return
        self.now = self.get_clock().now().nanoseconds*1e-9
        if self.phase == 'help':
            self.command()
            return
        if self.phase == 'skip':
            self.phase = 'active'
            self.program.throw(SkipTask(self.help_reason+'（操作员跳过）'))
            return
        if self.phase == 'reading':
            self.command()
            if not self.pending.done():
                return
            try:
                steps = self.pending.result()
            except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
                if self.trace:
                    self.note('\n'.join(self.trace))
                self.stop()
                self.note(f'模型解析未完成 {exc}', 'Instruction unavailable.')
                return
            self.pending = None
            self.note('\n'.join([*self.trace, json.dumps(steps, ensure_ascii=False)]))
            self.program = self.execute(steps)
            self.step_index, self.started = 0, self.now
            self.deadline = self.now+720.
            self.phase = 'active'
        if self.pose is None or any(not -.10 <= self.now-t <= 1.2 for t in self.stamps.values()):
            self.command()
            self.clear_path()
            self.report('Waiting for fresh RGB-D map and odometry.')
            return
        if self.phase == 'manual':
            self.manual_tick()
            return
        reobserve = False
        if self.phase == 'refresh':
            self.command()
            if any(self.stamps[k] <= t for k,t in self.resume_stamps.items()):
                return
            self.phase = 'active'
            reobserve = getattr(self,'row_reobserve',False) is True
        try:
            if reobserve:
                self.program.throw(Reobserve())
                return
            if self.now > self.deadline:
                self.deadline = self.now + 720.
                self.offer_control('本步骤长时间没有完成，请协助换位或取消')
                return
            try:
                if not self.clearance_ready():
                    return
            except Unmet as exc:
                self.offer_control(str(exc))
                return
            if self.status == 'Waiting for fresh RGB-D map and odometry.':
                self.report(f'Online step {self.step_index+1}: observations resumed.')
            if self.search_heading is not None:
                if self.search_station is None or math.dist(self.here, self.search_station[0]) > .65:
                    self.search_station = self.here, self.now
                elif self.now-self.search_station[1] > 90.:
                    self.offer_control('找行或路口时连续 90 仿真秒停留在同一观测区域')
                    return
            self.vision_tick()
            next(self.program)
        except StopIteration:
            self.stop(keep_row=True)
            if self.skipped:
                self.note('可执行部分结束，小车停车。已跳过：' + '、'.join(self.skipped),
                          'Instruction partially completed.')
            else:
                self.note(('人工协助后完成：' if self.assisted else '')+'所有已解析步骤均已完成，小车停车', 'Instruction complete.')
        except Unmet as exc:
            self.stop()
            self.note(f'第 {self.step_index+1} 步停止：{exc}'+('；先前未完成：'+'、'.join(self.skipped) if self.skipped else ''),
                      'Stopped: current step unverified.')


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = OnlineNavigator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.stop()
        node.vision.close()
        node.worker.shutdown(wait=False, cancel_futures=True)
        if node.journal:
            try:
                node.journal.event('在线探索退出，最后状态 ' + node.status)
            finally:
                node.journal.close()
            print(f'在线探索日志 {node.journal.path}', flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
