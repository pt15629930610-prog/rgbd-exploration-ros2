"""Operator handoff and keyboard interlocks on the normal ROS node interface."""

import unittest
import os
import pty
import threading
import time
import termios
from unittest.mock import Mock, patch

from std_msgs.msg import String
from camera_processing.online_navigator import OnlineNavigator
from camera_processing.online_skills import MotionSkills, Reobserve
from camera_processing.route_console import drive_keyboard, read_instruction


class OperatorTests(unittest.TestCase):
    def test_immediate_takeover_ignores_arrows_at_text_prompt(self):
        master, slave = pty.openpty()
        try:
            with os.fdopen(os.dup(slave)) as terminal, patch('sys.stdin', terminal):
                result = []
                thread = threading.Thread(target=lambda: result.append(read_instruction()), daemon=True)
                thread.start()
                for _ in range(100):
                    if not termios.tcgetattr(slave)[3] & termios.ICANON:
                        break
                    time.sleep(.01)
                os.write(master, b'\x1b[D\x1b[CY')
                thread.join(1.)
                self.assertEqual(result, ['Y'])
                self.assertTrue(termios.tcgetattr(slave)[3] & termios.ICANON)
        finally:
            os.close(master)
            os.close(slave)

    def test_force_takeover_from_idle_reading_and_active(self):
        for phase, expected in [('idle','idle'), ('reading','reading'), ('active','refresh')]:
            with self.subTest(phase=phase):
                n = Mock(spec=OnlineNavigator)
                n.phase, n.pose, n.motion_revision = phase, None, 0
                n.now, n.deadline = 12., 100.
                n.get_clock.return_value.now.return_value.nanoseconds = 12_000_000_000
                n.vision, n.recovery_sites, n.manual_gates, n.stamps = Mock(), [], [], {}
                OnlineNavigator.operator_key(n, String(data='Y'))
                n.command.assert_called_with()
                self.assertEqual(n.phase,'manual')
                OnlineNavigator.operator_key(n, String(data='r'))
                self.assertEqual(n.phase,expected)

    def test_return_from_manual_observes_before_motion_and_preserves_row_count(self):
        n = Mock(spec=OnlineNavigator)
        n.now, n.responses, n.search_heading = 10., 0, .5
        def search(step, seen, row_exit, branch, memory):
            if not memory.get('fresh'):
                memory['counted'].append((2.,3.))
                yield
            else:
                self.assertEqual(memory['counted'], [(2.,3.)])
                self.assertEqual(n.responses,3)
        n._seek_junction.side_effect = search
        task = MotionSkills.seek_junction(n,{'target':'row','label':'草莓'})
        next(task)
        task.throw(Reobserve())
        n.vision_start.assert_called_once_with('crop','草莓')
        for i in (1,2):
            n.responses=i
            next(task)
        self.assertTrue(all(not call.args for call in n.command.call_args_list))
        n.responses=3
        with self.assertRaises(StopIteration):
            next(task)

    def test_arrow_keys_on_linux_terminal(self):
        master, slave = pty.openpty()
        keys = []
        active = threading.Event()
        active.set()
        try:
            with os.fdopen(os.dup(slave)) as terminal, patch('sys.stdin', terminal):
                thread = threading.Thread(target=drive_keyboard, args=(keys.append, active, lambda: True))
                thread.start()
                try:
                    for _ in range(100):
                        if not termios.tcgetattr(slave)[3] & termios.ICANON:
                            break
                        time.sleep(.01)
                    os.write(master, b'\x1b[A\x1b[B\x1b[D\x1b[C r')
                    thread.join(2.)
                    self.assertEqual(keys, ['up','down','left','right','stop','r'])
                    self.assertTrue(termios.tcgetattr(slave)[3] & termios.ICANON)
                finally:
                    active.clear()
                    thread.join(1.)
        finally:
            os.close(master)
            os.close(slave)

    def test_offer_drive_resume_and_fresh_map(self):
        n = Mock(spec=OnlineNavigator)
        n.phase = 'active'
        n.pose = (0., 0., 0.)
        n.vision = Mock()
        n.now = 12.
        n.step_index = 2
        n.deadline = 100.
        n.motion_revision = 0
        n.manual_gates = []
        n.stamps = dict(local=12., global_map=12., odom=12.)
        n.recovery_sites = []
        n.search_heading = None
        n.view = Mock()
        n.forward_blocked = False
        n.speed_limit = .16
        n.local_translation_clear.return_value = n.view.straight_clear.return_value = True
        program = OnlineNavigator.await_operator(n, '模拟受阻')
        n.offer_control.side_effect = lambda reason: OnlineNavigator.offer_control(n,reason)
        next(program)
        self.assertEqual(n.phase,'help')
        n.get_clock.return_value.now.return_value.nanoseconds = 12_000_000_000
        OnlineNavigator.tick(n)
        n.vision_tick.assert_not_called()
        def key(k):
            OnlineNavigator.operator_key(n, String(data=k))
        key('y')
        self.assertEqual(n.phase, 'manual')
        with patch('camera_processing.online_navigator.time.monotonic', return_value=8.):
            key('down')
            OnlineNavigator.manual_tick(n)
            n.command.assert_called_with(-.1, 0.)
        with patch('camera_processing.online_navigator.time.monotonic', return_value=8.3):
            OnlineNavigator.manual_tick(n)
            n.command.assert_called_with(0., 0.)
        key('r')
        self.assertEqual(n.phase,'refresh')
        OnlineNavigator.tick(n)
        self.assertEqual(n.phase,'refresh')
        with self.assertRaises(StopIteration):
            next(program)
