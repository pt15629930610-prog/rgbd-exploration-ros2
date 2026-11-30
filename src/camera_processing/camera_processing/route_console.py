"""Greenhouse route terminal, with a model-only preview mode."""

import argparse
import codecs
import json
import os
import re
import sys
from threading import Event, Thread

from .online_language import interpret_online


def read_instruction():
    """Read a UTF-8 command, reserving a single Y at the empty prompt for handoff."""
    if not sys.stdin.isatty():
        return re.sub(r'\x1b(?:\[[0-?]*[ -/]*[@-~]|O[A-D])', '', input('指令 > ')).strip()
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    line = []
    escape = ''
    print('指令 > ', end='', flush=True)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        while True:
            raw = os.read(fd, 1)
            if not raw or raw == b'\x04':
                raise EOFError
            char = decoder.decode(raw)
            if not char:
                continue
            if escape == 'escape':
                escape = 'sequence' if char in '[O' else ''
                if escape:
                    continue
            elif escape == 'sequence':
                if '@' <= char <= '~':
                    escape = ''
                continue
            if char == '\x1b':
                escape = 'escape'
            elif char in '\r\n' or (not line and char.lower() == 'y'):
                print(char if char.lower() == 'y' else '', flush=True)
                return ''.join(line).strip() if line else char.strip()
            elif char in ('\b', '\x7f', '\x15'):
                if line:
                    if char == '\x15':
                        line.clear()
                    else:
                        line.pop()
                    print('\r\x1b[2K指令 > '+''.join(line), end='', flush=True)
            elif char.isprintable():
                line.append(char)
                print(char, end='', flush=True)
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, old)


def drive_keyboard(send, active, running):
    import os
    import select
    import sys
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    keys = {b'A':'up', b'B':'down', b'C':'right', b'D':'left'}
    pending = b''
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        while running() and active.is_set():
            if not select.select([fd], [], [], .1)[0]:
                continue
            chunk = os.read(fd, 32)
            if not chunk:
                raise EOFError
            pending += chunk
            while pending:
                if pending.startswith(b'\x1b'):
                    if len(pending) < 3:
                        break
                    key = keys.get(pending[2:3]) if pending[1:2] in (b'[',b'O') else None
                    pending = pending[3:]
                else:
                    key = {b' ':'stop', b'r':'r', b'f':'f', b'n':'n', b's':'s'}.get(pending[:1].lower())
                    pending = pending[1:]
                if key:
                    send(key)
                    if key in ('r','f','n','s'):
                        return
    except BaseException:
        send('stop')
        raise
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', metavar='指令', help='调用本地模型预演任务分解')
    parser.add_argument('--server', default='http://192.168.19.1:18080')
    args, ros_args = parser.parse_known_args()
    if args.preview:
        try:
            trace = []
            steps = interpret_online(args.server, args.preview, trace)
            print('\n'.join(trace))
            print('在线执行步骤（地标位置由运行时观测确定）')
            for index, step in enumerate(steps, 1):
                print(f'{index}. {json.dumps(step, ensure_ascii=False)}')
                if step['do'] == 'unsupported':
                    if step.get('dependent', True):
                        print('执行到这里时停车并报告。')
                        break
                    print('跳过这项后继续执行后续独立动作。')
        except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
            parser.exit(1, f'未执行：{exc}\n')
        return

    import rclpy
    from rclpy.executors import ExternalShutdownException
    from std_msgs.msg import String

    rclpy.init(args=ros_args)
    node = rclpy.create_node('route_console')
    pub = node.create_publisher(String, '/greenhouse/instruction', 5)
    manual = node.create_publisher(String, '/greenhouse/manual', 10)
    active = Event()
    def feedback(msg):
        if msg.data.startswith('已进入人工驾驶'):
            active.set()
        elif msg.data.startswith(('人工交还','已取消','任务结果','已停车','位姿出现跳变')):
            active.clear()
        print(msg.data, flush=True)
    def send(key):
        manual.publish(String(data=key))
    node.create_subscription(String, '/greenhouse/feedback', feedback, 10)
    thread = None

    def display():
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass

    try:
        print('等待大棚路线节点…', flush=True)
        while rclpy.ok() and not pub.get_subscription_count():
            rclpy.spin_once(node, timeout_sec=.2)
        thread = Thread(target=display, daemon=True)
        thread.start()
        print('输入自然语言路线。在空指令行按 Y 随时接管，无需回车；输入“停车”取消任务。', flush=True)
        while rclpy.ok():
            text = read_instruction()
            if text.lower() == 'y':
                active.clear()
                send('y')
                if active.wait(2.):
                    drive_keyboard(send, active, rclpy.ok)
                else:
                    print('尚未收到接管确认，请检查导航节点并再按 Y。', flush=True)
            elif text.lower() in ('n','s'):
                send(text.lower())
            elif text:
                pub.publish(String(data=text))
    except (KeyboardInterrupt, EOFError, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            pub.publish(String(data='停车'))
            rclpy.shutdown()
        if thread is not None:
            thread.join(timeout=1.)
        node.destroy_node()
