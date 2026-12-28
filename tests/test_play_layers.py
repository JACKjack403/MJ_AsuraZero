"""不连接游戏的层间约定、时序和坐标测试。"""

from ctypes.wintypes import POINT
from random import Random
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import idle_motion
import strategy
from play_input import GameInput
from play_policy import TurnPolicy
from play_state import RoomState, RoundState
from pointer_profile import desktop_path, retreat, think_delay
from web_window import BOUNDS, _curve
from window import Halt, ManualStop, SIZE, Window, client_point, click_plan, normalize_client


class Layers(TestCase):
    def test_read_only_policy_does_not_follow_next_turn(self):
        state = RoundState(strategy.EXPERT)
        state.river.append("7m")
        state.hand = tuple("2m 6m 7m 7m 4p 5p 4s 7s 8s 9s 1z 2z 6z 1p".split())
        snapshot = TurnPolicy.capture(state)
        state.record("1z")
        state.new_round()
        self.assertEqual(snapshot.river, ("7m",))
        self.assertEqual(snapshot.hand[11], "2z")
        self.assertEqual(snapshot.decide(deep=False).index, 11)
        self.assertFalse(state.hand or state.river)

    def test_room_evidence_is_per_game(self):
        room = RoomState()
        self.assertFalse(room.observe("友人场", 0))
        self.assertFalse(room.observe("友人场", 0))
        self.assertFalse(room.observe("比赛场", .1))
        self.assertFalse(room.observe(None, .3))
        self.assertFalse(room.observe("比赛场", 2))
        self.assertTrue(room.observe("比赛场", 2.1))
        self.assertFalse(room.observe("友人场", 3))
        self.assertEqual(room.kind, "比赛场")
        self.assertIsNone(RoomState().kind)

    def test_input_rejects_unchecked_command(self):
        w = Mock()
        with self.assertRaises(ValueError):
            GameInput(w).press(483, 414)
        w.click.assert_not_called()

    def test_skip_uses_desktop_motion_unless_urgent(self):
        for web, urgent in ((False, False), (False, True), (True, False)):
            w = Mock(urgent=urgent, web_mode=web, random_mouse=True)
            w.click.side_effect = lambda *args, **kw: w.urgent
            self.assertEqual(GameInput(w).skip((620, 414), lambda frame: True, False), web or urgent)
            self.assertEqual(w.urgent, urgent)

    def test_reserve_skip_also_accelerates_desktop(self):
        w = Mock(urgent=False, web_mode=False, random_mouse=True)
        w.click.side_effect = lambda *args, **kw: w.urgent
        self.assertTrue(GameInput(w).skip((620, 414), lambda frame: True, False, reserve=True))
        self.assertFalse(w.urgent)

    def test_countdown_interrupts_wait_and_restores_mode(self):
        w = Mock(urgent=False)
        w.click.side_effect = Halt("停止")
        with self.assertRaises(Halt):
            GameInput(w).skip((620, 414), lambda frame: True, False)
        self.assertFalse(w.urgent)
        for web in (True, False):
            self.assertEqual(click_plan(512, 502, True, True, urgent=True, web=web),
                             (512, 502, .012, .036, .008))

    def test_client_point_is_inverse_of_capture(self):
        for w, h in (SIZE, (2560, 1510)):
            a = np.zeros((h, w, 3), np.uint8)
            for x, y in ((19, 284), (483, 414), (732, 502), (834, 513)):
                p = client_point((-150, 5, w, h), x, y)
                u, v = p.x + 150, p.y - 5
                a[v-3:v+4, u-3:u+4] = 255
            mapped = normalize_client(a)
            for x, y in ((19, 284), (483, 414), (732, 502), (834, 513)):
                self.assertEqual(int(mapped[y, x, 0]), 255)
        with self.assertRaises(Halt):
            client_point((0, 0, 2560, 1510), 50, 2)

    def test_idle_motion_samples_pauses_and_sweeps(self):
        rng = Random(41)
        for web in (False, True):
            paths = [idle_motion.path((650, 355), web, rng) for _ in range(60)]
            self.assertTrue(all(240 <= x <= 755 and 305 <= y <= (375 if web else 440)
                                for path in paths for x, y in path))
            self.assertTrue(any(a == b for path in paths for a, b in zip(path, path[1:])))
            if not web:
                self.assertTrue(any(abs(a[0]-b[0]) > 150 for path in paths
                                    for a, b in zip(path[1:], path[2:])))

    # 待机移动优先级低于提示处理与用户接管，两种情况都要检查是否及时让出输入。
    def test_desktop_idle_yields_to_prompt_and_user(self):
        window = Window.__new__(Window)
        window.random_mouse = True
        window.next_idle = window.idle_origin = None
        window.idle_bounds = window.bounds = (0, 0, *SIZE)
        window.stop = Mock()
        window.stop.is_set.return_value = False
        window.u = Mock()
        window.u.GetAsyncKeyState.return_value = 0
        window._check_target = Mock()
        window._cursor = Mock(side_effect=lambda: POINT(*window.idle_origin))
        window._set_cursor = Mock()
        m = SimpleNamespace(seen=True, playing=True, last_board=10, turn=None, frozen_until=0,
                            ended=False, awaiting_next=False, recovering=None, animation_since=None,
                            notice=None, wait_hint=False, tactics=None)
        frame = np.zeros((562, 918, 3), np.uint8)
        with patch("buttons.buttons", return_value={}) as detect, patch(
                "idle_motion.monotonic", return_value=20):
            window.idle_motion(m, frame, 10)
            window._set_cursor.assert_not_called()
            window.idle_origin = (792, 356)
            window.idle_motion(m, frame, 10)
            window.next_idle = 0
            window.idle_motion(m, frame, 10)
            self.assertGreater(window._set_cursor.call_count, 1)
            window._set_cursor.reset_mock()
            detect.return_value = {"win": (620, 414)}
            window.idle_motion(m, frame, 10)
            self.assertIsNone(window.next_idle)
            detect.return_value = {}
            window.next_idle = 0
            window.random_mouse = False
            window.idle_motion(m, frame, 10)
            window.random_mouse = True
            window.idle_motion(m, frame, 10)
            window.next_idle = 0
            window._cursor.side_effect = lambda: POINT(0, 0)
            with self.assertRaises(ManualStop):
                window.idle_motion(m, frame, 10)
            window._set_cursor.assert_not_called()
            window.u.mouse_event.assert_not_called()

    def test_first_sweep_and_fine_adjustment(self):
        # 第 31.77 秒的横移，约前三成时间已走完约八成路程。
        path = list(desktop_path(POINT(1732, 1360), POINT(329, 1394),
                                 (0, 0, 2560, 1510), Random(9)))
        self.assertTrue(.48 < sum(delay for _, _, delay in path) < .62)
        x, y, _ = path[len(path)//3]
        self.assertTrue(.77 < (1732-x)/1403 < .89)
        self.assertLess(abs(y-1394), 45)
        self.assertLess(abs(path[-1][0]-329), 30)
        for start in (POINT(-500, -50), POINT(120, 1498)):
            for px, py, _ in desktop_path(start, POINT(20, 1300),
                                           (0, 0, 2560, 1510), Random(7)):
                self.assertTrue(0 <= px < 2560 and 0 <= py < 1510)

    def test_web_and_client_schedules_are_independent(self):
        rng = Random(42)
        desktop = [think_delay(web=False, rng=rng) for _ in range(80)]
        web = [think_delay(web=True, rng=rng) for _ in range(80)]
        self.assertGreater(max(desktop), 1)
        self.assertTrue(all(.28 <= t <= .74 for t in web))
        with patch("web_window.random", Random(42)):
            path = list(_curve(POINT(1000, 600), POINT(150, 450), BOUNDS))
        self.assertLessEqual(len(path), 9)
        self.assertLess(sum(delay for _, delay in path), .22)
        for _ in range(20):
            self.assertLess(retreat(730, web=False)[1], 389)
            self.assertLess(retreat(730, web=True)[1], 355)
