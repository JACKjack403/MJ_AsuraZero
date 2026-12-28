"""模拟预览父窗和 D3D 子窗，不枚举或移动任何真实窗口。"""

from unittest import TestCase
from unittest.mock import Mock, patch

from electron import preview_surface as surface


UI, D3D = 101, 102
OWNER, GPU = 201, 202
OFFSET = (-896, -532)
RECT = (0, 0, 768, 570)


class PreviewSurface(TestCase):
    def setUp(self):
        self.gui = gui = Mock()
        process = Mock()
        mocks = patch.multiple(surface, gui=gui, win32process=process, sleep=Mock())
        mocks.start()
        self.addCleanup(mocks.stop)
        process.GetWindowThreadProcessId.side_effect = {UI: (1, OWNER), D3D: (2, GPU)}.__getitem__
        gui.GetClassName.return_value = "Chrome_WidgetWin_1"
        gui.GetWindowText.return_value = "AsuraZero · 牌桌预览"
        gui.GetParent.side_effect = {UI: 0, D3D: UI}.__getitem__
        gui.IsIconic.return_value = False
        gui.FindWindowEx.side_effect = lambda parent, after, cls, title: 0 if after else D3D
        gui.GetWindowRect.return_value = gui.GetClientRect.return_value = RECT
        gui.ScreenToClient.return_value = OFFSET

    def test_stable_offset_moves_only_drawing_layer_once(self):
        gui = self.gui
        gui.ScreenToClient.side_effect = [OFFSET, OFFSET, (0, 0)]
        self.assertEqual(surface.align(UI, OWNER, GPU), (OFFSET, (0, 0)))
        con = surface.con
        flags = (con.SWP_NOSIZE | con.SWP_NOACTIVATE | con.SWP_NOZORDER
                 | con.SWP_NOOWNERZORDER | con.SWP_ASYNCWINDOWPOS)
        gui.SetWindowPos.assert_called_once_with(D3D, 0, 0, 0, 0, 0, flags)
        gui.ScreenToClient.assert_called_with(UI, (0, 0))

    def test_aligned_transient_and_changing_offsets(self):
        for offsets in ([(0, 0)], [OFFSET, (0, 0)], [OFFSET, (-895, -532)] * 3):
            with self.subTest(offsets=offsets):
                self.gui.ScreenToClient.side_effect = offsets
                surface.align(UI, OWNER, GPU)
                self.gui.SetWindowPos.assert_not_called()

    def test_geometry_must_match_across_consecutive_samples(self):
        sizes = [RECT, (0, 0, 1280, 720)] * 3
        self.gui.GetWindowRect.side_effect = sizes
        self.gui.GetClientRect.side_effect = sizes
        surface.align(UI, OWNER, GPU)
        self.gui.SetWindowPos.assert_not_called()

    def test_larger_buffer_only_needs_repair_if_client_area_is_uncovered(self):
        self.gui.GetWindowRect.return_value = (0, 0, 1280, 1024)
        self.gui.GetClientRect.return_value = (0, 0, 908, 627)
        self.gui.ScreenToClient.return_value = (-10, -10)
        surface.align(UI, OWNER, GPU)
        self.gui.SetWindowPos.assert_not_called()
        self.gui.ScreenToClient.side_effect = [OFFSET, OFFSET, (0, 0)]
        self.assertEqual(surface.align(UI, OWNER, GPU), (OFFSET, (0, 0)))
        self.gui.SetWindowPos.assert_called_once()

    def test_minimizing_between_samples_invalidates_first_offset(self):
        self.gui.IsIconic.side_effect = [False, True] * 3
        surface.align(UI, OWNER, GPU)
        self.gui.SetWindowPos.assert_not_called()

    # 即使窗口标题相同，也要检查所属进程、直属关系和候选唯一性。
    def test_only_unique_direct_child_of_matching_preview(self):
        gui = self.gui
        surface.align(UI, OWNER + 1, GPU)
        surface.align(UI, OWNER, GPU + 1)
        gui.SetWindowPos.assert_not_called()
        for name, replacement in (
            ("GetWindowText", Mock(return_value="雀魂")),
            ("GetClassName", Mock(return_value="OtherWindow")),
            ("GetParent", lambda hwnd: 0 if hwnd == UI else 999),
            ("FindWindowEx", Mock(return_value=0)),
            ("FindWindowEx", lambda parent, after, cls, title: 103 if after else D3D),
            ("IsIconic", Mock(return_value=True)),
            ("GetClientRect", Mock(return_value=(0, 0, 769, 570))),
        ):
            with self.subTest(name=name), patch.object(gui, name, replacement):
                surface.align(UI, OWNER, GPU)
                gui.SetWindowPos.assert_not_called()
