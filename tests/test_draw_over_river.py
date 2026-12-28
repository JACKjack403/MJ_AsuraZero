"""书法首格与牌底交叠。测试用色块和已有笔画特征，不包含个人截图。"""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

import brush_text
import buttons


def prompt():
    frame = np.zeros((562, 918, 3), np.uint8)
    frame[390:440, 433:533] = (20, 75, 200)
    frame[382:412, 456:480] = 220
    for x in (500, 620):
        frame[402:425, x-10:x+10] = 220
    return frame


class DrawOverRiver(TestCase):
    def test_requires_crossing_neutral_plate_and_matching_button_color(self):
        frame = prompt()
        original = frame.copy()
        refs = brush_text._refs()
        empty = np.zeros_like(refs["skip"])

        def read(view, slot):
            if slot == "skip":
                return refs["skip"]
            if view[395, 460, 0] != 64:
                return empty
            return refs[action] if slot == ("riichi" if action == "riichi" else "single") else empty

        with patch.object(brush_text, "directions", side_effect=read):
            action = "riichi"
            self.assertEqual(brush_text.draw_over_river(frame, warm=True), "riichi")
            np.testing.assert_array_equal(frame, original)
            for action in ("kan", "win", "chi", "pon"):
                self.assertIsNone(brush_text.draw_over_river(frame, warm=True))
            action = "kan"
            self.assertIsNone(brush_text.draw_over_river(frame, warm=False))
            frame[417:438, 438:528] = (150, 20, 160)
            self.assertIsNone(brush_text.draw_over_river(frame, warm=True))
            self.assertEqual(brush_text.draw_over_river(frame, warm=False), "kan")
            for action in ("chi", "pon", "win"):
                self.assertIsNone(brush_text.draw_over_river(frame, warm=False))
        with patch.object(brush_text, "moving_action") as reread:
            for area in (np.s_[382:392, 456:480], np.s_[392:416, 456:480]):
                frame = original.copy()
                frame[area] = (150, 180, 210)
                self.assertIsNone(brush_text.draw_over_river(frame, warm=True))
            reread.assert_not_called()

    # 只有已确认头像、第一槽未读清且第二槽为空时才尝试复读。第二槽出现和牌仍要优先处理。
    def test_only_unread_first_slot_with_known_avatar_and_empty_second_slot(self):
        frame = prompt()
        check = buttons.AvatarCheck()
        self.addCleanup(buttons.avatar_check.reset, buttons.avatar_check.set(check))
        with (patch.object(brush_text, "matches", side_effect=lambda _, key: key == "skip"),
              patch.object(brush_text, "single", return_value=None),
              patch.object(brush_text, "moving_action", return_value=None),
              patch.object(brush_text, "draw_over_river", return_value="riichi") as reread,
              patch.object(buttons, "_read", return_value=None),
              patch.object(buttons, "_word", return_value=None) as word):
            check.reference = check._gray(frame)
            self.assertIn("uncertain", buttons.buttons(frame, include_pon=True))
            check.recover_draw = True
            check.reference = None
            self.assertIn("uncertain", buttons.buttons(frame, include_pon=True))
            check.reference = check._gray(frame)
            self.assertIn("uncertain", buttons.buttons(frame))
            frame[401:425, 336:356] = 220
            word.side_effect = [None, "win"]
            opts = buttons.buttons(frame, include_pon=True)
            self.assertIn("win", opts)
            self.assertFalse(buttons.safe_to_skip(opts))
            frame[401:425, 336:356] = 0
            word.side_effect = None
            word.return_value = "win"
            self.assertIn("win", buttons.buttons(frame, include_pon=True))
            word.return_value = None
            frame[401:425, 199:219] = 220
            self.assertIn("uncertain", buttons.buttons(frame, include_pon=True))
            frame[401:425, 199:219] = 0
            reread.assert_not_called()
            self.assertEqual(buttons.buttons(frame, include_pon=True),
                             {"skip": (620, 414), "riichi": (483, 414)})
            reread.assert_called_once()
            reread.return_value = None
            self.assertIn("uncertain", buttons.buttons(frame, include_pon=True))
