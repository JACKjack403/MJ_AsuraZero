"""第二格书法槓的补读只使用原有实拍笔画特征。"""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

import brush_text
import buttons


class SecondKan(TestCase):
    def test_same_offset_both_halves_and_no_conflicting_action(self):
        refs = brush_text._refs()
        frame = np.zeros((562, 918, 3), np.uint8)
        empty = np.zeros_like(refs["skip"])

        def read(view, slot):
            return glyphs.get((918-view.shape[1], 562-view.shape[0], slot), empty)

        with patch.object(brush_text, "directions", side_effect=read):
            for dx, dy in ((0, 0), (0, 1), (6, 1), (10, 2)):
                glyphs = {(dx, dy, key): refs[key] for key in ("skip", "riichi")}
                glyphs[dx, dy, "second"] = refs["kan"]
                self.assertTrue(brush_text.kan_beside_riichi(frame))
                for slot in ("skip", "riichi", "second"):
                    original = glyphs.pop((dx, dy, slot))
                    glyphs[dx+1, dy, slot] = original
                    self.assertFalse(brush_text.kan_beside_riichi(frame))
                    del glyphs[dx+1, dy, slot]
                    for half in (0, 1):
                        weak = original.copy()
                        weak[half] *= .92
                        glyphs[dx, dy, slot] = weak
                        self.assertFalse(brush_text.kan_beside_riichi(frame))
                    glyphs[dx, dy, slot] = original
                for key in ("chi", "pon", "win"):
                    glyphs[4, 0, "skip"] = refs["skip"]
                    glyphs[4, 0, "riichi"] = refs["riichi"]
                    glyphs[4, 0, "second"] = refs[key]
                    self.assertFalse(brush_text.kan_beside_riichi(frame))

    # 仅放宽第二个槽位读不清的特定组合，其他否决条件逐一保留。
    def test_only_unread_second_slot_and_keep_other_vetoes(self):
        frame = np.zeros((562, 918, 3), np.uint8)
        frame[395:433, 440:520, 2] = 200
        for x in (620, 483, 346):
            frame[402:425, x-10:x+10] = 220
        with (patch.object(brush_text, "matches", return_value=True),
              patch.object(brush_text, "single", return_value=None) as first,
              patch.object(brush_text, "kan_beside_riichi", return_value=True) as reread,
              patch.object(buttons, "_read", return_value=None),
              patch.object(buttons, "_word", return_value=None) as word):
            self.assertIn("uncertain", buttons.buttons(frame, include_pon=True))
            check = buttons.AvatarCheck()
            token = buttons.avatar_check.set(check)
            self.addCleanup(buttons.avatar_check.reset, token)
            self.assertIn("uncertain", buttons.buttons(frame, include_pon=True))
            check.recover_draw = True
            self.assertIn("uncertain", buttons.buttons(frame))
            first.return_value = "pon"
            self.assertIn("uncertain", buttons.buttons(frame, include_pon=True))
            first.return_value = None
            word.return_value = "win"
            self.assertIn("win", buttons.buttons(frame, include_pon=True))
            reread.assert_not_called()
            word.return_value = None
            self.assertEqual(buttons.buttons(frame, include_pon=True),
                             {"skip": (620, 414), "riichi": (483, 414), "kan": (346, 414)})
            reread.assert_called_once_with(frame)
            frame[402:425, 199:219] = 220
            for other in ("win", None):
                word.side_effect = [None, other]
                opts = buttons.buttons(frame, include_pon=True)
                self.assertEqual(opts[other or "uncertain"], (209, 414))
                self.assertFalse(buttons.safe_to_skip(opts))
