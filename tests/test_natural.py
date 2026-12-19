"""Unit tests for continuous-prose handwriting naturalness improvements."""

from copy import deepcopy
from random import Random
import unittest

from src.stage2_strokes.hanzi_track import _carry_pen
from src.stage3_perturb.perturber import _advance_mixed_line
from src.stage3_perturb.writing_rhythm import RhythmState, sample_hanzi_step, wrist_curve
from src.stage4_ink.rasterizer import pressure_profiles
from src.writing_style import COURSE_ESSAY_STYLE, LEGACY_STYLE


class ContinuousProseNaturalnessTests(unittest.TestCase):
    def test_wrist_is_smooth_and_seeded(self):
        c1 = wrist_curve(100.0, 2100.0, 54.0, Random(42), amp_px=5.0)
        c2 = wrist_curve(100.0, 2100.0, 54.0, Random(42), amp_px=5.0)
        xs = [100.0 + i * 25.0 for i in range(81)]
        ys1 = [c1(x) for x in xs]
        ys2 = [c2(x) for x in xs]
        self.assertEqual(ys1, ys2)
        self.assertLessEqual(max(abs(y) for y in ys1), 5.0 + 1e-6)
        # Adjacent 25 px samples should move smoothly without sharp step jumps.
        max_step = max(abs(b - a) for a, b in zip(ys1, ys1[1:]))
        self.assertLess(max_step, 1.5)
        self.assertGreater(max(ys1) - min(ys1), 0.5)

    def test_tempo_drives_pressure_pose_and_spacing(self):
        base_glyph = {
            "id": "g1",
            "text": "矩",
            "symbol_id": "矩",
            "kind": "hanzi",
            "font_size_px": 54.0,
            "w": 52.0,
            "h": 52.0,
        }
        fast_state = RhythmState(tempo=1.5, fast_burst=3)
        slow_state = RhythmState(tempo=-1.5, fast_burst=0)

        g_fast = deepcopy(base_glyph)
        g_slow = deepcopy(base_glyph)
        _, w_fast, ang_fast, shear_fast, _, gap_fast, p_fast = sample_hanzi_step(
            g_fast, None, None, fast_state, Random(7), COURSE_ESSAY_STYLE, 1.0, True
        )
        _, w_slow, ang_slow, shear_slow, _, gap_slow, p_slow = sample_hanzi_step(
            g_slow, None, None, slow_state, Random(7), COURSE_ESSAY_STYLE, 1.0, True
        )

        self.assertGreater(g_fast["writing_speed"], g_slow["writing_speed"])
        self.assertLess(w_fast, w_slow)
        self.assertGreater(ang_fast, ang_slow)
        self.assertLess(shear_fast, shear_slow)
        self.assertLess(p_fast, p_slow)
        self.assertLess(gap_fast, gap_slow)

        # Approaching punctuation should slow down relative to mid-phrase.
        g_punct = deepcopy(base_glyph)
        punct_next = {"text": "。", "kind": "punctuation", "eq_id": None}
        sample_hanzi_step(
            g_punct, None, punct_next, fast_state, Random(7), COURSE_ESSAY_STYLE, 1.0, True
        )
        self.assertLess(g_punct["writing_speed"], g_fast["writing_speed"])

    def test_flight_respects_direction_speed_and_ink_calibration(self):
        # Forward-aligned consecutive strokes within flight distance.
        forward_paths = [
            {"points": [[10.0, 20.0, 0.72], [22.0, 22.0, 0.75]], "source": "sdt", "color": "ink", "width_scale": 1.0},
            {"points": [[29.0, 24.0, 0.70], [42.0, 26.0, 0.74]], "source": "sdt", "color": "ink", "width_scale": 1.0},
        ]
        # Reversing consecutive strokes (must NOT generate a flight).
        reverse_paths = [
            {"points": [[10.0, 20.0, 0.72], [22.0, 20.0, 0.75]], "source": "sdt", "color": "ink", "width_scale": 1.0},
            {"points": [[16.0, 20.0, 0.70], [6.0, 20.0, 0.74]], "source": "sdt", "color": "ink", "width_scale": 1.0},
        ]
        fast_glyph = {"id": "h1", "symbol_id": "的", "kind": "hanzi", "block_kind": "paragraph", "font_size_px": 54.0, "writing_speed": 1.1}
        slow_glyph = {**fast_glyph, "writing_speed": -0.2}

        # Slow glyph never adds a flight.
        slow_out = _carry_pen(deepcopy(forward_paths), slow_glyph, style=COURSE_ESSAY_STYLE, seed=1)
        self.assertFalse(any(p.get("is_flight") for p in slow_out))

        # Reversing strokes never add a flight even at high speed.
        rev_out = _carry_pen(deepcopy(reverse_paths), fast_glyph, style=COURSE_ESSAY_STYLE, seed=1)
        self.assertFalse(any(p.get("is_flight") for p in rev_out))

        # Legacy style leaves paths untouched.
        leg_out = _carry_pen(deepcopy(forward_paths), fast_glyph, style=LEGACY_STYLE, seed=1)
        self.assertEqual(leg_out, forward_paths)

        # Find a deterministic seed that triggers a flight and verify pressure calibration isolation.
        triggered = None
        for s in range(30):
            cand = _carry_pen(deepcopy(forward_paths), fast_glyph, style=COURSE_ESSAY_STYLE, seed=s)
            if any(p.get("is_flight") for p in cand):
                triggered = cand
                break
        self.assertIsNotNone(triggered)
        flights = [p for p in triggered if p.get("is_flight")]
        self.assertEqual(len(flights), 1)
        self.assertAlmostEqual(flights[0]["width_scale"], 0.36, places=2)

        # Pressure profile must ignore flight strokes so real strokes keep identical calibration.
        base_strokes = [p for p in triggered if not p.get("is_flight")]
        self.assertEqual(pressure_profiles(triggered), pressure_profiles(base_strokes))

        # Flight strokes must rasterize cleanly without ZeroDivisionError.
        from src.stage4_ink.rasterizer import _stroke_tile
        x, y, mask = _stroke_tile(flights[0], 2.85, Random(1), pressure_profiles(triggered))
        self.assertGreater(mask.size, 0)
        self.assertGreater(int(mask.max()), 0)

    def test_reserve_cannot_compress_ink_or_split_math(self):
        def make_line():
            glyphs = [
                {"id": "g0", "text": "矩", "symbol_id": "矩", "kind": "hanzi", "ast_role": "none", "eq_id": None,
                 "x": 100.0, "y": 100.0, "w": 50.0, "h": 50.0, "font_size_px": 54.0, "advance": 54.0, "spacing": 6.0},
                {"id": "g1", "text": "阵", "symbol_id": "阵", "kind": "hanzi", "ast_role": "none", "eq_id": None,
                 "x": 160.0, "y": 100.0, "w": 50.0, "h": 50.0, "font_size_px": 54.0, "advance": 54.0, "spacing": 6.0},
                {"id": "m0", "text": "A", "symbol_id": "A", "kind": "latin", "ast_role": "base", "eq_id": "eq1",
                 "x": 225.0, "y": 100.0, "w": 24.0, "h": 42.0, "font_size_px": 50.0},
                {"id": "m1", "text": "x", "symbol_id": "x", "kind": "latin", "ast_role": "base", "eq_id": "eq1",
                 "x": 255.0, "y": 100.0, "w": 22.0, "h": 34.0, "font_size_px": 50.0},
                {"id": "g2", "text": "解", "symbol_id": "解", "kind": "hanzi", "ast_role": "none", "eq_id": None,
                 "x": 295.0, "y": 100.0, "w": 50.0, "h": 50.0, "font_size_px": 54.0, "advance": 54.0, "spacing": 6.0},
            ]
            return glyphs

        l_no_res = make_line()
        l_with_res = make_line()
        bounds = (100.0, 0.0, 385.0, 500.0)
        _advance_mixed_line(l_no_res, [], bounds, 1.0, rich=True, right_reserve=0.0)
        _advance_mixed_line(l_with_res, [], bounds, 1.0, rich=True, right_reserve=120.0)

        # Glyph widths must NEVER be compressed by right_reserve.
        self.assertEqual([g["w"] for g in l_with_res], [g["w"] for g in l_no_res])
        # Inline math internal spacing (m1.x - m0.x) must remain rigid.
        self.assertAlmostEqual(
            l_with_res[3]["x"] - l_with_res[2]["x"],
            l_no_res[3]["x"] - l_no_res[2]["x"],
            places=5,
        )
        # Line with reserve should end no further right than line without reserve.
        self.assertLessEqual(
            l_with_res[-1]["x"] + l_with_res[-1]["w"],
            l_no_res[-1]["x"] + l_no_res[-1]["w"] + 1e-6,
        )


if __name__ == "__main__":
    unittest.main()
