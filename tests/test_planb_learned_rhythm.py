"""Tests for optional CASIA Plan B integration."""

import json
import math
import os
import statistics
import tempfile
import unittest

from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

from src.stage2_strokes.hanzi_track import hanzi_strokes
from src.stage2_strokes.planner import StrokePlanner

from src.stage3_perturb.learned_rhythm import (
    LearnedRhythm,
    ar1,
    character_bias,
    enabled,
    load_model,
    validate_model,
)


def fake_model():
    correlations = {
        "rho_gap": 0.72,
        "rho_h": 0.65,
        "rho_w": 0.61,
        "rho_y": 0.31,
        "rho_baseline": 0.60,
        "rho_drift": 0.85,
        "rho_bounce": 0.27,
        "rho_tilt": 0.55,
    }

    sigmas = {
        "gap": 0.12,
        "h": 0.10,
        "w": 0.13,
        "drift": 0.045,
        "bounce": 0.055,
        "y_step": 0.08,
        "tilt": 4.0,
        "line_start": 0.07,
    }

    return {
        "schema": "casia_layout_v1",
        "lines": 1200,
        "correlations": correlations,
        "distributions": {
            name: {
                "n": 5000,
                "mean": 0.0,
                "std": sigma,
                "q50": 0.0,
                "q05": -sigma * 1.6,
                "q95": sigma * 1.6,
            }
            for name, sigma in sigmas.items()
        },
        "char_bias": {
            "的": {
                "n": 500,
                "w": -0.12,
                "h": -0.05,
                "gap": -0.045,
            },
            "了": {
                "n": 250,
                "w": -0.22,
                "h": -0.04,
                "gap": -0.05,
            },
        },
        "pen": {
            "short_jump_rate": 0.25,
        },
        "line_start_observable": True,
    }


def glyph(ch="的", gid="g0", x=100.0):
    return {
        "id": gid,
        "text": ch,
        "symbol_id": ch,
        "kind": "hanzi",
        "block_kind": "paragraph",
        "eq_id": None,
        "ast_role": "none",
        "line_id": 0,
        "x": x,
        "y": 100.0,
        "w": 48.0,
        "h": 50.0,
        "baseline_y": 146.0,
        "font_size_px": 54.0,
    }


def sample_entry(writer="writer-1"):
    return {
        "writer_id": writer,
        "variants": [
            {
                "writer_id": writer,
                "strokes": [
                    [
                        [0.05, 0.10, 0.55],
                        [0.45, 0.80, 0.78],
                        [0.92, 0.20, 0.45],
                    ],
                    [
                        [0.15, 0.15, 0.60],
                        [0.85, 0.70, 0.65],
                    ],
                ],
            }
        ],
    }


def make_page(chars="的"):
    return {
        "page_index": 0,
        "width_px": 2480,
        "height_px": 3508,
        "rule_lines_y": [],
        "glyphs": [
            glyph(ch, f"g{i}", 100.0 + 60.0 * i)
            for i, ch in enumerate(chars)
        ],
        "structures": [],
    }


STYLE = SimpleNamespace(
    contextual_hanzi_height=True,
    prose_angle_cap_deg=2.5,
    prose_baseline_cap_px=4.5,
)

BASE_VALUES = (
    1.09,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
)


class TestModelLoading(unittest.TestCase):
    def test_disabled_by_default(self):
        with patch.dict(os.environ, {"HANDWRITING_PLANB": "0"}):
            self.assertFalse(enabled())
            self.assertIsNone(load_model())

    def test_missing_model_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.json"
            self.assertIsNone(load_model(path))

    def test_strict_missing_model_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.json"

            with self.assertRaises(FileNotFoundError):
                load_model(path, strict=True)

    def test_load_valid_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "casia_layout_model.json"

            path.write_text(
                json.dumps(fake_model(), ensure_ascii=False),
                encoding="utf-8",
            )

            model = load_model(path, strict=True)

            self.assertEqual(model["schema"], "casia_layout_v1")
            self.assertAlmostEqual(
                model["correlations"]["rho_gap"],
                0.72,
            )

    def test_invalid_correlation_rejected(self):
        model = fake_model()
        model["correlations"]["rho_gap"] = 1.2

        with self.assertRaises(ValueError):
            validate_model(model)

    def test_nonfinite_number_rejected(self):
        model = fake_model()
        model["distributions"]["gap"]["std"] = float("nan")

        with self.assertRaises(ValueError):
            validate_model(model)

    def test_corrupted_json_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{bad", encoding="utf-8")
            self.assertIsNone(load_model(path))


class TestMotionSampling(unittest.TestCase):
    def test_ar1_matches_positive_correlation(self):
        rng = Random(12345)
        z = 0.0
        values = []

        for _ in range(15000):
            z = ar1(z, 0.72, rng)
            values.append(z)

        rho = statistics.correlation(values[:-1], values[1:])

        self.assertAlmostEqual(rho, 0.72, delta=0.035)
        self.assertAlmostEqual(
            statistics.pstdev(values),
            1.0,
            delta=0.06,
        )

    def test_ar1_matches_negative_correlation(self):
        rng = Random(7788)
        z = 0.0
        values = []

        for _ in range(12000):
            z = ar1(z, -0.35, rng)
            values.append(z)

        rho = statistics.correlation(values[:-1], values[1:])
        self.assertAlmostEqual(rho, -0.35, delta=0.04)

    def test_deterministic_seed(self):
        a = LearnedRhythm(fake_model(), seed=42)
        b = LearnedRhythm(fake_model(), seed=42)

        self.assertEqual(
            [a.step() for _ in range(100)],
            [b.step() for _ in range(100)],
        )

    def test_different_seed_changes_output(self):
        a = LearnedRhythm(fake_model(), seed=42)
        b = LearnedRhythm(fake_model(), seed=43)

        self.assertNotEqual(a.step(), b.step())

    def test_common_character_bias(self):
        model = fake_model()

        self.assertLess(character_bias(model, "的")["w"], 0.0)
        self.assertLess(character_bias(model, "了")["gap"], 0.0)

        self.assertEqual(
            character_bias(model, "矩"),
            {"w": 0.0, "h": 0.0, "gap": 0.0},
        )

    def test_common_character_is_narrower(self):
        a = LearnedRhythm(fake_model(), seed=100)
        b = LearnedRhythm(fake_model(), seed=100)

        first = a.adjust(
            glyph("的"),
            BASE_VALUES,
            STYLE,
            1.0,
            next_g=glyph("数"),
        )

        second = b.adjust(
            glyph("矩"),
            BASE_VALUES,
            STYLE,
            1.0,
            next_g=glyph("数"),
        )

        self.assertLess(first[1], second[1])
        self.assertLess(first[5], second[5])

    def test_bounds_and_finite_values(self):
        sampler = LearnedRhythm(fake_model(), seed=3)

        for _ in range(2000):
            values = sampler.adjust(
                glyph("的"),
                BASE_VALUES,
                STYLE,
                1.0,
                next_g=glyph("数"),
            )

            self.assertTrue(all(math.isfinite(v) for v in values))
            self.assertGreaterEqual(values[1], 0.84)
            self.assertLessEqual(values[1], 1.13)
            self.assertLessEqual(abs(values[2]), 2.5)
            self.assertLessEqual(abs(values[4]), 4.5)
            self.assertGreaterEqual(values[5], -7.0)
            self.assertLessEqual(values[5], 9.0)

    def test_formula_is_unchanged(self):
        sampler = LearnedRhythm(fake_model(), seed=8)
        g = glyph("数")
        g["eq_id"] = "eq-1"

        result = sampler.adjust(
            g,
            BASE_VALUES,
            STYLE,
            1.0,
        )

        self.assertEqual(result, BASE_VALUES)

    def test_line_offset_clamped(self):
        sampler = LearnedRhythm(fake_model(), seed=8)

        for _ in range(200):
            value = sampler.line_offset(20.0, 1.0, line_comp=0.5)
            self.assertLessEqual(abs(value), 3.0)

    def test_line_reset(self):
        sampler = LearnedRhythm(fake_model(), seed=8)

        sampler.step()
        self.assertFalse(sampler.first)

        sampler.new_line()

        self.assertTrue(sampler.first)
        self.assertEqual(sampler.vertical_position, 0.0)


class TestHanziSources(unittest.TestCase):
    def test_casia_priority(self):
        entry = sample_entry()

        source, paths = hanzi_strokes(
            glyph("的"),
            {"的": entry},
            {"的": entry},
            Random(42),
            {},
            casia={"的": entry},
        )

        self.assertEqual(source, "casia")
        self.assertTrue(paths)
        self.assertTrue(all(p["source"] == "casia" for p in paths))

    def test_override_fallback(self):
        entry = sample_entry()

        source, paths = hanzi_strokes(
            glyph("矩"),
            {"矩": entry},
            {"矩": entry},
            Random(42),
            {},
            casia={},
        )

        self.assertEqual(source, "hanzi_override")
        self.assertTrue(paths)

    def test_sdt_fallback(self):
        source, paths = hanzi_strokes(
            glyph("矩"),
            {},
            {"矩": sample_entry()},
            Random(42),
            {},
            casia={},
        )

        self.assertEqual(source, "sdt")
        self.assertTrue(paths)

    def test_empty_casia_record_falls_back(self):
        source, paths = hanzi_strokes(
            glyph("矩"),
            {},
            {"矩": sample_entry()},
            Random(42),
            {},
            casia={"矩": {"variants": []}},
        )

        self.assertEqual(source, "sdt")
        self.assertTrue(paths)

    def test_missing_all_sources_is_explicit(self):
        source, paths = hanzi_strokes(
            glyph("矩"),
            {},
            {},
            Random(42),
            {},
            casia={},
        )

        self.assertEqual(source, "font_fallback")
        self.assertEqual(paths, [])

    def test_variant_avoidance(self):
        entry = sample_entry()
        entry["variants"].append(sample_entry()["variants"][0])

        rng = Random(123)
        recent = {}
        choices = []

        for i in range(10):
            source, paths = hanzi_strokes(
                glyph("的", f"g{i}"),
                {},
                {},
                rng,
                recent,
                casia={"的": entry},
            )

            self.assertEqual(source, "casia")
            choices.append(paths[0]["variant"])

        self.assertTrue(
            all(a != b for a, b in zip(choices, choices[1:]))
        )

    def test_planner_disables_diffink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            (root / "casia_hanzi_strokes.json").write_text(
                json.dumps({"的": sample_entry()}, ensure_ascii=False),
                encoding="utf-8",
            )

            (root / "diffink_prose_strokes.json").write_text(
                json.dumps({"old-diffink-cache": {"text": "的"}}),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"HANDWRITING_PLANB": "1"}):
                planner = StrokePlanner(samples_dir=root, seed=42)

                self.assertEqual(planner.diffink, {})
                self.assertIn("的", planner.casia)

                plan = planner.plan_page(make_page("的"))

            stats = plan["coverage_stats"]

            self.assertEqual(stats["casia"], 1)
            self.assertEqual(stats["font_fallback"], 0)
            self.assertEqual(stats["total_glyphs"], 1)
            self.assertEqual(plan["fallback_glyphs"], [])

    def test_planner_mixed_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            files = {
                "casia_hanzi_strokes.json": {"的": sample_entry()},
                "hanzi_override.json": {"矩": sample_entry()},
                "hanzi_strokes.json": {"阵": sample_entry()},
            }

            for filename, data in files.items():
                (root / filename).write_text(
                    json.dumps(data, ensure_ascii=False),
                    encoding="utf-8",
                )

            with patch.dict(os.environ, {"HANDWRITING_PLANB": "1"}):
                planner = StrokePlanner(samples_dir=root, seed=42)
                plan = planner.plan_page(make_page("的矩阵"))

            stats = plan["coverage_stats"]

            self.assertEqual(stats["casia"], 1)
            self.assertEqual(stats["hanzi_override"], 1)
            self.assertEqual(stats["sdt"], 1)
            self.assertEqual(stats["font_fallback"], 0)
            self.assertEqual(stats["total_glyphs"], 3)

    def test_disabled_planner_preserves_original_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            for name in (
                "casia_hanzi_strokes.json",
                "hanzi_strokes.json",
            ):
                (root / name).write_text(
                    json.dumps({"的": sample_entry()}, ensure_ascii=False),
                    encoding="utf-8",
                )

            with patch.dict(os.environ, {"HANDWRITING_PLANB": "0"}):
                planner = StrokePlanner(samples_dir=root, seed=42)
                plan = planner.plan_page(make_page("的"))

            self.assertEqual(planner.casia, {})
            self.assertEqual(plan["coverage_stats"]["sdt"], 1)
            self.assertNotIn("casia", plan["coverage_stats"])


if __name__ == "__main__":
    unittest.main()
