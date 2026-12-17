"""V6 regressions for the course_essay writing style, closed-vocab manuscript, and irregular rhythm."""

from collections import defaultdict
from itertools import groupby
from random import Random
import unittest
from unittest.mock import patch

import numpy as np

from src.config import COURSE_ESSAY_MD, USER_SAMPLES_DIR
from src.inventory import verify_document_coverage
from src.stage1_layout.extractor import extract_layout
from src.stage2_strokes import build_stroke_plans
from src.stage2_strokes.geometry import fit_strokes
from src.stage3_perturb import perturb_layout
from src.stage3_perturb.perturber import _rule_y
from src.stage5_compose import analyze_stationery
from src.writing_style import COURSE_ESSAY_STYLE
from tests.test_stage1_to_3 import overlap
from tests.test_stationery import REAL


@unittest.skipUnless(
    REAL.exists()
    and COURSE_ESSAY_MD.exists()
    and all((USER_SAMPLES_DIR / name).exists() for name in
            ("hanzi_strokes.json", "hanzi_override.json", "math_symbols.json")),
    "Full SCU sample set and course essay markdown required",
)
class CourseEssayV6Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = analyze_stationery(REAL)
        cls.layout = extract_layout(
            paper_path=COURSE_ESSAY_MD,
            stationery=cls.geometry,
            style=COURSE_ESSAY_STYLE,
            seed=42,
        )
        cls.doc = perturb_layout(cls.layout, seed=42, style=COURSE_ESSAY_STYLE)
        with patch("src.stage2_strokes.figure_drawer.LABELS", {}):
            cls.plans = build_stroke_plans(cls.doc, seed=42, style=COURSE_ESSAY_STYLE)

    def test_course_essay_closed_vocabulary_and_zero_fallbacks(self):
        inv = verify_document_coverage(COURSE_ESSAY_MD.read_text(encoding="utf-8-sig"))
        self.assertGreater(len(inv["hanzi"]), 150)
        for plan in self.plans:
            self.assertEqual(plan["fallback_glyphs"], [])
            stats = plan["coverage_stats"]
            self.assertEqual(stats["font_fallback"], 0)
            self.assertEqual(stats["builtin_math"], 0)
            self.assertEqual(stats.get("figure_builtin_math", 0), 0)
            self.assertEqual(stats.get("figure_builtin_label", 0), 0)

    def test_course_essay_detypeset_layout_and_rhythm_metrics(self):
        # 1. Display equations are left-anchored rather than robotically dead-centered.
        centered = 0
        total_display = 0
        for page in self.doc["pages"]:
            left, _, right, _ = page["stationery_bounds"]
            mid = 0.5 * (left + right)
            for eq in page["equations"]:
                if eq["display"] and eq.get("placement") != "inline":
                    total_display += 1
                    eq_mid = eq["x"] + eq["w"] / 2
                    if abs(eq_mid - mid) <= 40.0:
                        centered += 1
        self.assertGreaterEqual(total_display, 4)
        self.assertLess(centered / total_display, 0.35, (centered, total_display))

        # 2. Continuation line starts wobble organically (no laser-straight left column).
        cont_starts = []
        for page in self.doc["pages"]:
            by_line = defaultdict(list)
            for g in page["glyphs"]:
                if g["block_kind"] == "paragraph":
                    by_line[g["line_id"]].append(g)
            for lid, lg in by_line.items():
                if lid.endswith("_r0"):
                    continue
                cont_starts.append(min(g["x"] for g in lg))
        self.assertGreaterEqual(len(cont_starts), 10)
        self.assertGreaterEqual(float(np.std(cont_starts)), 7.5, cont_starts)

        # 3. Within-run Hanzi step std & CV show genuine organic rhythm (immune to equal-spacing cheats).
        run_stds = []
        all_dx = []
        for page in self.doc["pages"]:
            for _, line in groupby(page["glyphs"], key=lambda g: g["line_id"]):
                for is_h, grp in groupby(
                    line,
                    lambda g: g["kind"] == "hanzi" and not g["eq_id"] and g["block_kind"] == "paragraph",
                ):
                    run = list(grp)
                    if not is_h or len(run) < 6:
                        continue
                    centres = np.array([g["x"] + g["w"] / 2 for g in run])
                    dx = np.diff(centres)
                    run_stds.append(float(np.std(dx)))
                    all_dx.extend(dx.tolist())
        self.assertTrue(run_stds)
        self.assertGreaterEqual(float(np.median(run_stds)), 3.4, run_stds)
        cv = float(np.std(all_dx) / np.mean(all_dx))
        self.assertGreaterEqual(cv, 0.075, cv)

    def test_v6_continuous_sdt_and_latin_warp(self):
        cross = [
            [(0.1, 0.5, 0.7), (0.5, 0.5, 0.7), (0.9, 0.5, 0.7)],
            [(0.5, 0.1, 0.7), (0.5, 0.5, 0.7), (0.5, 0.9, 0.7)],
        ]
        for source, sym, kind in (("sdt", "矩", "hanzi"), ("math_symbols", "E", "latin")):
            glyph = {
                "id": f"g_{source}", "x": 200.0, "y": 300.0, "w": 46.0, "h": 50.0,
                "kind": kind, "symbol_id": sym, "eq_id": None,
                "ast_role": "none", "block_kind": "paragraph", "font_size_px": 54.0,
                "angle": 0.0, "shear": 0.0, "scale": 1.0,
            }
            strokes = fit_strokes(cross, glyph, source, Random(7), sample=True,
                                  style=COURSE_ESSAY_STYLE, seed=42)
            p_h = strokes[0]["points"][1]
            p_v = strokes[1]["points"][1]
            self.assertAlmostEqual(p_h[0], p_v[0], places=6)
            self.assertAlmostEqual(p_h[1], p_v[1], places=6)

    def test_v6_multi_seed_physical_safety(self):
        for seed in (0, 1, 7, 27, 42, 43, 99):
            lay = extract_layout(
                paper_path=COURSE_ESSAY_MD,
                stationery=self.geometry,
                style=COURSE_ESSAY_STYLE,
                seed=seed,
            )
            doc = perturb_layout(lay, seed=seed, style=COURSE_ESSAY_STYLE)
            for page in doc["pages"]:
                left, top, right, bottom = page["stationery_bounds"]
                lines = defaultdict(list)
                internal = {e["eq_id"]: e["stationery_rows"][0] for e in page["equations"]
                            if e.get("placement") == "display_spacious"
                            and len(e.get("stationery_rows", [])) == 2}
                for g in page["glyphs"]:
                    if g["block_kind"] == "page_number":
                        continue
                    lines[g["line_id"]].append(g)
                    self.assertGreaterEqual(g["x"], left - 1e-6, (seed, g["id"]))
                    self.assertLessEqual(g["x"] + g["w"], right + 1e-6, (seed, g["id"]))
                    self.assertGreaterEqual(g["y"], top - 1e-6, (seed, g["id"]))
                    self.assertLessEqual(g["y"] + g["h"], bottom + 1e-6, (seed, g["id"]))
                    for index, profile in enumerate(page["stationery_profiles"]):
                        if g["block_kind"] == "display_math" and internal.get(g["eq_id"]) == index:
                            continue
                        y = _rule_y(profile, g["x"] + g["w"] / 2)
                        self.assertFalse(g["y"] - 2.5 < y < g["y"] + g["h"] + 2.5, (seed, g["id"]))
                for line in lines.values():
                    self.assertNotIn(min(line, key=lambda g: g["x"])["text"], "。，、；：）】》”’！？.,;)")
                    for g in line:
                        if g["ast_role"] in {"superscript", "subscript"}:
                            self.assertFalse(any(overlap(g, o) for o in line if o is not g), (seed, g["id"]))
                        if not g["eq_id"]:
                            self.assertFalse(any(overlap(g, o) for o in line if o["eq_id"]), (seed, g["id"]))


if __name__ == "__main__":
    unittest.main()
