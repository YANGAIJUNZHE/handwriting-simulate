"""V8 regressions for semantic reflow, joint 2-row formula docking, elastic line fitting, and cross-line safety."""

from collections import defaultdict
from math import radians, tan
from statistics import median
import unittest
from unittest.mock import patch

from src.config import COURSE_ESSAY_MD, USER_SAMPLES_DIR
from src.inventory import verify_document_coverage
from src.stage1_layout.extractor import extract_layout
from src.stage2_strokes import build_stroke_plans
from src.stage3_perturb import perturb_layout
from src.stage3_perturb.perturber import _rule_y
from src.stage5_compose import analyze_stationery
from src.writing_style import COURSE_ESSAY_STYLE
from tests.test_stationery import REAL

SEEDS = (0, 1, 7, 27, 42, 43, 99)


def _boxes_overlap(a, b):
    return (
        a["x"] < b["x"] + b["w"]
        and b["x"] < a["x"] + a["w"]
        and a["y"] < b["y"] + b["h"]
        and b["y"] < a["y"] + a["h"]
    )


def _line_text(glyphs):
    return "".join(g["text"] for g in sorted(glyphs, key=lambda o: o["x"]))


@unittest.skipUnless(
    REAL.exists()
    and COURSE_ESSAY_MD.exists()
    and all((USER_SAMPLES_DIR / name).exists() for name in
            ("hanzi_strokes.json", "hanzi_override.json", "math_symbols.json")),
    "Full SCU sample set and course essay markdown required",
)
class CourseEssayV8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = analyze_stationery(REAL)
        cls.docs = {}
        for seed in SEEDS:
            lay = extract_layout(
                paper_path=COURSE_ESSAY_MD,
                stationery=cls.geometry,
                style=COURSE_ESSAY_STYLE,
                seed=seed,
            )
            cls.docs[seed] = perturb_layout(lay, seed=seed, style=COURSE_ESSAY_STYLE)
        with patch("src.stage2_strokes.figure_drawer.LABELS", {}):
            cls.plans_42 = build_stroke_plans(cls.docs[42], seed=42, style=COURSE_ESSAY_STYLE)

    def test_v8_source_integrity_and_zero_fallbacks(self):
        source = COURSE_ESSAY_MD.read_text(encoding="utf-8-sig")
        self.assertIn("已超过双精度机器精度倒数", source)
        self.assertNotIn("下图", source)
        self.assertNotIn("![", source)
        self.assertNotIn("表 1", source)
        self.assertNotRegex(source, r"[$]。(?:\n\n|$)|[.]\n[$][$]")
        self.assertIn("$。两端取范数", source)
        self.assertIn("$。因此", source)
        verify_document_coverage(source)
        for plan in self.plans_42:
            self.assertEqual(plan["fallback_glyphs"], [])
            stats = plan["coverage_stats"]
            self.assertEqual(stats["font_fallback"], 0)
            self.assertEqual(stats["builtin_math"], 0)
            self.assertEqual(stats.get("figure_builtin_math", 0), 0)
            self.assertEqual(stats.get("figure_builtin_label", 0), 0)

    def test_v8_formula_docking_and_semantic_integrity(self):
        for seed, doc in self.docs.items():
            joint_found = False
            pure_docked = False
            hilbert_docked = False
            for page in doc["pages"]:
                by_line = defaultdict(list)
                for g in page["glyphs"]:
                    if g["block_kind"] != "page_number":
                        by_line[g["line_id"]].append(g)

                for eq in page["equations"]:
                    tex = eq["tex"]
                    eq_glyphs = [g for g in page["glyphs"] if g.get("eq_id") == eq["eq_id"]]
                    eq_structs = [s for s in page["structures"] if s.get("eq_id") == eq["eq_id"]]
                    is_docked = any(g.get("docked_right") for g in eq_glyphs)

                    if "1 - \\kappa" in tex and "\\delta b" in tex:
                        joint_found = True
                        self.assertTrue(is_docked, f"seed={seed}: joint bound should dock right in full-packing mode")
                        self.assertFalse(any(g["text"] in ".。" for g in eq_glyphs))
                    elif "1 - \\kappa" in tex and "\\delta b" not in tex and eq.get("placement") == "display_spacious":
                        self.assertFalse(any(g["text"] in ".。" for g in eq_glyphs))
                        pure_docked = is_docked
                    elif "y^T H_n y" in tex and "\\int" in tex:
                        self.assertTrue(tex.endswith("> 0,"))
                        self.assertTrue(any(g["text"] == "," for g in eq_glyphs))
                        hilbert_docked = is_docked

                for lg in by_line.values():
                    txt = _line_text(lg)
                    # Lead-in to pure matrix bound stays intact on one line.
                    if "退化为" in txt:
                        self.assertIn("纯矩阵扰动界", txt, f"seed={seed}: split lead-in {txt!r}")
                    # Summary paragraph '由此可知，' must never be truncated to a 4-char stub.
                    if txt.startswith("由此可知"):
                        self.assertGreaterEqual(len(txt), 12, f"seed={seed}: stub paragraph line {txt!r}")
                    # Cooperating clause below Hilbert integral must end cleanly at period, never eat '但多项'.
                    if "严格对称正定" in txt:
                        self.assertNotIn("但多项", txt, f"seed={seed}: tore 多项式基 on {txt!r}")
                    # No compound term tear on 非零向量 or 受制于.
                    self.assertFalse(txt.endswith("非零向"), f"seed={seed}: split 非零向量 on {txt!r}")
                    self.assertFalse(txt.endswith("受制"), f"seed={seed}: split 受制于 on {txt!r}")

            self.assertTrue(joint_found, f"seed={seed}: missing joint perturbation bound")
            self.assertTrue(pure_docked, f"seed={seed}: pure matrix bound should dock right")
            self.assertTrue(hilbert_docked, f"seed={seed}: Hilbert integral should dock right")

    def test_v8_inline_math_axis_and_sum_layout(self):
        doc = self.docs[42]
        inline_sum_checked = False
        display_sum_checked = False
        spectral_checked = 0
        for page in doc["pages"]:
            by_line = defaultdict(list)
            for g in page["glyphs"]:
                by_line[g["line_id"]].append(g)

            for eq in page["equations"]:
                tex = eq["tex"]
                eq_glyphs = [g for g in page["glyphs"] if g.get("eq_id") == eq["eq_id"]]
                eq_structs = [s for s in page["structures"] if s.get("eq_id") == eq["eq_id"]]

                # 1. Inline sum e = \sum_{k=1}^n \alpha_k u_k must use side limits and align with Hanzi.
                if not eq["display"] and "\\sum" in tex:
                    inline_sum_checked = True
                    sums = [s for s in eq_structs if s.get("type") == "big_sum"]
                    self.assertTrue(sums and sums[0].get("limit_mode") == "side")
                    eq_sign = next(g for g in eq_glyphs if g["symbol_id"] == "=")
                    prose_h = [g for g in by_line[eq["line_id"]]
                               if not g["eq_id"] and g["kind"] == "hanzi" and g["text"] not in "一二三"]
                    hanzi_mid = median(g["y"] + g["h"] / 2 for g in prose_h)
                    eq_mid = eq_sign["y"] + eq_sign["h"] / 2
                    self.assertLessEqual(abs(eq_mid - hanzi_mid), 8.0, (eq_mid, hanzi_mid))

                # 2. Standalone residual sum fits in exactly 1 stationery row.
                if eq["display"] and "r = H_n e" in tex:
                    display_sum_checked = True
                    self.assertEqual(len(eq.get("stationery_rows", [eq.get("stationery_row")])), 1)

                # 3. Spectral condition numbers align closely with surrounding Hanzi.
                if not eq["display"] and "\\frac" in tex and ("\\sigma_{\\max}" in tex or "\\lambda_{\\max}" in tex):
                    spectral_checked += 1
                    eq_sign = next(g for g in eq_glyphs if g["symbol_id"] == "=")
                    prose_h = [g for g in by_line[eq["line_id"]]
                               if not g["eq_id"] and g["kind"] == "hanzi" and g["text"] not in "一二三"]
                    hanzi_mid = median(g["y"] + g["h"] / 2 for g in prose_h)
                    eq_mid = eq_sign["y"] + eq_sign["h"] / 2
                    self.assertLessEqual(abs(eq_mid - hanzi_mid), 8.0, (tex, eq_mid, hanzi_mid))

        self.assertTrue(inline_sum_checked)
        self.assertTrue(display_sum_checked)
        self.assertEqual(spectral_checked, 2)

    def test_v8_elastic_line_fitting_annotation_13(self):
        for seed, doc in self.docs.items():
            found = False
            for page in doc["pages"]:
                by_line = defaultdict(list)
                for g in page["glyphs"]:
                    by_line[g["line_id"]].append(g)
                for lg in by_line.values():
                    txt = _line_text(lg)
                    if "双精度机器精度倒数" in txt:
                        found = True
                        self.assertIn("4.50", txt, f"seed={seed}: A13 formula wrapped off line: {txt!r}")
                        self.assertIn("；", txt, f"seed={seed}: A13 semicolon wrapped off line: {txt!r}")
            self.assertTrue(found, f"seed={seed}: missing A13 line")

    def test_v8_multi_seed_pagination_and_cross_line_safety(self):
        for seed, doc in self.docs.items():
            self.assertEqual(len(doc["pages"]), 3, f"seed={seed}: expected 3 pages")
            for p_idx, page in enumerate(doc["pages"]):
                left, top, right, bottom = page["stationery_bounds"]
                profiles = page["stationery_profiles"]
                gs = [o for o in page["glyphs"] + page["structures"] if o.get("block_kind") != "page_number"]
                by_id = {g["id"]: g for g in gs}
                spacious = {e["eq_id"]: e["stationery_rows"] for e in page["equations"]
                            if e.get("placement") == "display_spacious"}
                used = {g["stationery_row"] for g in gs}
                # Removing the plot and its lead-out releases seven rows on the final page only.
                self.assertEqual(used, set(range((22, 22, 15)[p_idx])), (seed, p_idx))
                for i, a in enumerate(gs):
                    context = (seed, p_idx, a["id"])
                    self.assertGreaterEqual(a["x"], left - 1e-6, context)
                    self.assertLessEqual(a["x"] + a["w"], right + 1e-6, context)
                    self.assertGreaterEqual(a["y"], top - 1e-6, context)
                    self.assertLessEqual(a["y"] + a["h"], bottom + 1e-6, context)
                    r0 = r1 = a["stationery_row"]
                    if a.get("eq_id") in spacious:
                        r0, r1 = spacious[a["eq_id"]]
                        self.assertEqual(r1, r0 + 1)
                        if "text" in a:
                            self.assertEqual(a["block_kind"], "display_math")
                    # Test both outer profiles over every knot, including wide structures.
                    for idx in (r0 - 1, r1):
                        if idx < 0:
                            continue
                        prof = profiles[idx]
                        xs = [a["x"], a["x"] + a["w"]]
                        xs.extend(x for x, _ in prof if a["x"] < x < a["x"] + a["w"])
                        for x in xs:
                            ry = _rule_y(prof, x)
                            gap = a["y"] - ry if idx < r0 else ry - a["y"] - a["h"]
                            self.assertGreaterEqual(gap, 5 - 1e-6 if r0 != r1 else 2.5, context)
                    if a.get("type") == "frac_bar":
                        slope = tan(radians(a["tilt_deg"]))
                        for side in ("num_glyph_ids", "den_glyph_ids"):
                            for gid in a[side]:
                                g = by_id[gid]
                                for x in (g["x"], g["x"] + g["w"]):
                                    y = a["y"] + (x - a["x"] - a["w"] / 2) * slope
                                    gap = (y - g["y"] - g["h"] if side == "num_glyph_ids"
                                           else g["y"] - y - a["h"])
                                    self.assertGreater(gap, a["max_offset_px"], (context, gid))
                    for b in gs[i + 1:]:
                        if a["line_id"] != b["line_id"]:
                            self.assertFalse(_boxes_overlap(a, b), (context, b["id"]))

    def test_v11_table_and_caption(self):
        for seed, doc in self.docs.items():
            for page in doc["pages"]:
                self.assertFalse(any(o["type"] in {"figure_box", "table_line"} for o in page["structures"]))
            gs = doc["pages"][1]["glyphs"]
            caption = [g for g in gs if g["block_kind"] == "caption"]
            self.assertEqual(_line_text(caption), "Hilbert计算结果")
            table = [g for g in gs if g["block_kind"] == "table_cell"]
            cx = (min(g["cell"]["left"] for g in table) + max(g["cell"]["right"] for g in table)) / 2
            self.assertAlmostEqual((min(g["x"] for g in caption) + max(g["x"] + g["w"] for g in caption)) / 2, cx)
            slots = defaultdict(set)
            for g in table:
                slots[g["stationery_row"]].add(g["cell"]["left"])
                self.assertGreaterEqual(g["x"], g["cell"]["left"], seed)
                self.assertLessEqual(g["x"] + g["w"], g["cell"]["right"], seed)
            self.assertEqual(set(slots), set(range(16, 22)))
            self.assertEqual(len(slots[16]), 6)
            self.assertTrue(all(cols == slots[16] for cols in slots.values()))

    def test_v11_comma_flicks(self):
        slants = defaultdict(set)
        for page, plan in zip(self.docs[42]["pages"], self.plans_42):
            for glyph in page["glyphs"]:
                if glyph["text"] not in {",", "，"}:
                    continue
                item, = [s for s in plan["strokes"] if s.get("glyph_id") == glyph["id"]]
                self.assertEqual(item["source"], "math_symbols")
                self.assertIn("variant", item)
                self.assertEqual(item["nib_profile"], "comma_flick")
                self.assertLess(item["width_scale"], 1)
                pts = item["points"]
                self.assertLess(pts[0][2], .3)
                self.assertLess(pts[-1][2], .1)
                self.assertTrue(all(x > u and y < v for (x, y, _), (u, v, _) in zip(pts, pts[1:])))
                slants[glyph["text"]].add(round((pts[0][0] - pts[-1][0]) / (pts[-1][1] - pts[0][1]), 2))
        for key in (",", "，"):
            self.assertGreater(len(slants[key]), 3)

    def test_v9_two_row_elevation_dock_trail_and_full_packing(self):
        for seed, doc in self.docs.items():
            joint_checked = False
            pure_checked = False
            hilbert_trail_checked = False
            triangle_merged_checked = False
            for page in doc["pages"]:
                profiles = page["stationery_profiles"]
                by_line = defaultdict(list)
                for g in page["glyphs"]:
                    if g["block_kind"] != "page_number":
                        by_line[g["line_id"]].append(g)

                hilbert_row = None
                hilbert_x1 = None
                for eq in page["equations"]:
                    tex = eq["tex"]
                    eq_glyphs = [g for g in page["glyphs"] if g.get("eq_id") == eq["eq_id"]]
                    eq_structs = [s for s in page["structures"] if s.get("eq_id") == eq["eq_id"]]
                    eq_vis = eq_glyphs + eq_structs

                    if "1 - \\kappa" in tex and eq.get("placement") == "display_spacious":
                        r0, r1 = eq["stationery_rows"][:2]
                        mid_prof = profiles[r0]
                        bars = [s for s in eq_structs if s.get("type") == "frac_bar"]
                        bar_sets = [set(b["num_glyph_ids"] + b["den_glyph_ids"]) for b in bars]
                        top_bars = [b for b, s in zip(bars, bar_sets) if not any(s < o for o in bar_sets)]
                        self.assertTrue(top_bars, f"seed={seed}: missing top_bars in {eq['eq_id']}")
                        self.assertEqual(r1, r0 + 1)
                        self.assertFalse(any(g["text"] in ".。" for g in eq_glyphs))
                        by_id = {o["id"]: o for o in eq_vis}
                        crossed = False
                        for tb in top_bars:
                            den = [by_id[k] for k in tb["den_glyph_ids"]]
                            gap = min(g["y"] for g in den) - tb["y"] - tb["h"]
                            self.assertTrue(6 <= gap <= 9, (seed, eq["eq_id"], gap))
                            for g in den:
                                mid = _rule_y(mid_prof, g["x"] + g["w"] / 2)
                                crossed |= g["y"] < mid < g["y"] + g["h"]
                        self.assertTrue(crossed, (seed, eq["eq_id"]))
                        if "\\delta b" in tex:
                            joint_checked = True
                        else:
                            pure_checked = True
                    elif "y^T H_n y" in tex and "\\int" in tex:
                        self.assertEqual(len(eq.get("stationery_rows", [])), 1, f"seed={seed}: Hilbert integral should fit in 1 row")
                        hilbert_row = eq["stationery_rows"][0]
                        hilbert_x1 = max(o["x"] + o["w"] for o in eq_vis)
                        base_h = [g["h"] for g in eq_glyphs if g.get("ast_role") == "base" and g["symbol_id"] in "Hy"]
                        self.assertTrue(base_h and max(base_h) >= 34.0, f"seed={seed}: Hilbert integral scaled too small ({base_h})")

                for lg in by_line.values():
                    txt = _line_text(lg)
                    # Page 1 Line 1 never splits '残差'.
                    self.assertFalse(txt.endswith("病态矩阵，残"), f"seed={seed}: split 残差 on {txt!r}")
                    # Short lead-in '与相容性有' merges inline with the triangle inequality on the same line.
                    if "与相容性有" in txt:
                        self.assertIn("δx", txt, f"seed={seed}: unnecessary break after 与相容性有: {txt!r}")
                        triangle_merged_checked = True
                    # '故 H_n 严格对称正定。' appends to the right end of the Hilbert integral's upper row!
                    if "严格对称正定" in txt and hilbert_row is not None:
                        clause_row = lg[0].get("stationery_row")
                        clause_x0 = min(g["x"] for g in lg)
                        self.assertEqual(clause_row, hilbert_row, f"seed={seed}: clause not on Hilbert upper row")
                        self.assertGreater(clause_x0, hilbert_x1, f"seed={seed}: clause overlaps Hilbert integral")
                        hilbert_trail_checked = True

            self.assertTrue(joint_checked, f"seed={seed}: joint bound not checked")
            self.assertTrue(pure_checked, f"seed={seed}: pure matrix bound not checked")
            self.assertTrue(hilbert_trail_checked, f"seed={seed}: Hilbert dock_trail not checked")
            self.assertTrue(triangle_merged_checked, f"seed={seed}: triangle inequality merge not checked")

    def test_v8_deterministic_reproducibility(self):
        lay2 = extract_layout(
            paper_path=COURSE_ESSAY_MD,
            stationery=self.geometry,
            style=COURSE_ESSAY_STYLE,
            seed=42,
        )
        doc2 = perturb_layout(lay2, seed=42, style=COURSE_ESSAY_STYLE)
        g1 = [(g["x"], g["y"], g["w"], g["h"]) for p in self.docs[42]["pages"] for g in p["glyphs"]]
        g2 = [(g["x"], g["y"], g["w"], g["h"]) for p in doc2["pages"] for g in p["glyphs"]]
        self.assertEqual(g1, g2)


if __name__ == "__main__":
    unittest.main()
