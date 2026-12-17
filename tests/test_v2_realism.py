"""Physical and layout regressions for the real SCU manuscript, at 300 dpi."""

from collections import Counter, defaultdict
from itertools import groupby
from math import atan, degrees, hypot
from random import Random
import unittest
from unittest.mock import patch

import numpy as np

from src.config import USER_SAMPLES_DIR
from src.stage1_layout.extractor import extract_layout
from src.stage2_strokes import build_stroke_plans
from src.stage2_strokes.geometry import fit_strokes, stroke
from src.stage2_strokes.hanzi_track import hanzi_strokes
from src.stage3_perturb import perturb_layout
from src.stage3_perturb.perturber import _rule_y
from src.stage4_ink.rasterizer import _resample, _stroke_tile, pressure_profiles
from src.stage5_compose import analyze_stationery
from tests.test_stage1_to_3 import overlap
from tests.test_stationery import REAL


def stem_metrics(paths):
    """Fit x(y) independently. Report degrees and P95 absolute residual in px."""
    x, y, _ = np.array([p for path in paths for p in path["points"]]).T
    slope, intercept = np.polyfit(y, x, 1)
    return abs(degrees(atan(slope))), np.percentile(abs(x - slope*y - intercept), 95)


def spacing_metrics(doc):
    """Remove each run's initial offset. Never correlate across run boundaries."""
    residuals, pairs, steps = [], [], []
    for page in doc["pages"]:
        for _, line in groupby(page["glyphs"], key=lambda g: g["line_id"]):
            for prose, run in groupby(line, lambda g: g["kind"] == "hanzi" and
                                      g["block_kind"] in {"paragraph", "list_item"}):
                glyphs = list(run)
                if not prose or len(glyphs) < 8:
                    continue
                centres = np.array([g["x"]+g["w"]/2 for g in glyphs])
                pitch = glyphs[0].get("advance", 54.324)
                d = centres - np.arange(len(glyphs))*pitch
                d -= d.mean()
                residuals.extend(d)
                pairs.extend(zip(d, d[1:]))
                dx = np.diff(centres)
                steps.extend(zip(dx, dx[1:]))
    return (np.std(residuals), np.corrcoef(np.array(pairs).T)[0, 1],
            np.corrcoef(np.array(steps).T)[0, 1])


def effective_widths(plans):
    """Supersampled coverage area per px of travel, including actual pen lifts."""
    area, length = Counter(), Counter()
    for plan in plans:
        rng = Random(f"ink:42:{plan['page_index']}")
        profiles = pressure_profiles(plan["strokes"])
        for st in plan["strokes"]:
            source = st["source"]
            tile = _stroke_tile(st, 2.85, rng, profiles)[2]
            if source not in {"sdt", "hanzi_override", "math_symbols"}:
                continue
            area[source] += float(tile.sum())/255
            path = st["points"]
            length[source] += sum(hypot(u-x, v-y) for (x, y, _), (u, v, _) in zip(path, path[1:]))
    return {key: value/length[key] for key, value in area.items()}


class PenTests(unittest.TestCase):
    def test_density_invariant_pressure_dwell_and_lift(self):
        def line(n):
            return [[10+100*t, 20, .25+.5*t] for t in np.linspace(0, 1, n)]

        sparse, dense = line(30), [pt for pt in line(300) for _ in range(3)]
        a, b = list(_resample(sparse)), list(_resample(dense))
        np.testing.assert_allclose(a, b, atol=1e-8)
        np.testing.assert_allclose(np.diff(np.array(a)[:-1, 3]), .45)
        self.assertEqual(list(_resample([[0, 0, .4]]*8)), [(0, 0, .4, 0)])
        tiles = []
        for path in (sparse, dense):
            st = dict(source="math_symbols", points=path)
            profiles = pressure_profiles([st])
            self.assertAlmostEqual(profiles["math_symbols"][0], .5)
            tiles.append(_stroke_tile(st, 2.85, Random(0), profiles)[2])
        np.testing.assert_array_equal(*tiles)
        # An oversampled low-pressure stretch cannot dominate the other 90%.
        st = stroke([(0, 0, .2), (10, 0, .2), (100, 0, .8)], "sdt")
        self.assertAlmostEqual(pressure_profiles([st])["sdt"][0], .47)

    def test_bounded_aspect_and_centring(self):
        class Midpoint:
            @staticmethod
            def uniform(a, b):
                return (a+b)/2

        for char, ratio in [("方", .56), ("大", 1.29), ("了", .46), ("二", 2.3),
                            ("1", .07), ("=", 1.9), ("，", .32), ("一", 27)]:
            glyph = dict(symbol_id=char, kind="hanzi", x=2, y=5, w=51, h=54, font_size_px=54)
            path, = fit_strokes([[(0, 0), (ratio, 1)]], glyph, "sdt", Midpoint(), sample=True)
            x, y, _ = np.array(path["points"]).T
            factor = np.ptp(x)/np.ptp(y)/ratio
            self.assertAlmostEqual(x.mean(), 27.5, places=3)
            self.assertAlmostEqual(y.mean(), 32, places=3)
            if char in "方大":
                self.assertTrue(.879 <= factor <= 1.151, (char, factor))
            else:
                self.assertAlmostEqual(factor, 1, delta=.001)

    def test_math_aspect_preserves_writer(self):
        class Midpoint:
            @staticmethod
            def uniform(a, b):
                return (a + b) / 2

        cases = [
            ("A", "latin", .55),
            ("H", "latin", .70),
            ("x", "latin", .65),
            ("κ", "math_symbol", .52),
            ("λ", "math_symbol", 1.20),
            ("2", "digit", 1.20),
            ("m", "latin", .93),
            ("i", "latin", .15),
        ]
        for char, kind, ratio in cases:
            glyph = dict(symbol_id=char, kind=kind, x=0, y=0, w=48, h=35, font_size_px=54)
            path, = fit_strokes([[(0, 0), (ratio, 1)]], glyph, "math_symbols", Midpoint(), sample=True)
            xy = np.array(path["points"])[:, :2]
            actual = np.ptp(xy[:, 0]) / np.ptp(xy[:, 1])
            self.assertTrue(.90 <= actual / ratio <= 1.12, (char, actual / ratio))

    def test_override_field_is_continuous_across_strokes(self):
        glyph = dict(symbol_id="的", kind="hanzi", x=0, y=0, w=50, h=50, font_size_px=54)
        paths = [[(i/100, .5) for i in range(101)], [(.5, 0), (.5, .5), (.5, 1)]]
        shapes = []
        for i in range(12):
            _, (a, b) = hanzi_strokes(glyph, {"的": {"strokes": paths}}, {}, Random(i))
            self.assertEqual(a["points"][50], b["points"][1])
            xy = np.array(a["points"])[:, :2]
            self.assertLess(abs(np.diff(xy, n=2, axis=0)).max(), .01)
            shapes.append(xy[50]-(xy[0]+xy[-1])/2)
        self.assertGreater(np.std(shapes), .15)


@unittest.skipUnless(REAL.exists() and all((USER_SAMPLES_DIR / name).exists() for name in
                    ("hanzi_strokes.json", "hanzi_override.json", "math_symbols.json")),
                    "Full SCU sample set required")
class ManuscriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = analyze_stationery(REAL)
        cls.layout = extract_layout(stationery=cls.geometry)
        cls.doc = perturb_layout(cls.layout, seed=42)
        # A real render must not even access the built-in Chinese label paths.
        with patch("src.stage2_strokes.figure_drawer.LABELS", {}):
            cls.plans = build_stroke_plans(cls.doc, seed=42)
        cls.paths = defaultdict(list)
        cls.glyphs = [g for page in cls.doc["pages"] for g in page["glyphs"]]
        for plan in cls.plans:
            for path in plan["strokes"]:
                if "glyph_id" in path:
                    cls.paths[path["glyph_id"]].append(path)

    def test_real_ones_and_repeat_memory(self):
        last, body_last, shapes, ones = {}, {}, set(), []
        for paths in self.paths.values():
            self.assertIn(paths[0]["source"], {"sdt", "hanzi_override", "math_symbols"})
        keys = {g["id"]: g["symbol_id"] for g in self.glyphs}
        for key, paths in self.paths.items():
            first = paths[0]
            char = first.get("figure_label", keys.get(key))
            if char == "1":
                ones.append(stem_metrics(paths))
            if char == "的":
                xy = np.array([p[:2] for s in paths for p in s["points"]])
                shapes.add(((xy-xy.min(axis=0))/np.ptp(xy, axis=0)).round(3).tobytes())
            if first["source"] in {"sdt", "math_symbols"}:
                self.assertNotEqual(first["variant"], last.get(char), char)
                last[char] = first["variant"]
                if "figure_label" not in first:
                    self.assertNotEqual(first["variant"], body_last.get(char), char)
                    body_last[char] = first["variant"]
        angles, wobble = np.array(ones).T
        self.assertGreater(len(ones), 150)
        self.assertLess(np.percentile(wobble, 95), .9)
        self.assertTrue(4 <= np.median(angles) <= 7)
        self.assertEqual(len(shapes), 60)

    def test_prose_advances_and_body_height(self):
        sigma, lag, step_lag = spacing_metrics(self.doc)
        self.assertGreater(sigma, 2.5)
        self.assertGreater(lag, .4)
        self.assertGreater(step_lag, .1)
        heights = [np.ptp([y for st in self.paths[g["id"]] for _, y, _ in st["points"]])
                   for g in self.glyphs if g["kind"] == "hanzi" and g["block_kind"] in
                   {"paragraph", "list_item"}]
        pitch = self.geometry.rule_spacing_mm*3508/297
        self.assertTrue(.44 <= np.median(heights)/pitch <= .46)

    def test_effective_width(self):
        widths = effective_widths(self.plans)
        self.assertEqual(set(widths), {"sdt", "hanzi_override", "math_symbols"})
        self.assertLess(max(widths.values())/min(widths.values()), 1.15, widths)

    def test_figure_samples_and_accounting(self):
        plan, = [p for p in self.plans if p["coverage_stats"].get("figure_glyphs")]
        stats = plan["coverage_stats"]
        paths = {s["glyph_id"]: s for s in plan["strokes"] if "figure_label" in s}
        self.assertEqual(len(paths), stats["figure_glyphs"])
        self.assertEqual(stats["figure_sdt"] + stats["figure_hanzi_override"], 24)
        self.assertEqual(stats["figure_math_symbols"], 33)
        self.assertEqual(stats["figure_builtin_math"] + stats["figure_builtin_label"], 0)
        self.assertTrue(any(s["figure_label"] == "1" for s in paths.values()))
        for s in paths.values():
            self.assertIn(s["source"], {"sdt", "hanzi_override"} if s["figure_label"] >= "一"
                          else {"math_symbols"})
        for plan in self.plans:
            self.assertEqual(plan["coverage_stats"]["builtin_math"], 0)
            self.assertFalse(plan["fallback_glyphs"])

    def test_table_cell_offsets_and_borders(self):
        cells = defaultdict(list)
        for g in self.glyphs:
            if "cell" in g:
                cell = g["cell"]
                self.assertGreater(g["x"], cell["left"])
                self.assertLess(g["x"]+g["w"], cell["right"])
                if cell["row"]:
                    cells[g["line_id"]].append(g)
        self.assertEqual(len(cells), 24)
        widths, dxs, dys = set(), [], []
        for group in cells.values():
            g = group[0]
            widths.add(round(g["cell"]["right"]-g["cell"]["left"]))
            dxs.append(g["x"]+g["w"]/2-g["original"]["x"]-g["original"]["w"]/2)
            dys.append(g["baseline_y"]-g["original"]["baseline_y"])
        self.assertLess(abs(np.mean(dxs)), 8)
        self.assertTrue(3 <= np.std(dxs) <= 13, np.std(dxs))
        self.assertLess(np.max(np.abs(dxs)), 18)
        self.assertTrue(1 <= np.std(dys) <= 6, np.std(dys))
        self.assertLess(np.max(np.abs(dys)), 9)
        self.assertGreaterEqual(len(widths), 4)
        for page in self.doc["pages"]:
            for rule in page["structures"]:
                if rule["type"] == "table_line":
                    self.assertFalse(any(overlap(g, rule) for g in page["glyphs"]))

    def test_v3_layout_compactness_and_hand_drawn_dashes(self):
        # 1. No blank row skipped before display math equations.
        for page in self.doc["pages"]:
            display_rows = {eq["stationery_row"] for eq in page["equations"]
                            if eq["display"] and "stationery_row" in eq}
            written_rows = {g["stationery_row"] for g in page["glyphs"]
                            if "stationery_row" in g}
            for r in display_rows:
                if r > 0:
                    self.assertIn(r - 1, written_rows, (page["page_index"] + 1, r))

        # 2. No trailing opening punctuation at line end & compact CJK <-> inline math gaps.
        gaps = []
        for page in self.doc["pages"]:
            lines = defaultdict(list)
            for g in page["glyphs"]:
                if g["block_kind"] in {"paragraph", "list_item"}:
                    lines[g["line_id"]].append(g)
            for line in lines.values():
                ordered = sorted(line, key=lambda g: g["x"])
                self.assertNotIn(ordered[-1]["text"], "（【《“‘([", ordered[-1]["id"])
                for a, b in zip(ordered, ordered[1:]):
                    if bool(a["eq_id"]) != bool(b["eq_id"]):
                        if a["text"] not in "（【《“‘([" and b["text"] not in "。，、；：）】》”’！？.,;)":
                            gaps.append(b["x"] - (a["x"] + a["w"]))
        self.assertTrue(gaps)
        self.assertLess(np.percentile(gaps, 95), 24.0, np.percentile(gaps, 95))

        # 3. Hand-drawn dashed curve has natural non-uniform dash length variability.
        plan, = [p for p in self.plans if p["coverage_stats"].get("figure_glyphs")]
        dash_lengths = [
            sum(hypot(u - x, v - y) for (x, y, _), (u, v, _) in zip(st["points"], st["points"][1:]))
            for st in plan["strokes"] if st["source"] == "figure_bound"
        ]
        self.assertGreater(len(dash_lengths), 10)
        cv = np.std(dash_lengths) / np.mean(dash_lengths)
        self.assertGreater(cv, 0.15, cv)

    def test_v4_contextual_glyph_alignment_and_formula_economy(self):
        # 1. Flat Hanzi '一' stays optically centred relative to neighbor Hanzi (no bottom sink).
        # 2. Chinese colons '：' harmonize vertically with neighbor Hanzi.
        # 3. Superscript unary minus signs stay crisp and short instead of bloated KaTeX bars.
        one_mids, colon_mids, sup_minus_w = [], [], []
        for page in self.doc["pages"]:
            by_line = defaultdict(list)
            for g in page["glyphs"]:
                by_line[g["line_id"]].append(g)
            for lg in by_line.values():
                hanzi = [g for g in lg if g["kind"] == "hanzi" and g["text"] not in "一二三" and not g["eq_id"]]
                if len(hanzi) >= 3:
                    for g in lg:
                        if g["text"] in ("一", "：") and g["block_kind"] in {"paragraph", "list_item"}:
                            gx = g["x"] + g["w"] / 2
                            near = sorted(hanzi, key=lambda h: abs((h["x"] + h["w"] / 2) - gx))[:4]
                            ref_top = float(np.median([h["y"] for h in near]))
                            ref_bot = float(np.median([h["y"] + h["h"] for h in near]))
                            ref_h = max(1.0, ref_bot - ref_top)
                            rel = ((g["y"] + g["h"] / 2) - ref_top) / ref_h
                            if g["text"] == "一":
                                one_mids.append(rel)
                            else:
                                colon_mids.append(rel)
                for g in lg:
                    if g["symbol_id"] == "-" and g.get("op_role") == "unary_minus" and g["ast_role"] == "superscript":
                        sup_minus_w.append(g["w"])
        self.assertTrue(one_mids)
        self.assertTrue(all(0.40 <= m <= 0.62 for m in one_mids), one_mids)
        self.assertTrue(colon_mids)
        self.assertTrue(all(0.48 <= m <= 0.70 for m in colon_mids), colon_mids)
        self.assertTrue(sup_minus_w)
        self.assertLess(max(sup_minus_w), 21.0, sup_minus_w)

        # 4. Short simple display formulas merge inline; complex nested/integral formulas span 2 rows spaciously.
        eqs = [eq for p in self.doc["pages"] for eq in p["equations"]]
        inline_merged = [e for e in eqs if e["display"] and e.get("placement") == "inline"]
        spacious = [e for e in eqs if e.get("placement") == "display_spacious"]
        self.assertGreaterEqual(len(inline_merged), 1)
        self.assertGreaterEqual(len(spacious), 3)
        for e in spacious:
            self.assertEqual(len(e.get("stationery_rows", [])), 2, e["tex"])
            # Nested fractions and integral equations remain tall (>140px); standalone compact sums span ~118+ px.
            min_h = 115.0 if ("\\sum" in e["tex"] and "\\int" not in e["tex"] and "\\frac" not in e["tex"]) else 140.0
            self.assertGreater(e["h"], min_h, e["tex"])

        # 5. Closing delimiters stay cleanly separated from following non-script glyphs/punctuation.
        for page in self.doc["pages"]:
            for d in page["structures"]:
                if d.get("type") != "delim" or d.get("side") != "right":
                    continue
                d_cx = d["x"] + d["w"] / 2
                for g in page["glyphs"]:
                    if g.get("eq_id") != d.get("eq_id") or g.get("script_base_id") == d["id"]:
                        continue
                    if (g["x"] + g["w"] / 2) > d_cx:
                        self.assertGreaterEqual(g["x"], d["x"] + d["w"] + 3.0, (d["id"], g["id"], g["text"]))

        # 6. Pure-math-line trailing colon (e.g. 'n = 5, 8, 10, 12：') harmonizes with its adjacent digits.
        pure_math_colons = []
        for page in self.doc["pages"]:
            by_line = defaultdict(list)
            for g in page["glyphs"]:
                by_line[g["line_id"]].append(g)
            for lg in by_line.values():
                if any(g["kind"] == "hanzi" and not g["eq_id"] for g in lg):
                    continue
                digits = [g for g in lg if g["eq_id"] and g["kind"] == "digit" and g["ast_role"] == "base"]
                for g in lg:
                    if g["text"] == "：" and digits:
                        ref_top = float(np.median([d["y"] for d in digits]))
                        ref_bot = float(np.median([d["y"] + d["h"] for d in digits]))
                        pure_math_colons.append(((g["y"] + g["h"] / 2) - ref_top) / max(1.0, ref_bot - ref_top))
        self.assertTrue(pure_math_colons)
        self.assertTrue(all(0.45 <= m <= 0.72 for m in pure_math_colons), pure_math_colons)

    def test_leading_equation_cannot_push_last_character_over_margin(self):
        for seed in (27, 43):
            for page in perturb_layout(self.layout, seed=seed)["pages"]:
                left, _, right, _ = page["stationery_bounds"]
                for g in page["glyphs"]:
                    if g["block_kind"] in {"paragraph", "list_item"}:
                        self.assertGreaterEqual(g["x"], left-1e-6)
                        self.assertLessEqual(g["x"]+g["w"], right+1e-6)

    def test_bounds_rules_scripts_and_line_starts(self):
        for page in self.doc["pages"]:
            left, top, right, bottom = page["stationery_bounds"]
            lines = defaultdict(list)
            for g in page["glyphs"]:
                if g["block_kind"] == "page_number":
                    continue
                lines[g["line_id"]].append(g)
                self.assertGreaterEqual(g["x"], left-1e-6)
                self.assertLessEqual(g["x"]+g["w"], right+1e-6)
                self.assertGreaterEqual(g["y"], top-1e-6)
                self.assertLessEqual(g["y"]+g["h"], bottom+1e-6)
                for profile in page["stationery_profiles"]:
                    y = _rule_y(profile, g["x"]+g["w"]/2)
                    self.assertFalse(g["y"]-2.5 < y < g["y"]+g["h"]+2.5, g["id"])
            for line in lines.values():
                self.assertNotIn(min(line, key=lambda g: g["x"])["text"], "。，、；：）】》”’！？.,;)")
                for i, g in enumerate(line):
                    if g["ast_role"] in {"superscript", "subscript"}:
                        self.assertFalse(any(overlap(g, o) for o in line if o is not g), g["id"])
                        if i+1 < len(line):
                            other = line[i+1]
                            if (g.get("script_base_id") != other.get("script_base_id") and
                                    g["original"]["x"] < other["original"]["x"]):
                                self.assertGreaterEqual(other["x"]-g["x"]-g["w"], 3, g["id"])
                    if not g["eq_id"]:
                        self.assertFalse(any(overlap(g, o) for o in line if o["eq_id"]), g["id"])

    def test_v5_handwritten_math_style_dna(self):
        from src.math_style import sample_fraction_angle

        # 1. Continuous 2-harmonic math_warp moves crossing strokes identically at the intersection.
        paths = [
            [(0.1, 0.5, 0.7), (0.5, 0.5, 0.7), (0.9, 0.5, 0.7)],
            [(0.5, 0.1, 0.7), (0.5, 0.5, 0.7), (0.5, 0.9, 0.7)],
        ]
        glyph = {
            "id": "g_cross", "x": 100.0, "y": 200.0, "w": 40.0, "h": 44.0,
            "kind": "math_symbol", "symbol_id": "x", "eq_id": "e1",
            "ast_role": "base", "block_kind": "display_math", "font_size_px": 50.0,
            "angle": 0.0, "shear": 0.0, "scale": 1.0,
        }
        strokes = fit_strokes(paths, glyph, "math_symbols", Random(7), sample=True, math_warp=True)
        p_horiz = strokes[0]["points"][1]
        p_vert = strokes[1]["points"][1]
        self.assertAlmostEqual(p_horiz[0], p_vert[0], places=6)
        self.assertAlmostEqual(p_horiz[1], p_vert[1], places=6)

        # 2. Fraction bar angle distribution tilts upward-right (negative angle in screen y-down coords).
        rng = Random(42)
        angles = [sample_fraction_angle(rng, 180.0, 1.0) for _ in range(300)]
        self.assertTrue(-2.5 < float(np.median(angles)) < -0.7, float(np.median(angles)))
        frac_neg = sum(a < 0 for a in angles) / len(angles)
        self.assertTrue(0.60 < frac_neg < 0.95, frac_neg)

        # 3. Display big_sum is compact & proportional, with crisp clearance to upper/lower limits.
        big_sums = []
        for page in self.doc["pages"]:
            for st in page["structures"]:
                if st.get("type") == "big_sum" and st.get("eq_id"):
                    eq = next((e for e in page["equations"] if e["eq_id"] == st["eq_id"]), None)
                    if eq and eq.get("placement") == "display_spacious":
                        big_sums.append(st)
                        self.assertTrue(42.0 <= st["h"] <= 82.0, (st["id"], st["h"]))
                        for g in page["glyphs"]:
                            if g.get("eq_id") != st["eq_id"]:
                                continue
                            if g.get("limit_owner_id") == st["id"]:
                                if g["ast_role"] == "limit_upper":
                                    self.assertGreaterEqual(st["y"] - (g["y"] + g["h"]), 4.5, (st["id"], g["id"]))
                                elif g["ast_role"] == "limit_lower":
                                    self.assertGreaterEqual(g["y"] - (st["y"] + st["h"]), 4.5, (st["id"], g["id"]))
        self.assertGreaterEqual(len(big_sums), 2)

        # 4. Accent hats sit cleanly above their targets and carry the writer's right-skewed apex.
        hat_apex_rel = []
        for page, planned_page in zip(self.doc["pages"], self.plans):
            by_id = {g["id"]: g for g in page["glyphs"]}
            for st in page["structures"]:
                if st.get("type") == "accent_hat":
                    tgt = by_id[st["target_glyph_id"]]
                    self.assertGreaterEqual(tgt["y"] - (st["y"] + st["h"]), 2.0, (st["id"], tgt["id"]))
            for pst in planned_page["strokes"]:
                if pst.get("source") == "accent_hat":
                    pts = pst["points"]
                    xs = [p[0] for p in pts]
                    min_x, max_x = min(xs), max(xs)
                    apex = min(pts, key=lambda p: p[1])
                    if max_x > min_x:
                        hat_apex_rel.append((apex[0] - min_x) / (max_x - min_x))
        self.assertTrue(hat_apex_rel)
        self.assertGreater(float(np.median(hat_apex_rel)), 0.54, hat_apex_rel)


if __name__ == "__main__":
    unittest.main()
