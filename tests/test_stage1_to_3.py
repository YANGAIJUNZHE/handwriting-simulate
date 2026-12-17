"""Integration tests with real Edge, local KaTeX, the paper and isolated samples."""

from collections import Counter, defaultdict
from copy import deepcopy
import json
from math import log10
from pathlib import Path
from random import Random
import re
from statistics import mean
import string
import tempfile
import unittest

from src.config import INVENTORY_PATH, PAPER_MD, PageLayout
from src.inventory import APPENDIX, MARKUP_SPANS, build_inventory, math_glyphs
from src.stage1_layout.extractor import extract_layout
from src.stage2_strokes import StrokePlanner, build_stroke_plans
from src.stage2_strokes.builtin_math_strokes import builtin_strokes
from src.stage2_strokes.figure_drawer import draw_figure
from src.stage3_perturb import perturb_layout
from src.storage import read_json, write_json


def all_items(doc, key):
    return [obj for page in doc["pages"] for obj in page[key]]


def overlap(a, b):
    return all(a[k] < b[k] + b[d] and b[k] < a[k] + a[d] for k, d in (("x", "w"), ("y", "h")))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.saved = cls.root / "ast.json"
        cls.doc = extract_layout(PAPER_MD, output_path=cls.saved)
        cls.changed = perturb_layout(cls.doc, seed=42)
        cls.plans = build_stroke_plans(cls.changed, samples_dir=cls.root, seed=42)

    def check_bounds(self, doc):
        for page in doc["pages"]:
            for item in page["glyphs"] + page["structures"] + page["equations"]:
                for axis, length, limit in (("x", "w", "width_px"), ("y", "h", "height_px")):
                    self.assertGreater(item[length], 0)
                    self.assertGreaterEqual(item[axis], 0)
                    self.assertLessEqual(item[axis] + item[length], page[limit])

    def check_inventory(self, doc, inventory):
        expected = Counter({r["id"]: r["count"] for k in ("hanzi", "math_symbols", "punctuation")
                            for r in inventory[k]})
        actual = Counter(g["symbol_id"] for g in all_items(doc, "glyphs"))
        for item in all_items(doc, "structures"):
            if item["type"] == "delim":
                actual[item["symbol_id"]] += 1
            if item["type"] == "figure_box":
                # Inventory counts Markdown alt text, which isn't visible ink.
                actual.update(item["alt"])
        self.assertEqual(actual, expected)

    def check_clearance(self, doc):
        for page in doc["pages"]:
            ids = {g["id"]: g for g in page["glyphs"]}
            for item in page["structures"]:
                if item["type"] == "frac_bar":
                    for key in item["num_glyph_ids"] + item["den_glyph_ids"]:
                        self.assertFalse(overlap(item, ids[key]), (item, ids[key]))
            # A y sweep also catches a short code line snapping to the same
            # horizontal rule as the preceding code line.
            active = []
            for g in sorted(ids.values(), key=lambda item: item["y"]):
                active = [a for a in active if a["y"] + a["h"] > g["y"]]
                for a in active:
                    if a["line_id"] != g["line_id"]:
                        self.assertFalse(overlap(a, g), (a, g))
                active.append(g)

    def test_real_pages_and_exact_inventory(self):
        self.assertEqual(read_json(self.saved), self.doc)
        self.assertFalse(self.doc["include_appendix"])
        self.assertIn(len(self.doc["pages"]), range(4, 8))
        self.check_inventory(self.doc, read_json(INVENTORY_PATH))
        self.check_bounds(self.doc)
        glyphs = all_items(self.doc, "glyphs")
        ids = [o["id"] for o in glyphs + all_items(self.doc, "structures")]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(glyphs), 3983)
        self.assertEqual({g["kind"] for g in glyphs}, {"hanzi", "math_symbol", "latin", "digit", "punctuation"})
        self.assertEqual({g["block_kind"] for g in glyphs}, {
            "title", "h2", "h3", "paragraph", "list_item", "display_math", "table_cell", "caption", "code"})
        headings = []
        for i, p in enumerate(self.doc["pages"]):
            self.assertEqual((p["page_index"], p["width_px"], p["height_px"]), (i, 2480, 3508))
            self.assertFalse(p["rule_lines_y"])
            self.assertNotIn(p["glyphs"][-1]["block_kind"], ("title", "h2", "h3"))
            headings.extend(g["text"] for g in p["glyphs"] if g["block_kind"] in ("title", "h2", "h3"))
            if any(s["type"] == "figure_box" for s in p["structures"]):
                self.assertIn("图1", "".join(g["text"] for g in p["glyphs"] if g["block_kind"] == "caption"))
            if any(s["type"] == "table_line" for s in p["structures"]):
                rules = [s for s in p["structures"] if s["type"] == "table_line"]
                self.assertEqual([s["edge"] for s in rules], ["top", "header", "bottom"])
                self.assertTrue(all(s["orientation"] == "horizontal" for s in rules))
                cells = [g for g in p["glyphs"] if g["block_kind"] == "table_cell"]
                self.assertEqual(len(cells), 233)
                self.assertIn("κ2‖r‖2‖b‖2", "".join(g["symbol_id"] for g in cells))
        body = APPENDIX.split(PAPER_MD.read_text(encoding="utf-8-sig"), 1)[0]
        expected = "".join(re.findall(r"^#{1,3} (.*)$", body, re.M))
        self.assertEqual("".join(headings), re.sub(r"\s", "", expected))

    def test_no_line_leading_closing_punctuation(self):
        for doc in (self.doc, self.changed):
            for page in doc["pages"]:
                lines = defaultdict(list)
                for g in page["glyphs"]:
                    lines[g["line_id"]].append(g)
                for key, line in lines.items():
                    first = min(line, key=lambda g: g["x"])
                    self.assertNotIn(first["text"], "。，、；：）】》”’！？.,;)",
                                     (page["page_index"] + 1, key, "".join(g["text"] for g in line)))

    def test_inline_math_keeps_entire_punctuation_sequence(self):
        # Leave room for x alone at the end of the first line.
        tails = [ch + "），" for ch in "。，、；：）】》”’！？.,;)"]
        path = self.root / "tails.md"
        path.write_text("\n\n".join("甲"*12 + "$x$" + tail for tail in tails), encoding="utf-8")
        doc = extract_layout(path, layout=PageLayout(width_mm=112))
        blocks = defaultdict(list)
        for g in all_items(doc, "glyphs"):
            blocks[g["block_id"]].append(g)
        self.assertEqual(len(blocks), len(tails))
        for line, tail in zip(blocks.values(), tails):
            self.assertEqual("".join(g["text"] for g in line[12:]), "x" + tail)
            self.assertNotEqual(line[11]["line_id"], line[12]["line_id"])
            self.assertEqual({g["line_id"] for g in line[12:]}, {line[12]["line_id"]}, tail)

    def test_every_equation_and_role_links(self):
        source = APPENDIX.split(PAPER_MD.read_text(encoding="utf-8-sig"), 1)[0]
        formulas = [(m["block"] or m["inline"]).strip() for m in MARKUP_SPANS.finditer(source) if not m["code"]]
        actual = all_items(self.doc, "equations")
        self.assertEqual([e["tex"] for e in actual], formulas)
        self.assertEqual(sum(e["display"] for e in actual), 12)
        counts = Counter(o["type"] for o in all_items(self.doc, "structures"))
        self.assertEqual(counts, dict(frac_bar=26, accent_hat=13, big_sum=3, big_int=1,
                                      delim=8, table_line=3, figure_box=1))
        for page in self.doc["pages"]:
            ids = {g["id"]: g for g in page["glyphs"]}
            for eq in page["equations"]:
                group = [g for g in ids.values() if g["eq_id"] == eq["eq_id"]]
                # The only \left and \right in this paper are parentheses.
                tex = re.sub(r"\\(?:left\(|right\))", "", eq["tex"])
                self.assertEqual("".join(g["symbol_id"] for g in group),
                                 "".join(math_glyphs(tex, Counter())), eq["tex"])
                self.assertEqual({g["line_id"] for g in group}, {eq["line_id"]})
                if eq["tex"] == r"\kappa_2(H_n)":
                    self.assertEqual([g["ast_role"] for g in group],
                                     ["base", "subscript", "base", "base", "subscript", "base"])
                if r"\int_0^1" in tex:
                    self.assertIn(r"\sum_{i=1}^n", tex)
                    limits = [(g["text"], g["ast_role"]) for g in group if g["ast_role"].startswith("limit_")]
                    self.assertEqual(limits, list(zip("01i=1n", ["limit_lower", "limit_upper"] +
                                                      ["limit_lower"]*3 + ["limit_upper"])))
                if r"\mathbb{R}" in tex:
                    self.assertIn("ℝ", [g["text"] for g in group])
            for item in page["structures"]:
                if item["type"] == "frac_bar":
                    num, den = item["num_glyph_ids"], item["den_glyph_ids"]
                    self.assertTrue(num and den and set(num).isdisjoint(den))
                    self.assertTrue(all(ids[k]["eq_id"] == item["eq_id"] for k in num+den))
                    self.assertTrue(all(ids[k]["y"] < item["y"] for k in num))
                    self.assertTrue(all(ids[k]["y"] > item["y"] for k in den))
                if item["type"] == "accent_hat":
                    g = ids[item["target_glyph_id"]]
                    self.assertEqual((g["text"], g["ast_role"], g["eq_id"]), ("x", "hat_target", item["eq_id"]))
                    self.assertLess(item["y"], g["y"])

    def test_reproducible_perturbation_and_script_clearance(self):
        self.assertEqual(self.changed, perturb_layout(self.doc, seed=42))
        self.assertNotEqual(self.changed, perturb_layout(self.doc, seed=43))
        self.check_bounds(self.changed)
        self.check_clearance(self.changed)
        self.assertEqual(self.doc, read_json(self.saved))
        lines = defaultdict(list)
        for before, g in zip(all_items(self.doc, "glyphs"), all_items(self.changed, "glyphs")):
            self.assertEqual(g["original"], {k: before[k] for k in ("x", "y", "w", "h", "baseline_y")})
            self.assertLessEqual(abs(g["angle"]), 2.2)
            lines[g["line_id"]].append(g)
        scripts = []
        for line in lines.values():
            for g in line:
                if g["ast_role"] in ("superscript", "subscript"):
                    scripts.append(g)
                    self.assertLessEqual(1.12, g["h"]/g["original"]["h"])
                    self.assertLessEqual(g["h"]/g["original"]["h"], 1.20)
                    self.assertFalse(any(overlap(g, other) for other in line if other is not g), g)
        self.assertGreater(len(scripts), 200)
        self.assertGreater(mean(g["w"]/g["original"]["w"] for g in scripts), 1.1)
        prose = [g for g in max(lines.values(), key=len) if g["ast_role"] == "none"]
        offsets = [g["baseline_y"] - g["original"]["baseline_y"] for g in prose]
        self.assertGreater(max(offsets)-min(offsets), 2)
        self.assertGreater(mean(abs(g["angle"]) for g in scripts), .6)

    def test_inline_and_table_fraction_clearance(self):
        kinds = set()
        for page in self.changed["pages"]:
            ids = {g["id"]: g for g in page["glyphs"]}
            for bar in page["structures"]:
                if bar["type"] != "frac_bar":
                    continue
                num = [ids[k] for k in bar["num_glyph_ids"]]
                den = [ids[k] for k in bar["den_glyph_ids"]]
                kind = num[0]["block_kind"]
                if kind == "display_math":
                    continue
                kinds.add(kind)
                above = bar["y"] - max(g["y"] + g["h"] for g in num)
                below = min(g["y"] for g in den) - bar["y"] - bar["h"]
                self.assertGreaterEqual(min(above, below), 4.5, bar["eq_id"])
                if kind == "table_cell":
                    borders = [s for s in page["structures"] if s["type"] == "table_line"]
                    self.assertFalse(any(overlap(g, s) for g in num + den for s in borders))
        self.assertTrue({"paragraph", "table_cell"} <= kinds)

    def test_script_anchors_and_right_neighbors(self):
        mach_pages = []
        for page in self.changed["pages"]:
            glyphs = page["glyphs"]
            for g, following in zip(glyphs, glyphs[1:]):
                if g["ast_role"] not in ("superscript", "subscript"):
                    continue
                if g["line_id"] != following["line_id"] or g["script_base_id"] == following.get("script_base_id"):
                    continue
                # Reading order restarts on the left when entering a denominator.
                if following["original"]["x"] <= g["original"]["x"]:
                    continue
                gap = following["x"] - g["x"] - g["w"]
                self.assertGreaterEqual(gap, 3, (g["id"], following["text"]))
                if g["text"] == "h" and following["text"] == "≈":
                    mach_pages.append(page["page_index"] + 1)
                    self.assertGreaterEqual(gap, 8)
        self.assertEqual(mach_pages, [4, 5])

        page = self.changed["pages"][3]
        eq, = [e for e in page["equations"] if r"\int_0^1" in e["tex"]]
        group = [g for g in page["glyphs"] if g["eq_id"] == eq["eq_id"]]
        t = next(g for g in group if g["text"] == "t")
        exponent = [g for g in group if g.get("script_base_id") == t["id"]]
        self.assertEqual("".join(g["symbol_id"] for g in exponent), "i-1")
        self.assertLessEqual(exponent[0]["x"] - t["x"] - t["w"], .05*t["font_size_px"] + 1e-6)
        close, = [s for s in page["structures"] if s["eq_id"] == eq["eq_id"] and s.get("side") == "right"]
        square, = [g for g in group if g.get("script_base_id") == close["id"]]
        self.assertEqual(square["text"], "2")
        self.assertGreaterEqual(close["x"] - exponent[-1]["x"] - exponent[-1]["w"], 3)
        self.assertGreaterEqual(square["x"], close["x"] + close["w"])

    def test_ruled_paper_and_appendix(self):
        doc = extract_layout(include_appendix=True, layout=PageLayout(scale=.5, ruled_paper=True))
        self.check_inventory(doc, build_inventory(True))
        self.assertIn("importnumpyasnp", "".join(g["text"] for g in all_items(doc, "glyphs")))
        changed = perturb_layout(doc, seed=61)
        self.check_bounds(changed)
        self.check_clearance(changed)
        errors = [[], []]
        for i, version in enumerate([doc, changed]):
            for page in version["pages"]:
                self.assertEqual((page["width_px"], page["height_px"]), (1240, 1754))
                rules = page["rule_lines_y"]
                self.assertGreater(len(rules), 25)
                for g in page["glyphs"]:
                    if g["block_kind"] == "paragraph" and g["kind"] == "hanzi":
                        errors[i].append(min(abs(g["baseline_y"] + 3.5 - y) for y in rules))
        self.assertLess(mean(errors[1]), .6*mean(errors[0]))

    def test_extra_structures_and_hidden_nodes(self):
        path = self.root / "formula.md"
        path.write_text(r"""$\phantom{AB}x\|y\lVert z\rVert$

$$
\left\|\frac{a}{b}\right\| \left[\frac{1}{x}\right] \left\{\sqrt{2}\right\}
$$
""", encoding="utf-8")
        doc = extract_layout(path)
        self.assertEqual("".join(g["text"] for g in all_items(doc, "glyphs")), "x‖y‖z‖ab1x2")
        self.assertEqual("".join(s["symbol_id"] for s in all_items(doc, "structures") if s["type"] == "delim"),
                         "‖‖[]{}")
        plan, = build_stroke_plans(perturb_layout(doc), samples_dir=self.root)
        self.assertFalse(plan["fallback_glyphs"])
        self.assertEqual(sum(s["source"] == "sqrt" for s in plan["strokes"]), 1)
        self.assertEqual(sum(s["source"] == "delim" for s in plan["strokes"]), 8)

    def test_full_vector_coverage_and_serialization(self):
        inventory = build_inventory(True)
        symbols = {o["id"] for key in ("math_symbols", "punctuation") for o in inventory[key]}
        for ch in symbols | set(string.ascii_letters + string.digits):
            paths = builtin_strokes(ch)
            self.assertTrue(paths, ch)
            self.assertTrue(all(len(path) >= 2 and all(0 <= min(pt) <= max(pt) <= 1 for pt in path)
                                for path in paths))
        json.dumps(self.plans, allow_nan=False)
        self.assertEqual(len(self.plans), len(self.doc["pages"]))
        for page, plan in zip(self.changed["pages"], self.plans):
            stats = plan["coverage_stats"]
            self.assertEqual(stats["user_samples"] + stats["sdt"], 0)
            figure = any(s["type"] == "figure_box" for s in page["structures"])
            self.assertEqual(stats["total_glyphs"], len(page["glyphs"]) + (57 if figure else 0))
            self.assertEqual(stats["builtin_math"], sum(g["kind"] != "hanzi" for g in page["glyphs"])
                             + (33 if figure else 0))
            self.assertEqual(stats.get("builtin_label", 0), 24 if figure else 0)
            self.assertEqual(stats["font_fallback"], len(plan["fallback_glyphs"]))
            for g in plan["fallback_glyphs"]:
                self.assertEqual(g["kind"], "hanzi")
                self.assertEqual(g["char"], g["text"])
                self.assertTrue({"font_hint", "angle", "scale", "shear", "original"} <= g.keys())
            self.assertEqual(stats["structures"], Counter(s["type"] for s in page["structures"]))
            sources = Counter(st["source"] for st in plan["strokes"])
            for name, n in stats["structures"].items():
                self.assertGreaterEqual(sources[name if name != "figure_box" else "figure_axis"], n)
            for st in plan["strokes"]:
                self.assertIn(st["color"], {"ink", "blue", "red", "gray"})
                self.assertGreater(st["width_scale"], 0)
                self.assertGreaterEqual(len(st["points"]), 2)
                self.assertTrue(all(0 <= x <= page["width_px"] and 0 <= y <= page["height_px"] and 0 <= p <= 1
                                    for x, y, p in st["points"]))

    def test_plot_points_and_labels(self):
        box, = [s for s in all_items(self.doc, "structures") if s["type"] == "figure_box"]
        figure = [s for plan in self.plans for s in plan["strokes"]
                  if s["source"].startswith("figure_") or "figure_label" in s]
        for st in figure:
            self.assertTrue(all(box["x"] <= x <= box["x"]+box["w"] and box["y"] <= y <= box["y"]+box["h"]
                                for x, y, p in st["points"]))
        self.assertFalse(any(s["source"] == "figure_grid" for s in figure))
        self.assertTrue(any("figure_label" in s for s in figure))
        for key in ("axis", "tick", "legend", "arrow"):
            self.assertTrue(any(s["source"] == "figure_"+key for s in figure))
        for name, color, values in [
            ("bound", "gray", [3.40e-3, 1.04e2, 1.08e5, 9.68e7]),
            ("error", "red", [2.41e-3, 6.41e1, 6.19e4, 6.08e7]),
            ("residual", "blue", [7.13e-9, 6.82e-9, 6.71e-9, 5.90e-9]),
        ]:
            markers = [st for st in figure if st["source"] == f"figure_{name}_marker"]
            segments = [st for st in figure if st["source"] == f"figure_{name}"]
            self.assertTrue(all(s["color"] == color for s in markers + segments))
            self.assertEqual(len(markers) % 4, 0)
            self.assertGreater(len(markers), 0)
            self.assertTrue(len(segments) > 3 if name == "bound" else len(segments) == 3)
            for i, (n, value) in enumerate(zip((5, 8, 10, 12), values)):
                step = len(markers)//4
                points = [pt for st in markers[i*step:(i+1)*step] for pt in st["points"]]
                xs, ys, _ = zip(*points)
                x = ((max(xs)+min(xs))/2 - box["x"])*1704/box["w"]
                y = ((max(ys)+min(ys))/2 - box["y"])*1151/box["h"]
                self.assertAlmostEqual(x, 186 + (n-4.4)*1489/8.2, places=2)
                self.assertAlmostEqual(y, 1000 - (log10(value)+10)*970/21, places=2)

    def test_open_legend_labels_and_clearance(self):
        box, = [s for s in all_items(self.doc, "structures") if s["type"] == "figure_box"]
        strokes = draw_figure(dict(box, x=0, y=0, w=1704, h=1151), Random(42))
        sources = Counter(s["source"] for s in strokes)
        self.assertFalse({"figure_grid", "figure_legend_bar", "figure_legend_dot"} & sources.keys())
        self.assertEqual(sources["figure_legend_marker"], 3)
        labels = {}
        for s in strokes:
            if "figure_label" in s:
                labels.setdefault(s["glyph_id"], s["figure_label"])
        text = "".join(labels.values())
        self.assertIn("相对量级(对数坐标)", text)
        self.assertIn("矩阵阶数n", text)
        self.assertTrue(text.endswith("理论上界相对误差相对残差"))
        rows = list(labels)[-12:]
        prev = 0
        for i in range(0, 12, 4):
            points = [pt for s in strokes if s.get("glyph_id") in rows[i:i+4] for pt in s["points"]]
            xs, ys, _ = zip(*points)
            self.assertGreater(min(xs), 390)
            self.assertLess(max(xs), 597)
            self.assertGreater(min(ys), prev + 8)
            self.assertLess(max(ys), 300)
            prev = max(ys)

    def test_sample_selection_and_pressure(self):
        samples = self.root / "mock"
        page = deepcopy(self.changed["pages"][0])
        page["structures"] = []
        page["glyphs"] = [next(g for g in page["glyphs"] if g["symbol_id"] == ch) for ch in "矩阵条A"]
        def variant(pressure):
            return {"strokes": [[[0, .25, pressure, 0], [1, .75, .84, 14]]]}

        write_json(samples / "math_symbols.json", {"A": [variant(.2), variant(.3)]})
        write_json(samples / "hanzi_strokes.json", {"矩": [variant(.4)], "阵": [variant(.5), variant(.6)]})
        write_json(samples / "hanzi_override.json", {"矩": variant(.7)})
        plan = StrokePlanner(samples, seed=7).plan_page(page)
        self.assertEqual(plan, StrokePlanner(samples, seed=7).plan_page(page))
        self.assertEqual([s["source"] for s in plan["strokes"]], ["hanzi_override", "sdt", "math_symbols"])
        self.assertEqual(plan["strokes"][0]["points"][0][2], .7)
        self.assertEqual([g["char"] for g in plan["fallback_glyphs"]], ["条"])
        self.assertEqual(plan["coverage_stats"], dict(user_samples=2, math_symbols=1, hanzi_override=1,
                                                      sdt=1, builtin_math=0, font_fallback=1,
                                                      total_glyphs=4, structures={}))
        variants = [StrokePlanner(samples, seed=i).plan_page(page)["strokes"] for i in range(24)]
        self.assertEqual({v[1]["points"][0][2] for v in variants}, {.5, .6})
        self.assertEqual({v[2]["points"][0][2] for v in variants}, {.2, .3})

    def test_single_tap_and_bare_sdt_paths(self):
        samples = self.root / "taps"
        write_json(samples / "math_symbols.json", {".": [{"strokes": [[[.5, .5, .48, 2]]]}]})
        write_json(samples / "hanzi_strokes.json", {"矩": [[[0, .5], [1, .5]]]})
        page = self.changed["pages"][0]
        selected = [next(g for g in page["glyphs"] if g["symbol_id"] == key) for key in ".矩"]
        plan = StrokePlanner(samples).plan_page({**page, "glyphs": selected, "structures": []})
        dot, horizontal = plan["strokes"]
        self.assertEqual((dot["source"], horizontal["source"]), ("math_symbols", "sdt"))
        self.assertEqual(len(dot["points"]), 2)
        self.assertTrue(all(p == .48 for _, _, p in dot["points"]))
        self.assertFalse(plan["fallback_glyphs"])


if __name__ == "__main__":
    unittest.main()
