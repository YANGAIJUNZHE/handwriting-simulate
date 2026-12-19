"""Plan B v14 regression tests."""

import ast
import json
import math
import os
import unittest
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import mean, median, pstdev
from unittest.mock import patch

from src.config import (
    COURSE_ESSAY_MD,
    USER_SAMPLES_DIR,
    PAPER_PHOTOS_DIR,
    PageLayout,
)
from src.inventory import verify_document_coverage, is_hanzi
from src.stage1_layout.stationery_grid import _reflow_prose_block
from src.writing_style import resolve_style
from src.stage2_strokes import StrokePlanner
from src.stage5_compose.blender import blender_stationery

NEW = COURSE_ESSAY_MD.with_name(
    COURSE_ESSAY_MD.stem + "_手写优化版.md"
)
STYLE = resolve_style("planb_v14")


class Polish(unittest.TestCase):

    def test_presets_independent(self):
        old = resolve_style("course_essay")

        self.assertEqual(old.right_margin_overflow_em, 1.30)
        self.assertEqual(STYLE.right_margin_overflow_em, 0)
        self.assertNotEqual(old.name, STYLE.name)
        self.assertTrue(STYLE.strict_inventory)
        self.assertTrue(STYLE.organic_layout)
        self.assertFalse(old.organic_layout)
        self.assertFalse(resolve_style("legacy").organic_layout)
        self.assertTrue(STYLE.line_end_squeeze)
        self.assertFalse(old.line_end_squeeze)
        self.assertFalse(resolve_style("legacy").line_end_squeeze)

    @unittest.skipUnless(
        NEW.exists()
        and COURSE_ESSAY_MD.exists()
        and (USER_SAMPLES_DIR / "casia_hanzi_strokes.json").exists(),
        "Local manuscript and CASIA stroke bank required",
    )
    def test_text(self):
        source = NEW.read_text(encoding="utf-8")
        db = json.loads(
            (USER_SAMPLES_DIR / "casia_hanzi_strokes.json")
            .read_text(encoding="utf-8")
        )

        self.assertEqual(len(db), 384)

        chars = list(filter(is_hanzi, source))
        self.assertEqual(len(chars), 583)
        self.assertEqual(len(set(chars)), 200)
        self.assertFalse(set(chars) - db.keys())

        for ch in set(chars):
            self.assertTrue(
                any(v.get("strokes") for v in db[ch]["variants"]),
                ch,
            )

        original = COURSE_ESSAY_MD.read_text(
            encoding="utf-8-sig"
        ).strip().split("\n\n")

        for data_row in original[23].splitlines()[2:]:
            self.assertIn(data_row, source)
        self.assertIn(original[4], source)
        self.assertIn(original[6], source)
        self.assertIn(original[8], source)
        self.assertIn(original[13], source)
        self.assertIn(original[26], source)

        verify_document_coverage(source)

    @staticmethod
    def rows(seed, dry=False):
        items = [
            (
                "glyphs",
                dict(
                    text="解",
                    kind="hanzi",
                    x=54 * i,
                    y=0,
                    w=48,
                    h=48,
                    line_id="a",
                    font_size_px=54,
                    baseline_y=48,
                    advance=54,
                ),
            )
            for i in range(256)
        ]

        return _reflow_prose_block(
            items,
            "b3",
            "paragraph",
            [296, 0, 2164, 3508],
            122,
            1,
            style=STYLE,
            layout_rng=Random(42),
            page_left_bias=seed,
            mutate=not dry,
        )

    def test_flow(self):
        data = self.rows(4)

        self.assertEqual(data, self.rows(4))
        self.assertNotEqual(data, self.rows(-1))
        self.assertEqual(len(data), len(self.rows(4, True)))

        starts = []

        for index, (line, _) in enumerate(data):
            first = line[0][1]

            if index == 0:
                self.assertGreaterEqual(first["indent_em"], 1.45)
                self.assertLessEqual(first["indent_em"], 2.35)
            else:
                self.assertEqual(first["indent_em"], 0)

            self.assertAlmostEqual(
                first["x"], first["line_left_bound"]
            )

            self.assertLessEqual(
                max(o["x"] + o["w"] for _, o in line),
                2164,
            )

            starts.append(first["return_em"])

        self.assertGreater(max(starts) - min(starts), .12)

    def test_elastic_budget_preserves_start(self):
        from src.stage1_layout.line_fitting import line_elastic_budget

        budget = line_elastic_budget(
            [],
            [],
            [],
            108,
            30,
            54,
            1,
            is_first_para_line=True,
            lock_start=True,
        )

        self.assertEqual(budget["indent"], 0)
        self.assertEqual(budget["total"], 0)

    @patch.dict(os.environ, HANDWRITING_PLANB="1")
    def test_structure(self):
        page = dict(
            page_index=0,
            width_px=2480,
            height_px=3508,
            glyphs=[],
            structures=[
                dict(type="frac_bar", x=10, y=50, w=80, h=2)
            ],
        )

        plan = StrokePlanner(style=STYLE).plan_page(page)
        path = plan["strokes"][0]

        self.assertAlmostEqual(
            path["width_scale"], 1.15 * .91
        )
        self.assertEqual(path["pressure_gain"], .90)

    @patch.dict(os.environ, HANDWRITING_PLANB="0")
    def test_planb_required(self):
        with self.assertRaisesRegex(ValueError, "HANDWRITING_PLANB"):
            StrokePlanner(style=STYLE)

    def test_independent_paper_shapes(self):
        # Extract the pure geometry function without importing bpy.
        script = (
            Path(__file__).resolve().parents[1]
            / "src/stage5_compose/cycles_scene.py"
        )

        tree = ast.parse(script.read_text(encoding="utf-8"))

        fn = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "curl"
        )

        env = {
            "exp": math.exp,
            "sin": math.sin,
            "cos": math.cos,
        }

        exec(
            compile(
                ast.Module(body=[fn], type_ignores=[]),
                str(script),
                "exec",
            ),
            env,
        )

        curl = env["curl"]
        corners = [(0, 0), (1, 0), (0, 1), (1, 1)]
        dominant = []

        for k in range(3):
            values = [
                curl(u, v, k, .4, 4.5)
                for u, v in corners
            ]
            dominant.append(values.index(max(values)))

            heights = [
                curl(i / 30, j / 40, k, .4, 4.5)
                for i in range(31)
                for j in range(41)
            ]

            self.assertGreaterEqual(min(heights), .015)
            self.assertLess(max(heights), 9)

        self.assertEqual(dominant, [1, 2, 3])

    @unittest.skipUnless(
        NEW.exists()
        and PAPER_PHOTOS_DIR.exists()
        and any(PAPER_PHOTOS_DIR.glob("*.jpg"))
        and (USER_SAMPLES_DIR / "casia_hanzi_strokes.json").exists()
        and (USER_SAMPLES_DIR / "math_symbols.json").exists(),
        "Local manuscript, stationery photo, and Plan B sample banks required",
    )
    @patch.dict(os.environ, HANDWRITING_PLANB="1")
    def test_document(self):
        from src.stage1_layout.extractor import extract_layout
        from src.stage3_perturb import perturb_layout

        geo = blender_stationery(PAPER_PHOTOS_DIR)[1]

        doc = extract_layout(
            NEW,
            layout=PageLayout(ruled_paper=True),
            stationery=geo,
            style=STYLE,
            seed=42,
        )

        pages = perturb_layout(
            doc, seed=42, style=STYLE
        )["pages"]

        self.assertEqual(len(pages), 3)
        self.check_line_ends(pages)
        self.check_organic_layout(pages)

        planner = StrokePlanner(seed=42, style=STYLE)

        for page in pages:
            plan = planner.plan_page(page)
            stats = plan["coverage_stats"]
            self.check_rule_contact(page, plan)

            self.assertEqual(
                sum(
                    stats[k]
                    for k in (
                        "sdt",
                        "font_fallback",
                        "builtin_math",
                        "hanzi_override",
                    )
                ),
                0,
            )

            self.assertGreater(stats["casia"], 0)
            self.assertFalse(plan["fallback_glyphs"])

        # Verify single-row handwritten table layout (no header wrap, 5 ruled rows, inside cells).
        self.assertTrue(STYLE.table_natural_wander)
        self.assertTrue(STYLE.table_tuned_math)
        self.assertGreater(STYLE.table_handwritten_scale, 1.1)
        tuned_path = USER_SAMPLES_DIR / "math_symbols_table_tuned.json"
        if tuned_path.exists():
            tuned_db = json.loads(tuned_path.read_text(encoding="utf-8"))
            for ch in "0123456789×Hilbertn":
                self.assertGreaterEqual(len(tuned_db.get(ch, [])), 4, ch)
        table_glyphs = [g for g in pages[1]["glyphs"] if g["block_kind"] == "table_cell"]
        header_glyphs = [g for g in table_glyphs if g["cell"]["row"] == 0]
        self.assertEqual(len({g["stationery_row"] for g in header_glyphs}), 1)
        self.assertEqual(len({round(g["cell"]["left"]) for g in header_glyphs}), 6)
        self.assertEqual(len({g["stationery_row"] for g in table_glyphs}), 5)
        self.check_table_rows(table_glyphs)

        # Verify curated neat title bank and steadier title writing rhythm.
        self.assertTrue(STYLE.neat_title_hanzi)
        title_path = USER_SAMPLES_DIR / "casia_title_hanzi_strokes.json"
        if title_path.exists():
            title_db = json.loads(title_path.read_text(encoding="utf-8"))
            title_glyphs = [
                g for g in pages[0]["glyphs"]
                if g["block_kind"] == "title" and g["kind"] == "hanzi"
            ]
            self.assertGreaterEqual(len(title_glyphs), 10)
            for g in title_glyphs:
                self.assertIn(g["symbol_id"], title_db)
                self.assertGreaterEqual(len(title_db[g["symbol_id"]]["variants"]), 2)
                self.assertLessEqual(abs(g["angle"]), 1.2)
                self.assertGreaterEqual(g["scale"], 0.97)
                self.assertLessEqual(g["scale"], 1.035)

    def check_organic_layout(self, pages):
        rows = defaultdict(set)
        starts = {}
        displays = []
        for page in pages:
            left, top, right, bottom = page["stationery_bounds"]
            for g in page["glyphs"] + page["structures"]:
                if g.get("block_kind") == "page_number":
                    continue
                self.assertGreaterEqual(g["x"], left - .01)
                self.assertLessEqual(g["x"] + g["w"], right + .01)
                self.assertGreaterEqual(g["y"], top - .01)
                self.assertLessEqual(g["y"] + g["h"], bottom + .01)
                if "ast_role" in g:
                    rows[g["block_id"]].add((page["page_index"], g["stationery_row"]))
                if "return_em" in g:
                    starts.setdefault(g["line_id"], g)
            displays.extend(eq for eq in page["equations"] if eq.get("display"))

        self.assertEqual(rows["b14"], {(0, 20), (0, 21)})
        self.assertEqual(rows["b15"], {(1, 0)})
        indents = [g["indent_em"] for g in starts.values() if g["indent_em"]]
        self.assertGreater(max(indents) - min(indents), .75)
        returns = [g["x"] for g in starts.values() if not g["indent_em"]]
        self.assertGreater(pstdev(returns), 14)
        angles = [eq["line_tilt_deg"] for eq in displays]
        self.assertLess(min(angles), -.5)
        self.assertGreater(max(angles), .5)
        self.assertTrue(all(.35 <= abs(a) <= 1.2 for a in angles))
        anchors = [(eq["x"] - left) / 54 for eq in displays]
        self.assertTrue(any(1.2 <= a <= 2.2 for a in anchors))
        self.assertTrue(any(3.5 <= a <= 5.5 for a in anchors))

    def check_rule_contact(self, page, plan):
        from src.stage3_perturb.perturber import _rule_y

        # The reference table measures individual pen paths. For body
        # baselines use the lowest pen centre of each complete Hanzi.
        paths = defaultdict(list)
        for stroke in plan["strokes"]:
            if stroke.get("glyph_id") and stroke["points"]:
                paths[stroke["glyph_id"]].append(stroke["points"])
        clearances = defaultdict(list)
        for g in page["glyphs"]:
            if "cell" in g:
                group = g["cell"]["row"]
            elif "caption_center_x" in g:
                group = "caption"
            elif "return_em" in g and g["kind"] == "hanzi":
                group = "body"
            else:
                continue
            profile = page["stationery_profiles"][g["stationery_row"]]
            gaps = [min(_rule_y(profile, x) - y for x, y, *_ in path) for path in paths[g["id"]]]
            clearances[group].extend([min(gaps)] if group == "body" else gaps)

        if 0 in clearances:
            pitch = median(b - a for a, b in zip(page["rule_lines_y"], page["rule_lines_y"][1:]))
            for key in ("caption", 0, 1):
                gaps = clearances[key]
                self.assertTrue(.28 <= mean(d <= .05 * pitch for d in gaps) <= .5)
                self.assertTrue(.05 <= mean(d <= 0 for d in gaps) <= .16)
                self.assertGreater(min(gaps), -3.5)
            self.assertLess(median(clearances[0]), .12 * pitch)
        body = clearances["body"]
        self.assertTrue(3 < median(body) < 10)
        self.assertTrue(-3.5 < min(body) < 0)
        self.assertGreater(max(body), 12)

    def check_table_rows(self, glyphs):
        # The guides identify columns. The actual row envelopes must be disjoint.
        cells = defaultdict(lambda: defaultdict(list))
        for g in glyphs:
            cells[g["cell"]["row"]][g["cell"]["left"]].append(g)
        centres = defaultdict(list)
        gaps = defaultdict(list)
        widths = defaultdict(list)
        for row, columns in cells.items():
            self.assertEqual(len(columns), 6)
            for col, (_, members) in enumerate(sorted(columns.items())):
                x0 = min(g["x"] for g in members)
                x1 = max(g["x"] + g["w"] for g in members)
                centres[col].append((x0 + x1) / 2)
                if row:
                    widths[col].append(x1 - x0)
                if col:
                    self.assertGreater(x0 - previous_end, 12)
                    gaps[col].append(x0 - previous_end)
                previous_end = x1
        for xs in centres.values():
            self.assertGreater(max(xs) - min(xs), 35)
        self.assertLess(mean(gaps[4] + gaps[5]), .7 * mean(gaps[1] + gaps[2]))
        self.assertLess(mean(widths[4] + widths[5]), .9 * mean(widths[1] + widths[2]))

    def test_math_breaks_preserve_clusters(self):
        from src.stage1_layout.stationery_grid import _math_breaks

        # A fraction containing a plus, followed by a relation and a
        # parenthesized difference with a signed exponent.
        members = []
        for i, ch in enumerate("a+bc=(x−y)−1"):
            g = dict(id=str(i), x=10*i, w=8, text=ch, ast_role="base")
            if i >= 10:
                g.update(ast_role="superscript", script_base_id="9")
            members.append(("glyphs", g))
        members.append(("structures", dict(
            type="frac_bar", x=0, w=38, num_glyph_ids=["0", "1", "2"], den_glyph_ids=["3"],
        )))
        pieces = _math_breaks(dict(members=members, kind="eq"), 1)
        self.assertEqual(
            ["".join(o["text"] for k, o in p["members"] if k == "glyphs") for p in pieces],
            ["a+bc=", "(x−y)−1"],
        )

    def check_line_ends(self, pages):
        from tests.test_v8_layout_and_safety import _boxes_overlap

        blocks = defaultdict(dict)
        for page in pages:
            for a, b in combinations(page["glyphs"] + page["structures"], 2):
                self.assertFalse(_boxes_overlap(a, b), (a["id"], b["id"]))
            ids = {g["id"]: g for g in page["glyphs"] + page["structures"] if "id" in g}
            for g in page["glyphs"]:
                if "return_em" not in g:
                    continue
                blocks[g["block_id"]].setdefault(g["line_id"], []).append(g)
                if g.get("script_base_id"):
                    base = ids[g["script_base_id"]]
                    self.assertEqual((base["line_id"], base["eq_id"]), (g["line_id"], g["eq_id"]))
                if "end_scale" in g:
                    self.assertGreaterEqual(g["end_scale"], .82 - 1e-6)
                    self.assertLessEqual(g["w"], g["original"]["w"] + .01)
            for eq in page["equations"]:
                if "end_scale" in eq:
                    self.assertLessEqual(eq["w"], eq["original"]["w"] + .01)

        # Count continuations across page boundaries. Reflow can remove whole rows.
        right = pages[0]["stationery_bounds"][2]
        gaps = [right - max(g["x"] + g["w"] for g in line)
                for lines in blocks.values() for line in list(lines.values())[:-1]]
        self.assertGreaterEqual(len(gaps), 15)
        self.assertLess(max(gaps), 1.5 * 54)
        self.assertLess(sum(gaps) / len(gaps), .8 * 54)

        lines = [line for block in blocks.values() for line in block.values()]
        text = ["".join(g["text"] for g in line) for line in lines]
        for suffix in ("‖AB‖≤‖A‖‖B‖。", "IEEE-754float64，"):
            line = next(line for line, s in zip(lines, text) if s.endswith(suffix))
            tail = line[-6:]
            scales = [g["end_scale"] for g in tail]
            self.assertTrue(all(a > b for a, b in zip(scales, scales[1:])))
            self.assertLess(scales[-1], .95)
            self.assertNotIn("end_scale", line[0])
        split = next(i for i, s in enumerate(text) if s.endswith("得δx="))
        self.assertTrue(text[split + 1].startswith("A−1(δb−δAx−δAδx)"))


if __name__ == "__main__":
    unittest.main()
