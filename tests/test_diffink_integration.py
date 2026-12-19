"""Tests for DiffInk continuous prose-run extraction, pressure recovery, fitting, and planner integration."""

import json
from pathlib import Path
from random import Random
import tempfile
import unittest

from src.stage1_layout.prose_runs import export_document_prose_runs, extract_prose_runs
from src.stage2_strokes.diffink_track import diffink_run_strokes, fit_prose_run_strokes
from src.stage2_strokes.planner import StrokePlanner
from src.stage2_strokes.pressure_recovery import decode_diffink_5d, recover_stroke_pressure
from src.stage4_ink.rasterizer import rasterize_page


def _glyph(gid, text, *, line_id=0, x=100.0, y=100.0, w=48.0, h=50.0, kind="hanzi",
           block_kind="paragraph", eq_id=None):
    return {
        "id": gid,
        "text": text,
        "symbol_id": text,
        "kind": kind,
        "block_kind": block_kind,
        "eq_id": eq_id,
        "ast_role": "base" if eq_id else "none",
        "line_id": line_id,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "baseline_y": y + h - 4.0,
        "font_size_px": 54.0,
    }


class DiffInkIntegrationTests(unittest.TestCase):
    def test_prose_runs_respect_line_math_and_punct_boundaries(self):
        page = {
            "page_index": 0,
            "glyphs": [
                _glyph("g0", "设", line_id=0, x=100),
                _glyph("g1", "矩", line_id=0, x=155),
                _glyph("g2", "阵", line_id=0, x=210),
                _glyph("m0", "A", line_id=0, x=270, kind="latin", eq_id="eq1"),
                _glyph("g3", "非", line_id=0, x=320),
                _glyph("g4", "奇", line_id=0, x=375),
                _glyph("g5", "异", line_id=0, x=430),
                _glyph("p0", "，", line_id=0, x=485, kind="punctuation"),
                _glyph("g6", "则", line_id=0, x=540),  # single char -> below min_len=2
                _glyph("g7", "条", line_id=1, x=100),
                _glyph("g8", "件", line_id=1, x=155),
                _glyph("g9", "数", line_id=1, x=210),
            ],
        }
        runs = extract_prose_runs(page, min_len=2, max_len=24)
        self.assertEqual([r["text"] for r in runs], ["设矩阵", "非奇异", "条件数"])
        self.assertEqual(runs[0]["glyph_ids"], ["g0", "g1", "g2"])
        self.assertEqual(runs[1]["glyph_ids"], ["g3", "g4", "g5"])
        self.assertEqual(runs[2]["line_id"], 1)

        manifest = export_document_prose_runs({"style": "course_essay", "pages": [page]})
        self.assertEqual(manifest["run_count"], 3)
        self.assertEqual(manifest["unique_text_count"], 3)

    def test_decode_5d_and_curvature_pressure_recovery(self):
        # Two strokes encoded in DiffInk 5D format: (x, y, p_down, p_up, p_end)
        seq = [
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [20.0, 0.0, 1.0, 0.0, 0.0],
            [20.0, 20.0, 0.0, 1.0, 0.0],  # sharp 90-deg corner, then pen up
            [35.0, 5.0, 1.0, 0.0, 0.0],
            [60.0, 5.0, 0.0, 1.0, 0.0],
            [60.0, 5.0, 0.0, 0.0, 1.0],   # end of sequence
        ]
        strokes = decode_diffink_5d(seq, is_delta=False)
        self.assertEqual(len(strokes), 2)
        self.assertEqual(len(strokes[0]), 3)
        self.assertEqual(len(strokes[1]), 2)

        pts = recover_stroke_pressure(strokes[0], em=54.0, pressure_bias=0.0)
        self.assertGreater(len(pts), 5)
        pressures = [p[2] for p in pts]
        self.assertTrue(all(0.18 <= p <= 0.96 for p in pressures))
        # Sharp corner near the middle should carry higher pressure than the lifted exit tail.
        self.assertGreater(max(pressures[1:-1]), pressures[-1])

    def test_fit_prose_run_preserves_internal_geometry_and_rejects_bad_aspect(self):
        run = {"run_key": "p0:l0:occ0:设矩阵", "text": "设矩阵", "x": 100.0, "y": 200.0, "w": 160.0, "h": 50.0, "em": 54.0}
        good_strokes = [
            [[0.0, 0.0], [45.0, 10.0], [45.0, 50.0]],
            [[60.0, 5.0], [105.0, 48.0]],
            [[115.0, 2.0], [158.0, 49.0]],
        ]
        fitted = fit_prose_run_strokes(good_strokes, run)
        self.assertEqual(len(fitted), 3)
        self.assertTrue(all(s["source"] == "diffink" for s in fitted))
        xs = [pt[0] for s in fitted for pt in s["points"]]
        ys = [pt[1] for s in fitted for pt in s["points"]]
        self.assertGreaterEqual(min(xs), run["x"] - 1.0)
        self.assertLessEqual(max(xs), run["x"] + run["w"] + 1.0)
        self.assertGreaterEqual(min(ys), run["y"] - 1.0)
        self.assertLessEqual(max(ys), run["y"] + run["h"] + 1.0)

        # Extreme aspect distortion (tiny horizontal span for a 3-char box) must be rejected.
        squished = [[[0.0, 0.0], [5.0, 50.0]], [[6.0, 0.0], [10.0, 50.0]]]
        self.assertEqual(fit_prose_run_strokes(squished, run), [])

    def test_planner_uses_diffink_with_sdt_fallback_and_rasterizes(self):
        page = {
            "page_index": 0,
            "width_px": 800,
            "height_px": 400,
            "rule_lines_y": [],
            "structures": [],
            "glyphs": [
                _glyph("g0", "设", line_id=0, x=80, y=100),
                _glyph("g1", "矩", line_id=0, x=135, y=100),
                _glyph("g2", "阵", line_id=0, x=190, y=100),
                _glyph("p0", "，", line_id=0, x=250, y=100, w=20, h=20, kind="punctuation"),
                _glyph("g3", "非", line_id=0, x=280, y=100),
                _glyph("g4", "奇", line_id=0, x=335, y=100),
            ],
        }
        # Only cache "设矩阵"; "非奇" should fall back cleanly without crashing.
        diffink_cache = {
            "设矩阵": {
                "candidates": [
                    {
                        "strokes": [
                            [[0.0, 0.0], [45.0, 48.0]],
                            [[55.0, 4.0], [105.0, 46.0]],
                            [[112.0, 2.0], [156.0, 49.0]],
                        ]
                    }
                ]
            }
        }
        sdt_cache = {
            "非": [[[[0.2, 0.1, 0.7], [0.2, 0.9, 0.7]], [[0.7, 0.1, 0.7], [0.7, 0.9, 0.7]]]],
            "奇": [[[[0.2, 0.3, 0.7], [0.8, 0.3, 0.7]], [[0.5, 0.1, 0.7], [0.5, 0.9, 0.7]]]],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "diffink_prose_strokes.json").write_text(json.dumps(diffink_cache, ensure_ascii=False), encoding="utf-8")
            (root / "hanzi_strokes.json").write_text(json.dumps(sdt_cache, ensure_ascii=False), encoding="utf-8")
            planner = StrokePlanner(samples_dir=root, seed=42)
            plan = planner.plan_page(page)
            self.assertEqual(plan["coverage_stats"]["diffink"], 3)
            self.assertEqual(plan["coverage_stats"]["sdt"], 2)
            self.assertTrue(any(s["source"] == "diffink" for s in plan["strokes"]))

            layers = rasterize_page(plan, seed=42)
            alpha = layers.albedo.getchannel("A")
            self.assertGreater(alpha.getbbox()[2], 80)

    def test_colab_diffink_notebook_syntax(self):
        nb_path = Path("colab/diffink_prose_generator.ipynb")
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        for i, cell in enumerate(code_cells):
            lines = [ln for ln in cell["source"] if not ln.lstrip().startswith(("!", "%"))]
            compile("".join(lines), f"diffink_cell_{i}", "exec")


if __name__ == "__main__":
    unittest.main()
