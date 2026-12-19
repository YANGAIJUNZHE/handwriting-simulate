"""JSON-ready page plans. A plan counts characters separately from structures."""

from collections import Counter
from pathlib import Path
from random import Random
from typing import TypedDict

from ..config import USER_SAMPLES_DIR
from ..stage3_perturb.learned_rhythm import enabled as planb_enabled
# CASIA_PLANB_PLANNER
from ..stage1_layout.prose_runs import extract_prose_runs
from ..storage import read_json
from ..writing_style import LEGACY_STYLE, resolve_style
from .diffink_track import diffink_run_strokes
from .figure_drawer import draw_figure
from .hanzi_track import hanzi_strokes
from .math_track import math_strokes
from .procedural_structures import draw_structure


class PageStrokePlan(TypedDict):
    page_index: int
    width_px: int
    height_px: int
    rule_lines_y: list[float]
    strokes: list[dict]
    fallback_glyphs: list[dict]
    coverage_stats: dict


class StrokePlanner:
    def __init__(self, samples_dir=USER_SAMPLES_DIR, seed=0, style=LEGACY_STYLE):
        root = Path(samples_dir)
        self.overrides = read_json(root / "hanzi_override.json", default={})
        self.sdt = read_json(root / "hanzi_strokes.json", default={})
        self.math = read_json(root / "math_symbols.json", default={})
        self.structures_samples = read_json(root / "math_structures.json", default={})
        self.planb = planb_enabled()
        self.casia = (
            read_json(root / "casia_hanzi_strokes.json", default={})
            if self.planb else {}
        )
        self.diffink = (
            {} if self.planb else
            read_json(root / "diffink_prose_strokes.json", default={})
        )
        self.seed = seed
        self.style = resolve_style(style)
        if self.style.table_tuned_math:
            tuned_math = read_json(root / "math_symbols_table_tuned.json", default=None)
            if isinstance(tuned_math, dict) and tuned_math:
                self.math = {**self.math, **tuned_math}
        self.casia_title = (
            read_json(root / "casia_title_hanzi_strokes.json", default={})
            if self.planb and self.style.neat_title_hanzi else {}
        )
        if self.style.name == "planb_v14" and not self.planb:
            raise ValueError("Set HANDWRITING_PLANB=1")
        self.recent = {}
        self.next_index = 0

    def plan_page(self, page) -> PageStrokePlan:
        # Share memory only across consecutive pages of the same document.
        if page["page_index"] != self.next_index:
            self.recent.clear()
        self.next_index = page["page_index"] + 1
        rng = Random(f"{self.seed}:{page['page_index']}")
        strokes, fallback = [], []
        counts = dict.fromkeys(("hanzi_override", "math_symbols", "sdt", "builtin_math", "font_fallback"), 0)

        if self.planb:
            counts["casia"] = 0

        diffink_by_first_id = {}
        diffink_handled_ids = set()
        if self.diffink:
            for run in extract_prose_runs(page):
                source, run_paths = diffink_run_strokes(run, self.diffink, rng, recent=self.recent)
                if source == "diffink" and run_paths:
                    gids = run["glyph_ids"]
                    diffink_by_first_id[gids[0]] = (len(gids), run_paths)
                    diffink_handled_ids.update(gids)
            if diffink_handled_ids:
                counts["diffink"] = 0

        def resolve(glyph):
            if glyph["kind"] == "hanzi":
                return hanzi_strokes(
                    glyph, self.overrides, self.sdt, rng, self.recent,
                    style=self.style, seed=self.seed, casia=self.casia,
                    casia_title=self.casia_title,
                )
            return math_strokes(glyph, self.math, rng, self.recent,
                                style=self.style, seed=self.seed)

        # Draw figures at their position in the reading order. Their labels
        # participate in variant selection before the following caption.
        structures, labels = Counter(), Counter()
        figures = iter(item for item in page["structures"] if item["type"] == "figure_box")
        figure = next(figures, None)
        for glyph in page["glyphs"]:
            while figure and figure["y"] + figure["h"] <= glyph["y"]:
                strokes.extend(draw_figure(figure, rng, resolve, labels, style=self.style))
                figure = next(figures, None)
            gid = glyph.get("id")
            if gid in diffink_handled_ids:
                if gid in diffink_by_first_id:
                    run_len, run_paths = diffink_by_first_id[gid]
                    counts["diffink"] += run_len
                    strokes.extend(run_paths)
                continue
            source, paths = resolve(glyph)
            if self.style.name == "planb_v14":
                if glyph["kind"] == "hanzi" and source != "casia":
                    raise ValueError(
                        f"V14 requires CASIA for {glyph['text']!r}, got {source}"
                    )

                if (
                    self.style.neat_title_hanzi
                    and glyph["kind"] == "hanzi"
                    and glyph["block_kind"] == "title"
                ):
                    for path in paths:
                        path["pressure_gain"] = 1.035

                if (
                    source == "math_symbols"
                    and glyph.get("eq_id")
                    and glyph["block_kind"] != "table_cell"
                ):
                    body = glyph["ast_role"] in (
                        "base", "hat_target", "none"
                    )

                    for path in paths:
                        if body and path["width_scale"] > 1:
                            if glyph["symbol_id"] in "-−=‖":
                                path["width_scale"] *= .925
                            else:
                                path["width_scale"] *= .95

                        path["pressure_gain"] = .92 if body else .88

            counts[source] += 1
            if paths:
                strokes.extend(paths)
            else:
                fallback.append({**glyph, "char": glyph["text"], "angle": glyph.get("angle", 0),
                                 "scale": glyph.get("scale", 1), "shear": glyph.get("shear", 0),
                                 "font_hint": "STKAITI.TTF", "color": "ink"})

        while figure:
            strokes.extend(draw_figure(figure, rng, resolve, labels, style=self.style))
            figure = next(figures, None)
        for item in page["structures"]:
            kind = item["type"]
            if kind != "figure_box":
                paths = draw_structure(
                    item, rng, self.structures_samples, self.recent,
                    math_samples=self.math,
                )

                if self.style.name == "planb_v14" and kind in {
                    "frac_bar", "delim", "big_sum",
                    "big_int", "accent_hat",
                }:
                    for path in paths:
                        path["width_scale"] *= (
                            .91 if kind == "frac_bar" else .955
                        )
                        path["pressure_gain"] = .90

                strokes.extend(paths)
            structures[kind] += 1

        # Flat counters allow the CLI to sum pages directly. The figure_*
        # counters are a subset of the source totals, not additional glyphs.
        for source, count in labels.items():
            counts[source] = counts.get(source, 0) + count
        stats = {**counts, "total_glyphs": len(page["glyphs"]) + sum(labels.values()),
                 "user_samples": counts["hanzi_override"] + counts["math_symbols"],
                 "structures": dict(structures)}
        if labels:
            stats["figure_glyphs"] = sum(labels.values())
            for source in ("hanzi_override", "sdt", "math_symbols", "builtin_math", "builtin_label"):
                stats["figure_" + source] = labels[source]
            if self.planb:
                stats["figure_casia"] = labels["casia"]
        if self.style.strict_inventory:
            if (fallback or counts["builtin_math"] > 0 or labels.get("builtin_math", 0) > 0
                    or labels.get("builtin_label", 0) > 0):
                raise ValueError(
                    f"Strict inventory mode forbids fallbacks on page {page['page_index'] + 1}: "
                    f"fallback={len(fallback)}, builtin_math={counts['builtin_math']}, labels={dict(labels)}"
                )
        return PageStrokePlan(page_index=page["page_index"], width_px=page["width_px"],
                              height_px=page["height_px"], rule_lines_y=page.get("rule_lines_y", []),
                              strokes=strokes, fallback_glyphs=fallback, coverage_stats=stats)


def build_stroke_plans(layout_ast, *, samples_dir=USER_SAMPLES_DIR, seed=0, style=None):
    """Consume the output of extract_layout or perturb_layout, in page order."""
    resolved = resolve_style(style if style is not None else layout_ast.get("style"))
    planner = StrokePlanner(samples_dir, seed, style=resolved)
    return [planner.plan_page(page) for page in layout_ast["pages"]]
