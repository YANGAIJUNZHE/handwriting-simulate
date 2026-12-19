"""Deform the layout in page coordinates, before sampling any stroke paths."""

from bisect import bisect_left
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from itertools import groupby
from math import radians, sin, sqrt, tan, tau
from random import Random
from statistics import median

from ..math_style import (
    DEFAULT_MATH_STYLE,
    MathHandStyle,
    clamp,
    make_math_rng,
    sample_fraction_angle,
    sample_math_pose,
)
from ..stage1_layout.math_layout import (
    ensure_delim_outer_clearance,
    equation_axis_y,
    fit_spacious_equation,
    jitter_math_clusters,
    tighten_inline_fraction_vertical,
)
from ..writing_style import LEGACY_STYLE, resolve_style
# CASIA_PLANB_PERTURBER
from .learned_rhythm import create_sampler
from .writing_rhythm import (
    RhythmState,
    new_latin_run,
    sample_hanzi_step,
    sample_latin_glyph,
    wrist_curve,
)

SCRIPTS = {"superscript", "subscript"}
TIGHT_PAIRS = {"Ax", "dx", "dt", "Hn", "κ2", "f(", "(x", "x)"}
OPEN_PUNCT = frozenset("（【《“‘([{")
CLOSE_PUNCT = frozenset("。，、；：）】》”’！？.,;)")


def _center(item):
    return item["x"] + item["w"] / 2


def _shift(item, dx, dy=0):
    item["x"] += dx
    item["y"] += dy
    if "baseline_y" in item:
        item["baseline_y"] += dy


def _fit_page(obj, page):
    x = max(0, min(obj["x"], page["width_px"] - obj["w"]))
    y = max(0, min(obj["y"], page["height_px"] - obj["h"]))
    _shift(obj, x - obj["x"], y - obj["y"])


def _space_scripts(line, parts, unit, *, proportional=False):
    """Fit a whole exponent or index into its free band, sharing any clamp.

    Ink rectangles for italic bases can already overlap a subscript before
    enlargement. Do not consume the last digit's space to grow the first.
    """
    base_gap = .7 * unit
    obstacles = line + [o for o in parts if o.get("type") == "delim"]
    anchors = {o["id"]: o for o in obstacles}
    for (_, role, base_id), group in groupby(
            line, key=lambda g: (g["eq_id"], g["ast_role"], g.get("script_base_id"))):
        if role not in SCRIPTS:
            continue
        run = list(group)
        base = anchors.get(base_id)
        sibling_roles = {"base", "none", "hat_target"}
        if base and base.get("ast_role") in ("numerator", "denominator"):
            sibling_roles.add(base["ast_role"])
        first, last = _center(run[0]), _center(run[-1])
        end = run[-1]["original"]
        left, right = 0, float("inf")
        gap = base_gap
        for o in obstacles:
            if o in run:
                continue
            if o.get("ast_role") in SCRIPTS - {role} and first - o["w"]/2 < _center(o) < last + o["w"]/2:
                for g in run:
                    if role == "superscript":
                        _shift(g, 0, min(0, o["y"] - gap - g["y"] - g["h"]))
                    else:
                        _shift(g, 0, max(0, o["y"] + o["h"] + gap - g["y"]))
            overlaps = any(o["y"] < g["y"] + g["h"] + gap and
                           o["y"] + o["h"] > g["y"] - gap for g in run)
            if _center(o) < first and overlaps:
                left = max(left, o["x"] + o["w"] + gap)
            # A raised exponent can clear a following dash vertically yet
            # extend over it. Preserve some of KaTeX's wider operator spacing.
            sibling = o.get("ast_role") in sibling_roles or o.get("type") == "delim"
            if _center(o) > last and (overlaps or sibling):
                original_gap = o["original"]["x"] - end["x"] - end["w"]
                right = min(right, o["x"] - max(4 * unit, original_gap / 2))
        ink = sum(g["w"] for g in run)
        # First tighten internal script gap before shrinking glyphs.
        avail = max(unit, right - left)
        if len(run) > 1 and ink + (len(run) - 1) * gap > avail:
            gap = max(.35 * unit, (avail - ink) / (len(run) - 1))
        gutter = (len(run) - 1) * gap
        factor = min(1, max(unit, right - left - gutter) / max(1e-6, ink))
        span = factor * ink + gutter
        x = min((first + last - span)/2, right - span)
        if role == "superscript" and base:
            em = base.get("font_size_px", run[0]["font_size_px"])
            x = min(x, base["x"] + base["w"] + .05 * em)
        x = max(left, x)
        h_factor = max(.84, factor) if (proportional and factor < 1) else 1.0
        for g in run:
            g["x"] = x
            g["w"] *= factor
            if h_factor < 1.0:
                cy = g["y"] + g["h"] / 2
                g["h"] *= h_factor
                g["y"] = cy - g["h"] / 2
            x += g["w"] + gap


def _move_branch(bar, side, bars, by_id, dx, dy):
    ids = set(bar[side])
    for glyph_id in ids:
        _shift(by_id[glyph_id], dx, dy)
    for inner in bars:
        if inner is not bar and set(inner["num_glyph_ids"] + inner["den_glyph_ids"]) <= ids:
            _shift(inner, dx, dy)


def _clear_fraction_bars(bars, by_id, clearance):
    """Leave room for the bar's actual sampled upward-right tilt and bow."""
    for bar in sorted(bars, key=lambda b: len(b["num_glyph_ids"]) + len(b["den_glyph_ids"])):
        theta = radians(bar.get("tilt_deg", 0.0))
        bar_cx = bar["x"] + bar["w"] / 2
        bar_cy = bar["y"] + bar["h"] / 2
        extra = bar.get("max_offset_px", 0.0)
        # Keep baseline flat clearance PLUS exact tilted bar clearance at each glyph's x span!
        flat_gap = clearance + bar["w"] * tan(radians(1.2)) / 2
        for side in ("num_glyph_ids", "den_glyph_ids"):
            members = [by_id[k] for k in bar[side] if k in by_id]
            if not members:
                continue
            if side == "num_glyph_ids":
                shift = min(0.0, bar["y"] - flat_gap - max(g["y"] + g["h"] for g in members))
                for g in members:
                    top_at_g = min(
                        bar_cy + (g["x"] - bar_cx) * tan(theta),
                        bar_cy + (g["x"] + g["w"] - bar_cx) * tan(theta),
                    ) - bar["h"] / 2 - extra
                    shift = min(shift, top_at_g - clearance - (g["y"] + g["h"]))
            else:
                shift = max(0.0, bar["y"] + bar["h"] + flat_gap - min(g["y"] for g in members))
                for g in members:
                    bot_at_g = max(
                        bar_cy + (g["x"] - bar_cx) * tan(theta),
                        bar_cy + (g["x"] + g["w"] - bar_cx) * tan(theta),
                    ) + bar["h"] / 2 + extra
                    shift = max(shift, bot_at_g + clearance - g["y"])
            if shift:
                _move_branch(bar, side, bars, by_id, 0, shift)


def _rule_y(profile, x):
    """Interpolate between measured column centres in page pixels."""
    i = bisect_left(profile, x, key=lambda point: point[0])
    if not i:
        return profile[0][1]
    if i == len(profile):
        return profile[-1][1]
    (u, a), (v, b) = profile[i-1], profile[i]
    return a + (b-a)*(x-u)/(v-u)


def _band_over_span(profiles, index, x0, x1, top, bottom, clearance):
    """Check all profile knots across [x0, x1] so curved rules never clip wide objects."""
    def span_xs(prof):
        xs = [x0, (x0 + x1) / 2, x1]
        xs.extend(px for px, _ in prof if x0 < px < x1)
        return xs

    if index > 0:
        upper_p = profiles[index - 1]
        upper = max(_rule_y(upper_p, x) for x in span_xs(upper_p)) + clearance
    else:
        upper = top
    lower_p = profiles[index]
    lower = min(_rule_y(lower_p, x) for x in span_xs(lower_p)) - clearance
    return max(top, upper), min(bottom, lower)


def _fit_group(group, bounds):
    """Fit the whole line coherently, including scripts and bars."""
    left, top, right, bottom = bounds
    x0, y0 = (min(o[k] for o in group) for k in ("x", "y"))
    x1, y1 = (max(o[k]+o[d] for o in group) for k, d in (("x", "w"), ("y", "h")))
    if x1-x0 > right-left:
        ratio = (right-left)/(x1-x0)
        for obj in group:
            obj["x"] = x0 + (obj["x"]-x0)*ratio
            obj["w"] *= ratio
        x1 = x0 + right-left
    dx = max(left-x0, min(0, right-x1))
    dy = max(top-y0, min(0, bottom-y1))
    for obj in group:
        _shift(obj, dx, dy)


PROSE = {"paragraph", "list_item"}
CLAUSE_END = "。，、；：！？,;:!?"


@dataclass
class WritingState:
    """Correlated deviations, in standard units, for one continuous line."""
    size: float = 0
    slant: float = 0
    spacing: float = 0
    baseline_offset: float = 0
    pressure_bias: float = 0

    def step(self, rng, reset=False):
        def evolve(z, rho):
            if reset:
                rho *= .27
            return rho*z + sqrt(1-rho*rho)*rng.gauss(0, 1)

        self.size = evolve(self.size, .72)
        self.slant = evolve(self.slant, .80)
        self.spacing = evolve(self.spacing, .68)
        self.baseline_offset = evolve(self.baseline_offset, .83)
        self.pressure_bias = evolve(self.pressure_bias, .75)


def _prose(g):
    return not g["eq_id"] and g["block_kind"] in PROSE


def _advance_run(run, left, right, unit):
    """Accumulate natural advances, distributing any shortage over the run."""
    gaps = []
    for a, b in zip(run, run[1:]):
        em = a["font_size_px"]
        advance = a.get("advance", em)
        blank = max(0, b.get("origin_x", b["original"]["x"]) -
                    a.get("origin_x", a["original"]["x"]) - advance)
        natural = .48*advance + .52*(a["w"] + .082*em)
        if a["kind"] == "punctuation":
            natural = max(a["w"] + .14*em, .68*advance)
        kern = -.065*em if b["text"] in CLAUSE_END else 0
        if a["text"] in "（“‘" or a["symbol_id"] + b["symbol_id"] in TIGHT_PAIRS:
            kern -= .043*em
        gaps.append(max(1.2*unit, natural - a["w"] + a["spacing"] + kern + blank))

    x = max(left, run[0]["x"])
    ink = sum(g["w"] for g in run)
    slack = sum(gaps)
    x = max(left, x - min(5*unit, max(0, x + ink + slack - right)))
    x = max(left, min(x, right-ink-unit*len(gaps)))
    room = max(0, right - x)
    if ink + slack > room:
        minimum = unit * len(gaps)
        factor = min(1, max(0, room - minimum) / ink)
        if factor <= 0:
            raise ValueError(f"No space for prose on line {run[0]['line_id']}")
        for g in run:
            g["w"] *= factor
        fraction = max(0, room - ink - minimum) / max(.001, slack - minimum)
        gaps = [unit + (gap-unit)*fraction for gap in gaps]
    for g, gap in zip(run, gaps + [0]):
        g["x"] = x
        x += g["w"] + gap


def _advance_prose(line, parts, bounds, unit):
    # Legacy plain-page mode: keep equations fixed, advance prose runs between them.
    blocks = []
    for is_text, members in groupby(line, key=_prose):
        group = list(members)
        if not is_text:
            equations = {g["eq_id"] for g in group if g["eq_id"]}
            group.extend(o for o in parts if o.get("eq_id") in equations and "type" in o)
        blocks.append((is_text, group))
    for i, (is_text, run) in enumerate(blocks):
        if not is_text:
            continue
        left, right = bounds[0], bounds[2]
        if i:
            left = max(left, max(o["x"]+o["w"] for o in blocks[i-1][1]) + 5*unit)
        if i+1 < len(blocks):
            right = min(right, min(o["x"] for o in blocks[i+1][1]) - 5*unit)
        _advance_run(run, left, right, unit)


def _advance_mixed_line(line, parts, bounds, unit, *, rich=False, line_comp=0.0, right_reserve=0.0,
                        squeeze=False):
    """Advance prose glyphs AND inline equations together so no artificial gaps appear."""
    # Group line items in reading order: each prose glyph is a unit, each equation is a rigid unit.
    eq_parts = defaultdict(list)
    for p in parts:
        if p.get("eq_id"):
            eq_parts[p["eq_id"]].append(p)

    units = []
    seen_eq = set()
    for g in line:
        eq_id = g.get("eq_id")
        if eq_id:
            if eq_id in seen_eq:
                continue
            seen_eq.add(eq_id)
            members = [o for o in line if o.get("eq_id") == eq_id] + eq_parts[eq_id]
            vis = [o for o in members if "ast_role" in o or "type" in o]
            x0 = min(o["x"] for o in vis)
            x1 = max(o["x"] + o["w"] for o in vis)
            em = median([o["font_size_px"] for o in vis if "font_size_px" in o] or [50.0 * unit])
            # Script placement and cluster jitter can expand the original fitted box.
            # Constrain the entire equation, including its bars and accents, together.
            eq = next((o for o in members if "tex" in o), None)
            if squeeze and eq and "end_scale" in eq and x1 - x0 > eq["original"]["w"]:
                ratio = eq["original"]["w"] / (x1 - x0)
                for o in vis:
                    o["x"] = x0 + (o["x"] - x0) * ratio
                    o["w"] *= ratio
                x1 = x0 + eq["original"]["w"]
                eq.update(x=x0, w=x1 - x0)
            units.append(dict(is_eq=True, members=members, x0=x0, w=x1 - x0, em=em, spacing=0.0))
        else:
            units.append(dict(is_eq=False, glyph=g, members=[g], x0=g["x"], w=g["w"],
                              em=g["font_size_px"], spacing=g.get("spacing", 0.0)))

    if len(units) <= 1:
        return

    # Compute target gaps and safe floors between consecutive mixed units.
    gaps, floors = [], []
    for a, b in zip(units, units[1:]):
        em = 0.5 * (a["em"] + b["em"])
        if not a["is_eq"] and not b["is_eq"]:
            ag, bg = a["glyph"], b["glyph"]
            a_em = ag["font_size_px"]
            advance = ag.get("advance", a_em)
            blank = 0.25 * a_em if bg.get("space_before") else 0.0
            natural = .44 * advance + .56 * (ag["w"] + (.102 if rich else .078) * a_em)
            if ag["kind"] == "punctuation":
                natural = max(ag["w"] + .14 * a_em, .66 * advance)
            kern = -.062 * a_em if bg["text"] in CLAUSE_END else 0.0
            if ag["text"] in OPEN_PUNCT or ag["symbol_id"] + bg["symbol_id"] in TIGHT_PAIRS:
                kern -= .042 * a_em
            # Natural small pause at Latin <-> Hanzi boundary.
            if (ag["kind"] == "hanzi") != (bg["kind"] == "hanzi") and (
                    ag["kind"] != "punctuation" and bg["kind"] != "punctuation"):
                natural = max(natural, ag["w"] + .155 * a_em)
            min_gap = 0.85 * unit if rich else 1.2 * unit
            gap = max(min_gap, natural - ag["w"] + a["spacing"] + kern + blank)
            gaps.append(gap)
            floors.append(0.85 * unit if rich else 1.1 * unit)
        elif not a["is_eq"] and b["is_eq"]:
            ag = a["glyph"]
            if ag["text"] in OPEN_PUNCT:
                gap = max(3.0 * unit, .085 * em + .30 * a["spacing"])
                floors.append(2.5 * unit)
            else:
                gap = max(5.5 * unit, .175 * em + .45 * a["spacing"])
                floors.append(4.2 * unit)
            gaps.append(gap)
        elif a["is_eq"] and not b["is_eq"]:
            bg = b["glyph"]
            if bg["text"] in CLOSE_PUNCT:
                gap = max(3.0 * unit, .08 * em + .25 * b["spacing"])
                floors.append(2.5 * unit)
            else:
                gap = max(5.5 * unit, .175 * em + .45 * b["spacing"])
                floors.append(4.2 * unit)
            gaps.append(gap)
        else:
            gaps.append(max(6.5 * unit, .21 * em))
            floors.append(4.8 * unit)

    if any("return_em" in o for o in line):
        for i, (a, b) in enumerate(zip(units, units[1:])):
            if a["is_eq"] != b["is_eq"]:
                prose_unit = b if a["is_eq"] else a
                if prose_unit["glyph"]["kind"] == "hanzi":
                    floors[i] = max(floors[i], 5.8 * unit)
                    gaps[i] = max(
                        gaps[i],
                        .16 * (a["em"] + b["em"]) / 2,
                    )

    if squeeze and line_comp:
        # Restore Stage 1's tightened gaps near the edge. The normal advance
        # still uses the full em and would otherwise space narrow letters out.
        for i, (a, b) in enumerate(zip(units, units[1:])):
            if any("end_scale" in o for o in b["members"]):
                end = max(o["original"]["x"] + o["original"]["w"] for o in a["members"])
                start = min(o["original"]["x"] for o in b["members"])
                gaps[i] = max(floors[i], min(gaps[i], start - end))

    left, right = bounds[0], bounds[2]
    x = max(left, units[0]["x0"])
    ink = sum(u["w"] for u in units)
    slack = sum(gaps)
    # Gently pull the line start left up to 5 px before squeezing gaps.
    x = max(left, x - min(5 * unit, max(0, x + ink + slack - right)))
    min_gaps = sum(floors)
    x = max(left, min(x, right - ink - min_gaps))
    room = max(0, right - x)

    # Apply natural ragged-right reserve only from compressible gap slack; never compress glyph widths.
    eff_room = room
    if right_reserve > 0.0 and ink + min_gaps < room:
        compressible = max(0.0, slack - min_gaps)
        used_reserve = min(right_reserve, 0.48 * compressible)
        eff_room = max(ink + min_gaps, room - used_reserve)

    if ink + slack > eff_room:
        if ink + min_gaps <= eff_room:
            if rich:
                # Water-filling reduction: shift all gaps down evenly (clamped at floors) so
                # organic tight-loose spacing rhythm is preserved instead of flattened uniformly.
                target_slack = eff_room - ink
                lo_s, hi_s = 0.0, max((gp - fl for gp, fl in zip(gaps, floors)), default=0.0)
                for _ in range(18):
                    mid_s = 0.5 * (lo_s + hi_s)
                    if sum(max(fl, gp - mid_s) for fl, gp in zip(floors, gaps)) > target_slack:
                        lo_s = mid_s
                    else:
                        hi_s = mid_s
                gaps = [max(fl, gp - hi_s) for fl, gp in zip(floors, gaps)]
            else:
                frac = (eff_room - ink - min_gaps) / max(.001, slack - min_gaps)
                gaps = [fl + (gp - fl) * frac for fl, gp in zip(floors, gaps)]
        else:
            # Compress gaps to floor and gently trim prose glyph widths to stay in bounds.
            gaps = list(floors)
            prose_ink = sum(u["w"] for u in units if not u["is_eq"])
            eq_ink = ink - prose_ink
            if prose_ink > 0:
                factor = max(0.75, (room - min_gaps - eq_ink) / prose_ink)
                if factor < 1.0:
                    for u in units:
                        if not u["is_eq"]:
                            u["glyph"]["w"] *= factor
                            u["w"] *= factor

    cursor = x
    for u, gap in zip(units, gaps + [0.0]):
        dx = cursor - u["x0"]
        if dx:
            for obj in u["members"]:
                _shift(obj, dx, 0.0)
        cursor += u["w"] + gap


def _clear_printed_rules(line, parts, page, index, unit, by_id, *, style=LEGACY_STYLE, prose=True, equations=True):
    """Keep text clear of local printed guides using line-coherent shift & 2-row band protection."""
    profiles = page["stationery_profiles"]
    _, top, _, bottom = page["stationery_bounds"]
    clearance = 4.5 * unit

    if style.organic_layout:
        # Account for nib radius at the physical edges, even on shallow rows.
        top += 3 * unit
        bottom -= 3 * unit

    if prose:
        prose_glyphs = [g for g in line if not g["eq_id"]]
        if prose_glyphs:
            # Shift the whole line coherently whenever the line itself is pressed
            # against a printed bar/rule (e.g. shallow row 0 or row 22), without
            # letting a single low-hook character yank a normal line upward.
            anchor_glyphs = [g for g in prose_glyphs if g["kind"] == "hanzi"] or prose_glyphs
            # Only relax the lower writing rule. The previous row and the
            # stationery bottom (especially the last row) stay protected.
            allow_dip = style.organic_layout and line[0]["block_kind"] in PROSE

            def prose_band(g):
                lo, hi = _band_over_span(profiles, index, g["x"], g["x"] + g["w"], top, bottom, clearance)
                if allow_dip:
                    hi = min(bottom, hi + clearance + 3 * unit)
                return lo, hi

            needed = []
            for g in anchor_glyphs:
                lo, hi = prose_band(g)
                needed.append(max(lo - g["y"], min(0.0, hi - (g["y"] + g["h"]))))
            dy_line = median(needed)
            if dy_line:
                for g in prose_glyphs:
                    _shift(g, 0.0, dy_line)
            # Clamp any individual character still grazing a red rule.
            for g in prose_glyphs:
                lo, hi = prose_band(g)
                rem = max(lo - g["y"], min(0.0, hi - (g["y"] + g["h"])))
                if rem:
                    _shift(g, 0.0, rem)

    if not equations:
        return

    for eq in (p for p in parts if "tex" in p):
        items = [o for o in line + parts if o.get("eq_id") == eq["eq_id"] and o is not eq]
        if not items:
            continue

        rows = eq.get("stationery_rows", [])
        if (style.allow_internal_rule_crossing and eq.get("placement") == "display_spacious"
                and len(rows) == 2 and rows[1] == rows[0] + 1
                and all(g["block_kind"] == "display_math" for g in line if g.get("eq_id") == eq["eq_id"])):
            fit_spacious_equation(eq, items, profiles, rows[0], page["stationery_bounds"], unit)
            continue

        # Spacious 2-row equations: clear each branch/cluster strictly inside its OWN local row band
        # so red-rule tilt across a wide equation never drags left-side denominators downward!
        if eq.get("placement") == "display_spacious" or len(eq.get("stationery_rows", [])) >= 2:
            by_row = defaultdict(list)
            for o in items:
                if o.get("type") in ("delim", "big_int", "big_sum"):
                    continue
                by_row[o.get("stationery_row", index)].append(o)
            eq_bars = [o for o in items if o.get("type") == "frac_bar"]
            bar_sets_eq = [set(b["num_glyph_ids"] + b["den_glyph_ids"]) for b in eq_bars]
            top_bars_eq = [b for b, s in zip(eq_bars, bar_sets_eq) if not any(s < other for other in bar_sets_eq)]
            spacious_clear = 3.6 * unit
            for r_idx, r_objs in by_row.items():
                # Split Row-2 denominators into per-fraction local groups so each hugs its local red rule.
                groups_r = []
                if top_bars_eq and r_idx > eq.get("stationery_row", index):
                    assigned = set()
                    for tb in top_bars_eq:
                        den_ids_tb = set(tb.get("den_glyph_ids", []))
                        sub = [
                            o for o in r_objs
                            if o.get("id") in den_ids_tb
                            or (o.get("type") == "frac_bar" and set(o.get("num_glyph_ids", []) + o.get("den_glyph_ids", [])) <= den_ids_tb)
                            or (o.get("type") == "accent_hat" and o.get("target_glyph_id") in den_ids_tb)
                        ]
                        if sub:
                            groups_r.append(sub)
                            assigned.update(id(o) for o in sub)
                    rem = [o for o in r_objs if id(o) not in assigned]
                    if rem:
                        groups_r.append(rem)
                else:
                    groups_r = [r_objs]

                for grp in groups_r:
                    rx0 = min(o["x"] for o in grp)
                    rx1 = max(o["x"] + o["w"] for o in grp)
                    lo, hi = _band_over_span(profiles, r_idx, rx0, rx1, top, bottom, spacious_clear)
                    low = min(o["y"] for o in grp)
                    high = max(o["y"] + o["h"] for o in grp)
                    if high - low > hi - lo:
                        ratio = max(0.55, (hi - lo - 2.0 * unit) / (high - low))
                        rcx = 0.5 * (rx0 + rx1)
                        rcy = 0.5 * (low + high)
                        tcy = 0.5 * (lo + hi)
                        for o in grp:
                            ocx = o["x"] + o["w"] / 2
                            ocy = o["y"] + o["h"] / 2
                            o["w"] *= ratio
                            o["h"] *= ratio
                            o["x"] = rcx + ratio * (ocx - rcx) - o["w"] / 2
                            o["y"] = tcy + ratio * (ocy - rcy) - o["h"] / 2
                            if "baseline_y" in o:
                                o["baseline_y"] = tcy + ratio * (o["baseline_y"] - rcy)
                                o["font_size_px"] *= ratio
                                o["scale"] *= ratio
                    else:
                        dy = max(lo - low, min(0.0, hi - high))
                        if dy:
                            for o in grp:
                                _shift(o, 0.0, dy)
            # Re-fit tall delimiters to updated branch extents.
            delims = sorted([o for o in items if o.get("type") == "delim"], key=lambda d: d["x"])
            stack = []
            for d in delims:
                if d.get("side") == "left":
                    stack.append(d)
                elif d.get("side") == "right" and stack:
                    ld = stack.pop()
                    inner = [o for o in items if o is not ld and o is not d
                             and o["x"] + o["w"] / 2 > ld["x"] + ld["w"]
                             and o["x"] + o["w"] / 2 < d["x"]]
                    if inner:
                        iy0 = max(top, min(o["y"] for o in inner) - 3.0 * unit)
                        iy1 = min(bottom, max(o["y"] + o["h"] for o in inner) + 3.0 * unit)
                        for dm in (ld, d):
                            dm["y"] = iy0
                            dm["h"] = max(20.0 * unit, iy1 - iy0)
            ensure_delim_outer_clearance(items, unit)
            eq["x"] = min(o["x"] for o in items)
            eq["w"] = max(o["x"] + o["w"] for o in items) - eq["x"]
            eq["y"] = min(o["y"] for o in items)
            eq["h"] = max(o["y"] + o["h"] for o in items) - eq["y"]
            continue

        x0 = min(o["x"] for o in items)
        x1 = max(o["x"] + o["w"] for o in items)
        eq_row = eq.get("stationery_row", index)
        lo, hi = _band_over_span(profiles, eq_row, x0, x1, top, bottom, clearance)
        low = min(o["y"] for o in items)
        high = max(o["y"] + o["h"] for o in items)
        if high - low > hi - lo:
            bars = [o for o in items if o.get("type") == "frac_bar"]
            branches = [set(b["num_glyph_ids"] + b["den_glyph_ids"]) for b in bars]
            depth = max((1 + sum(ids < outer for outer in branches) for ids in branches), default=0)
            reserve = max(2, depth * 7) * unit
            ratio = max(.1, (hi - lo - reserve) / (high - low))
            cx = (x0 + x1) / 2
            horizontal = min(1.0, max(ratio * 1.04, ratio))
            for o in items:
                centre = cx + horizontal * (_center(o) - cx)
                o["w"] *= horizontal if o.get("type") == "frac_bar" else min(horizontal, ratio * 1.06)
                o["x"] = centre - o["w"] / 2
                o["y"] = low + ratio * (o["y"] - low)
                if "baseline_y" in o:
                    o["baseline_y"] = low + ratio * (o["baseline_y"] - low)
                    o["font_size_px"] *= ratio
                    o["scale"] *= ratio
                o["h"] *= ratio
            _clear_fraction_bars(bars, by_id, 4.5 * unit)
            low = min(o["y"] for o in items)
            high = max(o["y"] + o["h"] for o in items)
        is_standalone = (
            eq["display"]
            and eq.get("placement") != "inline"
            and not any(o.get("docked_right") for o in items)
        )
        dy = (lo + hi - low - high) / 2 if is_standalone else max(lo - low, min(0, hi - high))
        for o in items:
            _shift(o, 0, dy)
        eq["x"] = min(o["x"] for o in items)
        eq["w"] = max(o["x"] + o["w"] for o in items) - eq["x"]
        eq["y"], eq["h"] = low + dy, high - low


def _harmonize_line_context(line, parts, page, index, unit, *, style=LEGACY_STYLE):
    """Align flat Hanzi, punctuation, hyphens, and inline math axes to nearby Hanzi context."""
    profiles = page.get("stationery_profiles")
    if not profiles:
        return
    _, top, _, bottom = page["stationery_bounds"]
    clearance = 4.5 * unit
    profile = profiles[index]

    # Collect reliable reference Hanzi (normal aspect/height, not flat chars like '一', '二').
    refs = []
    for g in line:
        if (not g["eq_id"] and g["kind"] == "hanzi"
                and g["text"] not in "一二三"
                and g["h"] > 28.0 * unit and g["w"] / max(1.0, g["h"]) < 1.65):
            cx = _center(g)
            ry = _rule_y(profile, cx)
            # Detrend local red-rule curve so paper tilt doesn't distort relative height.
            refs.append((cx, g["y"] - ry, (g["y"] + g["h"]) - ry))
    if not refs:
        # Fallback for pure-math prose lines (e.g. 'n = 5, 8, 10, 12：'):
        # use main-level digits/letters of inline equations as the local reference box.
        for g in line:
            if (g["eq_id"] and g.get("ast_role") in ("base", "none")
                    and g["kind"] in ("digit", "latin") and g["h"] > 18.0 * unit):
                cx = _center(g)
                ry = _rule_y(profile, cx)
                refs.append((cx, g["y"] - ry, (g["y"] + g["h"]) - ry))
    if not refs:
        return

    def local_ref(x):
        nearest = sorted(refs, key=lambda r: abs(r[0] - x))[:5]
        ry = _rule_y(profile, x)
        ref_top = median(r[1] for r in nearest) + ry
        ref_bot = median(r[2] for r in nearest) + ry
        return ref_top, ref_bot, max(24.0 * unit, ref_bot - ref_top)

    for g in line:
        if g["eq_id"]:
            continue
        cx = _center(g)
        ref_top, ref_bot, ref_h = local_ref(cx)
        lo, hi = _band_over_span(profiles, index, g["x"], g["x"] + g["w"], top, bottom, clearance)
        txt = g["text"]
        dy = 0.0

        # 1. Flat horizontal Hanzi (e.g. '一' or squished '二'): anchor visual centre to ~0.50 of neighbor Hanzi.
        if g["kind"] == "hanzi":
            aspect = g["w"] / max(1.0, g["h"])
            rel_h = g["h"] / ref_h
            if rel_h < 0.45 and aspect > 1.8:
                target_mid = ref_top + 0.50 * ref_h
                dy = 0.85 * (target_mid - (g["y"] + g["h"] / 2))
            elif txt == "二" or (rel_h < 0.72 and aspect > 1.28):
                cur_mid = ((g["y"] + g["h"] / 2) - ref_top) / ref_h
                if cur_mid < 0.44 or cur_mid > 0.57:
                    target_mid = ref_top + 0.51 * ref_h
                    dy = 0.72 * (target_mid - (g["y"] + g["h"] / 2))

        # 2. Punctuation optical zones relative to neighboring Hanzi (compensates for 1.19x Hanzi growth).
        elif txt == "：":
            # Scale colon height slightly to harmonize with 1.19x Hanzi without stretching dots.
            target_h = min(hi - lo - 2.0 * unit, max(g["h"], 0.49 * ref_h))
            if target_h > g["h"]:
                ratio = min(1.18, target_h / g["h"])
                cy = g["y"] + g["h"] / 2
                g["h"] *= ratio
                g["w"] *= ratio
                g["x"] = cx - g["w"] / 2
                g["y"] = cy - g["h"] / 2
            target_mid = ref_top + 0.60 * ref_h
            dy = 0.88 * (target_mid - (g["y"] + g["h"] / 2))
        elif txt == "；":
            target_mid = ref_top + 0.66 * ref_h
            dy = 0.78 * (target_mid - (g["y"] + g["h"] / 2))
        elif txt in "，、":
            target_bot = ref_top + 0.99 * ref_h
            dy = 0.65 * (target_bot - (g["y"] + g["h"]))
        elif txt == "。":
            target_bot = ref_top + 0.95 * ref_h
            dy = 0.65 * (target_bot - (g["y"] + g["h"]))
        elif txt in "“”‘’":
            target_top = ref_top + 0.08 * ref_h
            dy = 0.75 * (target_top - g["y"])
        elif txt in "（）":
            target_mid = ref_top + 0.51 * ref_h
            dy = 0.75 * (target_mid - (g["y"] + g["h"] / 2))
        elif txt in "-–":
            target_mid = ref_top + 0.52 * ref_h
            dy = 0.85 * (target_mid - (g["y"] + g["h"] / 2))

        if dy:
            dy = max(lo - g["y"], min(hi - (g["y"] + g["h"]), dy))
            # Adjust optical ink box within the line's em-square without distorting line baseline_y.
            g["y"] += dy

    # 3. Align inline equations' mathematical axis to nearby Hanzi optical centre (clamped in band).
    for eq in (p for p in parts if "tex" in p):
        if eq["display"] and eq.get("placement") != "inline":
            continue
        items = [o for o in line + parts if o.get("eq_id") == eq["eq_id"] and o is not eq]
        if not items:
            continue
        x0 = min(o["x"] for o in items)
        x1 = max(o["x"] + o["w"] for o in items)
        lo, hi = _band_over_span(profiles, index, x0, x1, top, bottom, clearance)
        ref_top, _, ref_h = local_ref(0.5 * (x0 + x1))
        has_frac = any(o.get("type") == "frac_bar" for o in items)
        if style.inline_math_axis_align and has_frac:
            # First reclaim excess internal KaTeX vertical padding without shrinking glyphs!
            tighten_inline_fraction_vertical(items, unit, clearance=3.8)
        axis = equation_axis_y(items)
        target_axis = ref_top + 0.52 * ref_h
        low = min(o["y"] for o in items)
        high = max(o["y"] + o["h"] for o in items)
        if (style.inline_math_axis_align and not has_frac
                and any(o.get("type") == "big_sum" and o.get("limit_mode") == "side" for o in items)):
            # A curved guide can put the local reference well above the line's optical centre.
            # Compact side limits and the operator about the axis, preserving base letter size.
            centres = [g["y"] + g["h"] / 2 for g in line
                       if not g["eq_id"] and g["kind"] == "hanzi" and g["text"] not in "一二三"]
            if centres:
                target_axis = max(target_axis, median(centres) - 4 * unit)
            if high + target_axis - axis > hi and target_axis > axis:
                ratio = max(.68, (hi - target_axis) / max(1.0, high - axis))
                for o in items:
                    if o.get("type") == "big_sum" or o.get("ast_role") in SCRIPTS | {"limit_lower", "limit_upper"}:
                        o["y"] = axis + ratio * (o["y"] - axis)
                        o["h"] *= ratio
                        if "baseline_y" in o:
                            o["baseline_y"] = axis + ratio * (o["baseline_y"] - axis)
                low = min(o["y"] for o in items)
                high = max(o["y"] + o["h"] for o in items)
        # If aligning the math axis within 4.5 px of Hanzi centre would push a fraction's denominator
        # below the lower red rule `hi`, compact ONLY the fraction branch(es) about the math axis
        # so leading base symbols (like κ_2(A) =) stay full-sized and dead-aligned with prose!
        tol = 4.5 * unit
        if (style.inline_math_axis_align and has_frac
                and (target_axis - axis) > tol and (high + (target_axis - axis - tol)) > hi):
            desired_axis = target_axis - tol * 0.65
            avail_below = max(16.0 * unit, hi - desired_axis)
            bars_eq = [o for o in items if o.get("type") == "frac_bar"]
            by_eq_id = {o["id"]: o for o in items if "id" in o}
            frac_ids = set()
            for b in bars_eq:
                frac_ids.add(id(b))
                for gid in b.get("num_glyph_ids", []) + b.get("den_glyph_ids", []):
                    if gid in by_eq_id:
                        frac_ids.add(id(by_eq_id[gid]))
            for st_o in items:
                if st_o.get("type") == "accent_hat":
                    tid = st_o.get("target_glyph_id")
                    if tid in by_eq_id and id(by_eq_id[tid]) in frac_ids:
                        frac_ids.add(id(st_o))
            frac_objs = [o for o in items if id(o) in frac_ids]
            below_frac = max((o["y"] + o["h"] for o in frac_objs), default=high) - axis
            f_ratio = max(0.78, min(1.0, avail_below / max(1.0, below_frac)))
            if frac_objs and f_ratio < 0.985:
                # Scale each fraction cluster horizontally from its own left edge and shift following items left.
                for b in bars_eq:
                    b_ids = {id(b)} | {id(by_eq_id[g]) for g in b.get("num_glyph_ids", []) + b.get("den_glyph_ids", []) if g in by_eq_id}
                    for st_o in items:
                        if st_o.get("type") == "accent_hat" and st_o.get("target_glyph_id") in by_eq_id and id(by_eq_id[st_o["target_glyph_id"]]) in b_ids:
                            b_ids.add(id(st_o))
                    b_objs = [o for o in items if id(o) in b_ids]
                    bx0 = min(o["x"] for o in b_objs)
                    old_bx1 = max(o["x"] + o["w"] for o in b_objs)
                    for o in b_objs:
                        ocx = o["x"] + o["w"] / 2
                        ocy = o["y"] + o["h"] / 2
                        o["w"] *= f_ratio
                        o["h"] *= f_ratio
                        o["x"] = bx0 + f_ratio * (ocx - bx0) - o["w"] / 2
                        o["y"] = axis + f_ratio * (ocy - axis) - o["h"] / 2
                        if "baseline_y" in o:
                            o["baseline_y"] = axis + f_ratio * (o["baseline_y"] - axis)
                            o["font_size_px"] *= f_ratio
                    new_bx1 = max(o["x"] + o["w"] for o in b_objs)
                    b_dx = old_bx1 - new_bx1
                    if b_dx > 0.5 * unit:
                        for o in line + parts:
                            if id(o) not in b_ids and o is not eq and o["x"] >= old_bx1 - 4.0 * unit:
                                _shift(o, -b_dx, 0.0)
                low = min(o["y"] for o in items)
                high = max(o["y"] + o["h"] for o in items)
                axis = equation_axis_y(items)
                eq["x"] = min(o["x"] for o in items)
                eq["w"] = max(o["x"] + o["w"] for o in items) - eq["x"]
                eq["h"] = high - low
        dy = (0.94 if (style.inline_math_axis_align and has_frac) else 0.84) * (target_axis - axis)
        dy = max(lo - low, min(hi - high, dy))
        if abs(dy) > 0.2:
            for o in items:
                _shift(o, 0.0, dy)
            eq["y"] = low + dy
            axis += dy
        # When an inline fraction's denominator limits whole-equation drop near the lower rule,
        # let non-fraction base terms (e.g. κ_2(A) =) settle gently up to 6 px toward prose mid
        # just like natural handwriting beside a tall fraction.
        if style.inline_math_axis_align and has_frac and (target_axis - axis) > 4.0 * unit:
            bars_eq = [o for o in items if o.get("type") == "frac_bar"]
            by_eq_id = {o["id"]: o for o in items if "id" in o}
            frac_ids = set()
            for b in bars_eq:
                frac_ids.add(id(b))
                for gid in b.get("num_glyph_ids", []) + b.get("den_glyph_ids", []):
                    if gid in by_eq_id:
                        frac_ids.add(id(by_eq_id[gid]))
            for st_o in items:
                if st_o.get("type") == "accent_hat" and st_o.get("target_glyph_id") in by_eq_id and id(by_eq_id[st_o["target_glyph_id"]]) in frac_ids:
                    frac_ids.add(id(st_o))
            non_frac = [o for o in items if id(o) not in frac_ids]
            if non_frac:
                nf_hi = max(o["y"] + o["h"] for o in non_frac)
                nf_lo = min(o["y"] for o in non_frac)
                settle = min(6.5 * unit, target_axis - axis - 2.0 * unit)
                settle = max(lo - nf_lo, min(hi - nf_hi, settle))
                if settle > 0.3 * unit:
                    for o in non_frac:
                        _shift(o, 0.0, settle)
                    eq["y"] = min(o["y"] for o in items)
                    eq["h"] = max(o["y"] + o["h"] for o in items) - eq["y"]


def _table_rules(page, unit):
    """Keep three light rules well separated from the red printed guides."""
    profiles = page.get("stationery_profiles")
    if not profiles:
        return
    for rule in page["structures"]:
        if rule["type"] != "table_line" or "edge" not in rule:
            continue
        y = rule["y"] + rule["h"]/2
        profile = min(profiles, key=lambda p: abs(median(v for _, v in p)-y))
        if rule["edge"] == "top":
            rule["y"] = max(rule["y"], max(v for _, v in profile) + 14*unit)
        else:
            rule["y"] = min(rule["y"], min(v for _, v in profile) - 14*unit - rule["h"])


def _refresh_equations(objects):
    for eq in (o for o in objects if "tex" in o):
        members = [o for o in objects if o is not eq and o.get("eq_id") == eq["eq_id"]]
        if members:
            for pos, size in (("x", "w"), ("y", "h")):
                eq[pos] = min(o[pos] for o in members)
                eq[size] = max(o[pos] + o[size] for o in members) - eq[pos]


def _rest_on_rule(objects, profile, bounds, clearance, unit, *, lettering=False):
    """Align labels by typical foot height, numbers by the lowest base digit."""
    vis = [o for o in objects if "tex" not in o]
    gaps = [_rule_y(profile, _center(o)) - o["y"] - o["h"] for o in vis]
    drop = (median(gaps) if lettering else min(gaps)) - clearance * unit
    drop = clamp(drop, bounds[1] + 3 * unit - min(o["y"] for o in vis),
                 bounds[3] - 3 * unit - max(o["y"] + o["h"] for o in vis))
    for o, gap in zip(vis, gaps):
        # Keep long hooks from pulling the neighbouring letters off the rule.
        _shift(o, 0, min(drop, gap + 3 * unit))
    _refresh_equations(objects)


def _place_table_row(cells, profile, bounds, unit, style, rng):
    """Treat column guides as aims. Reserve space for the entire unplaced suffix."""
    left, _, right, _ = bounds
    gap = min(19 * unit, .25 * (right - left) / (len(cells) + 1))
    cells.sort(key=lambda pair: pair[0][0]["cell"]["left"])
    widths = []
    for i, (line, parts) in enumerate(cells):
        cell = line[0]["cell"]
        progress = i / max(1, len(cells) - 1)
        size = rng.uniform(.96, 1.12) - .08 * progress
        scale = size * (1.13 if not cell["row"] else style.table_handwritten_scale)
        angle = rng.choice((-1, 1)) * rng.uniform(1., 2.6)
        # Re-space scientific notation without disturbing stacked structures.
        if not any("type" in o for o in parts):
            last = None
            offset = 0.
            for g in sorted(line, key=_center):
                _shift(g, offset)
                if last:
                    space = g["x"] - last["x"] - last["w"]
                    if "×" in (g["text"], last["text"]):
                        target = rng.uniform(5, 18) * (1 - .48 * progress) * unit
                    elif g["ast_role"] in SCRIPTS and last["ast_role"] not in SCRIPTS:
                        target = rng.uniform(2, 7) * unit
                    else:
                        target = max(1.7 * unit, space * (1 - .22 * progress))
                    _shift(g, target - space)
                    offset += target - space
                last = g
        vis = line + [o for o in parts if "type" in o]
        x0 = min(o["x"] for o in vis)
        y0 = min(o["y"] for o in vis)
        sx = scale * (1 - .10 * progress ** 2)
        for o in vis:
            o["x"] = (o["x"] - x0) * sx
            o["w"] *= sx
            o["y"] = y0 + (o["y"] - y0) * scale
            o["h"] *= scale
            if "baseline_y" in o:
                o["baseline_y"] = y0 + (o["baseline_y"] - y0) * scale
                o["font_size_px"] *= scale
                o["scale"] *= scale
                o["angle"] += angle
            _shift(o, 0, _center(o) * tan(radians(angle)) + rng.uniform(-1.6, 1.6) * unit)
        widths.append(max(o["x"] + o["w"] for o in vis))

    span = right - left
    fit = min(1., (span - gap * (len(cells) + 1)) / sum(widths))
    stop = right - fit * sum(widths) - gap * len(cells)
    start = left + gap
    for (line, parts), width in zip(cells, widths):
        cell = line[0]["cell"]
        u = ((cell["left"] + cell["right"]) / 2 - left) / span
        # Spend more of the available space early, as in the sample table.
        aim = left + span * (u + .32 * u * (1 - u)) + rng.uniform(-46, 46) * unit
        x = clamp(aim - width * fit / 2, start, stop)
        objects = line + parts
        for o in objects:
            o["x"] = x + fit * o["x"]
            o["w"] *= fit
        header = cell["row"] == 0
        clearance = rng.uniform(-2.4, 1.2) if header else max(-3., rng.uniform(-5, 8))
        _rest_on_rule(objects, profile, bounds, clearance, unit, lettering=header)
        start = x + width * fit + gap
        stop += width * fit + gap


def _tilt_display(objects, page, index, unit, rng):
    """Apply a slow drift after band fitting. Keep fraction branches with their bar."""
    vis = [o for o in objects if "tex" not in o]
    x0 = min(o["x"] for o in vis)
    span = max(o["x"] + o["w"] for o in vis) - x0
    angle = rng.choice((-1, 1)) * rng.uniform(.4, 1.2)
    phase = rng.random() * tau
    anchors = {}
    bars = [o for o in vis if o.get("type") == "frac_bar"]
    for bar in sorted(bars, key=lambda o: o["w"]):
        for gid in bar["num_glyph_ids"] + bar["den_glyph_ids"]:
            anchors[gid] = _center(bar)
    # The pen extends beyond each nominal bar. Share the gap between
    # adjacent bars, and keep the nib away from neighbouring delimiters.
    for bar in bars:
        for other in vis:
            if (other is bar or other["y"] > bar["y"] + bar["h"] + 3 * unit
                    or other["y"] + other["h"] < bar["y"] - 3 * unit):
                continue
            left = other["x"] + other["w"] <= bar["x"]
            gap = (bar["x"] - other["x"] - other["w"] if left
                   else other["x"] - bar["x"] - bar["w"])
            if gap >= 0:
                key = "left_ext_px" if left else "right_ext_px"
                share = .5 if other.get("type") == "frac_bar" else 1.
                bar[key] = min(bar[key], max(0., (gap - 3 * unit) * share))
    offsets = []
    for o in vis:
        x = anchors.get(o.get("target_glyph_id", o.get("id")), _center(o)) - x0
        offsets.append((x - span / 2) * tan(radians(angle)) + 1.4 * unit * sin(phase + tau * x / span))

    # Shallow first/last rows can leave less headroom than the requested slope.
    _, top, _, bottom = page["stationery_bounds"]
    bands = [_band_over_span(page["stationery_profiles"], index, o["x"], o["x"] + o["w"],
                             top + 3 * unit, bottom - 3 * unit, 4.5 * unit) for o in vis]
    for gain in (1., .75, .5, .25, 0.):
        lo = max(a - o["y"] - gain * d for o, (a, b), d in zip(vis, bands, offsets))
        hi = min(b - o["y"] - o["h"] - gain * d for o, (a, b), d in zip(vis, bands, offsets))
        if lo <= hi:
            # Reject any drift that would close a vertical gap between
            # parts with overlapping horizontal spans (e.g. limits).
            if any(a["y"] + a["h"] <= b["y"] and a["x"] < b["x"] + b["w"]
                   and b["x"] < a["x"] + a["w"]
                   and a["y"] + a["h"] + gain * da > b["y"] + gain * db
                   for a, da in zip(vis, offsets) for b, db in zip(vis, offsets)):
                continue
            for o, d in zip(vis, offsets):
                _shift(o, 0, gain * d + clamp(0., lo, hi))
            for eq in objects:
                if "tex" in eq:
                    eq["line_tilt_deg"] = round(angle * gain, 3)
            _refresh_equations(objects)
            break


def _perturb_page(page, rng, ruled, layout, hand, page_seed=0, style=LEGACY_STYLE):
    unit = page["width_px"] / 2480
    width = page["width_px"]
    rich = style.name != "legacy"
    rhythm_rng = Random(f"rhythm:{page_seed}:{page['page_index']}:{style.name}") if rich else None
    learned = (
        create_sampler(
            seed=f"{page_seed}:{page['page_index']}:{style.name}"
        )
        if rich else None
    )
    block_states = {}
    if rich:
        math_st = MathHandStyle(
            angle_cap_deg=style.math_angle_cap_deg,
            size_sigma=style.math_size_sigma,
            width_sigma=style.math_width_sigma,
            baseline_sigma_em=style.math_baseline_sigma_em,
            baseline_cap_em=style.math_baseline_cap_em,
            spacing_sigma_em=style.math_spacing_sigma_em,
            spacing_local_sigma_em=style.math_spacing_local_sigma_em,
        )
    else:
        math_st = DEFAULT_MATH_STYLE
    lines, parts = defaultdict(list), defaultdict(list)
    by_id = {}
    for obj in page["glyphs"] + page["structures"] + page.get("equations", []):
        obj["original"] = {k: obj[k] for k in ("x", "y", "w", "h", "baseline_y") if k in obj}
        if "ast_role" in obj:
            lines[obj["line_id"]].append(obj)
            by_id[obj["id"]] = obj
        elif obj.get("line_id") is not None:
            parts[obj["line_id"]].append(obj)

    printed = page.get("stationery_rule_lines_y")
    rules = printed or page.get("rule_lines_y", [])
    if ruled and not rules:
        height = layout.get("height_mm", 297)
        step = layout.get("rule_spacing_mm", 9)
        rules = page["rule_lines_y"] = [y * page["height_px"]/height
                                       for i in range(int(height/step))
                                       if (y := 24 + (i+.76)*step) <= height-21.5]

    def signed(low, high):
        return rng.choice((-1, 1)) * rng.uniform(low, high)

    bounds = page.get("stationery_bounds", [0, 0, width, page["height_px"]])
    _table_rules(page, unit)

    # Pre-sample 3-level correlated table offsets (column + row + cell) instead of bimodal jumps.
    col_bias, row_drift, row_y_bias = {}, {}, {}

    def table_cell_offset(cell):
        col_key = round(cell["left"])
        row_key = cell["row"]
        if style.table_natural_wander:
            if col_key not in col_bias:
                col_bias[col_key] = max(-16.0 * unit, min(16.0 * unit, hand.gauss(0, 8.5 * unit)))
            if row_key not in row_drift:
                row_drift[row_key] = max(-10.0 * unit, min(10.0 * unit, hand.gauss(0, 5.2 * unit)))
                row_y_bias[row_key] = max(-4.8 * unit, min(4.8 * unit, hand.gauss(0, 2.4 * unit)))
            if row_key == 0:
                dx = max(-14.0 * unit, min(14.0 * unit, col_bias[col_key] * 0.65 + hand.gauss(0, 5.5 * unit)))
                dy = max(-4.5 * unit, min(4.5 * unit, hand.gauss(0, 2.0 * unit)))
                slope = tan(radians(max(-.65, min(.65, hand.gauss(0, .32)))))
                return dx, dy, slope
            dx = col_bias[col_key] + row_drift[row_key] + hand.gauss(0, 7.5 * unit)
            dy = row_y_bias[row_key] + hand.gauss(0, 2.8 * unit)
            dx = max(-24.0 * unit, min(24.0 * unit, dx))
            dy = max(-7.5 * unit, min(7.5 * unit, dy))
            slope = tan(radians(max(-.75, min(.75, hand.gauss(0, .36)))))
            return dx, dy, slope
        if col_key not in col_bias:
            col_bias[col_key] = max(-7.5 * unit, min(7.5 * unit, hand.gauss(0, 4.0 * unit)))
        if row_key not in row_drift:
            row_drift[row_key] = max(-5.5 * unit, min(5.5 * unit, hand.gauss(0, 2.8 * unit)))
            row_y_bias[row_key] = max(-3.0 * unit, min(3.0 * unit, hand.gauss(0, 1.4 * unit)))
        if row_key == 0:
            dx = max(-6.5 * unit, min(6.5 * unit, hand.gauss(0, 3.0 * unit)))
            dy = max(-2.2 * unit, min(2.2 * unit, hand.gauss(0, 0.9 * unit)))
            return dx, dy, 0.0
        dx = col_bias[col_key] + row_drift[row_key] + hand.gauss(0, 3.8 * unit)
        dy = row_y_bias[row_key] + hand.gauss(0, 1.5 * unit)
        dx = max(-15.5 * unit, min(15.5 * unit, dx))
        dy = max(-5.5 * unit, min(5.5 * unit, dy))
        slope = tan(radians(max(-.28, min(.28, hand.gauss(0, .14)))))
        return dx, dy, slope

    table_borders = [s for s in page["structures"] if s.get("type") == "table_line"]
    table_rows = defaultdict(list)
    previous_row = []
    for key, line in lines.items():
        if line[0]["block_kind"] == "page_number":
            for digit in line:
                digit.update(scale=1, angle=rng.uniform(-2, 2), shear=rng.uniform(-.03, .03))
            continue
        display = line[0]["block_kind"] == "display_math"
        if learned is not None:
            learned.new_line()
        table = line[0]["block_kind"] == "table_cell"
        factor = .23 if table else .45 if line[0]["block_kind"] == "code" else 1
        dx = signed(3, 9) * unit * factor
        is_docked_display = display and any(g.get("docked_right") for g in line)
        line_comp = max((g.get("line_compression", 0.0) for g in line), default=0.0) if style.constrained_line_fitting else 0.0
        if display:
            if is_docked_display:
                dx = clamp(rhythm_rng.gauss(0.0, 2.2 * unit), -4.5 * unit, 4.5 * unit)
            elif rich and style.display_alignment == "left_anchor":
                dx = clamp(rhythm_rng.gauss(0.0, 7.0 * unit), -16.0 * unit, 16.0 * unit)
            else:
                dx += signed(7, 23) * unit
        elif rich and style.ragged_right and line[0]["block_kind"] in PROSE:
            # Stage 1 already sampled correlated line-start offsets; keep Stage 3 shift subtle
            # (and extra gentle on elastically compressed lines).
            dx_cap = 3.0 * unit if line_comp > 0.25 else 7.0 * unit
            dx = clamp(rhythm_rng.gauss(0.0, 3.2 * unit * (1.0 - 0.55 * line_comp)), -dx_cap, dx_cap)
            if learned is not None:
                dx = learned.line_offset(dx, unit, line_comp)
        slope = tan(radians(signed(.20, .55))) * factor
        phase, wave = rng.random() * tau, rng.uniform(.7, 1.45) * tau
        amp = rng.uniform(1.2, 3.2) * unit * factor
        dy = 0
        profile = None
        index = 0
        cell = line[0].get("cell")
        free_cell = (style.organic_layout and table and cell and printed
                     and page.get("stationery_profiles") and not table_borders)
        if free_cell:
            dx = dy = slope = 0.
        elif cell:
            dx, dy, slope = table_cell_offset(cell)
            amp = 0
        prose_line = (
            printed
            and not display
            and not table
            and style.continuous_prose
            and any(_prose(g) for g in line)
        )
        prose_rng = Random(f"continuous_prose:{page_seed}:{page['page_index']}:{key}") if prose_line else None
        line_em = median([g.get("font_size_px", 54.0 * unit) for g in line if _prose(g)] or [54.0 * unit]) if prose_line else 54.0 * unit
        w_curve = None
        right_reserve = 0.0
        if prose_line:
            dx += clamp(prose_rng.gauss(0.0, 4.2 * unit * (1.0 - 0.65 * line_comp)), -9.0 * unit, 9.0 * unit)
        if prose_line and style.name == "planb_v14":
            # The primary return trajectory is already in Stage 1.
            dx = clamp(dx, -2 * unit, 2 * unit)
        if printed:
            if display or table:
                slope = slope if table else 0
                amp = 0
                if display:
                    if "stationery_row" in line[0]:
                        index = line[0]["stationery_row"]
                    else:
                        middle = median(o["y"] + o["h"]/2 for o in line)
                        pitch = layout["rule_spacing_mm"] * page["height_px"] / layout["height_mm"]
                        index = min(range(len(rules)), key=lambda i: abs(rules[i] - pitch/2 - middle))
            else:
                bases = [g["baseline_y"] for g in line if g["ast_role"] == "none"]
                base = median(bases or [g["baseline_y"] for g in line])
                if "stationery_row" in line[0]:
                    index = line[0]["stationery_row"]
                else:
                    index = min(range(len(rules)), key=lambda i: abs(rules[i] - 10*unit - base))
                if page.get("stationery_profiles"):
                    profile = page["stationery_profiles"][index]
                extra_lift = prose_rng.uniform(0.095, 0.195) * line_em if prose_line else 0.0
                dy = rules[index] - (rng.uniform(9.0, 11.2)*unit + extra_lift) - base
                is_neat_title = style.neat_title_hanzi and line[0]["block_kind"] == "title"
                if is_neat_title:
                    slope = tan(radians(rng.uniform(-.09, .09)))
                    amp = rng.uniform(.35, .85) * unit
                else:
                    slope = tan(radians(rng.uniform(-.21, .21)))
                    amp = rng.uniform(*style.prose_wave_range_px)*unit
                if prose_line and style.organic_layout and not is_neat_title:
                    dy = rules[index] - base - (7.8 * unit + .3 * extra_lift)
                    slope *= 1.75
                if prose_line:
                    x_min = min(g["x"] for g in line)
                    x_max = max(g["x"] + g["w"] for g in line)
                    wrist_amp = prose_rng.uniform(3.2, 5.8) * unit
                    if learned is not None:
                        wrist_amp = learned.wrist_amplitude(wrist_amp, line_em)
                    if style.organic_layout and not is_neat_title:
                        wrist_amp *= 1.25
                    w_curve = wrist_curve(
                        x_min, x_max, line_em, prose_rng, amp_px=wrist_amp
                    )
                    right_reserve = prose_rng.uniform(0.1, 2.2) * line_em * max(0.0, 1.0 - 0.75 * line_comp)
        elif ruled and line[0]["block_kind"] in ("paragraph", "list_item"):
            bases = [g["baseline_y"] for g in line if g["ast_role"] in ("none", "base")]
            if bases:
                base = median(bases)
                target = min(rules, key=lambda y: abs(y - 7*unit - base)) - 7*unit
                dy = .65 * (target - base)
                slope *= .48
                amp *= .62

        def drift(x):
            offset = _rule_y(profile, x+dx) - rules[index] if profile else 0
            return dy + offset + (x - width/2)*slope + amp*sin(phase + wave*x/width)

        centres = {o["eq_id"]: _center(o) for o in parts[key] if "tex" in o} if printed else {}
        for item in line + parts[key]:
            item_x = centres.get(item.get("eq_id"), _center(item))
            wrist_dy = w_curve(item_x) if (w_curve is not None and not item.get("eq_id") and item.get("block_kind") in PROSE) else 0.0
            _shift(item, dx, drift(item_x) + wrist_dy)
        bars = [o for o in parts[key] if o.get("type") == "frac_bar"]
        for bar in bars:
            # Pre-sample fraction bar tilt & extensions using an isolated RNG so layout
            # clearance and stroke rendering share identical geometry without shifting main RNG.
            f_rng = make_math_rng(page_seed, page["page_index"], bar["id"], "frac")
            bar["unit"] = unit
            bar["tilt_deg"] = sample_fraction_angle(f_rng, bar["w"], unit)
            bar["left_ext_px"] = f_rng.uniform(.8, 2.8) * unit
            bar["right_ext_px"] = f_rng.uniform(1.6, 5.2) * unit
            bar["bow_px"] = f_rng.uniform(.45, 1.35) * unit
            bar["max_offset_px"] = 1.15 * unit
            for side in ("num_glyph_ids", "den_glyph_ids"):
                delta = signed(2, 5.5) * unit * (.55 if table else 1)
                _move_branch(bar, side, bars, by_id, delta, 0)

        previous = None
        state = WritingState()
        r_state = None
        if rich and style.persist_paragraph_state:
            bid = line[0].get("block_id", key)
            if bid not in block_states:
                r_state = RhythmState()
                r_state.step(rhythm_rng, reset=True)
                block_states[bid] = r_state
            else:
                r_state = block_states[bid]
                r_state.step(rhythm_rng, new_line=True)
        latin_run = None
        eq_states = {}
        eq_runs = {}
        eq_slopes = {}
        pose_rng = make_math_rng(page_seed, page["page_index"], key, "pose")
        st = math_st
        # Precompute typical normal Hanzi height on this line for contextual tall-char damping.
        line_normal_hs = [
            g["h"] * (1.19 if printed else 1.09) for g in line
            if _prose(g) and g["kind"] == "hanzi" and g["text"] not in "一二三"
            and g["h"] <= 0.96 * g.get("font_size_px", 54.0 * unit)
        ]
        local_normal_h = median(line_normal_hs) if len(line_normal_hs) >= 3 else None

        for g_idx, g in enumerate(line):
            next_g = line[g_idx + 1] if g_idx + 1 < len(line) else None
            script = g["ast_role"] in SCRIPTS
            scale = rng.uniform(1.12, 1.20) if script else rng.uniform(.95, 1.05)
            angle, shear = rng.uniform(-2.2, 2.2), rng.uniform(-.035, .035)
            width_scale = scale
            if style.neat_title_hanzi and g["block_kind"] == "title" and g["kind"] == "hanzi":
                scale = rng.uniform(.975, 1.028)
                width_scale = scale * rng.uniform(.985, 1.015)
                angle = rng.uniform(-1.15, 1.15)
                shear = rng.uniform(-.018, .018)
                g["pressure_bias"] = rng.uniform(-.015, .025)
            in_latin_word = (
                rich and style.latin_run_rhythm and not g["eq_id"]
                and g["block_kind"] in (PROSE | {"code"})
                and g["kind"] in ("latin", "digit")
            )
            if in_latin_word:
                if latin_run is None or g.get("space_before") or (previous and previous["kind"] not in ("latin", "digit")):
                    latin_run = new_latin_run(rhythm_rng)
                scale, width_scale, angle, shear, b_dy, g_sp, p_bias = sample_latin_glyph(
                    g, next_g, latin_run, rhythm_rng, style, unit
                )
                g["pressure_bias"] = p_bias
                g["spacing"] = g_sp
                _shift(g, 0, b_dy)
            elif _prose(g):
                latin_run = None
                reset = not previous or not _prose(previous) or previous["text"] in CLAUSE_END
                if rich and r_state is not None:
                    r_state.step(rhythm_rng, reset=reset)
                    scale, width_scale, angle, shear, b_dy, g_sp, p_bias = sample_hanzi_step(
                        g, previous, next_g, r_state, rhythm_rng, style, unit, printed,
                        local_normal_h=local_normal_h,
                    )
                    if learned is not None:
                        scale, width_scale, angle, shear, b_dy, g_sp, p_bias = learned.adjust(
                            g,
                            (scale, width_scale, angle, shear, b_dy, g_sp, p_bias),
                            style,
                            unit,
                            reset=reset,
                            next_g=next_g,
                        )
                    if line_comp > 0.25:
                        width_scale = 1.0 + (width_scale - 1.0) * (1.0 - 0.25 * line_comp)
                    g["pressure_bias"] = p_bias
                    g["spacing"] = g_sp
                    _shift(g, 0, b_dy)
                else:
                    state.step(hand, reset)
                    angle = max(-2.2, min(2.2, .85*state.slant + .32*angle))
                    shear = -.019*state.slant + .35*shear
                    g["pressure_bias"] = .032*state.pressure_bias
                    g["spacing"] = 2.55*unit*state.spacing
                    _shift(g, 0, unit*max(-2, min(2, state.baseline_offset)))
                    size = 1 + .034*max(-2, min(2, state.size))
                    if g["kind"] == "hanzi":
                        scale = size * (1.19 if printed else 1.09)
                        width_scale = size * .99
                    elif printed and g["text"] in "（）":
                        scale = width_scale = size * 1.12
                    else:
                        scale = width_scale = size
            elif g["eq_id"]:
                latin_run = None
                # Lively, correlated writer-authentic math pose & subtle run flow.
                eq_id = g["eq_id"]
                if eq_id not in eq_states:
                    eq_st = WritingState()
                    eq_st.step(hand, reset=True)
                    eq_states[eq_id] = eq_st
                    eq_runs[eq_id] = 0
                    eq_slopes[eq_id] = (-pose_rng.uniform(0.20, 0.42) if pose_rng.random() < 0.70
                                        else pose_rng.uniform(-0.08, 0.25)) if style.math_variable_run_slope else -0.35
                else:
                    eq_st = eq_states[eq_id]
                    is_break = g["symbol_id"] in "=≤≥≈≠<>≫∈,;"
                    eq_st.step(hand, reset=is_break)
                    if is_break:
                        eq_runs[eq_id] = 0
                        if style.math_variable_run_slope:
                            eq_slopes[eq_id] = (-pose_rng.uniform(0.20, 0.42) if pose_rng.random() < 0.70
                                                else pose_rng.uniform(-0.08, 0.25))
                    else:
                        eq_runs[eq_id] += 1
                angle, shear = sample_math_pose(g, eq_st, pose_rng, st)
                g["pressure_bias"] = clamp(st.pressure_sigma * eq_st.pressure_bias + pose_rng.gauss(0, .012), -.085, .095)
                if not script:
                    size = clamp(1 + st.size_sigma * eq_st.size + pose_rng.gauss(0, .012), .90 if rich else .91, 1.10 if rich else 1.09)
                    if style.organic_layout and display:
                        size = clamp(1 + 1.28 * (size - 1), .88, 1.12)
                    scale = size
                    w_cap = .045 if rich else .03
                    width_scale = size * clamp(1 + pose_rng.gauss(0, st.width_sigma), 1 - w_cap, 1 + w_cap)
                    if g["ast_role"] in ("base", "none", "hat_target") and not table:
                        em_g = g.get("font_size_px", 50.0 * unit)
                        is_op = g["symbol_id"] in "=≤≥≈≠<>≫∈+-–×"
                        bounce = em_g * clamp(
                            st.baseline_sigma_em * eq_st.baseline_offset + pose_rng.gauss(0, .009),
                            -st.baseline_cap_em, st.baseline_cap_em,
                        )
                        if style.organic_layout and display:
                            bounce *= 1.32
                        if is_op:
                            bounce *= .55
                        if printed:
                            run_rise = clamp(eq_runs[eq_id] * eq_slopes[eq_id] * unit, -2.5 * unit, 2.5 * unit)
                        else:
                            run_rise = 0.0
                        _shift(g, 0, bounce + run_rise)
            else:
                latin_run = None
            if script:
                if printed and g["symbol_id"] == "-":
                    # Keep shortened superscript/subscript minus signs crisp without stretching width.
                    width_scale = 0.94
            if (
                style.name == "planb_v14"
                and g["eq_id"]
                and not table
                and g["ast_role"] == "base"
                and g["kind"] in ("latin", "digit")
            ):
                # Existing samples already carry the user's slant.
                angle *= .86
                shear *= .76

                # Preserve scripts, fractions and tall operators.
                if (
                    not display
                    and local_normal_h
                    and g["h"] < .83 * local_normal_h
                ):
                    scale *= 1.04
                    width_scale *= 1.018

            if style.line_end_squeeze and "end_scale" in g:
                width_scale = min(1., max(.98, width_scale))
            g.update(scale=scale, angle=angle, shear=shear)
            g["x"] -= (width_scale - 1) * g["w"] / 2
            anchor = g["y"] + g["h"]/2 if script else g["baseline_y"]
            g["y"] += (scale - 1) * (g["y"] - anchor)
            g["w"] *= width_scale
            g["h"] *= scale
            if script:
                delta = rng.uniform(.6, 1.8) * unit
                _shift(g, rng.uniform(-.8, 1.2)*unit, delta if g["ast_role"] == "subscript" else -delta)
            if previous and g["eq_id"] and g["eq_id"] == previous["eq_id"]:
                pair = previous["symbol_id"] + g["symbol_id"]
                if pair in TIGHT_PAIRS and abs(g["baseline_y"] - previous["baseline_y"]) < 18*unit:
                    gap = g["x"] - previous["x"] - previous["w"]
                    _shift(g, -min(rng.uniform(1.4, 3.5)*unit, max(0, gap - .65*unit)))
            previous = g

        # Zero-mean any positive spacing drift on elastically compressed lines so rhythm stays
        # organic (tight-loose-tight) without blowing past Stage 1's fitted width budget.
        if line_comp > 0.15:
            prose_sp_glyphs = [g for g in line if _prose(g) and "spacing" in g]
            if prose_sp_glyphs:
                mean_sp = sum(g["spacing"] for g in prose_sp_glyphs) / len(prose_sp_glyphs)
                if mean_sp > 0.0:
                    for g in prose_sp_glyphs:
                        g["spacing"] -= mean_sp

        # Resolve scripts, math-cluster spacing rhythm, fraction bars and rule scaling
        # BEFORE mixed-line progression so no trailing void appears.
        _space_scripts(line, parts[key], unit, proportional=bool(printed))
        if style.math_cluster_jitter and not table:
            is_prose_line = any(_prose(g) for g in line)
            for eq in (p for p in parts[key] if "tex" in p):
                eq_members = [o for o in line + parts[key] if o.get("eq_id") == eq["eq_id"]]
                eq_vis_before = [o for o in eq_members if o is not eq]
                pre_w = (max(o["x"] + o["w"] for o in eq_vis_before) - min(o["x"] for o in eq_vis_before)) if eq_vis_before else 0.0
                pre_x1 = max(o["x"] + o["w"] for o in eq_vis_before) if eq_vis_before else 0.0
                j_rng = make_math_rng(page_seed, page["page_index"], eq["eq_id"], "mjit")
                jitter_math_clusters(eq, eq_members, unit, j_rng, style)
                # Prevent random cluster jitter from inflating an elastically compressed line!
                if line_comp > 0.15 and pre_w > 1.0 and eq["w"] > pre_w + 1.0 * unit:
                    x0_eq = eq["x"]
                    ratio_eq = max(0.92, pre_w / eq["w"])
                    for o in eq_vis_before:
                        o["x"] = x0_eq + (o["x"] - x0_eq) * ratio_eq
                        o["w"] *= ratio_eq
                    eq["w"] = max(o["x"] + o["w"] for o in eq_vis_before) - min(o["x"] for o in eq_vis_before)
                # On non-prose mixed lines (e.g. captions) where _advance_mixed_line does not run,
                # push trailing punctuation/glyphs clear of any jittered equation expansion.
                if not is_prose_line and eq_vis_before:
                    post_x1 = max(o["x"] + o["w"] for o in eq_vis_before)
                    eq_set = {id(o) for o in eq_members}
                    trailing = [o for o in line + parts[key] if id(o) not in eq_set and o["x"] >= pre_x1 - 4.0 * unit]
                    if trailing:
                        first_x = min(o["x"] for o in trailing)
                        need_dx = (post_x1 + 3.0 * unit) - first_x
                        if need_dx > 0.0:
                            for o in trailing:
                                _shift(o, need_dx, 0.0)
            _space_scripts(line, parts[key], unit, proportional=bool(printed))
        _clear_fraction_bars(bars, by_id, (1.65 if display else 4.15) * unit)
        # Keep upper/lower limits cleanly separated from big_sum strokes after bounce:
        # stacked sums keep vertical clearance; side-limit inline sums keep horizontal clearance beside ∑!
        for op in parts[key]:
            if op.get("type") != "big_sum":
                continue
            oid = op.get("id")
            is_side = (op.get("limit_mode") == "side" and style.inline_limit_mode == "side")
            owned_ups = []
            owned_lows = []
            for g in line:
                if g.get("eq_id") != op.get("eq_id"):
                    continue
                is_owner = g.get("limit_owner_id") == oid or abs(_center(g) - _center(op)) < max(op["w"], 36 * unit)
                if not is_owner:
                    continue
                if g.get("ast_role") == "limit_upper":
                    owned_ups.append(g)
                elif g.get("ast_role") == "limit_lower":
                    owned_lows.append(g)
            if is_side:
                min_x = op["x"] + op["w"] + 1.5 * unit
                for grp in (owned_ups, owned_lows):
                    if not grp:
                        continue
                    gx0 = min(g["x"] for g in grp)
                    if gx0 < min_x:
                        for g in grp:
                            _shift(g, min_x - gx0, 0.0)
                if owned_ups and owned_lows:
                    u_bot = max(g["y"] + g["h"] for g in owned_ups)
                    l_top = min(g["y"] for g in owned_lows)
                    if u_bot + 2.0 * unit > l_top:
                        push = 0.5 * (u_bot + 2.0 * unit - l_top)
                        for g in owned_ups:
                            _shift(g, 0.0, -push)
                        for g in owned_lows:
                            _shift(g, 0.0, push)
            else:
                lim_pad = (3.4 if is_docked_display else 5.0) * unit
                for g in owned_ups:
                    need = (g["y"] + g["h"] + lim_pad) - op["y"]
                    if need > 0:
                        _shift(g, 0.0, -need)
                for g in owned_lows:
                    need = (op["y"] + op["h"] + lim_pad) - g["y"]
                    if need > 0:
                        _shift(g, 0.0, need)
        for part in parts[key]:
            if part.get("type") == "accent_hat":
                target = by_id[part["target_glyph_id"]]
                h_rng = make_math_rng(page_seed, page["page_index"], part["id"], "hat")
                part["w"] = max(part["w"], target["w"] * h_rng.uniform(.96, 1.14))
                part["h"] = max(part["h"], target["h"] * h_rng.uniform(.34, .46))
                part["x"] = _center(target) - part["w"] / 2 + h_rng.uniform(-.03, .08) * target["w"]
                part["y"] = min(part["y"], target["y"] - part["h"] - h_rng.uniform(2.6, 4.2) * unit)

        if printed and not table and page.get("stationery_profiles"):
            _clear_printed_rules(line, parts[key], page, index, unit, by_id, style=style,
                                 prose=False, equations=True)

        line_bounds = bounds
        r_lim = next((g["line_right_bound"] for g in line if "line_right_bound" in g), None)
        l_lim = next((g["line_left_bound"] for g in line if "line_left_bound" in g), None)
        if r_lim is not None or l_lim is not None:
            line_bounds = (
                max(bounds[0], l_lim) if l_lim is not None else bounds[0],
                bounds[1],
                min(bounds[2], r_lim) if r_lim is not None else bounds[2],
                bounds[3],
            )
        if prose_line and style.name == "planb_v14":
            if style.line_end_squeeze:
                right_reserve = .12 * line_em + .20 * right_reserve
            else:
                right_reserve = min(.30 * line_em, right_reserve)

        if any(_prose(g) for g in line) or (style.line_end_squeeze and "return_em" in line[0]):
            if printed:
                _advance_mixed_line(line, parts[key], line_bounds, unit, rich=rich,
                                    line_comp=line_comp, right_reserve=right_reserve,
                                    squeeze=style.line_end_squeeze)
            else:
                _advance_prose(line, parts[key], line_bounds, unit)

        if printed and not table and page.get("stationery_profiles"):
            _clear_printed_rules(line, parts[key], page, index, unit, by_id, style=style,
                                 prose=True, equations=True)
            if not display:
                _harmonize_line_context(line, parts[key], page, index, unit, style=style)

        # Keep table cells safely clear of table borders and red printed guides.
        if table and table_borders:
            top_b = max((b["y"] + b["h"] for b in table_borders
                         if b["y"] + b["h"] <= min(o["y"] for o in line) + 8*unit), default=bounds[1])
            bot_b = min((b["y"] for b in table_borders
                         if b["y"] >= max(o["y"] + o["h"] for o in line) - 8*unit), default=bounds[3])
            low_y = min(o["y"] for o in line + parts[key] if "ast_role" in o or "type" in o)
            high_y = max(o["y"] + o["h"] for o in line + parts[key] if "ast_role" in o or "type" in o)
            pad = 4.5 * unit if (cell and cell["row"] == 0) else 2.5 * unit
            shift_y = max(top_b + 2.5 * unit - low_y, min(0.0, bot_b - pad - high_y))
            if shift_y:
                for obj in line + parts[key]:
                    _shift(obj, 0.0, shift_y)
        if free_cell:
            table_rows[line[0]["stationery_row"]].append((line, parts[key]))
            continue
        if table and printed and page.get("stationery_profiles"):
            # Keep ALL table cells (header and data) cleanly clear of printed red guides.
            profiles = page["stationery_profiles"]
            vis_t = [o for o in line + parts[key] if "ast_role" in o or "type" in o]
            if cell is not None and vis_t:
                if style.table_handwritten_scale > 1.01:
                    t_scale = (
                        min(1.13, style.table_handwritten_scale * 0.90)
                        if cell["row"] == 0
                        else style.table_handwritten_scale
                    )
                    vx0 = min(o["x"] for o in vis_t)
                    vx1 = max(o["x"] + o["w"] for o in vis_t)
                    vy0 = min(o["y"] for o in vis_t)
                    vy1 = max(o["y"] + o["h"] for o in vis_t)
                    gutter = 24.0 * unit if style.table_natural_wander else 10.0 * unit
                    avail_w = max(12.0 * unit, (cell["right"] - cell["left"]) - gutter)
                    if (vx1 - vx0) * t_scale > avail_w:
                        t_scale = max(1.0, avail_w / max(1.0, vx1 - vx0))
                    vcx = 0.5 * (vx0 + vx1)
                    vcy = 0.5 * (vy0 + vy1)
                    for o in vis_t:
                        ocx = o["x"] + o["w"] / 2
                        ocy = o["y"] + o["h"] / 2
                        o["w"] *= t_scale
                        o["h"] *= t_scale
                        o["x"] = vcx + t_scale * (ocx - vcx) - o["w"] / 2
                        o["y"] = vcy + t_scale * (ocy - vcy) - o["h"] / 2
                        if "baseline_y" in o:
                            o["baseline_y"] = vcy + t_scale * (o["baseline_y"] - vcy)
                            o["font_size_px"] *= t_scale
                            o["scale"] *= t_scale
                mid_y = median(o["y"] + o["h"]/2 for o in vis_t)
                pitch = layout["rule_spacing_mm"] * page["height_px"] / layout["height_mm"]
                t_row = min(range(len(rules)), key=lambda i: abs(rules[i] - pitch/2 - mid_y))
                if style.table_no_rules:
                    t_row = line[0].get("stationery_row", t_row)
                tx0 = min(o["x"] for o in vis_t)
                tx1 = max(o["x"] + o["w"] for o in vis_t)
                lo, hi = _band_over_span(profiles, t_row, tx0, tx1, bounds[1], bounds[3], 4.2*unit)
                if table_borders:
                    top_b = max((b["y"] + b["h"] for b in table_borders
                                 if b["y"] + b["h"] <= mid_y), default=bounds[1])
                    bot_b = min((b["y"] for b in table_borders
                                 if b["y"] >= mid_y), default=bounds[3])
                    lo = max(lo, top_b + 2.5*unit)
                    hi = min(hi, bot_b - (4.5*unit if cell["row"] == 0 else 2.5*unit))
                low_y = min(o["y"] for o in vis_t)
                high_y = max(o["y"] + o["h"] for o in vis_t)
                if style.table_natural_wander:
                    # Rest handwritten table rows naturally near the lower red ruled line (like real handwriting).
                    target_bot = hi - max(1.0 * unit, min(10.0 * unit, 4.5 * unit + hand.gauss(0, 2.2 * unit)))
                    shift_y = target_bot - high_y
                    shift_y = max(lo - low_y, min(hi - high_y, shift_y))
                else:
                    shift_y = max(lo - low_y, min(0.0, hi - high_y))
                if shift_y:
                    for obj in line + parts[key]:
                        _shift(obj, 0.0, shift_y)

        # Titles and table headers skip mixed-line progression. After their size
        # jitter, separate adjacent prose boxes without moving the line centre.
        if style.line_end_squeeze and (table or line[0]["block_kind"] in ("title", "caption")):
            offset = 0.
            equation_offsets = {}
            for a, b in zip(line, line[1:]):
                if not a.get("eq_id") and not b.get("eq_id"):
                    offset = max(offset, a["x"] + a["w"] + 1.5 * unit - b["x"])
                _shift(b, offset)
                if b.get("eq_id"):
                    equation_offsets[b["eq_id"]] = offset
            if offset:
                for o in parts[key]:
                    _shift(o, equation_offsets.get(o.get("eq_id"), 0.))
                for o in line + parts[key]:
                    _shift(o, -offset / 2)

        organic_display = (style.organic_layout and display and printed
                           and page.get("stationery_profiles")
                           and not any(len(o.get("stationery_rows", [])) > 1 for o in parts[key]))
        if organic_display:
            display_rng = Random(f"display:{page_seed}:{key}")
            if not is_docked_display:
                indent = (display_rng.uniform(1.2, 2.2) if display_rng.random() < .5
                          else display_rng.uniform(3.5, 5.5))
                target = line_bounds[0] + indent * 54 * unit
                shift = target - min(o["x"] for o in line + parts[key] if "tex" not in o)
                for o in line + parts[key]:
                    _shift(o, shift)

        row = [] if table else line + [o for o in parts[key] if "type" in o]
        extra = 0
        if row and previous_row and max(o["y"] + o["h"] for o in previous_row) + 2*unit > min(o["y"] for o in row):
            extra = max((a["y"]+a["h"]+2*unit-b["y"] for a in previous_row for b in row
                         if a["x"] < b["x"]+b["w"] and b["x"] < a["x"]+a["w"]), default=0)
        for obj in line + parts[key]:
            _shift(obj, 0, max(0, extra))
            if not printed:
                _fit_page(obj, page)
        if cell:
            _fit_group(line + parts[key], (cell["left"]+5*unit, bounds[1],
                                           cell["right"]-5*unit, bounds[3]))
        elif page.get("stationery_bounds"):
            if style.center_table_caption and "caption_center_x" in line[0]:
                if style.table_handwritten_scale > 1.01:
                    c_scale = min(1.22, 0.94 * style.table_handwritten_scale)
                    vx0 = min(o["x"] for o in line)
                    vx1 = max(o["x"] + o["w"] for o in line)
                    vy0 = min(o["y"] for o in line)
                    vy1 = max(o["y"] + o["h"] for o in line)
                    vcx, vcy = 0.5 * (vx0 + vx1), 0.5 * (vy0 + vy1)
                    for o in line + parts[key]:
                        if "w" in o and "h" in o:
                            ocx, ocy = o["x"] + o["w"] / 2, o["y"] + o["h"] / 2
                            o["w"] *= c_scale
                            o["h"] *= c_scale
                            o["x"] = vcx + c_scale * (ocx - vcx) - o["w"] / 2
                            o["y"] = vcy + c_scale * (ocy - vcy) - o["h"] / 2
                            if "baseline_y" in o:
                                o["baseline_y"] = vcy + c_scale * (o["baseline_y"] - vcy)
                                o["font_size_px"] *= c_scale
                                o["scale"] *= c_scale
                cx = (min(g["x"] for g in line) + max(g["x"] + g["w"] for g in line)) / 2
                cap_jitter = max(-26.0 * unit, min(26.0 * unit, hand.gauss(0, 12.0 * unit))) if style.table_natural_wander else 0.0
                if style.organic_layout:
                    cap_jitter = hand.choice((-1, 1)) * hand.uniform(26, 64) * unit
                for obj in line + parts[key]:
                    _shift(obj, line[0]["caption_center_x"] + cap_jitter - cx, 0)
            _fit_group(line + parts[key], line_bounds)
            # Final safety pass: ensure no glyph grazed a printed red rule after harmonization/fit.
            if rich and printed and not table and page.get("stationery_profiles"):
                _clear_printed_rules(line, parts[key], page, index, unit, by_id, style=style,
                                     prose=True, equations=True)
        if style.line_end_squeeze and display:
            # Final rule fitting can leave a hat wider than its target, or a
            # side limit intruding into the integral. Move limits as a group.
            for part in parts[key]:
                if (part.get("type") == "accent_hat" and part.get("target_glyph_id") in by_id
                        and len(part.get("target_glyph_ids", [])) == 1):
                    target = by_id[part["target_glyph_id"]]
                    part["w"] = min(part["w"], target["w"])
                    part["x"] = clamp(part["x"], target["x"], target["x"] + target["w"] - part["w"])
                if part.get("type") == "big_int" and part.get("limit_mode") == "side":
                    for role in ("limit_lower", "limit_upper"):
                        limits = [g for g in line if g.get("limit_owner_id") == part["id"]
                                  and g["ast_role"] == role]
                        if not limits:
                            continue
                        x0 = min(g["x"] for g in limits)
                        x1 = max(g["x"] + g["w"] for g in limits)
                        stop = min((o["x"] for o in line + parts[key] if o["x"] >= x1),
                                   default=line_bounds[2])
                        shift = min(part["x"] + part["w"] + unit - x0, stop - unit - x1)
                        if shift > 0:
                            for g in limits:
                                _shift(g, shift)
        if organic_display:
            _tilt_display(line + parts[key], page, index, unit, display_rng)
        if style.organic_layout and "caption_center_x" in line[0] and page.get("stationery_profiles"):
            _rest_on_rule(line + parts[key], page["stationery_profiles"][index],
                          bounds, -.8, unit, lettering=True)
        previous_row = row

    for index, cells in table_rows.items():
        table_rng = Random(f"table:{page_seed}:{page['page_index']}:{index}")
        _place_table_row(cells, page["stationery_profiles"][index], bounds, unit, style, table_rng)


def perturb_layout(layout_ast, seed=0, *, ruled_paper=None, style=None):
    """Return an independent, deterministic layout. Scale is baked into w/h."""
    result = deepcopy(layout_ast)
    resolved_style = resolve_style(style if style is not None else result.get("style"))
    rng = Random(seed)
    if ruled_paper is None:
        ruled_paper = result.get("layout", {}).get("ruled_paper", False)
    result["perturbation"] = {"seed": seed, "ruled_paper": ruled_paper, "style": resolved_style.name}
    result["style"] = resolved_style.name
    for page in result["pages"]:
        hand = Random(f"hand:{seed}:{page['page_index']}")
        _perturb_page(page, rng, ruled_paper, result.get("layout", {}), hand, seed, resolved_style)
    return result
