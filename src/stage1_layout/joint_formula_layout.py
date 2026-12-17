"""Side-effect-free joint 2-row formula docking and 2D occupancy cooperation."""

from copy import deepcopy
from functools import partial
from dataclasses import dataclass
from math import radians, tan

from .math_layout import (
    equation_profile,
    layout_compact_one_row_big_op,
    layout_two_row_equation,
    profile_band,
    shift_obj,
)

SENTENCE_END = frozenset("。！？!?；;")
CONCLUSION_STARTS = ("故", "即", "从而", "因此", "所以", "可见", "于是", "其中", "此时")


@dataclass(frozen=True)
class OccupiedSpan:
    x0: float
    x1: float
    y0: float
    y1: float
    role: str
    blocks_prose: bool


def classify_two_row_dockability(eq_obj, items, full_w, unit, *, style=None):
    """Return True only when a 2-row display formula is structurally suitable for right-docking."""
    prof = equation_profile(eq_obj, [o for _, o in items], unit) if eq_obj else None
    if not prof:
        return False, prof
    # Reject multi-factor nested compound theorems unless full-line packing is active and width checks pass.
    if not (style and style.pack_lines_full):
        if prof["fraction_depth"] >= 2 and (prof["top_level_fraction_count"] >= 3 or prof["has_spanning_delims"]):
            return False, prof
    return True, prof


def measure_lower_row_occupancy(vis, profiles, lower_row, bounds, unit):
    """Measure exact 2D spans of a 2-row equation that intrude into `lower_row`."""
    lo2, hi2 = profile_band(
        profiles, lower_row, bounds[0] + 24.0 * unit, bounds[2] - 24.0 * unit,
        bounds[1], bounds[3], 4.5 * unit,
    )
    # Normal prose Hanzi on lower_row sit in the lower ~64 px above the lower red rule.
    prose_top = hi2 - 66.0 * unit
    spans = []
    for o in vis:
        ox0 = o["x"]
        ox1 = o["x"] + o["w"]
        oy0 = o["y"]
        oy1 = o["y"] + o["h"]
        if o.get("type") == "frac_bar":
            ox0 -= o.get("left_ext_px", 3.0 * unit)
            ox1 += o.get("right_ext_px", 5.5 * unit)
            rise = 0.5 * o["w"] * tan(radians(4.0)) + 2.0 * unit
            oy0 -= rise
            oy1 += rise
        if oy1 <= lo2 - 3.0 * unit:
            continue
        pad_x = 18.0 * unit
        pad_y = 6.0 * unit
        blocks_prose = (oy1 + pad_y) > prose_top
        spans.append(OccupiedSpan(
            x0=ox0 - pad_x,
            x1=ox1 + pad_x,
            y0=oy0 - pad_y,
            y1=oy1 + pad_y,
            role=o.get("type") or o.get("ast_role") or "glyph",
            blocks_prose=blocks_prose,
        ))
    return spans, lo2, hi2


def extract_leading_complete_clause(seg_items):
    """If `seg_items` starts with a short complete conclusion sentence (ending in '。'/'；'), split cleanly.

    Returns (clause_items, rest_items, clause_text) or None if no valid short conclusion clause exists.
    """
    glyphs = [o for k, o in seg_items if k == "glyphs"]
    if not glyphs:
        return None
    eq_items = {}
    for k, o in seg_items:
        if o.get("eq_id"):
            eq_items.setdefault(o["eq_id"], []).append((k, o))

    # Build reading-order prefix text to verify conclusion semantics.
    lead_chars = []
    for g in glyphs[:6]:
        if not g.get("eq_id"):
            lead_chars.append(g["text"])
        else:
            break
    lead_str = "".join(lead_chars)
    if not any(lead_str.startswith(p) for p in CONCLUSION_STARTS):
        return None

    # Find the first sentence-ending punctuation outside equations.
    split_glyph_idx = None
    clause_unit_count = 0
    seen_eq = set()
    for idx, g in enumerate(glyphs):
        eq_id = g.get("eq_id")
        if eq_id:
            if eq_id not in seen_eq:
                seen_eq.add(eq_id)
                clause_unit_count += 1
        else:
            clause_unit_count += 1
            if g["text"] in "。！？!?":
                split_glyph_idx = idx
                break
    if split_glyph_idx is None:
        return None
    # Require a substantive complete sentence (at least 5 units, at most 16 units) with real remainder.
    if clause_unit_count < 5 or clause_unit_count > 16:
        return None
    if split_glyph_idx + 1 >= len(glyphs):
        # Entire block is just this short sentence — still valid!
        return list(seg_items), [], lead_str

    clause_glyph_ids = {id(g) for g in glyphs[:split_glyph_idx + 1]}
    clause_eq_ids = {g["eq_id"] for g in glyphs[:split_glyph_idx + 1] if g.get("eq_id")}
    clause_items = []
    rest_items = []
    for k, o in seg_items:
        eq_id = o.get("eq_id")
        if (eq_id and eq_id in clause_eq_ids) or (k == "glyphs" and id(o) in clause_glyph_ids):
            clause_items.append((k, o))
        else:
            rest_items.append((k, o))
    if not clause_items:
        return None
    return clause_items, rest_items, lead_str


def evaluate_joint_two_row_dock(
    eq_items,
    last_prose_row,
    last_prose_items,
    next_unit,
    profiles,
    rules,
    bounds,
    pitch,
    unit,
    em_est,
    layout_rng,
    reflow_fn,
    *,
    style,
    just_docked=False,
    rule_right=None,
    next_next_unit=None,
):
    """Evaluate non-mutating candidates (D standalone, C leave lower blank, B complete clause, A underpass).

    Returns a dict describing the chosen plan:
      - mode: "standalone" | "dock_blank" | "dock_clause"
      - docked_items: laid-out equation items (when docked)
      - dock_left_guard: min safe x for the docked equation
      - prose_right_guard: max safe x for prev_row prose
      - clause_group: [(clause_line_items, base)] when mode == "dock_clause"
      - rest_meta: updated remainder of next_unit when mode == "dock_clause" (or None if fully consumed)
    """
    if just_docked or last_prose_row is None or last_prose_items is None:
        return {"mode": "standalone"}
    if last_prose_row + 1 >= len(rules):
        return {"mode": "standalone"}

    eq_objs = [o for k, o in eq_items if k == "equations"]
    eq_obj = eq_objs[0] if eq_objs else None
    vis_raw = [o for _, o in eq_items if "ast_role" in o or "type" in o]
    if not vis_raw:
        return {"mode": "standalone"}

    full_w = bounds[2] - bounds[0]
    dockable, prof = classify_two_row_dockability(eq_obj, eq_items, full_w, unit, style=style)
    if not dockable:
        return {"mode": "standalone"}

    use_compact_one_row = bool(
        style.pack_lines_full
        and prof["fraction_depth"] == 0
        and prof.get("big_int_count", 0) <= 1
        and prof.get("stacked_sum_count", 0) <= 1
    )
    row_span = 1 if use_compact_one_row else 2
    if row_span == 2 and last_prose_row + 1 >= len(rules):
        return {"mode": "standalone"}

    prev_vis = [o for _, o in last_prose_items if "ast_role" in o or "type" in o]
    if not prev_vis:
        return {"mode": "standalone"}
    prev_x0 = min(o["x"] for o in prev_vis)
    prev_x1 = max(o["x"] + o["w"] for o in prev_vis)
    prev_used = prev_x1 - bounds[0]
    # Lead-in line must have substantial prose on the left yet leave room on the right.
    if prev_used < 0.14 * full_w or prev_used > 0.64 * full_w:
        return {"mode": "standalone"}

    # Do not dock after a line ending with a full sentence period (unrelated previous sentence).
    prev_glyphs = [o for k, o in last_prose_items if k == "glyphs"]
    if prev_glyphs and prev_glyphs[-1].get("text") in "。！？!?":
        return {"mode": "standalone"}

    layout_eq = layout_compact_one_row_big_op if use_compact_one_row else partial(
        layout_two_row_equation, allow_internal_rule_crossing=style.allow_internal_rule_crossing,
    )
    # Trial 1: measure standalone size on a clean deepcopy to enforce width cap & >= 92% scale floor.
    standalone_trial = deepcopy(eq_items)
    layout_eq(standalone_trial, profiles, last_prose_row, bounds, unit, target_left=bounds[0] + 1.5 * em_est)
    st_vis = [o for _, o in standalone_trial if "ast_role" in o or "type" in o]
    st_w = max(o["x"] + o["w"] for o in st_vis) - min(o["x"] for o in st_vis)
    max_w_frac = 0.48 if style.pack_lines_full else 0.42
    if st_w > max_w_frac * full_w:
        return {"mode": "standalone"}

    # Natural writing gap after preceding prose (0.45..0.85 em), NEVER artificially pushed to far right!
    gap = layout_rng.uniform(0.45, 0.78) * em_est if style.pack_lines_full else layout_rng.uniform(0.48, 0.82) * em_est
    right_margin = 10.0 * unit if style.pack_lines_full else 0.40 * em_est
    max_dock_x1 = bounds[2] - right_margin
    dock_max_w = None
    if prev_x1 + gap + st_w > max_dock_x1:
        min_gap = (0.32 if style.pack_lines_full else 0.35) * em_est
        gap = max(min_gap, max_dock_x1 - st_w - prev_x1)
        if prev_x1 + gap + st_w > max_dock_x1:
            avail_dock_w = max_dock_x1 - (prev_x1 + min_gap)
            if style.pack_lines_full and not use_compact_one_row and avail_dock_w >= 0.88 * st_w:
                gap = min_gap
                dock_max_w = avail_dock_w - 6.0 * unit
            else:
                return {"mode": "standalone"}

    dock_left = prev_x1 + gap
    docked_trial = deepcopy(eq_items)
    if dock_max_w is not None:
        layout_eq(docked_trial, profiles, last_prose_row, bounds, unit, target_left=dock_left, max_width=dock_max_w)
    else:
        layout_eq(docked_trial, profiles, last_prose_row, bounds, unit, target_left=dock_left)
    d_vis = [o for _, o in docked_trial if "ast_role" in o or "type" in o]
    d_x0 = min(o["x"] for o in d_vis)
    d_x1 = max(o["x"] + o["w"] for o in d_vis)
    # Verify final docked equation stays cleanly right of prev_x1 and inside right margin.
    max_d_x1 = bounds[2] - (10.0 if style.pack_lines_full else 18.0) * unit
    if d_x0 < prev_x1 + 0.28 * em_est or d_x1 > max_d_x1:
        return {"mode": "standalone"}
    # Verify scale wasn't crushed relative to standalone layout.
    min_scale_ratio = 0.88 if dock_max_w is not None else 0.92
    if (d_x1 - d_x0) < min_scale_ratio * st_w:
        return {"mode": "standalone"}

    # Measure true 2D occupancy on lower row (`last_prose_row + 1`) when spanning 2 rows.
    lower_row = last_prose_row + 1
    if row_span == 2:
        spans, lo2, hi2 = measure_lower_row_occupancy(d_vis, profiles, lower_row, bounds, unit)
        blocking_spans = [s for s in spans if s.blocks_prose]
        lower_prose_limit = (
            min(s.x0 for s in blocking_spans) if blocking_spans
            else (min(s.x0 for s in spans) if spans else bounds[2] - 20.0 * unit)
        )
    else:
        lower_prose_limit = bounds[2] - 20.0 * unit

    prose_right_guard = d_x0 - 16.0 * unit
    dock_left_guard = prev_x1 + 16.0 * unit

    # Candidate T (highest priority when space remains to the right of the docked equation on `last_prose_row`):
    # append a short complete conclusion sentence (e.g. '故 H_n 严格对称正定。') directly after the formula!
    if next_unit is not None and next_unit[0] in ("paragraph", "list_item") and next_unit[3] is not None:
        seg_items_orig, sub_id, seg_kind, seg_no_indent, p_bias = next_unit[3]
        split = extract_leading_complete_clause(seg_items_orig)
        if split is not None:
            clause_orig, rest_orig, _ = split
            trail_gap = layout_rng.uniform(0.36, 0.58) * em_est
            trail_left = d_x1 + trail_gap
            trail_right = bounds[2] - 8.0 * unit
            if trail_right - trail_left >= 4.5 * em_est:
                trail_bounds = [trail_left - 6.0 * unit, bounds[1], trail_right + 12.0 * unit, bounds[3]]
                clause_trial = deepcopy(clause_orig)
                trial_meta = reflow_fn(
                    clause_trial, f"{sub_id}_tr", seg_kind, trail_bounds, pitch, unit,
                    no_indent=True, compact_done=True, mutate=False,
                    style=style, layout_rng=layout_rng, page_left_bias=0.0,
                    first_line_right_limit=trail_right, constrained_first_line=True,
                )
                if len(trial_meta) == 1:
                    clause_w, clause_cap = trial_meta[0]
                    if clause_w <= clause_cap + 2.0 * unit:
                        clause_commit = deepcopy(clause_orig)
                        clause_group = reflow_fn(
                            clause_commit, f"{sub_id}_tr", seg_kind, trail_bounds, pitch, unit,
                            no_indent=True, compact_done=True, mutate=True,
                            style=style, layout_rng=layout_rng, page_left_bias=0.0,
                            first_line_right_limit=trail_right, constrained_first_line=True,
                        )
                        c_vis = [o for _, o in clause_group[0][0] if "ast_role" in o or "type" in o]
                        if c_vis:
                            c_x0 = min(o["x"] for o in c_vis)
                            dx_t = trail_left - c_x0
                            if abs(dx_t) > 0.1:
                                for _, o in clause_group[0][0]:
                                    shift_obj(o, dx_t, 0.0)
                            c_x1 = max(o["x"] + o["w"] for o in c_vis)
                            if c_x1 <= trail_right:
                                for k_c, obj_c in clause_group[0][0]:
                                    if k_c == "glyphs":
                                        obj_c["line_left_bound"] = d_x1 + 14.0 * unit
                                        obj_c["line_right_bound"] = trail_right
                                for k_d, obj_d in docked_trial:
                                    if k_d == "glyphs" or "type" in obj_d:
                                        obj_d["line_left_bound"] = min(d_x0 - 4.0 * unit, dock_left_guard)
                                        obj_d["line_right_bound"] = trail_left - 12.0 * unit
                                        obj_d["docked_right"] = True
                                rest_unit = None
                                if rest_orig:
                                    rest_commit = deepcopy(rest_orig)
                                    rest_group = reflow_fn(
                                        rest_commit, f"{sub_id}_rs", seg_kind, bounds, pitch, unit,
                                        no_indent=True, compact_done=True, mutate=True,
                                        style=style, layout_rng=layout_rng, page_left_bias=p_bias,
                                        rule_right=rule_right,
                                    )
                                    rest_meta = (rest_commit, f"{sub_id}_rs", seg_kind, True, p_bias)
                                    rest_unit = (seg_kind, max(1, len(rest_group)), rest_group, rest_meta)
                                return {
                                    "mode": "dock_trail",
                                    "row_span": row_span,
                                    "docked_items": docked_trial,
                                    "prose_right_guard": prose_right_guard,
                                    "clause_group": clause_group,
                                    "rest_unit": rest_unit,
                                }

    # Candidate B: check whether next_unit begins with a complete conclusion sentence fitting safely on lower_row.
    if row_span == 2 and next_unit is not None and next_unit[0] in ("paragraph", "list_item") and next_unit[3] is not None:
        seg_items_orig, sub_id, seg_kind, seg_no_indent, p_bias = next_unit[3]
        split = extract_leading_complete_clause(seg_items_orig)
        if split is not None:
            clause_orig, rest_orig, _ = split
            # Check if the docked equation ended with a comma (sentence continuation -> flush/subtle indent).
            eq_glyphs = [o for k, o in docked_trial if k == "glyphs"]
            rightmost_eq_g = max(eq_glyphs, key=lambda g: g["x"]) if eq_glyphs else None
            eq_ends_comma = bool(rightmost_eq_g and rightmost_eq_g.get("text") in ",，")
            clause_no_indent = seg_no_indent or eq_ends_comma
            clause_limit = lower_prose_limit
            # Only attempt Candidate B if there is comfortable width for the complete clause on 1 single row.
            if clause_limit - bounds[0] >= 5.5 * em_est:
                clause_trial = deepcopy(clause_orig)
                trial_meta = reflow_fn(
                    clause_trial, f"{sub_id}_cl", seg_kind, bounds, pitch, unit,
                    no_indent=clause_no_indent, compact_done=True, mutate=False,
                    style=style, layout_rng=layout_rng, page_left_bias=p_bias,
                    first_line_right_limit=clause_limit, constrained_first_line=True,
                )
                if len(trial_meta) == 1:
                    clause_w, clause_cap = trial_meta[0]
                    if clause_w <= clause_cap + 2.0 * unit:
                        # Commit Candidate B cleanly on fresh deepcopies!
                        clause_commit = deepcopy(clause_orig)
                        clause_group = reflow_fn(
                            clause_commit, f"{sub_id}_cl", seg_kind, bounds, pitch, unit,
                            no_indent=clause_no_indent, compact_done=True, mutate=True,
                            style=style, layout_rng=layout_rng, page_left_bias=p_bias,
                            first_line_right_limit=clause_limit, constrained_first_line=True,
                        )
                        c_vis = [o for _, o in clause_group[0][0] if "ast_role" in o or "type" in o]
                        c_x1 = max(o["x"] + o["w"] for o in c_vis) if c_vis else bounds[0]
                        if c_x1 <= clause_limit - 4.0 * unit:
                            # Lock clause right bound and keep docked equation clear of prev_row prose.
                            for k_c, obj_c in clause_group[0][0]:
                                if k_c == "glyphs":
                                    obj_c["line_right_bound"] = clause_limit
                            for k_d, obj_d in docked_trial:
                                if k_d == "glyphs" or "type" in obj_d:
                                    obj_d["line_left_bound"] = min(d_x0 - 4.0 * unit, dock_left_guard)
                                    obj_d["docked_right"] = True
                            rest_unit = None
                            if rest_orig:
                                rest_commit = deepcopy(rest_orig)
                                rest_group = reflow_fn(
                                    rest_commit, f"{sub_id}_rs", seg_kind, bounds, pitch, unit,
                                    no_indent=True, compact_done=True, mutate=True,
                                    style=style, layout_rng=layout_rng, page_left_bias=p_bias,
                                    rule_right=rule_right,
                                )
                                rest_meta = (rest_commit, f"{sub_id}_rs", seg_kind, True, p_bias)
                                rest_unit = (seg_kind, max(1, len(rest_group)), rest_group, rest_meta)
                            return {
                                "mode": "dock_clause",
                                "row_span": 2,
                                "docked_items": docked_trial,
                                "prose_right_guard": prose_right_guard,
                                "clause_group": clause_group,
                                "rest_unit": rest_unit,
                            }

    # Candidate B2: in full-line packing mode, allow a multi-line following paragraph (not paired with
    # another 2-row display math) to start cleanly on the free left half of `lower_row` when it saves a full row!
    if (row_span == 2 and style.pack_lines_full
            and next_unit is not None and next_unit[0] in ("paragraph", "list_item")
            and next_unit[1] >= 2 and next_unit[3] is not None
            and not (next_next_unit is not None and next_next_unit[0] == "display_math" and next_next_unit[1] == 2)
            and lower_prose_limit - bounds[0] >= 10.5 * em_est):
        seg_items_orig, sub_id, seg_kind, seg_no_indent, p_bias = next_unit[3]
        wrap_commit = deepcopy(seg_items_orig)
        wrap_group = reflow_fn(
            wrap_commit, f"{sub_id}_wr", seg_kind, bounds, pitch, unit,
            no_indent=seg_no_indent, compact_done=True, mutate=True,
            style=style, layout_rng=layout_rng, page_left_bias=p_bias,
            first_line_right_limit=lower_prose_limit, constrained_first_line=True,
            rule_right=rule_right,
        )
        if 2 <= len(wrap_group) <= next_unit[1]:
            first_line_items = wrap_group[0][0]
            first_prose_g = [o for k_o, o in first_line_items if k_o == "glyphs" and not o.get("eq_id")]
            first_vis = [o for _, o in first_line_items if "ast_role" in o or "type" in o]
            first_x1 = max((o["x"] + o["w"] for o in first_vis), default=bounds[0])
            if len(first_prose_g) >= 10 and first_x1 <= lower_prose_limit - 4.0 * unit:
                for k_c, obj_c in first_line_items:
                    if k_c == "glyphs":
                        obj_c["line_right_bound"] = lower_prose_limit
                for k_d, obj_d in docked_trial:
                    if k_d == "glyphs" or "type" in obj_d:
                        obj_d["line_left_bound"] = min(d_x0 - 4.0 * unit, dock_left_guard)
                        obj_d["docked_right"] = True
                rest_group = wrap_group[1:]
                rest_unit = (seg_kind, len(rest_group), rest_group, None)
                return {
                    "mode": "dock_wrap",
                    "row_span": 2,
                    "docked_items": docked_trial,
                    "prose_right_guard": prose_right_guard,
                    "clause_group": [wrap_group[0]],
                    "rest_unit": rest_unit,
                }

    # Candidate C: dock on [last_prose_row, last_prose_row + row_span - 1], leave lower left clean.
    for k_d, obj_d in docked_trial:
        if k_d == "glyphs" or "type" in obj_d:
            obj_d["line_left_bound"] = min(d_x0 - 4.0 * unit, dock_left_guard)
            obj_d["docked_right"] = True
    return {
        "mode": "dock_blank",
        "row_span": row_span,
        "docked_items": docked_trial,
        "prose_right_guard": prose_right_guard,
    }
