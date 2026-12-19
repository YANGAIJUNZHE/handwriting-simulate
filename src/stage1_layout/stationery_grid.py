"""Paginate measured lines on the printed grid, with handwriting-aware reflow and formula economy."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from math import ceil
from random import Random
from statistics import median

from ..writing_style import LEGACY_STYLE, resolve_style
from .joint_formula_layout import evaluate_joint_two_row_dock
from .line_fitting import (
    _build_eq_clusters,
    compress_eq_horizontally,
    compression_penalty,
    line_elastic_budget,
    semantic_break_cost,
    solve_weighted_compression,
)
from .math_layout import (
    REL_SYMS,
    _recompute_eq_box,
    compact_equation,
    equation_axis_y,
    equation_profile,
    is_inline_mergeable,
    layout_two_row_equation,
    needs_two_rows,
    normalize_single_row_big_sum,
    profile_band,
    profile_y,
    shift_obj,
    tighten_inline_fraction_vertical,
)


OPEN_PUNCT = frozenset("（【《“‘([{")
CLOSE_PUNCT = frozenset("。，、；：）】》”’！？.,;)")
SENTENCE_END = frozenset("。！？!?")


def grid_settings(layout, geometry):
    """Reserve the inner edges of both bars plus nib and rotation clearance."""
    top, bottom = geometry.profiles[0], geometry.profiles[-1]
    y0 = max(y for x, y in top) + geometry.top_bar_height_frac / 2
    y1 = min(y for x, y in bottom) - geometry.bottom_bar_height_frac / 2
    left = max(profile[0][0] for profile in geometry.profiles)
    right = min(profile[-1][0] for profile in geometry.profiles)
    return dict(ruled_paper=True, top_mm=y0 * layout.height_mm + .65,
                bottom_mm=(1 - y1) * layout.height_mm + .65,
                left_mm=left * layout.width_mm + .6, right_mm=(1 - right) * layout.width_mm + .6,
                rule_spacing_mm=geometry.rule_spacing_mm * layout.height_mm / 297)


def _page_number(page, geometry):
    if geometry.page_num_x_frac is None:
        return
    w, h = page["width_px"], page["height_px"]
    text = str(page["page_index"] + 1)
    cx, cy = w * geometry.page_num_x_frac, h * geometry.page_num_y_frac
    size = min(.84 * h * geometry.page_num_height_frac, .84 * w * geometry.page_num_width_frac / (.76 * len(text)))
    x = cx - .38 * size * len(text)
    key = f"footer-{text}"
    for i, digit in enumerate(text):
        width = size * (.38 if digit == "1" else .59)
        page["glyphs"].append(dict(
            id=f"{key}-{i}", text=digit, symbol_id=digit, kind="digit", block_kind="page_number",
            block_id=key, line_id=key, eq_id=None, ast_role="none", bold=False, italic=False,
            x=x + .38 * size - width / 2, y=cy - size / 2, w=width, h=size, font_size_px=size,
            baseline_y=cy + size / 2))
        x += .76 * size


def _natural_prose_advance(glyph, *, rich=False):
    """Estimate handwritten advance matching Stage 3's _advance_mixed_line."""
    em = glyph.get("font_size_px", 54.0)
    advance = glyph.get("advance", em)
    w = glyph["w"]
    if glyph["kind"] == "punctuation":
        return max(w + 0.14 * em, 0.66 * advance)
    if glyph["kind"] == "hanzi":
        return 0.44 * advance + 0.56 * (w + (0.102 if rich else 0.078) * em)
    return 0.42 * advance + 0.58 * (w + 0.08 * em)


def _shorten_prose_hyphens(items, unit):
    """Trim overly wide KaiTi prose hyphens (e.g. IEEE-754, 2-范数) to natural handwritten width."""
    for k, o in items:
        if k == "glyphs" and not o.get("eq_id") and o.get("symbol_id") == "-":
            new_w = max(min(o["w"], 14.0 * unit), o["w"] * 0.60)
            o["x"] += (o["w"] - new_w) / 2
            o["w"] = new_w
            if "advance" in o:
                o["advance"] = min(o["advance"], new_w + 6.0 * unit)


def _sample_right_reserve(rng, em):
    u = rng.random()
    if u < 0.55:
        return rng.uniform(0.30, 0.95) * em
    if u < 0.85:
        return rng.uniform(0.95, 1.75) * em
    return rng.uniform(1.75, 2.80) * em


def _math_breaks(equation, unit):
    """Offer cuts only between whole clusters, outside paired delimiters."""
    visible = [o for k, o in equation["members"] if k != "equations"]
    if any(o.get("type") == "delim" for o in visible):
        return [equation]
    clusters = _build_eq_clusters(visible, unit)
    pairs = {"(": ")", "[": "]", "{": "}", "‖": "‖", "|": "|", "⟨": "⟩"}
    operators = REL_SYMS | set("+-−×,;")
    stack, cuts = [], []
    previous = None
    for i, (_, _, members) in enumerate(clusters):
        bases = [o for o in members if o.get("ast_role") in ("base", "hat_target")]
        for g in sorted(bases, key=lambda o: o["x"]):
            ch = g["text"]
            if stack and ch == stack[-1]:
                stack.pop()
            elif ch in pairs:
                stack.append(pairs[ch])
            elif ch in pairs.values():
                return [equation]
            elif (not stack and len(members) == 1 and ch in operators
                  and i and i + 1 < len(clusters) and previous not in operators
                  and g.get("op_role") != "unary_minus"):
                cuts.append(i + 1)
            previous = ch
    if stack or not cuts:
        return [equation]

    pieces = []
    start = 0
    for end in cuts + [len(clusters)]:
        ids = {id(o) for _, _, group in clusters[start:end] for o in group}
        members = [(k, o) for k, o in equation["members"] if id(o) in ids]
        if not any(k == "glyphs" for k, _ in members):
            return [equation]
        x = clusters[start][0]
        pieces.append(dict(equation, x=x, w=clusters[end - 1][1] - x,
                           members=members, fragment=start))
        start = end
    return pieces


def _join_math_fragments(units, equations):
    """Materialize only selected breaks, with one equation box per physical line."""
    joined = []
    for u in units:
        if "fragment" not in u:
            joined.append(u)
        elif joined and joined[-1].get("eq_id") == u["eq_id"]:
            prev = joined[-1]
            prev["members"].extend(u["members"])
            prev["w"] = u["x"] + u["w"] - prev["x"]
        else:
            joined.append(dict(u, members=list(u["members"])))
    for u in joined:
        if "fragment" not in u:
            continue
        eq = equations[u["eq_id"]].copy()
        if u["fragment"]:
            eq["eq_id"] += f'_part{u["fragment"]}'
            for _, obj in u["members"]:
                obj["eq_id"] = eq["eq_id"]
        _recompute_eq_box(eq, [o for _, o in u["members"]])
        u["members"].append(("equations", eq))
    return joined


_GAP_RECOVERY = .66
_TAPER_EM = 10.
_MAX_NARROWING = .18


def _end_budget(width, em, gaps, floors):
    # A linear scale ramp from 1 to .82 saves 9% of the last ten em.
    spacing = _GAP_RECOVERY * sum(max(0, g - f) for g, f in zip(gaps, floors))
    return spacing + .5 * _MAX_NARROWING * min(width - spacing, _TAPER_EM * em)


def _squeeze_end(units, gaps, floors, width, deficit, em):
    """Map both edges of every ink box through one monotone horizontal curve."""
    budget = _end_budget(width, em, gaps, floors)
    intensity = min(1., deficit / max(budget, 1e-6))
    for i, (gap, floor) in enumerate(zip(gaps, floors)):
        cut = _GAP_RECOVERY * intensity * max(0., gap - floor)
        gaps[i] -= cut
        deficit -= cut
        width -= cut
    span = max(1e-6, min(width, _TAPER_EM * em))
    saving = min(.5 * _MAX_NARROWING * span, max(0., deficit))

    def mapped(x):
        t = max(0., (x - width + span) / span)
        return x - saving * t * t

    cursor = 0.
    for i, u in enumerate(units):
        if i:
            gap = gaps[i - 1]
            gaps[i - 1] = mapped(cursor + gap) - mapped(cursor)
            cursor += gap
        end = cursor + u["w"]
        if end > width - span:
            for _, obj in u["members"]:
                x = cursor + obj["x"] - u["x"]
                w = mapped(x + obj["w"]) - mapped(x)
                if obj["w"] > 0:
                    obj["end_scale"] = w / obj["w"]
                obj["x"] = u["x"] + mapped(x) - mapped(cursor)
                obj["w"] = w
            u["w"] = mapped(end) - mapped(cursor)
        cursor = end
    return intensity


def _reflow_prose_block(items, block_id, block_kind, bounds, pitch, unit, *,
                        no_indent=False, compact_done=False, mutate=True,
                        style=LEGACY_STYLE, layout_rng=None, page_left_bias=0.0,
                        first_line_right_limit=None, constrained_first_line=False,
                        rule_right=None):
    """Re-break a paragraph or list item using handwriting widths & anti-orphan DP."""
    glyphs = [o for k, o in items if k == "glyphs"]
    if not glyphs:
        return []

    eq_objs = {o["eq_id"]: o for k, o in items if k == "equations"}
    eq_items = defaultdict(list)
    for k, o in items:
        if o.get("eq_id"):
            eq_items[o["eq_id"]].append((k, o))

    if not compact_done:
        _shorten_prose_hyphens(items, unit)
        for eq_id, eq_obj in eq_objs.items():
            compact_equation(eq_obj, [o for _, o in eq_items[eq_id]], unit)

    # Extract raw reading-order units: either an equation or a single prose glyph.
    units = []
    seen_eqs = set()
    for g in glyphs:
        eq_id = g.get("eq_id")
        if eq_id:
            if eq_id in seen_eqs:
                continue
            seen_eqs.add(eq_id)
            members = eq_items[eq_id]
            eq_obj = eq_objs[eq_id]
            vis = [o for _, o in members if o is not eq_obj]
            bases = [o["baseline_y"] for o in vis if o.get("ast_role") in ("base", "none", "hat_target")]
            base = median(bases) if bases else eq_obj["y"] + eq_obj["h"] * 0.72
            axis = equation_axis_y(vis)
            units.append(dict(
                kind="eq", eq_id=eq_id, members=members,
                x=eq_obj["x"], w=eq_obj["w"], base=base, axis=axis,
                em=median([o["font_size_px"] for o in vis if "font_size_px" in o] or [50.0 * unit]),
                space_before=False,
            ))
        else:
            units.append(dict(
                kind="glyph", glyph=g, members=[("glyphs", g)],
                x=g["x"], w=g["w"], base=g["baseline_y"],
                em=g["font_size_px"], text=g["text"], gkind=g["kind"],
                space_before=False,
            ))

    # Detect genuine word spaces between consecutive Latin/digit prose glyphs.
    for prev, cur in zip(units, units[1:]):
        if prev["kind"] == "glyph" and cur["kind"] == "glyph":
            pg, cg = prev["glyph"], cur["glyph"]
            if pg["line_id"] == cg["line_id"]:
                orig_blank = cg.get("origin_x", cg["x"]) - (
                    pg.get("origin_x", pg["x"]) + pg.get("advance", pg["w"])
                )
                if orig_blank > 0.18 * pg["font_size_px"]:
                    cur["space_before"] = True
                    if mutate:
                        cg["space_before"] = True
            else:
                if pg["kind"] in ("latin", "digit") and cg["kind"] in ("latin", "digit"):
                    cur["space_before"] = True
                    if mutate:
                        cg["space_before"] = True

    em = median([u["em"] for u in units]) if units else 54.0 * unit

    squeeze = style.line_end_squeeze
    if squeeze:
        units = [piece for u in units for piece in (
            _math_breaks(u, unit) if u["kind"] == "eq" and not eq_objs[u["eq_id"]].get("display")
            else [u])]

    # Group raw units into indivisible inline atoms.
    atoms = []
    i = 0
    while i < len(units):
        u = units[i]
        if u["kind"] == "glyph" and u["gkind"] in ("latin", "digit"):
            group = [u]
            j = i + 1
            while j < len(units):
                nxt = units[j]
                if nxt["kind"] != "glyph" or nxt["space_before"]:
                    break
                if nxt["gkind"] in ("latin", "digit") or nxt["text"] in "-.%–":
                    group.append(nxt)
                    j += 1
                    if nxt["text"] in "-–":
                        break
                else:
                    break
            atoms.append(group)
            i = j
        else:
            atoms.append([u])
            i += 1

    if block_kind == "list_item" and not no_indent and len(atoms) >= 2:
        first_txt = "".join(u.get("text", "") for u in atoms[0])
        if first_txt.endswith(".") and first_txt[:-1].isdigit():
            atoms[0].extend(atoms[1])
            del atoms[1]

    # Attach opening punctuation to FOLLOWING atom; closing punctuation to PRECEDING atom.
    merged = []
    pending_open = []
    for atom in atoms:
        if len(atom) == 1 and atom[0]["kind"] == "glyph" and atom[0]["text"] in OPEN_PUNCT:
            pending_open.extend(atom)
        else:
            if pending_open:
                merged.append(pending_open + atom)
                pending_open = []
            else:
                merged.append(atom)
    if pending_open:
        if merged:
            merged[-1].extend(pending_open)
        else:
            merged.append(pending_open)
    atoms = merged

    merged = []
    for atom in atoms:
        if (merged and len(atom) == 1 and atom[0]["kind"] == "glyph"
                and atom[0]["text"] in CLOSE_PUNCT):
            merged[-1].extend(atom)
        else:
            merged.append(atom)
    atoms = merged

    rich_adv = bool(style.constrained_line_fitting)

    def unit_gap(a, b):
        if b["space_before"]:
            return 0.27 * em
        if a["kind"] == "eq" and b["kind"] == "eq":
            if a["eq_id"] == b["eq_id"]:
                return b["x"] - a["x"] - a["w"]
            return 0.22 * em
        if a["kind"] == "eq" and b["kind"] == "glyph":
            if b["text"] in CLOSE_PUNCT:
                return 0.08 * em
            return 0.18 * em
        if a["kind"] == "glyph" and b["kind"] == "eq":
            if a["text"] in OPEN_PUNCT:
                return 0.08 * em
            return 0.18 * em
        ag, bg = a["glyph"], b["glyph"]
        nat_gap = max(1.8 * unit, _natural_prose_advance(ag, rich=rich_adv) - ag["w"])
        if bg["text"] in CLOSE_PUNCT:
            nat_gap = max(1.5 * unit, nat_gap - 0.06 * em)
        if ag["text"] in OPEN_PUNCT:
            nat_gap = max(1.5 * unit, nat_gap - 0.04 * em)
        if (ag["kind"] == "hanzi") != (bg["kind"] == "hanzi") and (
                ag["kind"] != "punctuation" and bg["kind"] != "punctuation"):
            nat_gap = max(nat_gap, 0.16 * em)
        return nat_gap

    def unit_gap_floor(a, b):
        if b["space_before"]:
            return 0.16 * em
        if a["kind"] == "eq" and b["kind"] == "eq":
            if a["eq_id"] == b["eq_id"]:
                return unit_gap(a, b)
            return 4.8 * unit
        if a["kind"] == "eq" and b["kind"] == "glyph":
            return 2.5 * unit if b["text"] in CLOSE_PUNCT else 4.2 * unit
        if a["kind"] == "glyph" and b["kind"] == "eq":
            return 2.5 * unit if a["text"] in OPEN_PUNCT else 4.2 * unit
        return 1.6 * unit

    def atom_width(atom):
        total = atom[0]["w"]
        for a, b in zip(atom, atom[1:]):
            total += unit_gap(a, b) + b["w"]
        return total

    widths = [atom_width(a) for a in atoms]
    inter_gaps = [unit_gap(atoms[k][-1], atoms[k + 1][0]) for k in range(len(atoms) - 1)]

    pref_w = [0.0]
    pref_g = [0.0]
    for w in widths:
        pref_w.append(pref_w[-1] + w)
    for g in inter_gaps:
        pref_g.append(pref_g[-1] + g)

    def span_width(i0, j0):
        return (pref_w[j0] - pref_w[i0]) + (pref_g[j0 - 1] - pref_g[i0] if j0 - i0 > 1 else 0.0)

    left_edge, right_edge = bounds[0], bounds[2]
    nom_right_edge = min(right_edge, rule_right) if rule_right is not None else right_edge
    full_cap = (nom_right_edge - left_edge) - (6.0 * unit if style.pack_lines_full else 24.0 * unit)
    ragged = bool(style.ragged_right and layout_rng is not None)
    if ragged:
        # Derive a deterministic per-block RNG so dry-run & real reflow agree identically!
        b_rng = Random(f"reflow:{layout_rng.getstate()[1][0]}:{block_id}:{len(atoms)}")
        if no_indent:
            first_indent = 0.0
        elif block_kind == "paragraph":
            if style.pack_lines_full:
                first_indent = b_rng.uniform(0.65, 1.25) * em if len(atoms) < 18 else b_rng.uniform(1.20, 1.72) * em
            elif len(atoms) < 18:
                first_indent = b_rng.uniform(0.65, 1.45) * em
            else:
                first_indent = b_rng.uniform(1.35, 2.08) * em
        else:
            first_indent = 0.0
        cont_indent = b_rng.uniform(0.65, 1.15) * em if block_kind == "list_item" else 0.0
        para_bias = b_rng.gauss(0.0, 5.5 * unit)
        line_start_offsets = []
        prev_off = page_left_bias + para_bias
        for _ in range(max(1, len(atoms) // 6 + 6)):
            prev_off = page_left_bias * 0.35 + para_bias * 0.45 + 0.55 * prev_off + b_rng.gauss(0.0, style.line_start_sigma_px * unit)
            max_off = 32.0 * unit if style.pack_lines_full else 42.0 * unit
            clamped = max(3.0 * unit, min(max_off, 14.0 * unit + prev_off))
            line_start_offsets.append(clamped)
        if style.pack_lines_full:
            reserves = [b_rng.uniform(-0.10, 0.32) * em for _ in range(len(atoms) + 2)]
        else:
            reserves = [_sample_right_reserve(b_rng, em) for _ in range(len(atoms) + 2)]
    else:
        first_indent = 0.0 if no_indent else (1.90 * em if block_kind == "paragraph" else 0.0)
        cont_indent = 1.25 * em if block_kind == "list_item" else 0.0
        line_start_offsets = None
        reserves = None

    def atom_tail_char(idx_atom):
        last_u = atoms[idx_atom][-1]
        return last_u.get("text", "") if last_u["kind"] == "glyph" else ""

    def atom_has_eq(idx_atom):
        return any(u["kind"] == "eq" for u in atoms[idx_atom])

    n = len(atoms)
    INF = 1e18
    dp = [INF] * (n + 1)
    nxt_break = [n] * (n + 1)
    dp[n] = 0.0

    polish = ragged and style.name == "planb_v14"
    if polish:
        # Keep this stream independent of the normal layout RNG.
        # The same candidate start always receives the same offset
        # in DP, dry runs and the final positioning pass.
        r = Random(f"v14:{page_left_bias}:{block_id.split('_')[0]}")

        if first_indent and block_kind == "paragraph":
            first_indent = em * r.uniform(1.45 if style.organic_layout else 1.65, 2.35)

        bias = .53 * em + r.uniform(-.30, .30) * em + page_left_bias
        wrist = r.gauss(0, (.27 if style.organic_layout else .20) * em)
        starts = []

        # Correlation decays with accumulated handwriting distance.
        # A complete line has approximately rho = .68.
        for j in range(n):
            if j:
                distance = pref_w[j] - pref_w[j - 1]
                rho = .68 ** (distance / max(em, full_cap))
                wrist = (
                    rho * wrist
                    + (1 - rho * rho) ** .5
                    * r.gauss(0, style.line_start_sigma_px * unit * 1.55)
                )

            starts.append(max(.08 * em, min(1.10 * em, bias + wrist)))

        # The docking algorithm supplies its own left-hand guard.
        if constrained_first_line and no_indent:
            starts[0] = 6 * unit

    for i0 in range(n - 1, -1, -1):
        indent = first_indent if i0 == 0 else cont_indent
        is_first_para = (i0 == 0 and block_kind == "paragraph" and not no_indent)
        is_constrained = (i0 == 0 and (first_line_right_limit is not None or constrained_first_line))
        extra_left = (line_start_offsets[0] if i0 == 0 else line_start_offsets[min(len(line_start_offsets) - 1, 1 + i0 // 16)]) if ragged else 0.0
        if polish:
            extra_left = starts[i0]
        line_right_edge = (min(right_edge, first_line_right_limit) if (i0 == 0 and first_line_right_limit is not None) else right_edge)
        line_nom_edge = (min(nom_right_edge, first_line_right_limit) if (i0 == 0 and first_line_right_limit is not None) else nom_right_edge)
        pad_r = 10.0 * unit if is_constrained else (26.0 * unit if style.pack_lines_full else 24.0 * unit)
        line_full_cap = (line_right_edge - left_edge) - pad_r
        cap = (line_right_edge - left_edge - extra_left - indent - 15 * unit) if polish else max(3.5 * em, line_full_cap - indent - (extra_left - 6.0 * unit if ragged else 0.0))
        nom_cap = max(3.5 * em, (line_nom_edge - left_edge) - (4.0 * unit if style.pack_lines_full else 24.0 * unit) - indent - (extra_left - 6.0 * unit if ragged else 0.0))
        if polish or not style.pack_lines_full or is_constrained:
            nom_cap = cap
        best_cost = INF
        best_j = i0 + 1
        target_slack = (0.15 * em if is_constrained else reserves[i0]) if ragged else 0.0
        for j0 in range(i0 + 1, n + 1):
            L = span_width(i0, j0)
            ends_with_eq = ragged and atom_has_eq(j0 - 1) and not is_constrained
            if style.constrained_line_fitting and ragged and not is_constrained:
                max_overflow = 1.30
            else:
                max_overflow = 1.18 if ends_with_eq else (1.02 if ragged else 1.045)
            if polish and not squeeze and j0 > i0 + 1 and L > cap + .24 * em:
                break
            if j0 > i0 + 1 and L > cap * max_overflow:
                break
            is_last = (j0 == n)
            slack = cap - L
            nom_slack = nom_cap - L
            sem_cost = semantic_break_cost(atoms, j0, constrained=is_constrained) if (style.semantic_reflow and not is_last) else 0.0
            if squeeze:
                # Prefer filling this line over preserving a compound word or balancing
                # future lines. Keep a small cost for splitting an inline expression.
                cost = 0.
                if slack < 0:
                    span = [u for atom in atoms[i0:j0] for u in atom]
                    gaps = [unit_gap(a, b) for a, b in zip(span, span[1:])]
                    floors = [unit_gap_floor(a, b) for a, b in zip(span, span[1:])]
                    budget = _end_budget(L, em, gaps, floors)
                    if -slack > budget and j0 > i0 + 1:
                        break
                    cost = 3.0 * (slack / max(1., budget)) ** 2
                elif not is_last:
                    cost = 2.0 * (max(0., slack - max(0., target_slack)) / em) ** 2
                if is_last:
                    if i0 and L < 2.2 * em:
                        cost += 16.
                elif atoms[j0][0].get("fragment"):
                    cost += 2.5
                elif atom_tail_char(j0 - 1):
                    cost += max(-.5, min(1., .12 * sem_cost))
            elif is_last:
                ems = L / max(1.0, em)
                if L > cap:
                    if style.constrained_line_fitting and ragged and not is_constrained:
                        span_u = [u for a in atoms[i0:j0] for u in a]
                        span_g = [unit_gap(a, b) for a, b in zip(span_u, span_u[1:])]
                        span_f = [unit_gap_floor(a, b) for a, b in zip(span_u, span_u[1:])]
                        budget = line_elastic_budget(
                            span_u, span_g, span_f, indent, extra_left, em, unit,
                            is_first_para_line=is_first_para, lock_start=polish,
                        )
                        if L - cap <= budget["total"]:
                            cost = compression_penalty(budget, L - cap, em)
                        elif j0 > i0 + 1:
                            break
                        else:
                            cost = ((L - cap) / em) ** 2 * 18.0
                    else:
                        cost = ((L - cap) / em) ** 2 * 18.0
                elif style.pack_lines_full and not is_constrained and L > nom_cap:
                    # Mild cost for spilling up to ~1 char past the red rule onto the white margin on the last line!
                    cost = ((L - nom_cap) / em) ** 2 * 1.8
                elif style.semantic_reflow and i0 > 0 and j0 - i0 == 1 and atom_has_eq(i0):
                    cost = 45.0
                elif ems < 2.2 and i0 > 0:
                    cost = 190.0 + (2.2 - ems) * 40.0
                elif ems < 3.6 and i0 > 0:
                    cost = 46.0 + (3.6 - ems) * 14.0 if ragged else 58.0 + (3.6 - ems) * 18.0
                else:
                    cost = 0.0
            elif ragged:
                if style.pack_lines_full and not is_constrained:
                    if nom_slack >= 0:
                        # Strongly prefer packing lines full right up to the end of the red rule.
                        diff = max(0.0, nom_slack - max(0.0, target_slack)) / max(1.0, em)
                        cost = 1.40 * (diff ** 2)
                        if nom_slack > 2.0 * em:
                            cost += ((nom_slack - 2.0 * em) / em) ** 2 * 2.2
                        if j0 < n and atom_has_eq(j0) and nom_slack > 1.5 * em:
                            cost += 3.0 * ((nom_slack - 1.5 * em) / em)
                        cost += sem_cost
                    elif slack >= 0:
                        # Natural slight spill past the right end of the red rule onto the white paper edge!
                        spill = (L - nom_cap) / max(1.0, em)
                        cost = 2.0 * (spill ** 2) + sem_cost
                    elif style.constrained_line_fitting:
                        span_u = [u for a in atoms[i0:j0] for u in a]
                        span_g = [unit_gap(a, b) for a, b in zip(span_u, span_u[1:])]
                        span_f = [unit_gap_floor(a, b) for a, b in zip(span_u, span_u[1:])]
                        budget = line_elastic_budget(
                            span_u, span_g, span_f, indent, extra_left, em, unit,
                            is_first_para_line=is_first_para, lock_start=polish,
                        )
                        deficit = -slack
                        if deficit > budget["total"]:
                            if j0 > i0 + 1:
                                break
                            cost = (deficit / em) ** 2 * 22.0
                        else:
                            spill_cap = max(0.0, (cap - nom_cap) / max(1.0, em))
                            cost = 3.2 * (spill_cap ** 2) + 1.45 * compression_penalty(budget, deficit, em) + sem_cost
                    else:
                        cost = ((-slack) / em) ** 2 * 18.0 + sem_cost
                else:
                    eff_target = min(target_slack, 0.25 * em) if ends_with_eq else target_slack
                    if slack >= 0:
                        diff = (slack - eff_target) / max(1.0, em)
                        cost = 0.65 * (diff ** 2)
                        if slack > 3.5 * em:
                            cost += ((slack - 3.5 * em) / em) ** 2 * 1.4
                        if j0 < n and atom_has_eq(j0) and slack > 1.8 * em:
                            cost += 2.6 * ((slack - 1.8 * em) / em)
                        if style.semantic_reflow:
                            cost += sem_cost
                        else:
                            tail = atom_tail_char(j0 - 1)
                            if tail in "。；！？":
                                cost -= (1.65 if is_constrained else 0.55)
                            elif tail in "，、：":
                                cost -= (0.65 if is_constrained else 0.24)
                    elif style.constrained_line_fitting and not is_constrained:
                        span_u = [u for a in atoms[i0:j0] for u in a]
                        span_g = [unit_gap(a, b) for a, b in zip(span_u, span_u[1:])]
                        span_f = [unit_gap_floor(a, b) for a, b in zip(span_u, span_u[1:])]
                        budget = line_elastic_budget(
                            span_u, span_g, span_f, indent, extra_left, em, unit,
                            is_first_para_line=is_first_para, lock_start=polish,
                        )
                        deficit = -slack
                        if deficit > budget["total"]:
                            if j0 > i0 + 1:
                                break
                            cost = (deficit / em) ** 2 * 22.0
                        else:
                            cost = compression_penalty(budget, deficit, em) + sem_cost
                    else:
                        ov_w = 1.6 if ends_with_eq else 22.0
                        cost = ((-slack) / em) ** 2 * ov_w + sem_cost
            else:
                if slack >= 0:
                    r = slack / em
                    cost = (r ** 2) * (1.2 if r <= 1.5 else 2.8)
                else:
                    cost = ((-slack) / em) ** 2 * 13.0
            total = cost + (.55 if squeeze else 1.) * dp[j0]
            if total < best_cost:
                best_cost = total
                best_j = j0
        dp[i0] = best_cost
        nxt_break[i0] = best_j

    if not mutate:
        # Dry run: return line count and trailing line slack for inline-merge evaluation.
        lines_meta = []
        idx = 0
        line_no = 0
        while idx < n:
            end = nxt_break[idx]
            indent = first_indent if line_no == 0 else cont_indent
            extra_left = starts[idx] if polish else line_start_offsets[min(len(line_start_offsets) - 1, line_no)] if ragged else 6.0 * unit
            line_right_edge = (min(right_edge, first_line_right_limit) if (line_no == 0 and first_line_right_limit is not None) else right_edge)
            line_full_cap = (line_right_edge - left_edge) - (12.0 * unit if (line_no == 0 and first_line_right_limit is not None) else 24.0 * unit)
            cap = (line_right_edge - left_edge - extra_left - indent - 15 * unit) if polish else max(3.5 * em, line_full_cap - indent - (extra_left - 6.0 * unit if ragged else 0.0))
            lines_meta.append((span_width(idx, end), cap))
            idx = end
            line_no += 1
        return lines_meta

    group_out = []
    idx = 0
    line_no = 0
    while idx < n:
        end = nxt_break[idx]
        line_atoms = atoms[idx:end]
        line_units = [u for a in line_atoms for u in a]
        if squeeze:
            line_units = _join_math_fragments(line_units, eq_objs)
        indent = first_indent if line_no == 0 else cont_indent
        is_first_para = (line_no == 0 and block_kind == "paragraph" and not no_indent)
        extra_left = starts[idx] if polish else line_start_offsets[min(len(line_start_offsets) - 1, line_no)] if ragged else 6.0 * unit
        line_right_edge = (min(right_edge, first_line_right_limit) if (line_no == 0 and first_line_right_limit is not None) else right_edge)
        pad_r = 10.0 * unit if ((line_no == 0 and first_line_right_limit is not None) or style.pack_lines_full) else 24.0 * unit
        line_full_cap = (line_right_edge - left_edge) - pad_r
        cap = (line_right_edge - left_edge - extra_left - indent - 15 * unit) if polish else max(3.5 * em, line_full_cap - indent - (extra_left - 6.0 * unit if ragged else 0.0))
        nat_w = span_width(idx, end)
        line_gaps = [unit_gap(a, b) for a, b in zip(line_units, line_units[1:])]
        line_floors = [unit_gap_floor(a, b) for a, b in zip(line_units, line_units[1:])]
        line_comp = 0.0
        if squeeze and nat_w > cap:
            line_comp = _squeeze_end(line_units, line_gaps, line_floors, nat_w, nat_w - cap, em)
        elif nat_w > cap and len(line_units) > 1:
            if style.constrained_line_fitting and ragged:
                budget = line_elastic_budget(
                    line_units, line_gaps, line_floors, indent, extra_left, em, unit,
                    is_first_para_line=is_first_para, lock_start=polish,
                )
                deficit = nat_w - cap
                line_comp = min(1.0, deficit / max(1e-6, budget["total"]))
                caps = [
                    budget["eq_gap"],
                    budget["inter_gap"],
                    budget["indent"],
                    budget["eq_width"],
                    budget["hanzi_width"],
                ]
                weights = [0.75, 1.45, 2.0, 3.6, 6.2]
                alloc_eq_g, alloc_inter_g, alloc_ind, alloc_eq_w, alloc_hz_w = solve_weighted_compression(
                    caps, weights, deficit
                )
                # 1. Reclaim inline equation internal spacing & gentle horizontal width.
                if alloc_eq_g > 0.1 or alloc_eq_w > 0.1:
                    eq_units = [u for u in line_units if u["kind"] == "eq"]
                    for u_eq, gc, wc in zip(eq_units, budget["eq_gap_caps"], budget["eq_width_caps"]):
                        g_rec = alloc_eq_g * (gc / budget["eq_gap"]) if budget["eq_gap"] > 1e-6 else 0.0
                        w_rec = alloc_eq_w * (wc / budget["eq_width"]) if budget["eq_width"] > 1e-6 else 0.0
                        compress_eq_horizontally(u_eq, g_rec, w_rec, unit)
                # 2. Reclaim excess extra_left & first-line indent (keeping authentic indent >= 0.95 em).
                if alloc_ind > 0.1:
                    el_cut = min(alloc_ind, max(0.0, extra_left - 6.0 * unit))
                    extra_left -= el_cut
                    rem_ind = alloc_ind - el_cut
                    if rem_ind > 0.0 and is_first_para and indent > 0.95 * em:
                        indent -= min(rem_ind, indent - 0.95 * em)
                # 3. Reclaim inter-unit gaps proportionally down to safe floors.
                if alloc_inter_g > 0.1 and budget["inter_gap"] > 1e-6:
                    frac = min(1.0, alloc_inter_g / budget["inter_gap"])
                    line_gaps = [g - frac * max(0.0, g - f) for g, f in zip(line_gaps, line_floors)]
                # 4. Gently narrow prose glyph horizontal width (down to 0.945x; height untouched).
                if alloc_hz_w > 0.1:
                    hz_units = [u for u in line_units if u["kind"] == "glyph" and u["gkind"] in ("hanzi", "latin", "digit")]
                    hz_sum = sum(u["w"] for u in hz_units)
                    if hz_sum > 1.0:
                        hz_ratio = max(0.945, 1.0 - alloc_hz_w / hz_sum)
                        for u_hz in hz_units:
                            u_hz["glyph"]["w"] *= hz_ratio
                            u_hz["w"] *= hz_ratio
                # Final safety check against actual right edge after elastic compression (keep >= 14 px right margin).
                eff_cap = max(3.5 * em, (line_right_edge - left_edge) - 14.0 * unit - indent - extra_left)
                cur_total = sum(u["w"] for u in line_units) + sum(line_gaps)
                if cur_total > eff_cap:
                    rem_gap_slack = sum(max(0.0, g - f) for g, f in zip(line_gaps, line_floors))
                    if rem_gap_slack > 0.1:
                        rf = min(1.0, (cur_total - eff_cap) / rem_gap_slack)
                        line_gaps = [g - rf * max(0.0, g - f) for g, f in zip(line_gaps, line_floors)]
            else:
                ink_sum = sum(u["w"] for u in line_units)
                gap_sum = max(1e-3, nat_w - ink_sum)
                gap_scale = max(0.38 if ragged else 0.55, (cap - ink_sum) / gap_sum)
                line_gaps = [g * gap_scale for g in line_gaps]
                if ragged and ink_sum + gap_sum * gap_scale > cap:
                    eq_units = [u for u in line_units if u["kind"] == "eq"]
                    eq_w_sum = sum(u["w"] for u in eq_units)
                    if eq_w_sum > 0:
                        need_trim = (ink_sum + gap_sum * gap_scale) - cap
                        x_ratio = max(0.84, 1.0 - need_trim / eq_w_sum)
                        if x_ratio < 0.995:
                            for u in eq_units:
                                ux0 = u["x"]
                                for _, obj in u["members"]:
                                    if "x" in obj and "w" in obj:
                                        obj["x"] = ux0 + (obj["x"] - ux0) * x_ratio
                                        obj["w"] *= x_ratio
                                u["w"] *= x_ratio

        line_id = f"{block_id}_r{line_no}"
        target_base = (line_no + 1) * pitch
        cursor = left_edge + extra_left + indent
        line_items = []
        # Compute nominal prose optical centre relative to baseline for inline math alignment.
        hanzi_mids = [u["base"] - (u["glyph"]["y"] + u["glyph"]["h"] / 2)
                      for u in line_units if u["kind"] == "glyph" and u["gkind"] == "hanzi"
                      and u["text"] not in "一二三"]
        prose_mid_above_base = median(hanzi_mids) if hanzi_mids else 0.42 * em

        for u_idx, u in enumerate(line_units):
            if u_idx > 0:
                cursor += line_gaps[u_idx - 1]
            dx = cursor - u["x"]
            if u["kind"] == "eq":
                # Align inline equation's mathematical axis with surrounding Hanzi optical centre!
                target_axis = target_base - prose_mid_above_base
                dy = target_axis - u["axis"]
            else:
                dy = target_base - u["base"]
            for k, obj in u["members"]:
                shift_obj(obj, dx, dy)
                if "line_id" in obj:
                    obj["line_id"] = line_id
                if line_no == 0 and first_line_right_limit is not None and k == "glyphs":
                    obj["line_right_bound"] = first_line_right_limit
                if polish and k == "glyphs":
                    obj.update(
                        line_left_bound=left_edge + extra_left + indent,
                        indent_em=indent / em,
                        return_em=extra_left / em,
                    )
                if line_comp > 0.0 and k == "glyphs":
                    obj["line_compression"] = line_comp
                line_items.append((k, obj))
            cursor += u["w"]
        group_out.append((line_items, target_base))
        idx = end
        line_no += 1
    return group_out


def _split_complex_inline_equations(items, block_id, block_kind, bounds, pitch, unit, *, style=LEGACY_STYLE):
    """Promote overly complex inline equations (e.g. 3-story nested fractions) to spacious 2-row blocks."""
    _shorten_prose_hyphens(items, unit)
    eq_objs = {o["eq_id"]: o for k, o in items if k == "equations"}
    eq_items = defaultdict(list)
    for k, o in items:
        if o.get("eq_id"):
            eq_items[o["eq_id"]].append((k, o))

    promoted_eqs = set()
    compact_sum = style.compact_display_sum
    for eq_id, eq_obj in eq_objs.items():
        members = [o for _, o in eq_items[eq_id]]
        compact_equation(eq_obj, members, unit)
        prof = equation_profile(eq_obj, members, unit)
        if needs_two_rows(prof, pitch, unit, compact_single_sum=compact_sum):
            promoted_eqs.add(eq_id)

    if not promoted_eqs:
        return [(block_kind, items, False, True)]

    # Split reading-order glyphs/structures/equations into prose + promoted display + continuation prose.
    glyphs = [o for k, o in items if k == "glyphs"]
    segments = []
    cur_prose = []
    i = 0
    seen_eq = set()
    while i < len(glyphs):
        g = glyphs[i]
        eq_id = g.get("eq_id")
        if eq_id and eq_id in promoted_eqs:
            if eq_id in seen_eq:
                i += 1
                continue
            seen_eq.add(eq_id)
            if cur_prose:
                segments.append((block_kind, cur_prose, bool(segments), True))
                cur_prose = []
            promo_items = list(eq_items[eq_id])
            # Advance past all glyphs of this equation.
            j = i + 1
            while j < len(glyphs) and glyphs[j].get("eq_id") == eq_id:
                j += 1
            # Attach immediately trailing closing punctuation (e.g. '。') to the promoted equation
            # so the continuation prose never begins with a stray period!
            eq_obj = eq_objs[eq_id]
            promo_vis = [o for _, o in promo_items if o is not eq_obj]
            axis = equation_axis_y(promo_vis)
            eq_right = max(o["x"] + o["w"] for o in promo_vis)
            eq_line_id = eq_obj["line_id"]
            while j < len(glyphs) and not glyphs[j].get("eq_id") and glyphs[j]["text"] in CLOSE_PUNCT:
                punct = glyphs[j]
                punct_dx = (eq_right + 4.5 * unit) - punct["x"]
                punct_dy = (axis + 0.18 * punct["font_size_px"]) - (punct["y"] + punct["h"] / 2)
                shift_obj(punct, punct_dx, punct_dy)
                punct["line_id"] = eq_line_id
                punct["eq_id"] = eq_id
                punct["ast_role"] = "base"
                punct["block_kind"] = "display_math"
                promo_items.append(("glyphs", punct))
                eq_right = punct["x"] + punct["w"]
                j += 1
            for _, obj in promo_items:
                if "block_kind" in obj:
                    obj["block_kind"] = "display_math"
            eq_obj["placement"] = "display_spacious"
            segments.append(("display_math", promo_items, False, True))
            i = j
        elif eq_id:
            if eq_id not in seen_eq:
                seen_eq.add(eq_id)
                cur_prose.extend(eq_items[eq_id])
            i += 1
        else:
            cur_prose.append(("glyphs", g))
            i += 1
    if cur_prose:
        segments.append((block_kind, cur_prose, bool(segments), True))
    return segments


def _center_horizontally(items, bounds):
    vis = [obj for _, obj in items if "ast_role" in obj or "type" in obj]
    if not vis:
        return
    cx = 0.5 * (min(o["x"] for o in vis) + max(o["x"] + o["w"] for o in vis))
    target_cx = 0.5 * (bounds[0] + bounds[2])
    dx = target_cx - cx
    if abs(dx) > 0.1:
        for _, obj in items:
            shift_obj(obj, dx, 0.0)


def _align_left_horizontally(items, target_left, bounds, unit):
    vis = [obj for _, obj in items if "ast_role" in obj or "type" in obj]
    if not vis:
        return target_left
    x0 = min(o["x"] for o in vis)
    x1 = max(o["x"] + o["w"] for o in vis)
    eq_w = x1 - x0
    clamped = max(bounds[0] + 18.0 * unit, min(target_left, bounds[2] - 28.0 * unit - eq_w))
    dx = clamped - x0
    if abs(dx) > 0.1:
        for _, obj in items:
            shift_obj(obj, dx, 0.0)
    return clamped


@dataclass
class _EquationAnchor:
    x: float | None = None
    prose_lines_since: int = 99


def _pick_display_left(items, anchor, bounds, unit, em, rng, *, is_two_row=False, lead_char=""):
    vis = [obj for _, obj in items if "ast_role" in obj or "type" in obj]
    eq_w = (max(o["x"] + o["w"] for o in vis) - min(o["x"] for o in vis)) if vis else 0.0
    full_w = bounds[2] - bounds[0]
    if anchor.x is not None and anchor.prose_lines_since <= 3:
        jitter = max(-0.65 * em, min(0.65 * em, rng.gauss(0.0, 0.28 * em)))
        requested = anchor.x + jitter
    else:
        if eq_w > 0.56 * full_w:
            indent = rng.uniform(0.70, 2.00) * em
        elif is_two_row:
            indent = rng.uniform(1.65, 3.60) * em
        elif lead_char in "得即则有为：":
            indent = rng.uniform(1.90, 3.70) * em
        else:
            indent = rng.uniform(2.20, 4.30) * em
        requested = bounds[0] + indent
    clamped = max(bounds[0] + 18.0 * unit, min(requested, bounds[2] - 28.0 * unit - eq_w))
    anchor.x = clamped
    anchor.prose_lines_since = 0
    return clamped


def _table_grid(items):
    """Map measured cell lines to ruled rows, sharing header depth across columns."""
    lines = defaultdict(list)
    cells = defaultdict(dict)
    for key, obj in items:
        if obj.get("type") == "table_line":
            continue
        lid = obj["line_id"]
        lines[lid].append((key, obj))
        if key == "glyphs":
            cell = obj["cell"]
            cells[cell["row"]].setdefault(cell["left"], {})[lid] = obj["baseline_y"]
    group = []
    start = 0
    for row in sorted(cells):
        columns = cells[row].values()
        for column in columns:
            for offset, lid in enumerate(sorted(column, key=column.get)):
                group.append((lines[lid], start + offset))
        start += max(map(len, columns))
    return start, group


def _units(blocks, sheet, pitch, bounds, unit, *, style=LEGACY_STYLE, layout_rng=None, rule_right=None):
    """Prepare reflowed prose, inline-merged short displays, and spacious 2-row complex formulas."""
    contents = defaultdict(list)
    for key in ("glyphs", "structures", "equations"):
        for obj in sheet[key]:
            contents[obj["block_id"]].append((key, obj))

    full_cap = (bounds[2] - bounds[0]) - 24.0 * unit
    em_est = 54.0 * unit
    page_left_bias = layout_rng.gauss(0.0, 4.0 * unit) if (style.ragged_right and layout_rng) else 0.0
    eq_anchor = _EquationAnchor()
    last_prose_tail = ""
    skip_indices = set()

    for index, block in enumerate(blocks):
        if index in skip_indices:
            continue
        block_id = f"b{index}"
        items = contents[block_id]
        kind = block["kind"]
        if kind == "paragraph" and block["html"].startswith("<strong>") and block["html"].endswith("</strong>"):
            kind = "h3"

        if kind == "figure":
            eq_anchor.prose_lines_since = 99
            fig_rows_target = 4.72 if style.pack_lines_full else (5.6 if style.ragged_right else 7.0)
            for _, box in items:
                target = min(box["h"], fig_rows_target * pitch * 1151 / 970)
                new_width = box["w"] * target / box["h"]
                box["x"] += (box["w"] - new_width) / 2
                box["w"], box["h"] = new_width, target
                if style.figure_offset_em != (0.0, 0.0) and layout_rng is not None:
                    off = layout_rng.uniform(*style.figure_offset_em) * em_est * layout_rng.choice((-1, 1))
                    new_x = max(bounds[0] + 24 * unit, min(bounds[2] - 24 * unit - box["w"], box["x"] + off))
                    box["x"] = new_x
            low = min(obj["y"] for _, obj in items)
            high = max(obj["y"] + obj["h"] for _, obj in items)
            rows = ceil((high - low) / pitch + .30)
            yield kind, rows, [(items, (low + high) / 2)], None
            continue

        if kind == "table":
            eq_anchor.prose_lines_since = 99
            if style.table_no_rules:
                rows, group = _table_grid(items)
                yield kind, rows, group, None
                continue
            if style.table_minimal_rules:
                # Let Sichuan University stationery horizontal rules naturally close the bottom of the table.
                items = [(k, obj) for k, obj in items
                         if not (k == "structures" and obj.get("type") == "table_line" and obj.get("edge") == "bottom")]
            low = min(obj["y"] for _, obj in items)
            high = max(obj["y"] + obj["h"] for _, obj in items)
            rows = ceil((high - low) / pitch + .15)
            yield kind, rows, [(items, (low + high) / 2)], None
            continue

        if kind == "display_math":
            eq_objs = [o for k, o in items if k == "equations"]
            if eq_objs:
                compact_equation(eq_objs[0], [o for _, o in items], unit)
            vis = [obj for _, obj in items if "ast_role" in obj or "type" in obj]
            prof = equation_profile(eq_objs[0], [o for _, o in items], unit) if eq_objs else None
            rows = 2 if (prof and needs_two_rows(prof, pitch, unit, compact_single_sum=style.compact_display_sum)) else 1
            if style.display_alignment == "left_anchor" and layout_rng is not None:
                target_left = _pick_display_left(
                    items, eq_anchor, bounds, unit, em_est, layout_rng,
                    is_two_row=(rows == 2), lead_char=last_prose_tail,
                )
                _align_left_horizontally(items, target_left, bounds, unit)
                if eq_objs:
                    eq_objs[0]["target_left"] = target_left
                    eq_objs[0]["placement"] = "display_spacious" if rows == 2 else "display_left"
            else:
                _center_horizontally(items, bounds)
                if eq_objs:
                    eq_objs[0]["placement"] = "display_spacious" if rows == 2 else "display_center"
            low = min(obj["y"] for obj in vis)
            high = max(obj["y"] + obj["h"] for obj in vis)
            yield kind, rows, [(items, (low + high) / 2)], None
            continue

        if kind in ("paragraph", "list_item"):
            segments = _split_complex_inline_equations(items, block_id, kind, bounds, pitch, unit, style=style)

            # Check if an immediately following short display_math can merge naturally onto the last prose segment!
            if (index + 1 < len(blocks) and blocks[index + 1]["kind"] == "display_math"
                    and segments and segments[-1][0] in ("paragraph", "list_item")):
                nxt_items = contents[f"b{index + 1}"]
                nxt_eqs = [o for k, o in nxt_items if k == "equations"]
                if nxt_eqs:
                    compact_equation(nxt_eqs[0], [o for _, o in nxt_items], unit)
                    nxt_prof = equation_profile(nxt_eqs[0], [o for _, o in nxt_items], unit)
                    seg_kind, seg_items, seg_no_indent, _ = segments[-1]
                    seg_glyphs = [o for k, o in seg_items if k == "glyphs"]
                    last_char = seg_glyphs[-1]["text"] if seg_glyphs else ""
                    merge_cap = (
                        0.62 * full_cap if style.pack_lines_full
                        else (0.48 * full_cap if style.ragged_right else 0.56 * full_cap)
                    )
                    if (last_char not in SENTENCE_END
                            and is_inline_mergeable(nxt_prof, merge_cap, unit, pitch)):
                        before_meta = _reflow_prose_block(
                            seg_items, block_id, seg_kind, bounds, pitch, unit,
                            no_indent=seg_no_indent, compact_done=True, mutate=False,
                            style=style, layout_rng=layout_rng, page_left_bias=page_left_bias,
                            rule_right=rule_right,
                        )
                        combined = list(seg_items) + list(nxt_items)
                        after_meta = _reflow_prose_block(
                            combined, block_id, seg_kind, bounds, pitch, unit,
                            no_indent=seg_no_indent, compact_done=True, mutate=False,
                            style=style, layout_rng=layout_rng, page_left_bias=page_left_bias,
                            rule_right=rule_right,
                        )
                        # Merge whenever the short formula fits on the trailing line without adding extra lines
                        # (in pack_lines_full mode allow tight packing; otherwise leave >= 0.7em breathing room).
                        extra_room = (after_meta[-1][1] - after_meta[-1][0]) if after_meta else 0.0
                        min_room = (
                            0.10 * em_est if style.pack_lines_full
                            else (0.70 * em_est if style.ragged_right else -1e9)
                        )
                        fits_cleanly = len(after_meta) <= len(before_meta) and extra_room >= min_room
                        if fits_cleanly:
                            for _, obj in nxt_items:
                                if "block_kind" in obj:
                                    obj["block_kind"] = seg_kind
                                obj["block_id"] = block_id
                            nxt_eqs[0]["placement"] = "inline"
                            segments[-1] = (seg_kind, combined, seg_no_indent, True)
                            skip_indices.add(index + 1)

            for seg_idx, (seg_kind, seg_items, seg_no_indent, c_done) in enumerate(segments):
                if seg_kind == "display_math":
                    eq_objs = [o for k, o in seg_items if k == "equations"]
                    if style.display_alignment == "left_anchor" and layout_rng is not None:
                        target_left = _pick_display_left(
                            seg_items, eq_anchor, bounds, unit, em_est, layout_rng,
                            is_two_row=True, lead_char=last_prose_tail,
                        )
                        _align_left_horizontally(seg_items, target_left, bounds, unit)
                        if eq_objs:
                            eq_objs[0]["target_left"] = target_left
                    else:
                        _center_horizontally(seg_items, bounds)
                    vis = [obj for _, obj in seg_items if "ast_role" in obj or "type" in obj]
                    low = min(obj["y"] for obj in vis)
                    high = max(obj["y"] + obj["h"] for obj in vis)
                    yield "display_math", 2, [(seg_items, (low + high) / 2)], None
                else:
                    sub_id = f"{block_id}_s{seg_idx}" if len(segments) > 1 else block_id
                    # Keep a pristine pre-reflow snapshot so joint 2-row clause splits never double-mutate!
                    raw_snapshot = deepcopy(seg_items) if style.joint_formula_layout else seg_items
                    group = _reflow_prose_block(
                        seg_items, sub_id, seg_kind, bounds, pitch, unit,
                        no_indent=seg_no_indent, compact_done=c_done, mutate=True,
                        style=style, layout_rng=layout_rng, page_left_bias=page_left_bias,
                        rule_right=rule_right,
                    )
                    seg_glyphs = [o for k, o in seg_items if k == "glyphs"]
                    last_prose_tail = seg_glyphs[-1]["text"] if seg_glyphs else ""
                    eq_anchor.prose_lines_since += max(1, len(group))
                    meta = (raw_snapshot, sub_id, seg_kind, seg_no_indent, page_left_bias)
                    yield seg_kind, max(1, len(group)), group, meta
            continue

        # Headings, captions, code: compact any inline equations and close trailing gaps.
        eq_anchor.prose_lines_since = 99
        _shorten_prose_hyphens(items, unit)
        lines = defaultdict(list)
        for key, obj in items:
            lines[obj["line_id"]].append((key, obj))
        group = []
        for line in lines.values():
            eq_objs = {o["eq_id"]: o for k, o in line if k == "equations"}
            if eq_objs:
                eq_map = defaultdict(list)
                for _, o in line:
                    if o.get("eq_id"):
                        eq_map[o["eq_id"]].append(o)
                for eq_id, eq_obj in sorted(eq_objs.items(), key=lambda kv: kv[1]["x"]):
                    old_right = eq_obj["x"] + eq_obj["w"]
                    compact_equation(eq_obj, eq_map[eq_id], unit)
                    new_right = eq_obj["x"] + eq_obj["w"]
                    delta = old_right - new_right
                    if delta > 0.5 * unit:
                        eq_set = {id(o) for o in eq_map[eq_id]}
                        for _, o in line:
                            if id(o) not in eq_set and o["x"] >= old_right - 4 * unit:
                                shift_obj(o, -delta, 0.0)
            if kind == "caption":
                if style.center_table_caption and index + 1 < len(blocks) and blocks[index + 1]["kind"] == "table":
                    # The prose right margin includes overhang. Centre on the actual table.
                    cells = [o["cell"] for _, o in contents[f"b{index + 1}"] if "cell" in o]
                    left, right = min(c["left"] for c in cells), max(c["right"] for c in cells)
                    _center_horizontally(line, (left, bounds[1], right, bounds[3]))
                    for _, o in line:
                        o["caption_center_x"] = (left + right) / 2
                elif style.left_align_captions and layout_rng is not None:
                    cap_left = bounds[0] + layout_rng.uniform(0.35, 1.25) * em_est
                    _align_left_horizontally(line, cap_left, bounds, unit)
                else:
                    _center_horizontally(line, bounds)
            elif kind == "title" and style.ragged_right and layout_rng is not None:
                _center_horizontally(line, bounds)
                title_off = layout_rng.uniform(-0.65, 0.65) * em_est
                for _, o in line:
                    shift_obj(o, title_off, 0.0)
            bases = [o["baseline_y"] for _, o in line if o.get("ast_role") == "none"]
            if not bases:
                bases = [o["baseline_y"] for _, o in line if "baseline_y" in o]
            base = median(bases) if bases else line[0][1]["y"] + pitch / 2
            group.append((line, base))
        yield kind, max(1, len(group)), group, None


def _tighten_big_op_limits(vis, unit):
    """Pull tall summation/integral limits slightly closer to their operator before scaling."""
    big_ops = {o["id"]: o for o in vis if o.get("type") in ("big_sum", "big_int") and "id" in o}
    if not big_ops:
        return
    op_list = list(big_ops.values())
    for o in vis:
        role = o.get("ast_role")
        if role not in ("limit_upper", "limit_lower"):
            continue
        owner_id = o.get("limit_owner_id")
        op = big_ops.get(owner_id) if owner_id in big_ops else min(
            op_list, key=lambda b: abs(b["x"] + b["w"] / 2 - (o["x"] + o["w"] / 2))
        )
        if role == "limit_upper":
            gap = op["y"] - (o["y"] + o["h"])
            if gap > 3.5 * unit:
                shift_obj(o, 0.0, gap - 3.5 * unit)
        else:
            gap = o["y"] - (op["y"] + op["h"])
            if gap > 3.5 * unit:
                shift_obj(o, 0.0, -(gap - 3.5 * unit))


def _scale_equation_to_band(items, lo, hi, unit, *, center=True, compact_sum=False, max_fill=1.0):
    """Proportionally fit a 1-row equation inside its allocated row band."""
    vis = [obj for _, obj in items if "ast_role" in obj or "type" in obj]
    eq_objs = [obj for k, obj in items if k == "equations"]
    if not vis:
        return
    if compact_sum and any(o.get("type") == "big_sum" for o in vis):
        normalize_single_row_big_sum(vis, unit)
    else:
        _tighten_big_op_limits(vis, unit)
    low = min(o["y"] for o in vis)
    high = max(o["y"] + o["h"] for o in vis)
    avail = (hi - lo) * max_fill
    if high - low <= avail:
        dy = (lo + hi - low - high) / 2 if center else max(lo - low, min(0.0, hi - high))
        for _, obj in items:
            shift_obj(obj, 0.0, dy)
        return
    bars = [o for o in vis if o.get("type") == "frac_bar"]
    branches = [set(b["num_glyph_ids"] + b["den_glyph_ids"]) for b in bars]
    depth = max((1 + sum(ids < outer for outer in branches) for ids in branches), default=0)
    reserve = max(1.5, depth * 5.0) * unit
    ratio = max(0.35, (avail - reserve) / (high - low))
    x0 = min(o["x"] for o in vis)
    x1 = max(o["x"] + o["w"] for o in vis)
    cx = (x0 + x1) / 2
    cy = (low + high) / 2
    target_cy = (lo + hi) / 2 if center else (hi - 0.5 * (high - low) * ratio - 1.5 * unit)
    for o in vis:
        ocx = o["x"] + o["w"] / 2
        ocy = o["y"] + o["h"] / 2
        o["w"] *= ratio
        o["h"] *= ratio
        o["x"] = cx + ratio * (ocx - cx) - o["w"] / 2
        o["y"] = target_cy + ratio * (ocy - cy) - o["h"] / 2
        if "baseline_y" in o:
            o["baseline_y"] = target_cy + ratio * (o["baseline_y"] - cy)
            o["font_size_px"] *= ratio
    for eq in eq_objs:
        eq["x"] = min(o["x"] for o in vis)
        eq["y"] = min(o["y"] for o in vis)
        eq["w"] = max(o["x"] + o["w"] for o in vis) - eq["x"]
        eq["h"] = max(o["y"] + o["h"] for o in vis) - eq["y"]


def paginate(sheet, blocks, settings, geometry, *, style=LEGACY_STYLE, seed=0):
    """Map each prose line to one boundary and place display math/tables/figures."""
    style = resolve_style(style)
    layout_rng = Random(f"layout:{seed}:{style.name}")
    w, h = sheet["width_px"], sheet["height_px"]
    unit = w / 2480
    sx, sy = w / settings["width_mm"], h / settings["height_mm"]
    bounds = [settings["left_mm"] * sx, settings["top_mm"] * sy,
              w - settings["right_mm"] * sx, h - settings["bottom_mm"] * sy]
    rule_right = geometry.right_x_frac * w if style.right_margin_overflow_em > 0 else bounds[2]
    if style.right_margin_overflow_em > 0:
        bounds[2] = min(w - 95.0 * unit, rule_right + style.right_margin_overflow_em * 54.0 * unit)
    pitch = settings["rule_spacing_mm"] * sy
    rules = [y * h for y in (*geometry.rule_lines_y_frac, geometry.bottom_bar_y_frac)]
    profiles = [[[x * w, y * h] for x, y in p] for p in geometry.profiles[1:]]
    edges = [bounds[1], *rules[:-1], bounds[3]]
    last_height = bounds[3] - max(y for _, y in profiles[-2])
    pages = []

    def new_page():
        page = dict(page_index=len(pages), width_px=w, height_px=h, glyphs=[], structures=[],
                    equations=[], rule_lines_y=rules, stationery_rule_lines_y=rules,
                    stationery_profiles=profiles, stationery_bounds=bounds)
        pages.append(page)
        return page

    def place(items, dy, row_idx=None, preserve_rows=False):
        for key, obj in items:
            shift_obj(obj, 0.0, dy)
            if row_idx is not None and not preserve_rows and (key in ("glyphs", "equations") or "type" in obj):
                obj["stationery_row"] = row_idx
            page[key].append(obj)

    def _place_prose_row(items, base, target_row):
        prose_objs = [obj for _, obj in items if not obj.get("eq_id") and "ast_role" in obj]
        all_vis = [obj for _, obj in items if "ast_role" in obj or "type" in obj]
        check_objs = prose_objs or all_vis
        above = base - min(obj["y"] for obj in check_objs)
        below = max(obj["y"] + obj["h"] for obj in check_objs) - base
        if target_row == 0:
            x0 = min(o["x"] for o in check_objs)
            x1 = max(o["x"] + o["w"] for o in check_objs)
            local_top = profile_y(profiles[0], (x0 + x1) / 2)
            if local_top - above - .12 * pitch < bounds[1]:
                target_row += 1
        target = min(rules[target_row] - .09 * pitch, bounds[3] - below - .04 * pitch)
        place(items, target - base, row_idx=target_row)
        row_eqs = defaultdict(list)
        for k, obj in items:
            if obj.get("eq_id"):
                row_eqs[obj["eq_id"]].append((k, obj))
        for eq_members in row_eqs.values():
            vis = [o for _, o in eq_members if "ast_role" in o or "type" in o]
            if not vis:
                continue
            x0 = min(o["x"] for o in vis)
            x1 = max(o["x"] + o["w"] for o in vis)
            lo, hi = profile_band(profiles, target_row, x0, x1, bounds[1], bounds[3], 4.5 * unit)
            has_frac = any(o.get("type") == "frac_bar" for o in vis)
            if style.inline_math_axis_align and has_frac:
                tighten_inline_fraction_vertical(vis, unit, clearance=4.3)
            low = min(o["y"] for o in vis)
            high = max(o["y"] + o["h"] for o in vis)
            if low < lo or high > hi:
                old_x1 = max(o["x"] + o["w"] for o in vis)
                _scale_equation_to_band(eq_members, lo, hi, unit, center=False,
                                        compact_sum=style.compact_display_sum,
                                        max_fill=1.0)
                new_x0 = min(o["x"] for o in vis)
                if abs(new_x0 - x0) > 0.1:
                    for _, o in eq_members:
                        shift_obj(o, x0 - new_x0, 0.0)
                new_x1 = max(o["x"] + o["w"] for o in vis)
                delta = old_x1 - new_x1
                if delta > 0.5 * unit:
                    eq_set = {id(o) for _, o in eq_members}
                    for _, o in items:
                        if id(o) not in eq_set and o["x"] >= old_x1 - 4.0 * unit:
                            shift_obj(o, -delta, 0.0)
        return target_row

    page, row = new_page(), 0
    last_prose_row = None
    last_prose_items = None
    just_docked = False
    last_placed_kind = None
    em_est = 54.0 * unit
    units = list(_units(blocks, sheet, pitch, bounds, unit, style=style, layout_rng=layout_rng, rule_right=rule_right))
    i = 0
    while i < len(units):
        kind, rows, group, meta = units[i]

        needed, j = rows, i
        while j + 1 < len(units):
            current, following = units[j][0], units[j + 1][0]
            if current in ("title", "h2", "h3") and following in ("paragraph", "list_item"):
                needed += min(2, units[j + 1][1])
                break
            # Keep a formula lead-in paragraph paired with its immediately following display_math
            # when balanced_pagination is enabled (prevents splitting '...则残差为' from its equation across pages!).
            if (style.balanced_pagination and current in ("paragraph", "list_item")
                    and following == "display_math" and units[j][1] <= 3):
                cur_grp = units[j][2]
                tail_g = [o for k_o, o in cur_grp[-1][0] if k_o == "glyphs"] if cur_grp else []
                if tail_g and tail_g[-1].get("text") in "为有得则即：:":
                    # A complete multi-line lead-in may fill the sheet exactly.
                    # Keep short or partial lead-ins with the formula.
                    if style.organic_layout and rows >= 2 and row + rows == len(rules):
                        break
                    needed += units[j + 1][1]
                    break
            if (current not in ("title", "h2", "h3")
                    and not (current == "figure" and following == "caption")
                    and not (current == "caption" and following == "table")):
                break
            j += 1
            needed += units[j][1]

        remaining = len(rules) - row
        if style.balanced_pagination:
            # Avoid starting a paragraph in 1 cramped row at the bottom of a page (or <= 3 cramped rows right below a figure).
            min_split_rows = 3 if last_placed_kind == "figure" else 2
            splittable = (
                kind in ("paragraph", "list_item")
                and rows >= 2
                and remaining >= min_split_rows
                and needed <= rows  # Don't split a formula lead-in paragraph away from its following display_math!
            )
            # Also avoid splitting if the bottom line on this page would end with a dangling lead-in like '例如'.
            if splittable and remaining < rows:
                split_line = group[remaining - 1][0]
                tail_chars = "".join(o["text"] for k_o, o in split_line if k_o == "glyphs" and not o.get("eq_id"))
                if any(tail_chars.endswith(p) for p in ("例如", "比如", "此时", "因此", "从而", "整理得", "展开为")):
                    splittable = False
        else:
            splittable = kind in ("paragraph", "list_item") and rows >= 2 and remaining >= 1

        if needed > remaining and row and not splittable:
            page, row = new_page(), 0
            last_prose_row = None
            last_prose_items = None
            just_docked = False
            last_placed_kind = None

        if kind == "display_math":
            if rows > len(rules):
                raise ValueError(f"{kind} is taller than the stationery writing area")
            (items, _), = group
            vis = [obj for _, obj in items if "ast_role" in obj or "type" in obj]

            # Side-effect-free joint 2-row formula docking evaluation (V8-V10).
            if style.joint_formula_layout and rows == 2 and vis:
                next_unit = units[i + 1] if i + 1 < len(units) else None
                next_next_unit = units[i + 2] if i + 2 < len(units) else None
                plan = evaluate_joint_two_row_dock(
                    items, last_prose_row, last_prose_items, next_unit,
                    profiles, rules, bounds, pitch, unit, em_est, layout_rng,
                    _reflow_prose_block, style=style, just_docked=just_docked,
                    rule_right=rule_right, next_next_unit=next_next_unit,
                )
                if plan["mode"] in ("dock_blank", "dock_clause", "dock_trail", "dock_wrap"):
                    # Lock previous prose row safely left of the docked formula.
                    for k_p, obj_p in last_prose_items:
                        if k_p == "glyphs":
                            obj_p["line_right_bound"] = plan["prose_right_guard"]
                    place(plan["docked_items"], 0.0, row_idx=last_prose_row, preserve_rows=True)
                    if plan["mode"] == "dock_trail":
                        clause_items, clause_base = plan["clause_group"][0]
                        _place_prose_row(clause_items, clause_base, last_prose_row)
                        if plan["rest_unit"] is not None:
                            units[i + 1] = plan["rest_unit"]
                        else:
                            i += 1
                    elif plan["mode"] in ("dock_clause", "dock_wrap"):
                        clause_items, clause_base = plan["clause_group"][0]
                        _place_prose_row(clause_items, clause_base, last_prose_row + 1)
                        if plan["rest_unit"] is not None:
                            units[i + 1] = plan["rest_unit"]
                        else:
                            i += 1
                    row = last_prose_row + plan.get("row_span", 2)
                    last_prose_row = None
                    last_prose_items = None
                    just_docked = True
                    last_placed_kind = "display_math"
                    i += 1
                    continue

            if row + rows > len(rules):
                page, row = new_page(), 0
                last_prose_row = None
                last_prose_items = None
                just_docked = False
                last_placed_kind = None
            x0 = min(o["x"] for o in vis) if vis else bounds[0]
            x1 = max(o["x"] + o["w"] for o in vis) if vis else bounds[2]
            if rows == 2:
                eq_objs = [o for k, o in items if k == "equations"]
                t_left = eq_objs[0].get("target_left") if eq_objs else None
                layout_two_row_equation(items, profiles, row, bounds, unit, target_left=t_left,
                                        allow_internal_rule_crossing=style.allow_internal_rule_crossing)
                place(items, 0.0, row_idx=row, preserve_rows=True)
            else:
                lo, hi = profile_band(profiles, row, x0, x1, bounds[1], bounds[3], 4.6 * unit)
                _scale_equation_to_band(items, lo, hi, unit, center=True,
                                        compact_sum=style.compact_display_sum)
                place(items, 0.0, row_idx=row)
                for k, obj in items:
                    if k == "equations":
                        obj["stationery_rows"] = [row]
            row += rows
            last_prose_row = None
            last_prose_items = None
            just_docked = False
            last_placed_kind = "display_math"
            i += 1
            continue

        if kind in ("table", "figure"):
            if rows > len(rules):
                raise ValueError(f"{kind} is taller than the stationery writing area")
            if kind == "table" and style.table_no_rules:
                for items, offset in group:
                    vis = [o for k, o in items if k != "equations"]
                    x0, x1 = min(o["x"] for o in vis), max(o["x"] + o["w"] for o in vis)
                    lo, hi = profile_band(profiles, row + offset, x0, x1, bounds[1], bounds[3], 4.5 * unit)
                    y0, y1 = min(o["y"] for o in vis), max(o["y"] + o["h"] for o in vis)
                    place(items, (lo + hi - y0 - y1) / 2, row_idx=row + offset)
                row += rows
                last_prose_row = last_prose_items = None
                just_docked = False
                last_placed_kind = kind
                i += 1
                continue
            (items, centre), = group
            height = 2 * (centre - min(obj["y"] for _, obj in items))
            available = edges[row + rows] - edges[row]
            if height > available and row:
                page, row = new_page(), 0
                available = edges[rows] - edges[0]
                last_prose_row = None
                last_prose_items = None
                just_docked = False
            if height > available:
                raise ValueError(f"{kind} does not fit between printed bars")
            offset = 0
            if kind == "figure":
                start = edges[row + 1] - .38 * pitch
                offset = min((available - height) / 2, max(-(available - height) / 2,
                             start + height / 2 - (edges[row] + edges[row + rows]) / 2))
            place(items, (edges[row] + edges[row + rows]) / 2 + offset - centre)
            row += rows
            last_prose_row = None
            last_prose_items = None
            just_docked = False
            last_placed_kind = kind
            i += 1
            continue

        for n, (items, base) in enumerate(group):
            if row >= len(rules):
                page, row = new_page(), 0
                last_prose_row = None
                last_prose_items = None
                just_docked = False
            prose_objs = [obj for _, obj in items if not obj.get("eq_id") and "ast_role" in obj]
            all_vis = [obj for _, obj in items if "ast_role" in obj or "type" in obj]
            check_objs = prose_objs or all_vis
            above = base - min(obj["y"] for obj in check_objs)
            below = max(obj["y"] + obj["h"] for obj in check_objs) - base
            if row == len(rules) - 1 and above + below + .08 * pitch > last_height:
                page, row = new_page(), 0
                last_prose_row = None
                last_prose_items = None
                just_docked = False
            row = _place_prose_row(items, base, row)
            if kind in ("paragraph", "list_item"):
                last_prose_row = row
                last_prose_items = items
            else:
                last_prose_row = None
                last_prose_items = None
            row += 1
        if not group:
            row += 1
        just_docked = False
        last_placed_kind = kind
        i += 1
    for page in pages:
        _page_number(page, geometry)
    return pages
