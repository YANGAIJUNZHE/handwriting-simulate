"""Handwriting-aware equation geometry: semantic minus sizing, compaction, and 2-row layout."""

from bisect import bisect_left
from collections import defaultdict
from statistics import median


REL_SYMS = frozenset("=≤≥≈≠<>≫∈")
BIN_SYMS = frozenset("+-–×")


def profile_y(profile, x):
    i = bisect_left(profile, x, key=lambda pt: pt[0])
    if not i:
        return profile[0][1]
    if i == len(profile):
        return profile[-1][1]
    (u, a), (v, b) = profile[i - 1], profile[i]
    return a + (b - a) * (x - u) / (v - u)


def profile_band(profiles, row, x0, x1, top_bound, bottom_bound, clearance, *, last_row=None):
    """Exact local vertical band between red rules across all knots in [x0, x1]."""
    def span_xs(prof):
        xs = [x0, (x0 + x1) / 2, x1]
        xs.extend(px for px, _ in prof if x0 < px < x1)
        return xs

    if row > 0:
        upper_prof = profiles[row - 1]
        lo = max(profile_y(upper_prof, x) for x in span_xs(upper_prof)) + clearance
    else:
        lo = top_bound
    lower_prof = profiles[row if last_row is None else last_row]
    hi = min(profile_y(lower_prof, x) for x in span_xs(lower_prof)) - clearance
    return max(top_bound, lo), min(bottom_bound, hi)


def shift_obj(obj, dx, dy=0.0):
    obj["x"] += dx
    obj["y"] += dy
    if "baseline_y" in obj:
        obj["baseline_y"] += dy
    if "origin_x" in obj:
        obj["origin_x"] += dx


def _recompute_eq_box(eq_obj, visible):
    if not visible:
        return
    eq_obj["x"] = min(o["x"] for o in visible)
    eq_obj["y"] = min(o["y"] for o in visible)
    eq_obj["w"] = max(o["x"] + o["w"] for o in visible) - eq_obj["x"]
    eq_obj["h"] = max(o["y"] + o["h"] for o in visible) - eq_obj["y"]


def _shorten_minus_glyphs(visible, unit):
    """Shorten overly wide KaTeX minus signs by semantic role (unary vs binary)."""
    for o in visible:
        if o.get("symbol_id") != "-" or "ast_role" not in o:
            continue
        role = o.get("ast_role", "base")
        op_role = o.get("op_role")
        is_script = role in ("superscript", "subscript", "limit_upper", "limit_lower")
        if op_role == "unary_minus":
            factor = 0.54 if is_script else 0.58
            floor = 10.5 * unit if is_script else 12.0 * unit
        else:
            factor = 0.66 if is_script else 0.68
            floor = 11.5 * unit if is_script else 13.5 * unit
        new_w = max(min(o["w"], floor), o["w"] * factor)
        dx = (o["w"] - new_w) / 2
        o["x"] += dx
        o["w"] = new_w


def _compact_horizontal_clusters(visible, unit, *, is_subexpr=False):
    """Compact horizontal gaps across non-overlapping clusters in a math span."""
    if len(visible) <= 1:
        return

    by_id = {o["id"]: o for o in visible if "id" in o}
    vis_ids = {id(o) for o in visible}
    parent = {id(o): id(o) for o in visible}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for o in visible:
        oid = id(o)
        if o.get("type") == "frac_bar":
            for gid in o.get("num_glyph_ids", []) + o.get("den_glyph_ids", []):
                if gid in by_id and id(by_id[gid]) in vis_ids:
                    union(oid, id(by_id[gid]))
        if o.get("type") == "accent_hat":
            for gid in o.get("target_glyph_ids", []):
                if gid in by_id and id(by_id[gid]) in vis_ids:
                    union(oid, id(by_id[gid]))
        base_id = o.get("script_base_id")
        if base_id and base_id in by_id and id(by_id[base_id]) in vis_ids:
            union(oid, id(by_id[base_id]))
        owner_id = o.get("limit_owner_id")
        if owner_id and owner_id in by_id and id(by_id[owner_id]) in vis_ids:
            union(oid, id(by_id[owner_id]))

    # Fallback for any limit without explicit owner_id.
    big_ops = [o for o in visible if o.get("type") in ("big_sum", "big_int")]
    if big_ops:
        for o in visible:
            if o.get("ast_role") in ("limit_lower", "limit_upper") and not o.get("limit_owner_id"):
                cx = o["x"] + o["w"] / 2
                nearest = min(big_ops, key=lambda op: abs(op["x"] + op["w"] / 2 - cx))
                union(id(o), id(nearest))

    def build_clusters():
        groups = defaultdict(list)
        for o in visible:
            groups[find(id(o))].append(o)
        clusters = []
        for members in groups.values():
            x0 = min(m["x"] for m in members)
            x1 = max(m["x"] + m["w"] for m in members)
            clusters.append([x0, x1, members])
        clusters.sort(key=lambda c: c[0])
        return clusters

    changed = True
    while changed:
        changed = False
        clusters = build_clusters()
        for a, b in zip(clusters, clusters[1:]):
            if b[0] < a[1] + 0.5 * unit:
                union(id(a[2][0]), id(b[2][0]))
                changed = True

    clusters = build_clusters()
    if len(clusters) <= 1:
        return

    sizes = [o["font_size_px"] for o in visible if "font_size_px" in o]
    base_sizes = [o["font_size_px"] for o in visible
                  if o.get("ast_role") in ("base", "none", "hat_target") and "font_size_px" in o]
    em = median(base_sizes or sizes or [50.0 * unit])

    norm_role = {}
    in_norm = False
    for _, _, members in clusters:
        if len(members) == 1 and members[0].get("symbol_id") == "‖":
            norm_role[id(members[0])] = "close" if in_norm else "open"
            in_norm = not in_norm

    def cluster_edge(members, side):
        if side == "right":
            return max(members, key=lambda m: m["x"] + m["w"])
        return min(members, key=lambda m: m["x"])

    def has_script(members):
        return any(m.get("ast_role") in ("superscript", "subscript") for m in members)

    def has_frac(members):
        return any(m.get("type") == "frac_bar" for m in members)

    cursor = clusters[0][1]
    for i in range(1, len(clusters)):
        _, prev_x1, prev_m = clusters[i - 1]
        cur_x0, cur_x1, cur_m = clusters[i]
        orig_gap = cur_x0 - prev_x1

        left_o = cluster_edge(prev_m, "right")
        right_o = cluster_edge(cur_m, "left")
        ls = left_o.get("symbol_id", "")
        rs = right_o.get("symbol_id", "")

        if not is_subexpr and orig_gap > 0.92 * em:
            target = 0.80 * orig_gap
        elif norm_role.get(id(left_o)) == "close" and norm_role.get(id(right_o)) == "open":
            target = max(0.17 * em, min(orig_gap + 0.06 * em, 0.22 * em))
        elif norm_role.get(id(left_o)) == "open" or norm_role.get(id(right_o)) == "close":
            target = min(orig_gap, 0.082 * em)
        elif ls in REL_SYMS or rs in REL_SYMS:
            target = min(orig_gap, 0.18 * em)
        elif ls in BIN_SYMS or rs in BIN_SYMS:
            unary = (
                (ls == "-" and left_o.get("op_role") == "unary_minus")
                or (rs == "-" and right_o.get("op_role") == "unary_minus")
            )
            target = min(orig_gap, (0.075 if unary else 0.138) * em)
        elif rs in ",;":
            target = min(orig_gap, 0.068 * em)
        elif ls in ",;":
            target = min(orig_gap, 0.17 * em)
        elif ls == "." or rs == ".":
            target = min(orig_gap, 0.065 * em)
        elif ls in "([{" or rs in ")]}":
            target = min(orig_gap, 0.078 * em)
        elif rs in "([{" or ls in ")]}":
            target = min(orig_gap, 0.090 * em)
        elif has_frac(prev_m) or has_frac(cur_m):
            target = min(orig_gap, 0.135 * em)
        else:
            target = min(orig_gap, 0.092 * em)

        if has_script(prev_m) and not is_subexpr:
            floor = 0.18 * em if rs in REL_SYMS else 0.125 * em
            target = max(min(orig_gap, max(floor, 6.5 * unit)), target)
        else:
            floor = 3.0 * unit if is_subexpr else 4.0 * unit
            target = max(min(orig_gap, floor), target)

        dx = (cursor + target) - cur_x0
        for m in cur_m:
            shift_obj(m, dx, 0.0)
        cursor = cur_x1 + dx


def compact_equation(eq_obj, items, unit):
    """Shorten minus signs semantically, reclaim sub-expression space, and compact clusters."""
    if eq_obj.get("_compacted"):
        return
    visible = [o for o in items if o is not eq_obj]
    if not visible:
        return
    eq_obj["_compacted"] = True
    _shorten_minus_glyphs(visible, unit)

    # 1. Reclaim space inside script runs (e.g. 10^{-8}, A^{-1}, t^{i-1}, t^{n-1}).
    script_runs = defaultdict(list)
    for o in visible:
        role = o.get("ast_role")
        if role in ("superscript", "subscript") and o.get("script_base_id"):
            script_runs[(role, o["script_base_id"])].append(o)
    for run in script_runs.values():
        if len(run) <= 1:
            continue
        run.sort(key=lambda g: g["x"])
        old_left = run[0]["x"]
        cursor = run[0]["x"] + run[0]["w"]
        for prev, cur in zip(run, run[1:]):
            orig_gap = cur["x"] - (prev["x"] + prev["w"])
            em = prev.get("font_size_px", 32.0 * unit)
            if prev.get("symbol_id") == "-" and prev.get("op_role") == "unary_minus":
                target = min(orig_gap, max(2.8 * unit, 0.095 * em))
            elif prev.get("symbol_id") in BIN_SYMS or cur.get("symbol_id") in BIN_SYMS:
                target = min(orig_gap, max(3.5 * unit, 0.14 * em))
            else:
                target = min(orig_gap, max(2.8 * unit, 0.11 * em))
            dx = (cursor + target) - cur["x"]
            shift_obj(cur, dx, 0.0)
            cursor = cur["x"] + cur["w"]
        # Anchor shortened script run cleanly at its original left edge.
        dx0 = old_left - run[0]["x"]
        if dx0:
            for g in run:
                shift_obj(g, dx0, 0.0)

    # 2. Reclaim space inside fraction branches (innermost fractions first) and trim bar width.
    by_id = {o["id"]: o for o in visible if "id" in o}
    bars = [o for o in visible if o.get("type") == "frac_bar"]
    bars.sort(key=lambda b: len(b["num_glyph_ids"]) + len(b["den_glyph_ids"]))
    for bar in bars:
        bar_cx = bar["x"] + bar["w"] / 2
        branch_widths = []
        for side in ("num_glyph_ids", "den_glyph_ids"):
            gids = set(bar[side])
            members = [by_id[k] for k in bar[side] if k in by_id]
            # Include any inner structures belonging solely to this branch.
            for st in visible:
                if st is bar or "type" not in st:
                    continue
                if st.get("type") == "frac_bar" and set(st["num_glyph_ids"] + st["den_glyph_ids"]) <= gids:
                    members.append(st)
                elif st.get("type") == "accent_hat" and st.get("target_glyph_id") in gids:
                    members.append(st)
            if not members:
                continue
            _compact_horizontal_clusters(members, unit, is_subexpr=True)
            mx0 = min(m["x"] for m in members)
            mx1 = max(m["x"] + m["w"] for m in members)
            mcx = 0.5 * (mx0 + mx1)
            for m in members:
                shift_obj(m, bar_cx - mcx, 0.0)
            branch_widths.append(mx1 - mx0)
        if branch_widths:
            new_bar_w = min(bar["w"], max(branch_widths) + 4.5 * unit)
            bar["x"] = bar_cx - new_bar_w / 2
            bar["w"] = new_bar_w

    # 3. Compact top-level clusters across the full equation.
    _compact_horizontal_clusters(visible, unit, is_subexpr=False)
    _recompute_eq_box(eq_obj, visible)


def _jitter_clusters_span(visible, unit, rng, style, *, is_subexpr=False):
    """Apply handwritten cluster-level spacing irregularity & asymmetric operator gaps."""
    if len(visible) <= 1:
        return
    by_id = {o["id"]: o for o in visible if "id" in o}
    vis_ids = {id(o) for o in visible}
    parent = {id(o): id(o) for o in visible}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for o in visible:
        oid = id(o)
        if o.get("type") == "frac_bar":
            for gid in o.get("num_glyph_ids", []) + o.get("den_glyph_ids", []):
                if gid in by_id and id(by_id[gid]) in vis_ids:
                    union(oid, id(by_id[gid]))
        if o.get("type") == "accent_hat":
            for gid in o.get("target_glyph_ids", []):
                if gid in by_id and id(by_id[gid]) in vis_ids:
                    union(oid, id(by_id[gid]))
            if o.get("target_glyph_id") in by_id and id(by_id[o["target_glyph_id"]]) in vis_ids:
                union(oid, id(by_id[o["target_glyph_id"]]))
        base_id = o.get("script_base_id")
        if base_id and base_id in by_id and id(by_id[base_id]) in vis_ids:
            union(oid, id(by_id[base_id]))
        owner_id = o.get("limit_owner_id")
        if owner_id and owner_id in by_id and id(by_id[owner_id]) in vis_ids:
            union(oid, id(by_id[owner_id]))

    big_ops = [o for o in visible if o.get("type") in ("big_sum", "big_int")]
    if big_ops:
        for o in visible:
            if o.get("ast_role") in ("limit_lower", "limit_upper") and not o.get("limit_owner_id"):
                cx = o["x"] + o["w"] / 2
                nearest = min(big_ops, key=lambda op: abs(op["x"] + op["w"] / 2 - cx))
                union(id(o), id(nearest))

    groups = defaultdict(list)
    for o in visible:
        groups[find(id(o))].append(o)

    clusters = []
    for members in groups.values():
        x0 = min(m["x"] for m in members)
        x1 = max(m["x"] + m["w"] for m in members)
        clusters.append((x0, x1, members))
    clusters.sort(key=lambda c: c[0])
    if len(clusters) <= 1:
        return

    norm_glyphs = sorted([o for o in visible if o.get("symbol_id") == "‖"], key=lambda o: o["x"])
    norm_role = {id(o): ("open" if idx % 2 == 0 else "close") for idx, o in enumerate(norm_glyphs)}
    em = median([o["font_size_px"] for o in visible if "font_size_px" in o] or [50.0 * unit])

    def edge_item(members, side):
        return max(members, key=lambda m: m["x"] + m["w"]) if side == "right" else min(members, key=lambda m: m["x"])

    def has_script(members):
        return any(m.get("ast_role") in ("superscript", "subscript") for m in members)

    # Pre-sample asymmetric left/right operator biases so e.g. `Ax = b` rarely has identical gaps on both sides.
    op_asym = {}
    op_common = {}
    sig = style.math_spacing_sigma_em
    loc = style.math_spacing_local_sigma_em
    tempo = rng.gauss(0, 1)
    for idx, (_, _, members) in enumerate(clusters):
        if len(members) == 1 and members[0].get("symbol_id") in (REL_SYMS | BIN_SYMS):
            op_common[idx] = rng.gauss(0, sig * 0.72 * em)
            op_asym[idx] = rng.gauss(0, sig * 0.96 * em)

    cursor = clusters[0][1]
    for i in range(1, len(clusters)):
        _, prev_x1, prev_m = clusters[i - 1]
        cur_x0, cur_x1, cur_m = clusters[i]
        orig_gap = cur_x0 - prev_x1
        # Preserve deliberate wide \qquad gaps while letting them breathe slightly.
        if not is_subexpr and orig_gap > 0.75 * em:
            delta = rng.gauss(0, 0.08 * em)
            target = max(0.58 * em, orig_gap + delta)
            dx = (cursor + target) - cur_x0
            for m in cur_m:
                shift_obj(m, dx, 0.0)
            cursor = cur_x1 + dx
            continue

        left_o = edge_item(prev_m, "right")
        right_o = edge_item(cur_m, "left")
        ls = left_o.get("symbol_id", "")
        rs = right_o.get("symbol_id", "")

        # Evolve correlated equation rhythm slowly across clusters.
        tempo = 0.65 * tempo + 0.76 * rng.gauss(0, 1)
        jitter = em * (sig * 0.52 * tempo + loc * rng.gauss(0, 1))

        if norm_role.get(id(left_o)) == "close" and norm_role.get(id(right_o)) == "open":
            # Protect adjacent norm pairs (‖A‖‖x‖) from merging into a four-bar fence.
            floor = max(0.145 * em, 5.5 * unit)
            target = max(floor, min(0.24 * em, orig_gap + 0.55 * jitter))
        elif i in op_asym:
            # Approaching an operator from the left.
            unary = (rs == "-" and right_o.get("op_role") == "unary_minus")
            if unary:
                target = max(2.2 * unit, min(0.105 * em, orig_gap + 0.45 * jitter))
            else:
                floor = max(0.085 * em, 3.6 * unit)
                cap = 0.25 * em if rs in REL_SYMS else 0.20 * em
                target = max(floor, min(cap, orig_gap + op_common[i] + op_asym[i] + 0.35 * loc * em * rng.gauss(0, 1)))
        elif (i - 1) in op_asym:
            # Leaving an operator to the right (asymmetric counterpart).
            unary = (ls == "-" and left_o.get("op_role") == "unary_minus")
            if unary:
                target = max(2.0 * unit, min(0.095 * em, orig_gap + 0.40 * jitter))
            else:
                floor = max(0.085 * em, 3.6 * unit)
                cap = 0.25 * em if ls in REL_SYMS else 0.20 * em
                target = max(floor, min(cap, orig_gap + op_common[i - 1] - 0.65 * op_asym[i - 1] + 0.35 * loc * em * rng.gauss(0, 1)))
        elif ls == "." or rs == ".":
            target = max(1.8 * unit, min(0.085 * em, orig_gap + 0.35 * jitter))
        elif norm_role.get(id(left_o)) == "open" or norm_role.get(id(right_o)) == "close":
            target = max(2.4 * unit, min(0.125 * em, orig_gap + 0.55 * jitter))
        elif ls in "([{" or rs in ")]}":
            target = max(2.4 * unit, min(0.12 * em, orig_gap + 0.55 * jitter))
        else:
            # Consecutive variables/letters (e.g. Ax, dt, max, min, y_i t^{i-1}): organic crowding & release.
            tight_pair = (ls.isalpha() and rs.isalpha())
            bias = -0.012 * em if tight_pair else 0.0
            floor = 2.0 * unit if (tight_pair or is_subexpr) else 2.8 * unit
            cap = 0.165 * em if not is_subexpr else 0.145 * em
            target = max(floor, min(cap, orig_gap + bias + jitter))

        if has_script(prev_m) and not is_subexpr:
            s_floor = max(4.2 * unit, 0.11 * em)
            target = max(s_floor, target)

        dx = (cursor + target) - cur_x0
        for m in cur_m:
            shift_obj(m, dx, 0.0)
        cursor = cur_x1 + dx


def jitter_math_clusters(eq_obj, items, unit, rng, style):
    """Add organic handwritten spacing rhythm to math expressions without breaking structure."""
    visible = [o for o in items if o is not eq_obj]
    if len(visible) <= 1:
        return
    old_left = min(o["x"] for o in visible)
    by_id = {o["id"]: o for o in visible if "id" in o}
    bars = [o for o in visible if o.get("type") == "frac_bar"]
    bars.sort(key=lambda b: len(b["num_glyph_ids"]) + len(b["den_glyph_ids"]))
    for bar in bars:
        bar_cx = bar["x"] + bar["w"] / 2
        branch_widths = []
        for side in ("num_glyph_ids", "den_glyph_ids"):
            gids = set(bar[side])
            members = [by_id[k] for k in bar[side] if k in by_id]
            for st in visible:
                if st is bar or "type" not in st:
                    continue
                if st.get("type") == "frac_bar" and set(st["num_glyph_ids"] + st["den_glyph_ids"]) <= gids:
                    members.append(st)
                elif st.get("type") == "accent_hat" and st.get("target_glyph_id") in gids:
                    members.append(st)
            if not members:
                continue
            _jitter_clusters_span(members, unit, rng, style, is_subexpr=True)
            mx0 = min(m["x"] for m in members)
            mx1 = max(m["x"] + m["w"] for m in members)
            mcx = 0.5 * (mx0 + mx1)
            # Subtle hand-written horizontal asymmetry when centering numerator/denominator over bar.
            asym_shift = rng.gauss(0, 1.6 * unit)
            for m in members:
                shift_obj(m, bar_cx - mcx + asym_shift, 0.0)
            branch_widths.append(mx1 - mx0 + 2 * abs(asym_shift))
        if branch_widths:
            need_w = max(branch_widths) + 4.5 * unit
            if need_w > bar["w"]:
                bar["x"] = bar_cx - need_w / 2
                bar["w"] = need_w

    _jitter_clusters_span(visible, unit, rng, style, is_subexpr=False)
    ensure_delim_outer_clearance(visible, unit)
    # Keep equation's left anchor stable so line/equation alignment isn't drifted unexpectedly.
    new_left = min(o["x"] for o in visible)
    if abs(new_left - old_left) > 0.1:
        for o in visible:
            shift_obj(o, old_left - new_left, 0.0)
    _recompute_eq_box(eq_obj, visible)


def fraction_depth(visible):
    bars = [o for o in visible if o.get("type") == "frac_bar"]
    if not bars:
        return 0
    branches = [set(b["num_glyph_ids"] + b["den_glyph_ids"]) for b in bars]
    return max(1 + sum(ids < outer for outer in branches) for ids in branches)


def equation_axis_y(visible):
    """Estimate the equation's mathematical axis: top-level relation ops -> main frac bars -> binary ops -> base glyphs."""
    bars = [o for o in visible if o.get("type") == "frac_bar"]
    bar_sets = [set(b["num_glyph_ids"] + b["den_glyph_ids"]) for b in bars]
    top_bars = [b for b, s in zip(bars, bar_sets) if not any(s < other for other in bar_sets)]
    in_frac = set().union(*bar_sets) if bar_sets else set()

    axis_pts = []
    for o in visible:
        if o.get("id") in in_frac:
            continue
        if o.get("ast_role") in ("base", "none") and o.get("symbol_id") in REL_SYMS:
            axis_pts.append(o["y"] + o["h"] / 2)
    if not axis_pts:
        axis_pts = [b["y"] + b["h"] / 2 for b in top_bars]
    if not axis_pts:
        for o in visible:
            if o.get("id") in in_frac:
                continue
            if o.get("ast_role") in ("base", "none") and o.get("symbol_id") in BIN_SYMS:
                axis_pts.append(o["y"] + o["h"] / 2)
    if not axis_pts:
        for o in visible:
            if o.get("id") in in_frac:
                continue
            if o.get("ast_role") in ("base", "none", "hat_target") and "h" in o:
                axis_pts.append(o["y"] + o["h"] / 2)
    if not axis_pts:
        return 0.5 * (min(o["y"] for o in visible) + max(o["y"] + o["h"] for o in visible))
    return median(axis_pts)


def tighten_inline_fraction_vertical(visible, unit, *, clearance=4.3):
    """Reclaim excess KaTeX vertical padding around single-level fraction bars before any scaling."""
    if fraction_depth(visible) != 1:
        return
    if any(o.get("type") in ("big_int", "big_sum") for o in visible):
        return
    from math import radians, tan

    by_id = {o["id"]: o for o in visible if "id" in o}
    bars = [o for o in visible if o.get("type") == "frac_bar"]
    for bar in bars:
        tilt_deg = bar.get("tilt_deg", -2.2)
        theta = radians(tilt_deg)
        bar_cx = bar["x"] + bar["w"] / 2
        bar_cy = bar["y"] + bar["h"] / 2
        extra = bar.get("max_offset_px", 1.15 * unit)
        flat_gap = clearance * unit + bar["w"] * tan(radians(1.2)) / 2

        num_members = [by_id[k] for k in bar.get("num_glyph_ids", []) if k in by_id]
        den_members = [by_id[k] for k in bar.get("den_glyph_ids", []) if k in by_id]
        # Include any accent_hat attached to numerator/denominator glyphs.
        num_ids = set(bar.get("num_glyph_ids", []))
        den_ids = set(bar.get("den_glyph_ids", []))
        for st in visible:
            if st.get("type") == "accent_hat":
                tid = st.get("target_glyph_id")
                if tid in num_ids:
                    num_members.append(st)
                elif tid in den_ids:
                    den_members.append(st)

        if num_members:
            # Compute max safe downward shift for numerator while keeping tilted bar clearance.
            max_down = float("inf")
            for g in num_members:
                if "ast_role" not in g:
                    continue
                top_at_g = min(
                    bar_cy + (g["x"] - bar_cx) * tan(theta),
                    bar_cy + (g["x"] + g["w"] - bar_cx) * tan(theta),
                ) - bar["h"] / 2 - extra
                limit_y = min(bar["y"] - flat_gap, top_at_g - clearance * unit)
                max_down = min(max_down, limit_y - (g["y"] + g["h"]))
            if 0.5 * unit < max_down < 24.0 * unit:
                for m in num_members:
                    shift_obj(m, 0.0, max_down)

        if den_members:
            # Compute max safe upward shift for denominator while keeping tilted bar clearance.
            max_up = float("inf")
            for g in den_members:
                if "ast_role" not in g:
                    continue
                bot_at_g = max(
                    bar_cy + (g["x"] - bar_cx) * tan(theta),
                    bar_cy + (g["x"] + g["w"] - bar_cx) * tan(theta),
                ) + bar["h"] / 2 + extra
                limit_y = max(bar["y"] + bar["h"] + flat_gap, bot_at_g + clearance * unit)
                max_up = min(max_up, g["y"] - limit_y)
            if 0.5 * unit < max_up < 24.0 * unit:
                for m in den_members:
                    shift_obj(m, 0.0, -max_up)


def equation_profile(eq_obj, items, unit):
    """Summarize structural complexity, natural bounds, and readability limits."""
    visible = [o for o in items if o is not eq_obj]
    if not visible:
        return dict(w=0, h=0, fraction_depth=0, fraction_count=0, top_level_fraction_count=0,
                    big_op_count=0, stacked_sum_count=0, side_sum_count=0, big_int_count=0,
                    has_spanning_delims=False, has_limits=False, has_qquad=False,
                    min_glyph_h=50.0, compact_sum_est_h=0.0, axis_y=0.0)
    x0 = min(o["x"] for o in visible)
    x1 = max(o["x"] + o["w"] for o in visible)
    y0 = min(o["y"] for o in visible)
    y1 = max(o["y"] + o["h"] for o in visible)
    glyphs = [o for o in visible if "ast_role" in o]
    bars = [o for o in visible if o.get("type") == "frac_bar"]
    bar_sets = [set(b["num_glyph_ids"] + b["den_glyph_ids"]) for b in bars]
    top_level_fracs = sum(1 for s in bar_sets if not any(s < other for other in bar_sets))
    big_ops = [o for o in visible if o.get("type") in ("big_sum", "big_int")]
    big_int_count = sum(1 for o in big_ops if o.get("type") == "big_int")
    sums = [o for o in big_ops if o.get("type") == "big_sum"]
    side_sum_count = sum(1 for o in sums if o.get("limit_mode") == "side")
    stacked_sum_count = len(sums) - side_sum_count
    has_spanning_delims = any(o.get("type") == "delim" for o in visible)
    has_limits = any(o.get("ast_role") in ("limit_upper", "limit_lower") for o in glyphs)
    # Estimate normalized 1-row height if a single stacked ∑ is compacted.
    compact_sum_est_h = y1 - y0
    if stacked_sum_count == 1 and big_int_count == 0 and not bars:
        up_hs = [o["h"] for o in glyphs if o.get("ast_role") == "limit_upper"]
        lo_hs = [o["h"] for o in glyphs if o.get("ast_role") == "limit_lower"]
        body_hs = [o["h"] for o in glyphs if o.get("ast_role") in ("base", "none")
                   and o.get("symbol_id") not in ("-", "−", ".", ",", "=", "+", "≤", "≥", "<", ">")]
        bh = median(body_hs) if body_hs else 34.0 * unit
        sum_h = max(44.0 * unit, min(50.0 * unit, 1.44 * bh))
        u_h = (max(up_hs) + 4.5 * unit) if up_hs else 0.0
        l_h = (max(lo_hs) + 4.5 * unit) if lo_hs else 0.0
        compact_sum_est_h = max(bh, sum_h + u_h + l_h)
    # Detect explicit wide spacing (\qquad) between consecutive glyphs.
    em = median([g["font_size_px"] for g in glyphs if g.get("ast_role") in ("base", "none")] or [50.0 * unit])
    xs_sorted = sorted((o["x"], o["x"] + o["w"]) for o in visible)
    max_gap = 0.0
    cur_end = xs_sorted[0][1]
    for a0, a1 in xs_sorted[1:]:
        if a0 > cur_end:
            max_gap = max(max_gap, a0 - cur_end)
        cur_end = max(cur_end, a1)
    non_dash_h = [g["h"] for g in glyphs if g.get("symbol_id") not in ("-", "−", ".", "·", ",")]
    min_h = min(non_dash_h) if non_dash_h else 24.0 * unit
    return dict(
        w=x1 - x0,
        h=y1 - y0,
        fraction_depth=fraction_depth(visible),
        fraction_count=len(bars),
        top_level_fraction_count=top_level_fracs,
        big_op_count=len(big_ops),
        stacked_sum_count=stacked_sum_count,
        side_sum_count=side_sum_count,
        big_int_count=big_int_count,
        has_spanning_delims=has_spanning_delims,
        has_limits=has_limits,
        has_qquad=max_gap > 0.72 * em,
        min_glyph_h=min_h,
        compact_sum_est_h=compact_sum_est_h,
        axis_y=equation_axis_y(visible),
    )


def needs_two_rows(prof, pitch, unit, *, compact_single_sum=False):
    """Decide if a formula is too complex/tall for 1 row and deserves spacious 2-row layout."""
    if prof["fraction_depth"] >= 2:
        return True
    stacked_sums = prof.get("stacked_sum_count", prof["big_op_count"] - prof.get("big_int_count", 0))
    if prof.get("big_int_count", 0) >= 1 or stacked_sums >= 2:
        return True
    # A standalone single stacked ∑ (no integral, no nested fraction) fits comfortably in 1 stationery row
    # when its compact trial height fits cleanly inside the local row band (with at most gentle ~0.88x scaling).
    if compact_single_sum and stacked_sums == 1 and prof["fraction_depth"] == 0:
        if prof.get("compact_sum_est_h", prof["h"]) <= 1.08 * pitch:
            return False
        return True
    # Side-limit inline ∑ without fractions stays single-row.
    if prof.get("side_sum_count", 0) >= 1 and stacked_sums == 0 and prof["fraction_depth"] == 0:
        return False
    avail_1 = 0.86 * pitch
    if prof["h"] > avail_1:
        scale_1 = avail_1 / prof["h"]
        if scale_1 < 0.62 and prof["min_glyph_h"] * scale_1 < 14.0 * unit:
            return True
    return False


def normalize_single_row_big_sum(vis, unit):
    """Size a standalone 1-row stacked ∑ compactly (~44-50 px) while leaving side-limit inline ∑ untouched."""
    sums = [o for o in vis if o.get("type") == "big_sum" and o.get("limit_mode") != "side"]
    if not sums:
        return
    body = [o for o in vis if o.get("ast_role") in ("base", "none")
            and o.get("symbol_id") not in ("-", "−", ".", ",", "=", "+", "≤", "≥", "<", ">")]
    if not body:
        return
    body_mid = 0.5 * (min(o["y"] for o in body) + max(o["y"] + o["h"] for o in body))
    body_h = median([o["h"] for o in body] or [34.0 * unit])
    for op in sums:
        oid = op.get("id")
        target_h = max(44.0 * unit, min(50.0 * unit, 1.44 * body_h))
        op["y"] = body_mid - target_h * 0.52
        op["h"] = target_h
        new_w = min(op["w"], target_h * 0.80)
        op["x"] += (op["w"] - new_w) / 2
        op["w"] = new_w
        ups = [o for o in vis if o.get("ast_role") == "limit_upper" and o.get("limit_mode") != "side"
               and (o.get("limit_owner_id") == oid or abs(o["x"] + o["w"]/2 - (op["x"] + op["w"]/2)) < 45 * unit)]
        lows = [o for o in vis if o.get("ast_role") == "limit_lower" and o.get("limit_mode") != "side"
                and (o.get("limit_owner_id") == oid or abs(o["x"] + o["w"]/2 - (op["x"] + op["w"]/2)) < 45 * unit)]
        if ups:
            u_bot = max(o["y"] + o["h"] for o in ups)
            dy_u = (op["y"] - 4.5 * unit) - u_bot
            for u in ups:
                shift_obj(u, 0.0, dy_u)
        if lows:
            l_top = min(o["y"] for o in lows)
            dy_l = (op["y"] + op["h"] + 4.5 * unit) - l_top
            for l in lows:
                shift_obj(l, 0.0, dy_l)


def is_inline_mergeable(prof, max_width, unit, pitch=None):
    """Short flat displays and short single-level fractions can flow inline naturally."""
    if prof["big_op_count"] > 0 or prof["has_qquad"]:
        return False
    if prof["fraction_depth"] == 0:
        return prof["h"] <= 88.0 * unit and prof["w"] <= max_width
    # Allow compact single-level fractions (e.g. κ_2(A) = σ_max(A)/σ_min(A))
    # when narrow enough and cleanly legible inside one writing row.
    if prof["fraction_depth"] == 1 and prof["fraction_count"] <= 2:
        h_limit = 1.48 * pitch if pitch else 180.0 * unit
        return prof["h"] <= h_limit and prof["w"] <= 0.42 * max_width / 0.56
    return False


def _scale_items_about(items, ratio, cx, cy, target_cx, target_cy):
    for o in items:
        ocx = o["x"] + o["w"] / 2
        ocy = o["y"] + o["h"] / 2
        o["w"] *= ratio
        o["h"] *= ratio
        o["x"] = target_cx + ratio * (ocx - cx) - o["w"] / 2
        o["y"] = target_cy + ratio * (ocy - cy) - o["h"] / 2
        if "baseline_y" in o:
            o["baseline_y"] = target_cy + ratio * (o["baseline_y"] - cy)
            o["font_size_px"] *= ratio


def _fit_subset_to_band(subset, lo, hi, unit, *, anchor="center"):
    """Fit a subset of items strictly inside [lo, hi], scaling gently only if taller than band."""
    if not subset:
        return
    y0 = min(o["y"] for o in subset)
    y1 = max(o["y"] + o["h"] for o in subset)
    avail = hi - lo
    if y1 - y0 > avail:
        ratio = max(0.45, (avail - 2.0 * unit) / (y1 - y0))
        cx = 0.5 * (min(o["x"] for o in subset) + max(o["x"] + o["w"] for o in subset))
        cy = 0.5 * (y0 + y1)
        _scale_items_about(subset, ratio, cx, cy, cx, 0.5 * (lo + hi))
        return
    if anchor == "top":
        dy = lo - y0
    elif anchor == "bottom":
        dy = hi - y1
    else:
        dy = 0.5 * (lo + hi - y0 - y1)
    for o in subset:
        shift_obj(o, 0.0, dy)


def ensure_delim_outer_clearance(visible, unit):
    """Ensure closing delimiters never collide with their scripts or following glyphs/punctuation."""
    delims = sorted([o for o in visible if o.get("type") == "delim"], key=lambda d: d["x"])
    # Identify left-right pairs so we know which items are strictly inside vs after a closing delim.
    stack = []
    left_of = {}
    for d in delims:
        if d.get("side") == "left":
            stack.append(d)
        elif d.get("side") == "right" and stack:
            left_of[id(d)] = stack.pop()

    for d in delims:
        if d.get("side") != "right":
            continue
        did = d.get("id")
        d_cx = d["x"] + d["w"] / 2
        d_right = d["x"] + d["w"]
        scripts = [o for o in visible if did and o.get("script_base_id") == did]
        script_ids = {id(o) for o in scripts}
        # First keep scripts (e.g. ^2) cleanly outside right edge of ')'.
        if scripts:
            s_min_x = min(s["x"] for s in scripts)
            need_s = (d_right + 2.5 * unit) - s_min_x
            if need_s > 0:
                for s in scripts:
                    shift_obj(s, need_s, 0.0)
        # Collect all following non-script items to the right of d's centre (preserving relative spacing like 'dt').
        after = [o for o in visible if o is not d and id(o) not in script_ids
                 and (o["x"] + o["w"] / 2) > d_cx - 2.0 * unit
                 and not (o.get("type") == "delim" and o is left_of.get(id(d)))]
        if not after:
            continue
        first_after = min(after, key=lambda o: o["x"])
        is_punct = first_after.get("symbol_id", "") in ".,;，。；"
        pad = (5.0 if is_punct else 7.5) * unit
        wall = d_right + pad
        # If there is a superscript on ')' (like )^2), also keep normal following glyphs clear of its right edge
        # when vertically overlapping, or at least slightly past ')' so ')^2 dt' reads crisply.
        if scripts and not is_punct:
            wall = max(wall, max(s["x"] + s["w"] for s in scripts) + 3.0 * unit)
        shift_x = wall - first_after["x"]
        if shift_x > 0:
            for o in after:
                shift_obj(o, shift_x, 0.0)


def _stretch_delims(visible, unit):
    """Re-fit tall delimiter pairs to match the vertical span of their enclosed content."""
    delims = sorted([o for o in visible if o.get("type") == "delim"], key=lambda d: d["x"])
    stack = []
    pairs = []
    for d in delims:
        if d.get("side") == "left":
            stack.append(d)
        elif d.get("side") == "right" and stack:
            pairs.append((stack.pop(), d))
    for left_d, right_d in pairs:
        inner = [o for o in visible if o is not left_d and o is not right_d
                 and o["x"] + o["w"] / 2 > left_d["x"] + left_d["w"]
                 and o["x"] + o["w"] / 2 < right_d["x"]]
        if not inner:
            continue
        iy0 = min(o["y"] for o in inner) - 3.0 * unit
        iy1 = max(o["y"] + o["h"] for o in inner) + 3.0 * unit
        for d in (left_d, right_d):
            d["y"] = iy0
            d["h"] = max(20.0 * unit, iy1 - iy0)


def fit_spacious_equation(eq, vis, profiles, row, bounds, unit):
    """Fit one equation in the union of two adjacent rows, excluding all docked prose.

    Row labels describe logical ownership. Only the outer profiles constrain ink.
    Keep each nested branch rigid when restoring the gap after perturbation.
    """
    bars = [o for o in vis if o.get("type") == "frac_bar"]
    sets = [set(b["num_glyph_ids"] + b["den_glyph_ids"]) for b in bars]
    roots = [b for b, ids in zip(bars, sets) if not any(ids < other for other in sets)]
    for bar in roots:
        for side in ("num_glyph_ids", "den_glyph_ids"):
            ids = set(bar[side])
            branch = [o for o in vis if o.get("id") in ids or o.get("target_glyph_id") in ids]
            branch.extend(b for b, nested in zip(bars, sets) if nested <= ids)
            if not branch:
                continue
            # Allow for the sampled tilt (up to 2.9 px each side) and bow.
            gap = 7.5 * unit
            if side == "den_glyph_ids":
                dy = bar["y"] + bar["h"] + gap - min(o["y"] for o in branch)
            else:
                dy = bar["y"] - gap - max(o["y"] + o["h"] for o in branch)
            for o in branch:
                shift_obj(o, 0, dy)
                o["stationery_row"] = row + int(side == "den_glyph_ids")

    _stretch_delims(vis, unit)
    ensure_delim_outer_clearance(vis, unit)
    x0 = min(o["x"] for o in vis)
    x1 = max(o["x"] + o["w"] for o in vis)
    lo, hi = profile_band(profiles, row, x0, x1, bounds[1], bounds[3], 5 * unit, last_row=row + 1)
    low = min(o["y"] for o in vis)
    high = max(o["y"] + o["h"] for o in vis)
    if high - low > hi - lo:
        ratio = (hi - lo) / (high - low)
        cx = (x0 + x1) / 2
        _scale_items_about(vis, ratio, cx, (low + high) / 2, cx, (lo + hi) / 2)
    else:
        # A little above the guide keeps the mathematical axis distinguishable from red ink.
        dy = 0
        if roots:
            axis = median(b["y"] + b["h"] / 2 for b in roots)
            dy = profile_y(profiles[row], (x0 + x1) / 2) - 16 * unit - axis
        dy = max(lo - low, min(dy, hi - high))
        for o in vis:
            shift_obj(o, 0, dy)
    if eq is not None:
        _recompute_eq_box(eq, vis)


def layout_two_row_equation(items, profiles, row, bounds, unit, *, target_left=None, max_width=None,
                            allow_internal_rule_crossing=False):
    """Lay out a complex equation across two rows, optionally sharing the middle guide."""
    vis = [obj for _, obj in items if "ast_role" in obj or "type" in obj]
    eq_objs = [obj for k, obj in items if k == "equations"]
    if not vis:
        return
    eq_obj = eq_objs[0] if eq_objs else None

    # First scale the whole equation to a generous, spacious handwriting size.
    x0 = min(o["x"] for o in vis)
    x1 = max(o["x"] + o["w"] for o in vis)
    y0 = min(o["y"] for o in vis)
    y1 = max(o["y"] + o["h"] for o in vis)

    lo1, hi1 = profile_band(profiles, row, bounds[0] + 40 * unit, bounds[2] - 40 * unit,
                            bounds[1], bounds[3], 5.0 * unit)
    lo2, hi2 = profile_band(profiles, row + 1, bounds[0] + 40 * unit, bounds[2] - 40 * unit,
                            bounds[1], bounds[3], 5.0 * unit)
    total_h = hi2 - lo1
    avail_w = (bounds[2] - bounds[0]) - 90 * unit
    if max_width is not None:
        avail_w = min(avail_w, max_width)

    # Spacious natural scale: generous & proud handwriting size across 2 rows.
    max_scale = 1.12 if fraction_depth(vis) < 2 else 1.04
    scale = min(max_scale, avail_w / max(1.0, x1 - x0), (0.86 * total_h) / max(1.0, y1 - y0))
    scaled_w = (x1 - x0) * scale
    if target_left is not None:
        r_pad = 12 * unit if max_width is not None else 28 * unit
        clamped_left = max(bounds[0] + 18 * unit, min(target_left, bounds[2] - r_pad - scaled_w))
        target_cx = clamped_left + scaled_w / 2
    else:
        target_cx = 0.5 * (bounds[0] + bounds[2])
    target_cy = 0.5 * (lo1 + hi2)
    _scale_items_about(vis, scale, 0.5 * (x0 + x1), 0.5 * (y0 + y1), target_cx, target_cy)

    # Compute tighter local horizontal span bands after centering.
    nx0 = min(o["x"] for o in vis)
    nx1 = max(o["x"] + o["w"] for o in vis)
    lo1, hi1 = profile_band(profiles, row, nx0, nx1, bounds[1], bounds[3], 5.2 * unit)
    lo2, hi2 = profile_band(profiles, row + 1, nx0, nx1, bounds[1], bounds[3], 5.2 * unit)

    bars = [o for o in vis if o.get("type") == "frac_bar"]
    by_id = {o["id"]: o for o in vis if "id" in o}

    if allow_internal_rule_crossing and bars:
        for o in vis:
            o["stationery_row"] = row
    elif fraction_depth(vis) >= 2 and bars:
        # Branch-level placement around middle rule R1.
        bar_sets = [set(b["num_glyph_ids"] + b["den_glyph_ids"]) for b in bars]
        top_bars = [b for b, s in zip(bars, bar_sets) if not any(s < other for other in bar_sets)]

        num_ids, den_ids = set(), set()
        for b in top_bars:
            num_ids.update(b["num_glyph_ids"])
            den_ids.update(b["den_glyph_ids"])

        def collect_branch(gid_set):
            members = [by_id[k] for k in gid_set if k in by_id]
            for st in vis:
                if "type" not in st or st in top_bars:
                    continue
                if st.get("type") == "frac_bar" and set(st["num_glyph_ids"] + st["den_glyph_ids"]) <= gid_set:
                    members.append(st)
                elif st.get("type") == "accent_hat" and st.get("target_glyph_id") in gid_set:
                    members.append(st)
            return members

        num_group = collect_branch(num_ids)
        den_group = collect_branch(den_ids)
        used = {id(o) for o in num_group + den_group}
        delims = [o for o in vis if o.get("type") == "delim" and id(o) not in used]
        delim_ids = {id(o) for o in delims}
        axis_group = [o for o in vis if id(o) not in used and id(o) not in delim_ids]

        # Record which glyphs/punctuation were originally outside each closing delimiter
        # so scaling `upper`/`lower` horizontally can never pull trailing punctuation inside ')'.
        right_delims = sorted([d for d in delims if d.get("side") == "right"], key=lambda d: d["x"])
        delim_after_orig = {}
        for rd in right_delims:
            rd_cx = rd["x"] + rd["w"] / 2
            delim_after_orig[id(rd)] = [
                o for o in vis if o is not rd and (o["x"] + o["w"] / 2) > rd_cx
            ]

        num_h = (max(o["y"] + o["h"] for o in num_group) - min(o["y"] for o in num_group)) if num_group else 0
        den_h = (max(o["y"] + o["h"] for o in den_group) - min(o["y"] for o in den_group)) if den_group else 0
        upper_cand = num_group + axis_group
        upper_cand_h = (
            max(o["y"] + o["h"] for o in upper_cand) - min(o["y"] for o in upper_cand)
        ) if upper_cand else 0
        # Always prefer Plan A (keeping numerators + main fraction bars + <= in Row 1 right above the
        # middle rule) whenever they fit comfortably in Row 1, instead of dropping the main bar into Row 2!
        use_plan_a = (den_h >= num_h) or (upper_cand_h <= 1.12 * max(1.0, hi1 - lo1))

        if use_plan_a:
            # Plan A: Numerators + main axis (bars, <=, +) sit snugly in B1; denominators hug top of B2.
            # Gently trim overly tall standalone relation ops (e.g. <=) that sit far below the main bar
            # so the main fraction bars sit closer to the middle red rule with less visual chasm!
            if top_bars:
                main_bar_y = median(b["y"] + b["h"] / 2 for b in top_bars)
                for o in axis_group:
                    if o.get("symbol_id") in REL_SYMS and o.get("h", 0) > 38.0 * unit:
                        new_h = max(34.0 * unit, o["h"] * 0.84)
                        cy = main_bar_y
                        o["h"] = new_h
                        o["y"] = cy - new_h / 2
                        if "baseline_y" in o:
                            o["baseline_y"] = cy + new_h * 0.35
                # Tighten excess vertical air between top-level numerators and their fraction bar.
                for b in top_bars:
                    b_num = collect_branch(set(b["num_glyph_ids"]))
                    if b_num:
                        num_bot = max(o["y"] + o["h"] for o in b_num)
                        gap_above = b["y"] - num_bot
                        if gap_above > 7.0 * unit:
                            pull_down = gap_above - 6.0 * unit
                            for m in b_num:
                                shift_obj(m, 0.0, pull_down)

            upper = num_group + axis_group
            u_lo1, u_hi1 = profile_band(profiles, row, nx0, nx1, bounds[1], bounds[3], 3.8 * unit)
            _fit_subset_to_band(upper, u_lo1, u_hi1, unit, anchor="bottom")
            # Anchor EACH top-level fraction's denominator independently to ITS OWN local [bx0, bx1]
            # red-rule top band so page tilt on the right never drags left denominators downward!
            for b in top_bars:
                b_den = collect_branch(set(b["den_glyph_ids"]))
                if not b_den:
                    continue
                bx0 = min(o["x"] for o in b_den)
                bx1 = max(o["x"] + o["w"] for o in b_den)
                b_lo2, b_hi2 = profile_band(profiles, row + 1, bx0, bx1, bounds[1], bounds[3], 3.6 * unit)
                _fit_subset_to_band(b_den, b_lo2, b_hi2, unit, anchor="top")
            for o in upper:
                o["stationery_row"] = row
            for o in den_group:
                o["stationery_row"] = row + 1
        else:
            # Plan B: Deep numerators sit cleanly at bottom of B1; main axis + denominators sit at top of B2.
            lower = axis_group + den_group
            for b in top_bars:
                b_num = collect_branch(set(b["num_glyph_ids"]))
                if not b_num:
                    continue
                bx0 = min(o["x"] for o in b_num)
                bx1 = max(o["x"] + o["w"] for o in b_num)
                b_lo1, b_hi1 = profile_band(profiles, row, bx0, bx1, bounds[1], bounds[3], 3.8 * unit)
                _fit_subset_to_band(b_num, b_lo1, b_hi1, unit, anchor="bottom")
            l_lo2, l_hi2 = profile_band(profiles, row + 1, nx0, nx1, bounds[1], bounds[3], 3.6 * unit)
            _fit_subset_to_band(lower, l_lo2, l_hi2, unit, anchor="top")
            for o in num_group:
                o["stationery_row"] = row
            for o in lower:
                o["stationery_row"] = row + 1

        # Re-anchor closing delimiters snugly outside their enclosed content and keep trailing items after them!
        _stretch_delims(vis, unit)
        for rd in right_delims:
            after_items = delim_after_orig.get(id(rd), [])
            if after_items:
                rd_right = rd["x"] + rd["w"]
                first_after = min(after_items, key=lambda o: o["x"])
                is_punct = first_after.get("symbol_id", "") in ".,;，。；"
                need_x = rd_right + (5.0 if is_punct else 7.5) * unit
                if first_after["x"] < need_x:
                    dx_a = need_x - first_after["x"]
                    for ao in after_items:
                        shift_obj(ao, dx_a, 0.0)
        ensure_delim_outer_clearance(vis, unit)
        for d in delims:
            d["stationery_row"] = row
    else:
        # Tall big-operator equation (e.g. integral + sum with limits):
        # Main body + upper limits sit in B1; lower limits sit at top of B2;
        # big_int / big_sum / tall delims span smoothly across R1.
        tall_structs = [o for o in vis if o.get("type") in ("big_int", "big_sum", "delim")]
        tall_ids = {id(o) for o in tall_structs}
        lower_limits = [o for o in vis if o.get("ast_role") == "limit_lower"]
        lower_ids = {id(o) for o in lower_limits}
        upper_body = [o for o in vis if id(o) not in tall_ids and id(o) not in lower_ids]

        # Shift upper_body to lower portion of B1 so it sits tightly above lower_limits in B2.
        ub_y0 = min(o["y"] for o in upper_body)
        ub_y1 = max(o["y"] + o["h"] for o in upper_body)
        if ub_y1 - ub_y0 > (hi1 - lo1):
            _fit_subset_to_band(upper_body, lo1, hi1, unit, anchor="bottom")
        else:
            dy_ub = (hi1 - 2.0 * unit) - ub_y1
            for o in upper_body:
                shift_obj(o, 0.0, dy_ub)
        for o in upper_body:
            o["stationery_row"] = row

        # Place lower limits neatly at top of B2 (just below R1).
        if lower_limits:
            _fit_subset_to_band(lower_limits, lo2 + 1.5 * unit, hi2, unit, anchor="top")
            for o in lower_limits:
                o["stationery_row"] = row + 1

        # Re-anchor big_int / big_sum vertically to bridge their upper & lower limits seamlessly.
        for op in [o for o in tall_structs if o.get("type") in ("big_int", "big_sum")]:
            oid = op.get("id")
            ups = [o for o in upper_body if o.get("ast_role") == "limit_upper" and o.get("limit_owner_id") == oid]
            if not ups:
                ups = [o for o in upper_body if o.get("ast_role") == "limit_upper"
                       and abs(o["x"] + o["w"]/2 - (op["x"] + op["w"]/2)) < 45 * unit]
            lows = [o for o in lower_limits if o.get("limit_owner_id") == oid]
            if not lows:
                lows = [o for o in lower_limits if abs(o["x"] + o["w"]/2 - (op["x"] + op["w"]/2)) < 45 * unit]
            body_non_lim = [o for o in upper_body if o.get("ast_role") in ("base", "none")]
            body_h = median([
                o["h"] for o in body_non_lim
                if o.get("symbol_id") not in ("-", "−", ".", ",", "=", "+", "≤", "≥", "<", ">")
            ] or [38.0 * unit])
            body_top = min(o["y"] for o in body_non_lim) if body_non_lim else lo1 + 10 * unit
            body_bot = max(o["y"] + o["h"] for o in body_non_lim) if body_non_lim else hi1 - 4 * unit
            body_mid = 0.5 * (body_top + body_bot)
            if op["type"] == "big_sum":
                # Keep ∑ compact and proportional (~1.75–1.90x adjacent body height) like the writer's quiz hand,
                # with crisp breathing room below upper limit and above lower limit.
                target_h = max(56.0 * unit, min(74.0 * unit, 1.85 * body_h))
                bot_y = (min(o["y"] for o in lows) - 6.0 * unit) if lows else body_bot + 10 * unit
                u_span = (max(o["y"] + o["h"] for o in ups) - min(o["y"] for o in ups)) if ups else 0.0
                min_top = lo1 + (u_span + 6.5 * unit if ups else 0.0)
                top_y = max(min_top, bot_y - target_h)
                if ups:
                    u_bot = max(o["y"] + o["h"] for o in ups)
                    dy_u = (top_y - 6.5 * unit) - u_bot
                    for u in ups:
                        shift_obj(u, 0.0, max(lo1 - u["y"], dy_u))
                op["y"] = top_y
                op["h"] = max(44.0 * unit, min(hi2, bot_y) - op["y"])
                new_w = min(op["w"], op["h"] * 0.80)
                op["x"] += (op["w"] - new_w) / 2
                op["w"] = new_w
            else:
                # Integral sits tall & slender with natural forward lean, limits tucked cleanly by its hooks.
                top_y = min((min(o["y"] for o in ups) + 2 * unit) if ups else body_top - 18 * unit,
                            body_mid - 1.12 * body_h)
                bot_y = max((max(o["y"] + o["h"] for o in lows) - 2 * unit) if lows else body_bot + 18 * unit,
                            body_mid + 1.08 * body_h)
                op["y"] = max(lo1, top_y)
                op["h"] = max(48.0 * unit, min(hi2, bot_y) - op["y"])
                new_w = min(op["w"], op["h"] * 0.38)
                op["x"] += (op["w"] - new_w) / 2
                op["w"] = new_w
                # Tuck upper/lower limits snugly beside the top-right and bottom-right hooks of ∫,
                # stopping safely before any following delimiter or glyph.
                right_neighbors = [
                    o["x"] for o in vis
                    if o is not op and o not in ups and o not in lows and o["x"] > op["x"] + op["w"] * 0.5
                ]
                wall_x = min(right_neighbors) - 4.0 * unit if right_neighbors else 1e9
                if ups:
                    u_x0 = min(u["x"] for u in ups)
                    u_x1 = max(u["x"] + u["w"] for u in ups)
                    target_ux = min(op["x"] + op["w"] + 2.0 * unit, wall_x - (u_x1 - u_x0))
                    u_y0 = min(u["y"] for u in ups)
                    target_uy = max(lo1, op["y"] - 1.5 * unit)
                    for u in ups:
                        shift_obj(u, target_ux - u_x0, target_uy - u_y0)
                if lows:
                    l_x0 = min(l["x"] for l in lows)
                    l_x1 = max(l["x"] + l["w"] for l in lows)
                    target_lx = min(op["x"] + op["w"] * 0.72 + 2.0 * unit, wall_x - (l_x1 - l_x0))
                    for l in lows:
                        shift_obj(l, target_lx - l_x0, 0.0)
            op["stationery_row"] = row

        _stretch_delims(vis, unit)
        for d in [o for o in tall_structs if o.get("type") == "delim"]:
            d["stationery_row"] = row
            did = d.get("id")
            if did:
                for sup in [o for o in upper_body if o.get("script_base_id") == did and o.get("ast_role") == "superscript"]:
                    sup["y"] = max(lo1, min(d["y"] - 0.10 * sup["h"], hi1 - sup["h"]))
        ensure_delim_outer_clearance(vis, unit)

    if allow_internal_rule_crossing:
        fit_spacious_equation(eq_obj, vis, profiles, row, bounds, unit)
    if eq_obj is not None:
        _recompute_eq_box(eq_obj, vis)
        eq_obj["stationery_row"] = row
        eq_obj["stationery_rows"] = [row, row + 1]
        eq_obj["placement"] = "display_spacious"


def layout_compact_one_row_big_op(items, profiles, row, bounds, unit, *, target_left=None):
    """Lay out a fraction-free big-op equation (e.g. ∫_0^1 (∑)^2 dt) at full readable size inside 1 row."""
    vis = [obj for _, obj in items if "ast_role" in obj or "type" in obj]
    eq_objs = [obj for k, obj in items if k == "equations"]
    if not vis:
        return
    eq_obj = eq_objs[0] if eq_objs else None

    body = [
        o for o in vis
        if o.get("ast_role") in ("base", "none")
        and o.get("symbol_id") not in ("-", "−", ".", ",", "=", "+", "≤", "≥", "<", ">")
    ]
    body_mid = 0.5 * (min(o["y"] for o in body) + max(o["y"] + o["h"] for o in body)) if body else 0.5 * (
        min(o["y"] for o in vis) + max(o["y"] + o["h"] for o in vis)
    )
    body_h = median([o["h"] for o in body] or [34.0 * unit])

    # Compact ∑ + limits cleanly (~80 px total span) so the whole equation stays at full prose size.
    for op in [o for o in vis if o.get("type") == "big_sum" and o.get("limit_mode") != "side"]:
        oid = op.get("id")
        target_h = max(38.0 * unit, min(43.0 * unit, 1.30 * body_h))
        op["y"] = body_mid - target_h * 0.52
        op["h"] = target_h
        new_w = min(op["w"], target_h * 0.80)
        op["x"] += (op["w"] - new_w) / 2
        op["w"] = new_w
        ups = [o for o in vis if o.get("ast_role") == "limit_upper" and o.get("limit_mode") != "side"
               and (o.get("limit_owner_id") == oid or abs(o["x"] + o["w"] / 2 - (op["x"] + op["w"] / 2)) < 45 * unit)]
        lows = [o for o in vis if o.get("ast_role") == "limit_lower" and o.get("limit_mode") != "side"
                and (o.get("limit_owner_id") == oid or abs(o["x"] + o["w"] / 2 - (op["x"] + op["w"] / 2)) < 45 * unit)]
        if ups:
            u_bot = max(o["y"] + o["h"] for o in ups)
            dy_u = (op["y"] - 3.6 * unit) - u_bot
            for u in ups:
                shift_obj(u, 0.0, dy_u)
        if lows:
            l_top = min(o["y"] for o in lows)
            dy_l = (op["y"] + op["h"] + 3.6 * unit) - l_top
            for l in lows:
                shift_obj(l, 0.0, dy_l)

    for op in [o for o in vis if o.get("type") == "big_int"]:
        oid = op.get("id")
        target_h = max(66.0 * unit, min(74.0 * unit, 2.08 * body_h))
        op["y"] = body_mid - target_h * 0.52
        op["h"] = target_h
        new_w = min(op["w"], target_h * 0.36)
        op["x"] += (op["w"] - new_w) / 2
        op["w"] = new_w
        ups = [o for o in vis if o.get("ast_role") == "limit_upper"
               and (o.get("limit_owner_id") == oid or abs(o["x"] + o["w"] / 2 - (op["x"] + op["w"] / 2)) < 45 * unit)]
        lows = [o for o in vis if o.get("ast_role") == "limit_lower"
                and (o.get("limit_owner_id") == oid or abs(o["x"] + o["w"] / 2 - (op["x"] + op["w"] / 2)) < 45 * unit)]
        right_neighbors = [
            o["x"] for o in vis
            if o is not op and o not in ups and o not in lows and o["x"] > op["x"] + op["w"] * 0.5
        ]
        wall_x = min(right_neighbors) - 4.0 * unit if right_neighbors else 1e9
        if ups:
            u_x0 = min(u["x"] for u in ups)
            u_x1 = max(u["x"] + u["w"] for u in ups)
            u_y0 = min(u["y"] for u in ups)
            target_ux = min(op["x"] + op["w"] + 2.0 * unit, wall_x - (u_x1 - u_x0))
            target_uy = op["y"]
            for u in ups:
                shift_obj(u, target_ux - u_x0, target_uy - u_y0)
        if lows:
            l_x0 = min(l["x"] for l in lows)
            l_x1 = max(l["x"] + l["w"] for l in lows)
            l_y1 = max(l["y"] + l["h"] for l in lows)
            target_lx = min(op["x"] + op["w"] * 0.72 + 2.0 * unit, wall_x - (l_x1 - l_x0))
            target_ly1 = op["y"] + op["h"]
            for l in lows:
                shift_obj(l, target_lx - l_x0, target_ly1 - l_y1)

    _stretch_delims(vis, unit)
    for d in [o for o in vis if o.get("type") == "delim"]:
        did = d.get("id")
        if did:
            # Tuck superscript (e.g. )^2) cleanly beside the upper tip of ')' instead of floating above it.
            for sup in [o for o in vis if o.get("script_base_id") == did and o.get("ast_role") == "superscript"]:
                sup["y"] = d["y"] + 1.0 * unit
    ensure_delim_outer_clearance(vis, unit)

    x0 = min(o["x"] for o in vis)
    x1 = max(o["x"] + o["w"] for o in vis)
    if target_left is not None:
        clamped_left = max(bounds[0] + 18.0 * unit, min(target_left, bounds[2] - 12.0 * unit - (x1 - x0)))
        dx = clamped_left - x0
        if abs(dx) > 0.1:
            for o in vis:
                shift_obj(o, dx, 0.0)

    nx0 = min(o["x"] for o in vis)
    nx1 = max(o["x"] + o["w"] for o in vis)
    lo1, hi1 = profile_band(profiles, row, nx0, nx1, bounds[1], bounds[3], 5.0 * unit)
    y0 = min(o["y"] for o in vis)
    y1 = max(o["y"] + o["h"] for o in vis)
    pre_x0 = nx0
    if y1 - y0 > (hi1 - lo1):
        _fit_subset_to_band(vis, lo1, hi1, unit, anchor="center")
        post_x0 = min(o["x"] for o in vis)
        if target_left is not None and abs(post_x0 - pre_x0) > 0.1:
            for o in vis:
                shift_obj(o, pre_x0 - post_x0, 0.0)
    else:
        # Align base glyphs near the prose optical midline/baseline, clamped strictly inside [lo1, hi1].
        bases = [o["baseline_y"] for o in body if "baseline_y" in o]
        target_base = hi1 - 16.0 * unit
        dy = (target_base - median(bases)) if bases else 0.5 * (lo1 + hi1 - y0 - y1)
        dy = max(lo1 - y0, min(hi1 - y1, dy))
        if abs(dy) > 0.1:
            for o in vis:
                shift_obj(o, 0.0, dy)

    for o in vis:
        o["stationery_row"] = row
    if eq_obj is not None:
        _recompute_eq_box(eq_obj, vis)
        eq_obj["stationery_row"] = row
        eq_obj["stationery_rows"] = [row]
        eq_obj["placement"] = "display_left"
