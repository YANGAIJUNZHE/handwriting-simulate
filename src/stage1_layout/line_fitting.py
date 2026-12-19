"""Semantic line-breaking costs and graded elastic line-fitting for natural handwriting."""

from collections import defaultdict
from statistics import median

from .math_layout import BIN_SYMS, REL_SYMS, _recompute_eq_box, ensure_delim_outer_clearance, shift_obj

# Common Chinese mathematical & academic compound terms that should not be torn across lines.
COMPOUND_TERMS = (
    "纯矩阵扰动界", "机器精度倒数", "三角不等式", "后向稳定性", "标准正交",
    "多项式基", "非零向量", "矩阵条件数", "谱条件数", "算子范数", "向量范数",
    "相对误差", "相对残差", "理论上界", "系数矩阵", "对称正定", "线性相关",
    "指数衰减", "有效数字", "舍入误差", "高斯消去", "前向误差", "正交分解",
    "浮点环境", "数值验证", "人工扰动", "交错扰动", "病态矩阵", "矩阵范数",
    "条件数", "扰动界", "双精度", "奇异值", "特征值", "特征基", "右端项",
    "列主元", "正则化", "相容性", "病态性", "精确解", "数值解", "真实解",
    "逆矩阵", "机器精度", "最大值", "最小值", "可靠性", "稳定性", "受制于", "倒数",
    "残差", "误差",
)

# Lead-in endings that naturally bind to an immediately following inline formula.
STRONG_EQ_LEADINS = ("例如", "比如", "倒数", "下界", "上界", "扰动界", "整理得", "展开为", "受制于", "条件数为")
SOFT_EQ_LEADINS = ("即", "则", "得", "有", "为", "令", "取", "设", "若", "当", "由", "经", "至", "：")


def _atom_text(atom):
    return "".join(u.get("text", "") for u in atom if u["kind"] == "glyph")


def _atom_has_eq(atom):
    return any(u["kind"] == "eq" for u in atom)


def _atom_tail_char(atom):
    last_u = atom[-1]
    return last_u.get("text", "") if last_u["kind"] == "glyph" else ""


def semantic_break_cost(atoms, j0, *, constrained=False):
    """Return additive DP cost for breaking a line between atoms[j0 - 1] and atoms[j0]."""
    n = len(atoms)
    if j0 <= 0 or j0 >= n:
        return 0.0

    cost = 0.0
    tail = _atom_tail_char(atoms[j0 - 1])
    next_has_eq = _atom_has_eq(atoms[j0])

    # 1. Clause-ending rewards (stronger on constrained short lines to keep clauses whole).
    if tail in "。；！？":
        cost -= 16.0 if constrained else 3.2
    elif tail in "，、":
        cost -= 3.0 if constrained else 0.75
    elif tail == "：":
        if not next_has_eq:
            cost -= 1.2 if constrained else 0.35

    # 2. Avoid splitting Chinese mathematical compound terms across a line break.
    left_chars = []
    for k in range(max(0, j0 - 6), j0):
        if _atom_has_eq(atoms[k]):
            left_chars = []
        else:
            left_chars.append(_atom_text(atoms[k]))
    left_str = "".join(left_chars)

    right_chars = []
    for k in range(j0, min(n, j0 + 6)):
        if _atom_has_eq(atoms[k]):
            break
        right_chars.append(_atom_text(atoms[k]))
    right_str = "".join(right_chars)

    if left_str and right_str:
        joined = left_str + right_str
        split_idx = len(left_str)
        split_term = False
        for term in COMPOUND_TERMS:
            start = 0
            while True:
                pos = joined.find(term, start)
                if pos == -1:
                    break
                if pos < split_idx < pos + len(term):
                    split_term = True
                    break
                start = pos + 1
            if split_term:
                break
        if split_term:
            cost += 42.0 if constrained else 34.0

    # 3. Avoid detaching a formula lead-in phrase from its immediately following inline equation.
    if next_has_eq and left_str:
        if any(left_str.endswith(p) for p in STRONG_EQ_LEADINS):
            cost += 24.0 if constrained else 18.0
        elif any(left_str.endswith(p) for p in SOFT_EQ_LEADINS):
            cost += 12.0 if constrained else 7.5

    return cost


def _build_eq_clusters(visible, unit):
    """Group an equation's visible items into top-level horizontal clusters."""
    if not visible:
        return []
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

    def build():
        groups = defaultdict(list)
        for o in visible:
            groups[find(id(o))].append(o)
        out = []
        for members in groups.values():
            x0 = min(m["x"] for m in members)
            x1 = max(m["x"] + m["w"] for m in members)
            out.append([x0, x1, members])
        out.sort(key=lambda c: c[0])
        return out

    changed = True
    while changed:
        changed = False
        clusters = build()
        for a, b in zip(clusters, clusters[1:]):
            if b[0] < a[1] + 0.5 * unit:
                union(id(a[2][0]), id(b[2][0]))
                changed = True
    return build()


def _eq_gap_floors(clusters, visible, unit):
    """Compute safe minimum horizontal gap between consecutive clusters in an inline equation."""
    if len(clusters) <= 1:
        return []
    em = median([o["font_size_px"] for o in visible if "font_size_px" in o] or [50.0 * unit])
    norm_glyphs = sorted([o for o in visible if o.get("symbol_id") == "‖"], key=lambda o: o["x"])
    norm_role = {id(o): ("open" if idx % 2 == 0 else "close") for idx, o in enumerate(norm_glyphs)}

    def edge_item(members, side):
        return max(members, key=lambda m: m["x"] + m["w"]) if side == "right" else min(members, key=lambda m: m["x"])

    def has_script(members):
        return any(m.get("ast_role") in ("superscript", "subscript") for m in members)

    floors = []
    for i in range(1, len(clusters)):
        _, prev_x1, prev_m = clusters[i - 1]
        cur_x0, _, cur_m = clusters[i]
        orig_gap = max(0.0, cur_x0 - prev_x1)
        left_o = edge_item(prev_m, "right")
        right_o = edge_item(cur_m, "left")
        ls = left_o.get("symbol_id", "")
        rs = right_o.get("symbol_id", "")

        if orig_gap > 0.75 * em:
            fl = 0.58 * em
        elif norm_role.get(id(left_o)) == "close" and norm_role.get(id(right_o)) == "open":
            fl = max(5.5 * unit, 0.14 * em)
        elif ls in REL_SYMS or rs in REL_SYMS:
            fl = max(4.2 * unit, 0.082 * em)
        elif ls in BIN_SYMS or rs in BIN_SYMS:
            fl = max(3.6 * unit, 0.070 * em)
        elif ls == "." or rs == ".":
            fl = 1.6 * unit
        elif ls in "([{" or rs in ")]}":
            fl = 2.0 * unit
        else:
            fl = 2.0 * unit

        if has_script(prev_m):
            fl = max(fl, 4.2 * unit)
        floors.append(min(orig_gap, fl))
    return floors


def measure_eq_elasticity(eq_unit, unit):
    """Estimate safely reclaimable horizontal width inside an inline equation (gap + glyph width)."""
    eq_obj = next((o for k, o in eq_unit["members"] if k == "equations"), None)
    visible = [o for _, o in eq_unit["members"] if o is not eq_obj]
    if not visible:
        return 0.0, 0.0
    clusters = _build_eq_clusters(visible, unit)
    floors = _eq_gap_floors(clusters, visible, unit)
    gap_cap = sum(
        max(0.0, (clusters[i][0] - clusters[i - 1][1]) - floors[i - 1])
        for i in range(1, len(clusters))
    )
    # Allow gentle horizontal glyph narrowing down to 0.92x (heights stay untouched!).
    has_frac = any(o.get("type") == "frac_bar" for o in visible)
    min_w_ratio = 0.94 if has_frac else 0.92
    glyph_cap = max(0.0, (eq_unit["w"] - gap_cap) * (1.0 - min_w_ratio))
    return gap_cap, glyph_cap


def compress_eq_horizontally(eq_unit, gap_reclaim, width_reclaim, unit):
    """Apply graded horizontal compression to an inline equation (internal gaps first, then gentle width)."""
    if gap_reclaim <= 0.1 and width_reclaim <= 0.1:
        return 0.0
    eq_obj = next((o for k, o in eq_unit["members"] if k == "equations"), None)
    visible = [o for _, o in eq_unit["members"] if o is not eq_obj]
    if not visible:
        return 0.0
    old_w = eq_unit["w"]
    old_x0 = min(o["x"] for o in visible)

    # 1. Reclaim internal cluster spacing proportionally up to safe floors.
    if gap_reclaim > 0.1:
        clusters = _build_eq_clusters(visible, unit)
        floors = _eq_gap_floors(clusters, visible, unit)
        slack_list = [
            max(0.0, (clusters[i][0] - clusters[i - 1][1]) - floors[i - 1])
            for i in range(1, len(clusters))
        ]
        total_slack = sum(slack_list)
        if total_slack > 0.1:
            frac = min(1.0, gap_reclaim / total_slack)
            cursor = clusters[0][1]
            for i in range(1, len(clusters)):
                _, _, cur_m = clusters[i]
                orig_gap = clusters[i][0] - clusters[i - 1][1]
                new_gap = orig_gap - frac * slack_list[i - 1]
                dx = (cursor + new_gap) - clusters[i][0]
                for m in cur_m:
                    shift_obj(m, dx, 0.0)
                cursor = clusters[i][1] + dx

    # 2. Gently narrow equation horizontal scale (preserving vertical height & bar clearance).
    cur_x0 = min(o["x"] for o in visible)
    cur_w = max(o["x"] + o["w"] for o in visible) - cur_x0
    if width_reclaim > 0.1 and cur_w > 1.0:
        has_frac = any(o.get("type") == "frac_bar" for o in visible)
        min_ratio = 0.94 if has_frac else 0.92
        ratio = max(min_ratio, 1.0 - width_reclaim / cur_w)
        if ratio < 0.998:
            for o in visible:
                o["x"] = cur_x0 + (o["x"] - cur_x0) * ratio
                o["w"] *= ratio

    ensure_delim_outer_clearance(visible, unit)
    new_x0 = min(o["x"] for o in visible)
    if abs(new_x0 - old_x0) > 0.05:
        for o in visible:
            shift_obj(o, old_x0 - new_x0, 0.0)
    if eq_obj is not None:
        _recompute_eq_box(eq_obj, visible)
        eq_unit["x"] = eq_obj["x"]
        eq_unit["w"] = eq_obj["w"]
    else:
        eq_unit["x"] = min(o["x"] for o in visible)
        eq_unit["w"] = max(o["x"] + o["w"] for o in visible) - eq_unit["x"]
    return max(0.0, old_w - eq_unit["w"])


def solve_weighted_compression(capacities, weights, deficit):
    """Solve min sum_i w_i * (d_i / c_i)^2  s.t. sum_i d_i = deficit, 0 <= d_i <= c_i."""
    n = len(capacities)
    if deficit <= 0.0 or n == 0:
        return [0.0] * n
    total_cap = sum(capacities)
    if total_cap <= 1e-6:
        return [0.0] * n
    if deficit >= total_cap - 1e-6:
        return list(capacities)

    # KKT condition: d_i(mu) = clamp(mu * c_i^2 / w_i, 0, c_i)
    # Find upper bound for mu where sum d_i(mu) >= deficit.
    hi = max((w / c for c, w in zip(capacities, weights) if c > 1e-6), default=1.0)
    lo = 0.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        s = 0.0
        for c, w in zip(capacities, weights):
            if c > 1e-6:
                s += min(c, mid * (c * c) / max(1e-6, w))
        if s < deficit:
            lo = mid
        else:
            hi = mid
    mu = hi
    out = [min(c, mu * (c * c) / max(1e-6, w)) if c > 1e-6 else 0.0
           for c, w in zip(capacities, weights)]
    # Normalize minor floating residue.
    s = sum(out)
    if s > 1e-6 and abs(s - deficit) > 1e-3:
        scale = deficit / s
        out = [min(c, v * scale) for c, v in zip(capacities, out)]
    return out


def line_elastic_budget(line_units, unit_gaps, gap_floors, indent, extra_left, em, unit, *, is_first_para_line=False, lock_start=False):
    """Compute reclaimable capacity breakdown for a candidate line without mutating objects."""
    # Bucket 0: inter-unit gaps above safe floor
    inter_gap_cap = sum(max(0.0, g - f) for g, f in zip(unit_gaps, gap_floors))
    # Bucket 1: inline equation internal gaps
    eq_gap_caps = []
    eq_width_caps = []
    for u in line_units:
        if u["kind"] == "eq":
            gc, wc = measure_eq_elasticity(u, unit)
            eq_gap_caps.append(gc)
            eq_width_caps.append(wc)
    eq_gap_cap = sum(eq_gap_caps)
    eq_width_cap = sum(eq_width_caps)
    # Bucket 2: paragraph first-line indent + extra_left + right margin relaxation
    # (keep authentic first-line indent >= 0.95 em and safe right margin >= 14 px!).
    if is_first_para_line and indent > 0.95 * em:
        indent_cap = max(0.0, indent - 0.95 * em) + max(0.0, extra_left - 6.0 * unit) + 10.0 * unit
    else:
        indent_cap = max(0.0, extra_left - 6.0 * unit) + 10.0 * unit
    if lock_start:
        indent_cap = 0.0

    # Bucket 3: gentle prose glyph horizontal narrowing (down to 0.945x; height untouched)
    prose_w = sum(u["w"] for u in line_units if u["kind"] == "glyph" and u["gkind"] in ("hanzi", "latin", "digit"))
    hanzi_width_cap = 0.055 * prose_w

    total_cap = inter_gap_cap + eq_gap_cap + indent_cap + eq_width_cap + hanzi_width_cap
    return dict(
        inter_gap=inter_gap_cap,
        eq_gap=eq_gap_cap,
        indent=indent_cap,
        eq_width=eq_width_cap,
        hanzi_width=hanzi_width_cap,
        total=total_cap,
        eq_gap_caps=eq_gap_caps,
        eq_width_caps=eq_width_caps,
    )


def compression_penalty(budget, deficit, em):
    """Compute smooth DP penalty for squeezing a line by `deficit` px within `budget`."""
    if deficit <= 0.0:
        return 0.0
    if deficit > budget["total"]:
        return 1e12
    caps = [
        budget["eq_gap"],
        budget["inter_gap"],
        budget["indent"],
        budget["eq_width"],
        budget["hanzi_width"],
    ]
    weights = [0.75, 1.45, 2.0, 3.6, 6.2]
    alloc = solve_weighted_compression(caps, weights, deficit)
    # Weighted quadratic cost scaled nicely against DP slack/break costs (~1..15 for natural squeeze).
    cost = 0.0
    for d, c, w in zip(alloc, caps, weights):
        if c > 1e-6 and d > 0.0:
            cost += w * ((d / c) ** 2) * 3.8
    # Extra gentle guard when using > 85% of total elastic capacity.
    ratio = deficit / max(1e-6, budget["total"])
    if ratio > 0.85:
        cost += ((ratio - 0.85) / 0.15) ** 2 * 6.0
    return cost
