#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Install Plan B v14 for handwriting_simulate."""

from pathlib import Path
from datetime import datetime
import json
import os
import shutil
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.config import COURSE_ESSAY_MD
from src.inventory import verify_document_coverage, is_hanzi

FILES = {}


def edit(name, old, new, count=1):
    path = Path("src", name + ".py")
    source = FILES.get(path, path.read_text(encoding="utf-8"))
    actual = source.count(old)
    if actual != count:
        raise RuntimeError(
            f"Patch anchor mismatch: {path}\n"
            f"Expected {count}, found {actual}\n{old!r}"
        )
    FILES[path] = source.replace(old, new)


def span(name, start, end, new):
    path = Path("src", name + ".py")
    source = FILES.get(path, path.read_text(encoding="utf-8"))
    i = source.index(start)
    j = source.index(end, i)
    edit(name, source[i:j], new)


# ------------------------------------------------------------
# 1. Independent writing preset
# ------------------------------------------------------------

edit(
    "writing_style",
    "from dataclasses import dataclass",
    "from dataclasses import dataclass, replace",
)

edit(
    "writing_style",
    "STYLES = {",
    '''STYLES = {
    "planb_v14": replace(
        COURSE_ESSAY_STYLE,
        name="planb_v14",
        right_margin_overflow_em=0.0,
        line_start_sigma_px=10.5,
    ),''',
)

edit(
    "cli",
    'choices=("legacy", "course_essay")',
    'choices=("legacy", "course_essay", "planb_v14")',
    2,
)

edit(
    "cli",
    "Pack the first selected page",
    "Pack each selected page",
)

edit(
    "cli",
    "('legacy' or 'course_essay')",
    "(planb_v14 requires HANDWRITING_PLANB=1)",
)


# ------------------------------------------------------------
# 2. Stage 1: correlated paragraph and wrist return
# ------------------------------------------------------------

g = "stage1_layout/stationery_grid"

edit(
    g,
    "    for i0 in range(n - 1, -1, -1):",
    '''    polish = ragged and style.name == "planb_v14"
    if polish:
        # Keep this stream independent of the normal layout RNG.
        # The same candidate start always receives the same offset
        # in DP, dry runs and the final positioning pass.
        r = Random(f"v14:{page_left_bias}:{block_id.split('_')[0]}")

        if first_indent and block_kind == "paragraph":
            first_indent = em * r.uniform(1.65, 2.35)

        bias = .53 * em + r.uniform(-.30, .30) * em + page_left_bias
        wrist = r.gauss(0, .20 * em)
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

    for i0 in range(n - 1, -1, -1):''',
)

edit(
    g,
    "        line_right_edge = (min(right_edge, first_line_right_limit) if (i0",
    """        if polish:
            extra_left = starts[i0]
        line_right_edge = (min(right_edge, first_line_right_limit) if (i0""",
)

edit(
    g,
    "line_start_offsets[min(len(line_start_offsets) - 1, line_no)]",
    "starts[idx] if polish else "
    "line_start_offsets[min(len(line_start_offsets) - 1, line_no)]",
    2,
)

# Use exactly the same width budget for candidate evaluation,
# dry-run evaluation and actual line placement.

edit(
    g,
    "cap = max(3.5 * em, line_full_cap - indent",
    "cap = (line_right_edge - left_edge - extra_left - indent "
    "- 15 * unit) if polish else max(3.5 * em, line_full_cap - indent",
    3,
)

edit(
    g,
    "if not style.pack_lines_full or is_constrained:",
    "if polish or not style.pack_lines_full or is_constrained:",
)

# Reject aggressive over-packing before asking the elastic solver.
edit(
    g,
    "if j0 > i0 + 1 and L > cap * max_overflow:",
    """if polish and j0 > i0 + 1 and L > cap + .24 * em:
                break
            if j0 > i0 + 1 and L > cap * max_overflow:""",
)

edit(
    g,
    "is_first_para_line=is_first_para,",
    "is_first_para_line=is_first_para, lock_start=polish,",
    4,
)

edit(
    "stage1_layout/line_fitting",
    "*, is_first_para_line=False):",
    "*, is_first_para_line=False, lock_start=False):",
)

edit(
    "stage1_layout/line_fitting",
    "    # Bucket 3: gentle",
    """    if lock_start:
        indent_cap = 0.0

    # Bucket 3: gentle""",
)

# Share the actual start with Stage 3 so re-advancing and fitting
# cannot silently consume the sampled indentation.

edit(
    g,
    '                if line_comp > 0.0 and k == "glyphs":',
    '''                if polish and k == "glyphs":
                    obj.update(
                        line_left_bound=left_edge + extra_left + indent,
                        indent_em=indent / em,
                        return_em=extra_left / em,
                    )
                if line_comp > 0.0 and k == "glyphs":''',
)


# ------------------------------------------------------------
# 3. Stage 3: math appearance and controlled final placement
# ------------------------------------------------------------

p = "stage3_perturb/perturber"

edit(
    p,
    "        if printed:\n            if display or table:",
    '''        if prose_line and style.name == "planb_v14":
            # The primary return trajectory is already in Stage 1.
            dx = clamp(dx, -2 * unit, 2 * unit)
        if printed:
            if display or table:''',
)

edit(
    p,
    "        if any(_prose(g) for g in line):\n            if printed:",
    '''        if prose_line and style.name == "planb_v14":
            right_reserve = min(.30 * line_em, right_reserve)

        if any(_prose(g) for g in line):
            if printed:''',
)

edit(
    p,
    "            g.update(scale=scale, angle=angle, shear=shear)",
    '''            if (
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

            g.update(scale=scale, angle=angle, shear=shear)''',
)

edit(
    p,
    '    left, right = bounds[0], bounds[2]\n'
    '    x = max(left, units[0]["x0"])',
    '''    if any("return_em" in o for o in line):
        for i, (a, b) in enumerate(zip(units, units[1:])):
            if a["is_eq"] != b["is_eq"]:
                prose_unit = b if a["is_eq"] else a
                if prose_unit["glyph"]["kind"] == "hanzi":
                    floors[i] = max(floors[i], 5.8 * unit)
                    gaps[i] = max(
                        gaps[i],
                        .16 * (a["em"] + b["em"]) / 2,
                    )

    left, right = bounds[0], bounds[2]
    x = max(left, units[0]["x0"])''',
)


# ------------------------------------------------------------
# 4. Stage 2: normalize samples and procedural structures
# ------------------------------------------------------------

p = "stage2_strokes/planner"

edit(
    p,
    "        self.recent = {}",
    '''        if self.style.name == "planb_v14" and not self.planb:
            raise ValueError("Set HANDWRITING_PLANB=1")
        self.recent = {}''',
)

edit(
    p,
    "            counts[source] += 1",
    '''            if self.style.name == "planb_v14":
                if glyph["kind"] == "hanzi" and source != "casia":
                    raise ValueError(
                        f"V14 requires CASIA for {glyph['text']!r}, got {source}"
                    )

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

            counts[source] += 1''',
)

span(
    p,
    "                strokes.extend(draw_structure",
    "            structures[kind]",
    '''                paths = draw_structure(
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
''',
)


# ------------------------------------------------------------
# 5. Stage 4: local pressure gain after family calibration
# ------------------------------------------------------------

edit(
    "stage4_ink/rasterizer",
    "            mean, gain = profile",
    '''            mean, gain = profile
            gain *= stroke.get("pressure_gain", 1.0)''',
)


# ------------------------------------------------------------
# 6. Cycles: independent sheet curvature, lighting, cameras
# ------------------------------------------------------------

c = "stage5_compose/cycles_scene"

edit(
    c,
    "def sheet(scene, name, mat, height, rng=None):",
    '''def curl(u, v, k, phase, lift):
    """Continuous A4 paper surface. Return height in millimetres."""

    # Corner order: bottom-left, bottom-right, top-left, top-right.
    heights = (
        (.3, lift, 1.1, .6),
        (1.7, .4, lift, .5),
        (.8, 1.5, .3, lift),
    )[k]

    corners = ((0, 0), (1, 0), (0, 1), (1, 1))

    z = sum(
        a * exp(-((u - x) * 6) ** 2 - ((v - y) * 9) ** 2)
        for a, (x, y) in zip(heights, corners)
    )

    # Different relaxed turning edges.
    t = (u, 1 - u, v)[k]
    z += (
        (1.2, 1.8, 1.45)[k]
        * t ** 9
        * (.8 + .2 * cos(10 * (u + v) + phase))
    )

    # Broad, low-frequency paper undulation.
    z += .16 * (1 + sin(10 * u + phase + 3 * v)) * (
        1 + .65 * cos(13 * v)
    )

    # A shallow compression surrounded by a relaxed raised region.
    x, y = ((.83, .19), (.17, .78), (.76, .83))[k]

    z += .65 * exp(
        -((u - x) / .18) ** 2
        - ((v - y) / .13) ** 2
    )

    z -= .42 * exp(
        -((u - x + .35 * (v - y)) / .036) ** 2
        - ((v - y) / .065) ** 2
    )

    # Keep the bottom of the solidified stock above the backing.
    return max(.015, z)


def sheet(scene, name, mat, height, rng=None, rig=0):''',
)

span(
    c,
    "                # Low, broad",
    "            vertices.append",
    "                z += curl(u, v, rig, phase, lift)\n",
)

span(
    c,
    "def light(scene, rng):",
    '    lens = bpy.data.cameras.new',
    '''def light(scene, k):
    scene.world = bpy.data.worlds.new("Diffuse fill")
    scene.world.use_nodes = True

    sky = scene.world.node_tree.nodes["Background"]
    sky.inputs["Color"].default_value = (.85, .91, 1, 1)
    sky.inputs["Strength"].default_value = .32

    x, y, size, rgb = (
        (-.45, .31, .38, (1, .91, .80)),
        (.48, .26, .25, (1, .87, .72)),
        (-.26, -.48, .48, (.94, .97, 1)),
    )[k]

    bounce_color = (.84, .91, 1) if k != 2 else (1, .89, .75)

    lamps = (
        ("Key", (x, y, .66), size, 6.35, rgb),
        ("Bounce", (-x, -y, .55), .52, .82, bounce_color),
    )

    for name, loc, width, power, tint in lamps:
        data = bpy.data.lights.new(name, type="AREA")
        data.shape = "RECTANGLE"
        data.size = width
        data.size_y = width * 1.18
        data.energy = power
        data.color = tint

        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        obj.location = loc
        obj.rotation_euler = (
            -obj.location
        ).to_track_quat("-Z", "Y").to_euler()


def camera(scene, corners, rng, k, points):
''',
)

span(
    c,
    "    roll = rng.choice",
    "    lens.dof.use_dof",
    '''    rx, ry, rz, distance, fstop = (
        (2.5, -1.3, .34, .341, 14),
        (-1.7, 1.45, -.24, .354, 16),
        (1.2, 2.55, .42, .332, 15),
    )[k]

    cam.rotation_euler = Euler(tuple(
        radians(a + rng.uniform(-.12, .12))
        for a in (rx, ry, rz)
    ))

    cam.location = (
        cam.rotation_euler.to_matrix()
        @ Vector((0, 0, distance))
    )
''',
)

edit(
    c,
    "aperture_fstop = 13",
    "aperture_fstop = fstop",
)

span(
    c,
    "    def project():",
    "def render_page(",
    '''    def project(pts):
        return [
            world_to_camera_view(scene, cam, p)
            for p in pts
        ]

    w = scene.render.resolution_x
    h = scene.render.resolution_y

    # Fit all evaluated vertices, including the solidified edges.
    x, y, z = zip(*project(points))

    lens.lens *= .953 / max(
        max(x) - min(x), max(y) - min(y)
    )

    bpy.context.view_layer.update()

    x, y, z = zip(*project(points))

    lens.shift_x = (
        (min(x) + max(x) - 1) / 2
        + rng.uniform(-.003, .003)
    ) * w / h

    lens.shift_y = (
        (min(y) + max(y) - 1) / 2
        + rng.uniform(-.003, .003)
    )

    bpy.context.view_layer.update()

    x, y, z = zip(*project(points))

    margin = min(
        min(x), min(y), 1 - max(x), 1 - max(y)
    )

    if min(z) <= lens.clip_start or margin < .016:
        raise ValueError(
            f"Unsafe manuscript framing, margin={margin:.5f}"
        )

    return dict(
        corners=[
            [round(p.x * w, 2), round((1 - p.y) * h, 2)]
            for p in project(corners)
        ],
        size_px=[w, h],
        lens_mm=round(lens.lens, 3),
        rig=k,
        frame_margin=margin,
        fstop=fstop,
    )


''',
)

span(
    c,
    "    _, corners = sheet",
    "    scene.render.filepath = str(folder",
    '''    k = (number - 1) % 3

    obj, local = sheet(
        scene, f"Manuscript {number}", mat, .34, rng, k
    )

    x, y, angle = (
        (-1.3, 1.1, -.82),
        (1.5, -1.2, .83),
        (.4, 1.7, -.14),
    )[k]

    obj.location = (x * .001, y * .001, 0)
    obj.rotation_euler.z = radians(angle)

    light(scene, k)
    bpy.context.view_layer.update()

    matrix = obj.matrix_world.copy()
    deps = bpy.context.evaluated_depsgraph_get()
    surface = obj.evaluated_get(deps)

    points = [
        matrix @ vertex.co
        for vertex in surface.data.vertices
    ]

    details = camera(
        scene,
        [matrix @ Vector(point) for point in local],
        rng, k, points,
    )

    details["pose_mm_deg"] = [x, y, angle]
''',
)

# Keep each editable Blender scene instead of only the first one.

edit(
    c,
    'folder / "scene.blend"',
    'folder / f"{number}.blend"',
)

edit(
    c,
    'job["save_blend"] and index == 0',
    'job["save_blend"]',
)

edit(
    c,
    "pages={})",
    "pages={}, multi_blend=True)",
)

span(
    "stage5_compose/blender",
    "            blend = root /",
    "        return settings",
    '''            settings["blends"] = []
            multi = result.get("multi_blend", False)

            # Retain compatibility with existing single-scene jobs.
            for page in (pages if multi else pages[:1]):
                n = page["page"]
                dst = root / f"page_{n:02d}.blend"
                src = work / (
                    f"{n}.blend" if multi else "scene.blend"
                )

                src.replace(dst)
                settings["blends"].append(str(dst))

            settings["blend"] = settings["blends"][0]
''',
)


# ------------------------------------------------------------
# 7. Optimized manuscript
# ------------------------------------------------------------

def rewrite(old):
    b = old.strip().split("\n\n")

    if len(b) != 30 or not b[23].startswith("| 阶数"):
        raise ValueError("原稿段落结构已改变，请检查版本")

    return "\n\n".join([
        b[0],

        r'解 $Ax=b$，常用残差 $r=b-A\hat{x}$ 检验数值解。但残差很小，解也可能很不准确。取 $8$ 阶 Hilbert 矩阵，加扰动后相对残差仅为 $6.82\times10^{-9}$，相对误差却有 $64.1$。',

        r'设 $A\in\mathbb{R}^{n\times n}$ 非奇异，$b\neq0$。精确解为 $x^*$，取 $e=x^*-\hat{x}$。由 $Ax^*=b$ 得',

        b[4],
        b[5],
        b[6],

        r'两式相乘，除以 $\|b\|\|x^*\|$ 就得上界。反过来，用 $\|r\|\le\|A\|\|e\|$ 与 $\|x^*\|\le\|A^{-1}\|\|b\|$ 可得下界。取条件数 $\kappa(A)=\|A\|\|A^{-1}\|$，合并得',

        b[8],

        r'由 $1=\|I\|=\|AA^{-1}\|\le\kappa(A)$，条件数不小于 $1$。在 $2$ 范数下，$\|A\|_2=\sigma_{\max}(A)$，$\|A^{-1}\|_2=1/\sigma_{\min}(A)$，故谱条件数 $\kappa_2(A)=\sigma_{\max}(A)/\sigma_{\min}(A)$。',

        r'当 $A$ 对称正定时，特征值 $\lambda_1\ge\dots\ge\lambda_n>0$ 与奇异值一致，故 $\kappa_2(A)=\lambda_1/\lambda_n$。',

        r'对右端项加扰动。用 $A(x+\delta x)=b+\delta b$ 减去 $Ax=b$，得 $A\delta x=\delta b$。于是 $\delta x=A^{-1}\delta b$，有 $\|\delta x\|\le\|A^{-1}\|\|\delta b\|$。结合 $\|b\|\le\|A\|\|x\|$，同上得',

        '$$\n'
        + r'\frac{1}{\kappa(A)}\frac{\|\delta b\|}{\|b\|}\le\frac{\|\delta x\|}{\|x\|}\le\kappa(A)\frac{\|\delta b\|}{\|b\|}'
        + '\n$$',

        r'当 $A$ 也有扰动时，展开 $(A+\delta A)(x+\delta x)=b+\delta b$，消去 $Ax=b$，得 $\delta x=A^{-1}(\delta b-\delta A x-\delta A\delta x)$。由三角不等式及范数相容性得',

        b[13],

        r'取 $a=\|\delta A\|/\|A\|$，$d=\|\delta b\|/\|b\|$。当 $\|A^{-1}\|\|\delta A\|=\kappa(A)a<1$ 时，$A+\delta A$ 非奇异。将含 $\|\delta x\|$ 的项移至左端，除以 $\|x\|$，用 $\|b\|\le\|A\|\|x\|$，得',

        '$$\n'
        + r'\frac{\|\delta x\|}{\|x\|}\le\frac{\kappa(A)(a+d)}{1-\kappa(A)a}'
        + '\n$$',

        r'取 $\delta b=0$，右端就为 $\kappa(A)a/(1-\kappa(A)a)$。两种扰动的放大上限均与条件数有关。',

        r'用 $n$ 阶 Hilbert 矩阵 $H_n$ 作验证。其第 $i$ 行第 $j$ 列为 $1/(i+j-1)$。对任意非零向量 $y=(y_1,\dots,y_n)^T$，有',

        b[19].replace("0,", "0"),

        r'故 $H_n$ 对称正定。但在 $[0,1]$ 上，基 $\{1,t,\dots,t^{n-1}\}$ 随次数增加趋于近似线性相关，最小特征值随 $n$ 呈指数衰减。',

        r'取 $x^*=(1,1,\dots,1)^T$，$b=H_nx^*$。用 Python 双精度浮点数（IEEE-754 float64，$\varepsilon_{\mathrm{mach}}\approx2.22\times10^{-16}$），取 $n=5,8,10,12$，计算 $\kappa_2(H_n)$。加交错扰动 $\delta b_i=(-1)^{i-1}\times10^{-8}$（$i=1,\dots,n$），用列主元 LU 分解求 $H_n\hat{x}=b+\delta b$，取 $\delta b=0$ 作对照。两次均用原右端项计算相对残差 $\|b-H_n\hat{x}\|_2/\|b\|_2$，相对误差为 $\|\hat{x}-x^*\|_2/\|x^*\|_2$。',

        # Preserve the original heading, columns and all experiment data.
        b[22],
        b[23],

        r'对比前两行，相对残差由 $7.13\times10^{-9}$ 减至 $6.82\times10^{-9}$，相对误差却由 $2.41\times10^{-3}$ 增至 $64.1$，有效数字完全丧失。到 $12$ 阶已有 $6.08\times10^7$。表中相对误差均在上界以下，$8$ 阶时实际相对误差与上界之比为 $64.1/(1.04\times10^2)\approx0.62$。',

        r'按 $H_n$ 的标准正交特征基 $\{u_k\}_{k=1}^n$ 展开 $e=\sum_{k=1}^n\alpha_k u_k$，设 $\lambda_1>\dots>\lambda_n>0$，则',

        b[26],

        r'最小特征值方向 $u_n$ 上的误差经 $H_n$ 压缩为原来的 $\lambda_n$ 倍。如 $n=8$ 时，$\lambda_8\approx1.11\times10^{-10}$，分量为 $181$ 时，残差的对应分量仅约 $2.0\times10^{-8}$。反过来，$H_n^{-1}$ 将该方向的扰动放大 $1/\lambda_n$ 倍。',

        r'表中 $\kappa_2(H_{12})\approx1.64\times10^{16}$，已超过 $1/\varepsilon_{\mathrm{mach}}\approx4.50\times10^{15}$。即使无人工扰动，相对残差仅为 $4.76\times10^{-17}$，舍入误差放大后相对误差仍有 $20.0\%$。',

        r'列主元高斯消去通常具有后向稳定性。即使 $A\hat{x}$ 与 $b$ 接近，前向误差的上界仍是条件数乘以相对残差。判断解的可靠性还须结合条件数。正交分解可改善计算稳定性，病态问题也可考虑 Tikhonov 正则化。',

    ]) + "\n"


original = COURSE_ESSAY_MD.read_text(encoding="utf-8-sig")
manuscript = rewrite(original)

new_path = COURSE_ESSAY_MD.with_name(
    COURSE_ESSAY_MD.stem + "_手写优化版.md"
).relative_to(ROOT)

database = json.loads(
    Path("data/user_samples/casia_hanzi_strokes.json")
    .read_text(encoding="utf-8")
)

hanzi = [ch for ch in manuscript if is_hanzi(ch)]
unique = set(hanzi)
missing = unique - database.keys()

if len(database) != 384:
    raise RuntimeError(f"Unexpected CASIA inventory size: {len(database)}")

if missing:
    raise RuntimeError(f"CASIA missing: {sorted(missing)}")

empty = [
    ch for ch in unique
    if not any(
        variant.get("strokes")
        for variant in database[ch].get("variants", [])
    )
]

if empty:
    raise RuntimeError(f"CASIA entries without strokes: {empty}")

verify_document_coverage(manuscript)

if original.strip().split("\n\n")[23] not in manuscript:
    raise RuntimeError("Experiment table changed")

print(
    f"CASIA verification: {len(hanzi)} occurrences, "
    f"{len(unique)} unique, missing=0"
)

FILES[new_path] = manuscript


# ------------------------------------------------------------
# 8. Regression tests
# ------------------------------------------------------------

FILES[Path("tests/test_v14_polish.py")] = r'''"""Plan B v14 regression tests."""

import ast
import json
import math
import os
import unittest
from pathlib import Path
from random import Random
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

    def test_text(self):
        source = NEW.read_text(encoding="utf-8")
        db = json.loads(
            (USER_SAMPLES_DIR / "casia_hanzi_strokes.json")
            .read_text(encoding="utf-8")
        )

        self.assertEqual(len(db), 384)

        chars = list(filter(is_hanzi, source))
        self.assertEqual(len(chars), 588)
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

        self.assertIn(original[23], source)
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
                self.assertGreaterEqual(first["indent_em"], 1.65)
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

        planner = StrokePlanner(seed=42, style=STYLE)

        for page in pages:
            plan = planner.plan_page(page)
            stats = plan["coverage_stats"]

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

            for glyph in page["glyphs"]:
                if "return_em" in glyph:
                    self.assertGreaterEqual(
                        glyph["x"],
                        page["stationery_bounds"][0] - .01,
                    )
                    self.assertLessEqual(
                        glyph["x"] + glyph["w"],
                        page["stationery_bounds"][2] + .01,
                    )


if __name__ == "__main__":
    unittest.main()
'''


# ------------------------------------------------------------
# 9. Preflight, backup, installation, exception rollback
# ------------------------------------------------------------

for path, content in FILES.items():
    if path.suffix == ".py":
        compile(content, str(path), "exec")

for path in (new_path, Path("tests/test_v14_polish.py")):
    if path.exists() and path.read_text(encoding="utf-8") != FILES[path]:
        raise FileExistsError(
            f"Refusing to overwrite existing independent file: {path}"
        )

stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
backup = Path("output") / f"v14_backup_{stamp}"
backup.mkdir(parents=True, exist_ok=False)

originals = {}

for path in FILES:
    if path.exists():
        originals[path] = path.read_bytes()

        destination = backup / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    else:
        originals[path] = None

manifest = {
    "version": "planb_v14",
    "files": [str(p) for p in FILES],
    "created": [
        str(path)
        for path, data in originals.items()
        if data is None
    ],
    "source_manuscript": str(COURSE_ESSAY_MD),
    "new_manuscript": str(new_path),
    "hanzi_occurrences": len(hanzi),
    "hanzi_unique": len(unique),
    "hanzi_missing": sorted(missing),
}

(backup / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

written = []

try:
    for path, content in FILES.items():
        path.parent.mkdir(parents=True, exist_ok=True)

        temp = path.with_name(
            path.name + ".v14_install_" + stamp
        )

        try:
            temp.write_text(
                content,
                encoding="utf-8",
                newline="\n",
            )

            os.replace(temp, path)
            written.append(path)

        finally:
            if temp.exists():
                temp.unlink()

        print(f"Installed: {path}")

except BaseException:
    for path in reversed(written):
        original_bytes = originals[path]

        if original_bytes is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(original_bytes)

    raise

print()
print("Plan B v14 installed.")
print(f"Backup: {backup}")
print(f"New manuscript: {new_path}")
print("Original manuscript unchanged.")
print("Next: python -m unittest discover -s tests -v")
