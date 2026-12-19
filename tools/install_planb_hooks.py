"""Install CASIA Plan B hooks into the existing handwriting pipeline."""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKUP = ROOT / "output" / "planb_source_backup"

PLANNER = ROOT / "src/stage2_strokes/planner.py"
HANZI = ROOT / "src/stage2_strokes/hanzi_track.py"
PERTURBER = ROOT / "src/stage3_perturb/perturber.py"
RASTERIZER = ROOT / "src/stage4_ink/rasterizer.py"
LEARNED = ROOT / "src/stage3_perturb/learned_rhythm.py"

FILES = (PLANNER, HANZI, PERTURBER, RASTERIZER)


def replace_once(text, old, new, label):
    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, got {count}"
        )

    return text.replace(old, new, 1)


def patch_planner(text):
    if "# CASIA_PLANB_PLANNER" in text:
        return text

    text = replace_once(
        text,
        "from ..config import USER_SAMPLES_DIR",
        (
            "from ..config import USER_SAMPLES_DIR\n"
            "from ..stage3_perturb.learned_rhythm import enabled as planb_enabled\n"
            "# CASIA_PLANB_PLANNER"
        ),
        "planner imports",
    )

    text = replace_once(
        text,
        '        self.diffink = read_json(root / "diffink_prose_strokes.json", default={})',
        '''        self.planb = planb_enabled()
        self.casia = (
            read_json(root / "casia_hanzi_strokes.json", default={})
            if self.planb else {}
        )
        self.diffink = (
            {} if self.planb else
            read_json(root / "diffink_prose_strokes.json", default={})
        )''',
        "planner database loading",
    )

    text = replace_once(
        text,
        '        diffink_by_first_id = {}',
        '''        if self.planb:
            counts["casia"] = 0

        diffink_by_first_id = {}''',
        "planner counts",
    )

    text = replace_once(
        text,
        '''                return hanzi_strokes(glyph, self.overrides, self.sdt, rng, self.recent,
                                     style=self.style, seed=self.seed)''',
        '''                return hanzi_strokes(
                    glyph, self.overrides, self.sdt, rng, self.recent,
                    style=self.style, seed=self.seed, casia=self.casia,
                )''',
        "planner Hanzi resolver",
    )

    text = replace_once(
        text,
        '''                stats["figure_" + source] = labels[source]''',
        '''                stats["figure_" + source] = labels[source]
            if self.planb:
                stats["figure_casia"] = labels["casia"]''',
        "planner figure counts",
    )

    return text


def patch_hanzi(text):
    if "# CASIA_PLANB_HANZI" in text:
        return text

    text = replace_once(
        text,
        '    if source in ("sdt", "hanzi_override"):',
        '    if source in ("sdt", "hanzi_override", "casia"):',
        "Hanzi carry pen sources",
    )

    text = replace_once(
        text,
        '''                    if c_rng.random() < prob:''',
        '''                    if "casia_short_jump_rate" in glyph:
                        observed = float(glyph["casia_short_jump_rate"])
                        prob *= max(0.35, min(1.15, observed / 0.25))
                        prob = min(0.45, prob)
                    if c_rng.random() < prob:''',
        "Hanzi learned flight probability",
    )

    text = replace_once(
        text,
        '''def hanzi_strokes(glyph, overrides, sdt, rng, recent=None, *, style=LEGACY_STYLE, seed=0):
    key = glyph["symbol_id"]
    for source, database in (("hanzi_override", overrides), ("sdt", sdt)):''',
        '''# CASIA_PLANB_HANZI
def hanzi_strokes(
    glyph, overrides, sdt, rng, recent=None, *,
    style=LEGACY_STYLE, seed=0, casia=None,
):
    key = glyph["symbol_id"]
    databases = (
        ("casia", casia or {}),
        ("hanzi_override", overrides),
        ("sdt", sdt),
    )
    for source, database in databases:''',
        "Hanzi source priority",
    )

    return text


def patch_perturber(text):
    if "# CASIA_PLANB_PERTURBER" in text:
        return text

    text = replace_once(
        text,
        "from .writing_rhythm import (",
        (
            "# CASIA_PLANB_PERTURBER\n"
            "from .learned_rhythm import create_sampler\n"
            "from .writing_rhythm import ("
        ),
        "perturber imports",
    )

    text = replace_once(
        text,
        '''    block_states = {}''',
        '''    learned = (
        create_sampler(
            seed=f"{page_seed}:{page['page_index']}:{style.name}"
        )
        if rich else None
    )
    block_states = {}''',
        "perturber sampler creation",
    )

    text = replace_once(
        text,
        '''        table = line[0]["block_kind"] == "table_cell"''',
        '''        if learned is not None:
            learned.new_line()
        table = line[0]["block_kind"] == "table_cell"''',
        "perturber line reset",
    )

    text = replace_once(
        text,
        '''            dx = clamp(rhythm_rng.gauss(0.0, 3.2 * unit * (1.0 - 0.55 * line_comp)), -dx_cap, dx_cap)''',
        '''            dx = clamp(rhythm_rng.gauss(0.0, 3.2 * unit * (1.0 - 0.55 * line_comp)), -dx_cap, dx_cap)
            if learned is not None:
                dx = learned.line_offset(dx, unit, line_comp)''',
        "perturber line offset",
    )

    text = replace_once(
        text,
        '''                    w_curve = wrist_curve(x_min, x_max, line_em, prose_rng, amp_px=prose_rng.uniform(3.2, 5.8) * unit)''',
        '''                    wrist_amp = prose_rng.uniform(3.2, 5.8) * unit
                    if learned is not None:
                        wrist_amp = learned.wrist_amplitude(wrist_amp, line_em)
                    w_curve = wrist_curve(
                        x_min, x_max, line_em, prose_rng, amp_px=wrist_amp
                    )''',
        "perturber wrist amplitude",
    )

    text = replace_once(
        text,
        '''                        local_normal_h=local_normal_h,
                    )
                    if line_comp > 0.25:''',
        '''                        local_normal_h=local_normal_h,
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
                    if line_comp > 0.25:''',
        "perturber learned adjustments",
    )

    return text


def patch_rasterizer(text):
    if "# CASIA_PLANB_RASTERIZER" in text:
        return text

    text = replace_once(
        text,
        '''        if family not in {"sdt", "hanzi_override", "math_symbols", "structure", "figure", "diffink"} or not item["points"]:''',
        '''        # CASIA_PLANB_RASTERIZER
        if family not in {"sdt", "hanzi_override", "math_symbols", "structure", "figure", "diffink", "casia"} or not item["points"]:''',
        "rasterizer pressure family",
    )

    return text


def restore():
    for path in FILES:
        original = BACKUP / path.relative_to(ROOT)

        if not original.is_file():
            raise FileNotFoundError(original)

    for path in FILES:
        original = BACKUP / path.relative_to(ROOT)
        shutil.copy2(original, path)
        print("Restored:", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()

    if args.restore:
        restore()
        return

    if not LEARNED.is_file():
        raise FileNotFoundError(LEARNED)

    compile(LEARNED.read_bytes(), str(LEARNED), "exec")

    patchers = {
        PLANNER: patch_planner,
        HANZI: patch_hanzi,
        PERTURBER: patch_perturber,
        RASTERIZER: patch_rasterizer,
    }

    changes = {}

    for path, patcher in patchers.items():
        original = path.read_text(encoding="utf-8")
        updated = patcher(original)
        compile(updated, str(path), "exec")

        if original != updated:
            changes[path] = updated
            print("Ready:", path.relative_to(ROOT))
        else:
            print("Already installed:", path.relative_to(ROOT))

    if args.check:
        print("Syntax and source matching passed")
        return

    for path in changes:
        backup = BACKUP / path.relative_to(ROOT)
        backup.parent.mkdir(parents=True, exist_ok=True)

        if not backup.exists():
            shutil.copy2(path, backup)

    originals = {
        path: path.read_bytes()
        for path in changes
    }

    try:
        for path, updated in changes.items():
            temporary = path.with_suffix(".py.planb.part")
            temporary.write_text(updated, encoding="utf-8")
            temporary.replace(path)
            print("Installed:", path.relative_to(ROOT))

    except BaseException:
        for path, data in originals.items():
            path.write_bytes(data)
        raise

    print("CASIA Plan B hooks installed")
    print("Backup:", BACKUP)


if __name__ == "__main__":
    main()
