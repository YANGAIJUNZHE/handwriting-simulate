"""Writing style presets separating paper physics from human layout & handwriting rhythm."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class WritingStyle:
    name: str = "legacy"

    # Inventory & safety
    strict_inventory: bool = False

    # Layout / typesetting de-formalization
    display_alignment: str = "center"  # "center" | "left_anchor"
    ragged_right: bool = False
    line_start_sigma_px: float = 0.0
    left_align_captions: bool = False
    table_minimal_rules: bool = False
    figure_offset_em: tuple[float, float] = (0.0, 0.0)
    bold_weight_scale: float = 1.12
    semantic_reflow: bool = False
    joint_formula_layout: bool = False
    constrained_line_fitting: bool = False
    balanced_pagination: bool = False
    inline_limit_mode: str = "legacy"  # "legacy" | "side"
    compact_display_sum: bool = False
    inline_math_axis_align: bool = False
    contextual_hanzi_height: bool = False
    independent_norm_bars: bool = False
    figure_show_log_note: bool = True
    figure_show_legend_frame: bool = True
    pack_lines_full: bool = False
    right_margin_overflow_em: float = 0.0

    # Hanzi-to-Hanzi irregularity
    persist_paragraph_state: bool = False
    prose_spacing_sigma_em: float = 0.047
    prose_local_spacing_sigma_em: float = 0.0
    prose_tempo_gain_em: float = 0.0
    prose_size_sigma: float = 0.034
    prose_height_noise: float = 0.0
    prose_width_noise: float = 0.0
    prose_aspect_sigma: float = 0.0
    prose_angle_cap_deg: float = 2.2
    prose_baseline_cap_px: float = 2.0
    prose_wave_range_px: tuple[float, float] = (0.7, 1.8)
    sdt_warp: bool = False

    # English word (LatinRun) irregularity
    latin_run_rhythm: bool = False
    latin_word_spacing_sigma_em: float = 0.024
    latin_pair_spacing_sigma_em: float = 0.025
    latin_height_noise: float = 0.036
    latin_baseline_sigma_px: float = 1.2
    latin_angle_cap_deg: float = 2.6
    latin_warp: bool = False

    # Math expression micro-irregularity
    math_cluster_jitter: bool = False
    math_angle_cap_deg: float = 2.2
    math_size_sigma: float = 0.042
    math_width_sigma: float = 0.018
    math_baseline_sigma_em: float = 0.026
    math_baseline_cap_em: float = 0.058
    math_spacing_sigma_em: float = 0.020
    math_spacing_local_sigma_em: float = 0.011
    math_variable_run_slope: bool = False
    center_table_caption: bool = False
    table_no_rules: bool = False
    table_handwritten_scale: float = 1.0
    table_natural_wander: bool = False
    table_tuned_math: bool = False
    neat_title_hanzi: bool = False
    light_comma_flick: bool = False
    allow_internal_rule_crossing: bool = False
    continuous_prose: bool = False
    line_end_squeeze: bool = False
    organic_layout: bool = False


LEGACY_STYLE = WritingStyle(name="legacy")

COURSE_ESSAY_STYLE = WritingStyle(
    name="course_essay",
    strict_inventory=True,
    display_alignment="left_anchor",
    ragged_right=True,
    line_start_sigma_px=9.0,
    left_align_captions=True,
    center_table_caption=True,
    table_no_rules=True,
    light_comma_flick=True,
    allow_internal_rule_crossing=True,
    continuous_prose=True,
    figure_offset_em=(0.55, 1.35),
    bold_weight_scale=1.04,
    semantic_reflow=True,
    joint_formula_layout=True,
    constrained_line_fitting=True,
    balanced_pagination=True,
    inline_limit_mode="side",
    compact_display_sum=True,
    inline_math_axis_align=True,
    contextual_hanzi_height=True,
    independent_norm_bars=True,
    figure_show_log_note=False,
    figure_show_legend_frame=False,
    pack_lines_full=True,
    right_margin_overflow_em=1.30,
    persist_paragraph_state=True,
    prose_spacing_sigma_em=0.072,
    prose_local_spacing_sigma_em=0.066,
    prose_tempo_gain_em=0.050,
    prose_size_sigma=0.045,
    prose_height_noise=0.030,
    prose_width_noise=0.028,
    prose_aspect_sigma=0.032,
    prose_angle_cap_deg=3.1,
    prose_baseline_cap_px=3.8,
    prose_wave_range_px=(1.4, 2.8),
    sdt_warp=True,
    latin_run_rhythm=True,
    latin_word_spacing_sigma_em=0.024,
    latin_pair_spacing_sigma_em=0.026,
    latin_height_noise=0.038,
    latin_baseline_sigma_px=1.25,
    latin_angle_cap_deg=2.7,
    latin_warp=True,
    math_cluster_jitter=True,
    math_angle_cap_deg=2.7,
    math_size_sigma=0.050,
    math_width_sigma=0.028,
    math_baseline_sigma_em=0.032,
    math_baseline_cap_em=0.068,
    math_spacing_sigma_em=0.026,
    math_spacing_local_sigma_em=0.018,
    math_variable_run_slope=True,
)

STYLES = {
    "planb_v14": replace(
        COURSE_ESSAY_STYLE,
        name="planb_v14",
        line_end_squeeze=True,
        right_margin_overflow_em=0.0,
        organic_layout=True,
        line_start_sigma_px=13.0,
        prose_size_sigma=.055,
        prose_spacing_sigma_em=.084,
        prose_tempo_gain_em=.062,
        prose_wave_range_px=(2.4, 4.6),
        table_handwritten_scale=1.26,
        table_natural_wander=True,
        table_tuned_math=True,
        neat_title_hanzi=True,
    ),
    "legacy": LEGACY_STYLE,
    "course_essay": COURSE_ESSAY_STYLE,
}


def resolve_style(style=None) -> WritingStyle:
    if style is None:
        return LEGACY_STYLE
    if isinstance(style, WritingStyle):
        return style
    if isinstance(style, str) and style in STYLES:
        return STYLES[style]
    raise ValueError(f"Unknown writing style: {style!r}")
