"""Project paths and physical page settings. Importing this module creates no files."""

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_MD = PROJECT_ROOT / "论文" / "矩阵条件数与数值计算的稳定性_手写版.md"
COURSE_ESSAY_MD = PROJECT_ROOT / "论文" / "矩阵条件数与数值计算的稳定性_课堂小论文版.md"
PAPER_FIG = PAPER_MD.parent / "fig_handwritten_ref.png"
DATA_DIR = PROJECT_ROOT / "data"
INVENTORY_PATH = DATA_DIR / "inventory.json"
QA_FLAGGED_PATH = DATA_DIR / "qa_flagged_hanzi.json"
USER_SAMPLES_DIR = DATA_DIR / "user_samples"
PAPER_PHOTOS_DIR = DATA_DIR / "paper_photos"
OUTPUT_DIR = PROJECT_ROOT / "output"


@dataclass(frozen=True)
class PageLayout:
    """Dimensions are in millimetres. Scale changes the raster resolution only."""

    width_mm: float = 210
    height_mm: float = 297
    dpi: int = 300
    scale: float = 1.0
    ruled_paper: bool = False
    rule_spacing_mm: float = 8

    @property
    def size_px(self) -> tuple[int, int]:
        pixels_per_mm = self.dpi * self.scale / 25.4
        return round(self.width_mm * pixels_per_mm), round(self.height_mm * pixels_per_mm)


@dataclass(frozen=True)
class ProjectConfig:
    layout: PageLayout = field(default_factory=PageLayout)
    include_appendix: bool = False
