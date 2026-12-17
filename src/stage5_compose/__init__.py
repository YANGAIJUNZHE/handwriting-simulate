"""Page projection, paper optics and camera simulation."""

from .compositor import compose_page
from .paper_bg import detect_paper_quad, paper_photos
from .stationery import StationeryGeometry, analyze_stationery, find_stationery

__all__ = ["compose_page", "detect_paper_quad", "paper_photos", "StationeryGeometry",
           "analyze_stationery", "find_stationery"]
