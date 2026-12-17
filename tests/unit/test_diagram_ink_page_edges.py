import numpy as np

from src.analyzers.diagram.ink import FIGURE_ZOOM, printed_ink
from src.krm.models import NormalizedRect


def test_fractional_pdf_page_edge_clips_last_raster_pixel():
    ink = np.ones((2, 2), dtype=bool)
    page = (100.1, 100.2)
    result = printed_ink(np, ink, 100 - 1 / FIGURE_ZOOM, 100 - 1 / FIGURE_ZOOM, page)
    bounds = NormalizedRect(*result["box"])
    assert bounds.x1 == bounds.y1 == 1
    assert result["runs"] == [[0, 0, 2], [1, 0, 2]]
