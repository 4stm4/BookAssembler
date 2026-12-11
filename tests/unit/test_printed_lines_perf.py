"""Unit tests for printed.py optimizations, multi-core determinism, and pipeline subprogress."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from src.analyzers.base import AnalyzerManifest, BaseAnalyzer, KGPermission, KRMPermission, RGPermission
from src.analyzers.pipeline import PipelineRunner
from src.analyzers.printed import _fast_median_uint8, _fast_median_uint16, _lift, _straightened, read_printed_lines
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.reading_graph import ReadingGraph
from src.krm.models import ContainerUnit, KnowledgeDocument, ParagraphBlock, StyledTextSpan, TextLineInline


def test_fast_medians_match_numpy_median():
    rng = np.random.default_rng(42)
    for size in (1, 2, 3, 4, 17, 64, 511, 512):
        u8 = rng.integers(0, 256, size=size, dtype=np.uint8)
        assert _fast_median_uint8(np, u8) == float(np.median(u8))

        u16 = rng.integers(0, 766, size=size, dtype=np.uint16)
        assert _fast_median_uint16(np, u16, 766) == float(np.median(u16))

    for arr_u8 in (
        np.zeros(10, dtype=np.uint8),
        np.full(11, 255, dtype=np.uint8),
        np.array([0, 255], dtype=np.uint8),
    ):
        assert _fast_median_uint8(np, arr_u8) == float(np.median(arr_u8))


def test_straightened_matches_reference_column_loop():
    def ref_straightened(region, skew: float):
        h, w = region.shape
        lift = _lift(skew, w)
        out = np.zeros((h + int(round(abs(skew) * w)) + 1, w), dtype=bool)
        for x in range(w):
            shift = lift - int(round(skew * x))
            lo = max(0, shift)
            src_lo = max(0, -shift)
            n = min(h - src_lo, out.shape[0] - lo)
            if n > 0:
                out[lo:lo + n, x] = region[src_lo:src_lo + n, x]
        return out

    rng = np.random.default_rng(7)
    for h, w in ((0, 0), (1, 10), (35, 400), (42, 750)):
        region = rng.random((h, w)) > 0.7 if (h and w) else np.zeros((h, w), dtype=bool)
        for skew in (0.0, 0.004, -0.0035, 0.012):
            assert np.array_equal(_straightened(np, region, skew), ref_straightened(region, skew))


def _make_multipage_pdf(path: Path, pages: int = 5) -> List[Tuple[str, str, int, Tuple[float, float, float, float], str]]:
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    items: List[Tuple[str, str, int, Tuple[float, float, float, float], str]] = []
    for p in range(pages):
        page = doc.new_page(width=400, height=400)
        pw, ph = page.rect.width, page.rect.height
        # Title (bold)
        page.insert_text((40, 60), f"SECTION {p + 1} OVERVIEW", fontsize=12, fontname="hebo")
        # Body lines (regular + italic + short token)
        lines = [
            (f"The processor executes instruction {p + 1} in two clock cycles.", 40, 100, "helv", 10),
            (f"See register A and flag CY for details on mode {p}.", 40, 118, "heit", 10),
            ("128", 40, 140, "helv", 10),
            ("This underlined summary line ends the test section here.", 40, 170, "helv", 10),
        ]
        for txt, x, y, fname, fs in lines:
            page.insert_text((x, y), txt, fontsize=fs, fontname=fname)
        # Underline under last line
        page.draw_line((40, 173), (295, 173), width=0.8)
        for b in page.get_text("dict").get("blocks", []):
            for l in b.get("lines", []):
                txt = " ".join(s.get("text", "") for s in l.get("spans", [])).strip()
                if not txt:
                    continue
                x0, y0, x1, y1 = l["bbox"]
                items.append((f"blk_{p}_{len(items)}", "line", p, (x0 / pw, y0 / ph, x1 / pw, y1 / ph), txt))
    doc.save(path)
    doc.close()
    return items


def test_read_printed_lines_sequential_vs_multiprocess_and_progress(tmp_path: Path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    pdf_path = tmp_path / "sample5.pdf"
    items = _make_multipage_pdf(pdf_path, pages=5)
    assert len(items) >= 20

    progress_seq: List[Tuple[int, int]] = []
    progress_mp: List[Tuple[int, int]] = []

    monkeypatch.setenv("KAE_PRINTED_WORKERS", "1")
    doc = pymupdf.open(pdf_path)
    try:
        seq_out = read_printed_lines(
            np, pymupdf, doc, items, on_page_done=lambda d, t: progress_seq.append((d, t))
        )
    finally:
        doc.close()

    monkeypatch.setenv("KAE_PRINTED_WORKERS", "2")
    doc = pymupdf.open(pdf_path)
    try:
        mp_out = read_printed_lines(
            np, pymupdf, doc, items, on_page_done=lambda d, t: progress_mp.append((d, t))
        )
    finally:
        doc.close()

    assert len(progress_seq) == 5
    assert progress_seq[-1] == (5, 5)
    assert len(progress_mp) == 5
    assert sorted(progress_mp)[-1] == (5, 5)

    assert len(seq_out) == len(mp_out) == len(items)
    for (owner_s, line_s), (owner_m, line_m) in zip(seq_out, mp_out):
        assert owner_s == owner_m
        assert line_s == line_m


def test_pipeline_subprogress_and_rollback():
    class _SubprogressAnalyzer(BaseAnalyzer):
        def __init__(self) -> None:
            super().__init__(
                AnalyzerManifest(
                    name="SubprogressStep",
                    version="1.0.0",
                    description="Reports subprogress",
                    krm_permissions={KRMPermission.READ, KRMPermission.MUTATE_ATTRIBUTES},
                )
            )

        def run(self, doc, rg, kg, context=None) -> None:
            cb = (context or {}).get("on_subprogress")
            if cb:
                cb("стр. 1/2")
                cb("стр. 2/2")
            doc.title = "Updated Title"

    class _CrashingAnalyzer(BaseAnalyzer):
        def __init__(self) -> None:
            super().__init__(
                AnalyzerManifest(
                    name="CrashStep",
                    version="1.0.0",
                    description="Mutates then crashes",
                    krm_permissions={KRMPermission.READ, KRMPermission.MUTATE_ATTRIBUTES},
                    depends_on=["SubprogressStep"],
                )
            )

        def run(self, doc, rg, kg, context=None) -> None:
            doc.title = "Corrupted Title"
            raise RuntimeError("boom")

    doc = KnowledgeDocument(
        source_uri="file:///tmp/test.pdf",
        title="Original Title",
        root_containers=[
            ContainerUnit(
                title="Root",
                children=[ParagraphBlock(inlines=[TextLineInline(spans=[StyledTextSpan(text="Hello")])])],
            )
        ],
    )
    rg = ReadingGraph()
    kg = KnowledgeGraph()
    seen: List[Tuple[int, int, str]] = []

    runner = PipelineRunner([_SubprogressAnalyzer(), _CrashingAnalyzer()])
    runner.execute(doc, rg, kg, on_progress=lambda s, t, msg: seen.append((s, t, msg)))

    assert (0, 2, "SubprogressStep") in seen
    assert (0, 2, "SubprogressStep: стр. 1/2") in seen
    assert (0, 2, "SubprogressStep: стр. 2/2") in seen
    assert seen[-1] == (2, 2, "done")
    assert doc.title == "Updated Title"
    assert len(runner.failures) == 1
    assert runner.failures[0][0] == "CrashStep"
