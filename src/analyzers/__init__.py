"""
Analyzers package for Knowledge Assembly Engine (KAE).
Provides base analyzer interface, manifest models, permission enums, and pipeline runner.
"""

from typing import List

from src.analyzers.base import (
    AnalyzerManifest,
    BaseAnalyzer,
    KGPermission,
    KRMPermission,
    RGPermission,
    SecurityViolationError,
)
from src.analyzers.algorithm import AlgorithmDetectorAnalyzer
from src.analyzers.bibliography import BibliographyDetectorAnalyzer
from src.analyzers.block_classifier import BlockClassifierAnalyzer
from src.analyzers.toc import TocAnalyzer, TocLinkAnalyzer
from src.analyzers.callout import CalloutDetectorAnalyzer
from src.analyzers.caption import CaptionAnalyzer
from src.analyzers.citation import CitationLinkerAnalyzer
from src.analyzers.definition import DefinitionDetectorAnalyzer
from src.analyzers.diagram import DiagramDetectorAnalyzer
from src.analyzers.entity import EntityExtractorAnalyzer
from src.analyzers.ephemera import EphemeraDetectorAnalyzer
from src.analyzers.font_stats import FontStatsAnalyzer
from src.analyzers.footnote import FootnoteDetectorAnalyzer
from src.analyzers.formula import FormulaDetectorAnalyzer
from src.analyzers.llm_refinement import LLMRefinementAnalyzer
from src.analyzers.heading import HeadingAnalyzer
from src.analyzers.index import IndexDetectorAnalyzer
from src.analyzers.list import ListDetectorAnalyzer
from src.analyzers.normalization import NormalizationAnalyzer
from src.analyzers.notebook_outputs import NotebookOutputAnalyzer
from src.analyzers.ocr import OCRAnalyzer
from src.analyzers.page_order import PageOrderAnalyzer
from src.analyzers.page_agent import PageAgentAnalyzer
from src.analyzers.paragraph import ParagraphAnalyzer
from src.analyzers.printed_lines import PrintedLinesAnalyzer
from src.analyzers.pipeline import PipelineRunner
from src.analyzers.proper_noun import ProperNounExtractorAnalyzer
from src.analyzers.reading_order import ReadingOrderAnalyzer
from src.analyzers.register import RegisterAnalyzer
from src.analyzers.scan_noise import ScanNoiseAnalyzer
from src.analyzers.table import TableDetectorAnalyzer
from src.analyzers.theorem import TheoremDetectorAnalyzer
from src.analyzers.title_page import TitlePageAnalyzer
from src.analyzers.unknown_resolver import UnknownResolverAnalyzer
from src.analyzers.vision_fallback import VisionFallbackAnalyzer


def create_default_pipeline() -> List[BaseAnalyzer]:
    return [
        NormalizationAnalyzer(),
        # Scan debris (a logo read as ", 1IIIIiK,8I") is judged here, not
        # dropped by the adapter (RFC 0008 §5.2) — before headings or the
        # title page can take it for text.
        ScanNoiseAnalyzer(),
        # Recovers text on pages with no text layer before anything tries to
        # read it — every detector downstream works on text (RFC 0008 §75).
        OCRAnalyzer(),
        # No-op unless the document came from a notebook (RFC 0008 §3.4).
        NotebookOutputAnalyzer(),
        # A register drawn as a framed row of bits, a table of them -
        # before its ticks, read as stray letters, are measured as text.
        RegisterAnalyzer(),
        # How each line of a scanned page was printed - its weight, size,
        # face - read once, before anything judges by it (a heading's
        # weight), for the builder to set the page by.
        PrintedLinesAnalyzer(),
        # A scanned page's blocks in the order it is read - before anything
        # builds the document's structure out of their order.
        PageOrderAnalyzer(),
        FontStatsAnalyzer(),
        EphemeraDetectorAnalyzer(),
        # Before headings: a contents line in a chapter-heading size was
        # promoted to a heading first, and a heading keeps no line geometry
        # to read the entry from. TocLinkAnalyzer links it up later.
        TocAnalyzer(),
        DiagramDetectorAnalyzer(),
        HeadingAnalyzer(),
        ListDetectorAnalyzer(),
        FormulaDetectorAnalyzer(),
        TheoremDetectorAnalyzer(),
        DefinitionDetectorAnalyzer(),
        CalloutDetectorAnalyzer(),
        FootnoteDetectorAnalyzer(),
        BibliographyDetectorAnalyzer(),
        AlgorithmDetectorAnalyzer(),
        IndexDetectorAnalyzer(),
        TitlePageAnalyzer(),
        TableDetectorAnalyzer(),
        # Ask a vision agent about table-like pages TableDetector missed
        # (calls the "table"-role agent; no-op if none is reachable).
        PageAgentAnalyzer(),
        CaptionAnalyzer(),
        # Contents entries → the headings they name, and printed page
        # numbers → page indices, once the heading tree exists.
        TocLinkAnalyzer(),
        BlockClassifierAnalyzer(),
        LLMRefinementAnalyzer(),
        VisionFallbackAnalyzer(),
        EntityExtractorAnalyzer(),
        ProperNounExtractorAnalyzer(),
        CitationLinkerAnalyzer(),
        # Every classifier above had its chance to claim an UnknownBlock;
        # whatever is left is ordinary prose (RFC 0002 §2, UnknownBlock).
        # Must run before ReadingOrderAnalyzer and the assemblers, which
        # only understand ParagraphBlock.
        UnknownResolverAnalyzer(),
        # A paragraph OCR cut into pieces, whole again.
        ParagraphAnalyzer(),
        # Last: reading order is built over the final tree. Running it early
        # (it used to be step 3) linked the pre-restructure leaves, and every
        # detector that then wrapped a paragraph into a list / callout / table
        # or promoted it to a container left the MAIN_FLOW edges pointing at
        # nodes the chunker no longer sees (RFC 0007 §5). No analyzer consumes
        # the reading graph mid-pipeline, so this is safe to defer.
        ReadingOrderAnalyzer(),
    ]


def create_pipeline_with_plugins(plugins_dir: str) -> List[BaseAnalyzer]:
    """Create a pipeline that includes the default analyzers plus any discovered plugin analyzers.

    Args:
        plugins_dir: Path to the directory containing plugin packages.

    Returns:
        A list of BaseAnalyzer instances (default + plugin analyzers).
    """
    from pathlib import Path
    from src.analyzers.pipeline import PipelineRunner

    pipeline = create_default_pipeline()
    runner = PipelineRunner(pipeline)
    plugin_analyzers = runner._load_plugin_analyzers(Path(plugins_dir))
    pipeline.extend(plugin_analyzers)
    return pipeline


__all__ = [
    "AlgorithmDetectorAnalyzer",
    "AnalyzerManifest",
    "BaseAnalyzer",
    "BibliographyDetectorAnalyzer",
    "BlockClassifierAnalyzer",
    "TocAnalyzer",
    "TocLinkAnalyzer",
    "CalloutDetectorAnalyzer",
    "CaptionAnalyzer",
    "CitationLinkerAnalyzer",
    "DefinitionDetectorAnalyzer",
    "EntityExtractorAnalyzer",
    "EphemeraDetectorAnalyzer",
    "FontStatsAnalyzer",
    "FootnoteDetectorAnalyzer",
    "FormulaDetectorAnalyzer",
    "HeadingAnalyzer",
    "IndexDetectorAnalyzer",
    "KGPermission",
    "LLMRefinementAnalyzer",
    "ListDetectorAnalyzer",
    "KRMPermission",
    "NormalizationAnalyzer",
    "NotebookOutputAnalyzer",
    "ParagraphAnalyzer",
    "PageOrderAnalyzer",
    "PrintedLinesAnalyzer",
    "PipelineRunner",
    "ProperNounExtractorAnalyzer",
    "RGPermission",
    "ReadingOrderAnalyzer",
    "RegisterAnalyzer",
    "ScanNoiseAnalyzer",
    "SecurityViolationError",
    "TableDetectorAnalyzer",
    "TheoremDetectorAnalyzer",
    "TitlePageAnalyzer",
    "UnknownResolverAnalyzer",
    "VisionFallbackAnalyzer",
    "create_default_pipeline",
    "create_pipeline_with_plugins",
]
