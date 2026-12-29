"""
Translation of a KRM document and assembly of the translated book (RFC 0021).

Translation runs over *units*: a heading, a paragraph, a caption, a footnote,
a contents entry — or a sentence the page break cut in two, sent as one piece
so it comes back as one sentence rather than two halves translated blind.
Every finished unit is recorded at once as a TranslatedSegment in the
metadata of its blocks (the source is never mutated, §5.1), so a job that
stops — a crash, a deploy, a GPU session that ran out — resumes where it
stopped: a unit whose segment was made from the same source text with the
same prompt is not sent again (§2.2).

The work is shared by every reachable agent that declares the `translate`
role: the GPU runner (RFC 0022) with a couple of requests in flight, and each
edge-cluster ollama as a worker of its own — ollama answers one request at a
time. A unit an agent failed goes back to the queue for any worker. A reply
that is not a translation (empty, the source echoed back, another script) is
never recorded as one: the renderer then keeps the source, which shows,
instead of passing English off as Russian.

Assembly (`assemble_book`) only renders; it never calls a model.
"""

from collections import Counter
import hashlib
import logging
import os
import queue
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from src.agents.text import generate_text
from src.analyzers.ocr.rules import is_ocr_no_text_response
from src.krm.models import (
    BibEntryBlock,
    CalloutBlock,
    CaptionBlock,
    ContainerUnit,
    DiagramBlock,
    DOCUMENT_CONTAINER,
    FootnoteBlock,
    KnowledgeDocument,
    ListBlock,
    MathInline,
    ParagraphBlock,
    TableBlock,
    TitlePageBlock,
    TocEntryBlock,
    UnknownBlock,
)
from src.krm.traversal import walk

log = logging.getLogger(__name__)

# RFC 0015 §4: WER above this escalates the segment to human review.
DRIFT_WER_THRESHOLD = 0.15

# One paragraph of "Programming the Z80" is ~230 tokens of Russian; a 7B model
# on the rpi5 CPU makes 1.9 tokens/s. Minutes per unit are normal there.
EDGE_TIMEOUT = int(os.environ.get("KAE_TRANSLATE_EDGE_TIMEOUT", "900"))
GPU_TIMEOUT = int(os.environ.get("KAE_TRANSLATE_GPU_TIMEOUT", "300"))
# Requests kept in flight on a GPU agent; its Manager queues the rest (RFC 0022 §5.6).
GPU_WORKERS = int(os.environ.get("KAE_TRANSLATE_GPU_WORKERS", "2"))
# Longest translation the GPU is asked for: a paragraph's Russian runs to a
# few hundred tokens; a decode that starts repeating itself stops here.
GPU_MAX_TOKENS = int(os.environ.get("KAE_TRANSLATE_MAX_TOKENS", "1536"))
MAX_ATTEMPTS = 3
# Retire an unreachable agent after this many consecutive missing responses.
RETIRE_AFTER = 5


_GLOSSARY: dict[str, dict[str, str]] = {
    "Russian": {
        "two's complement": "дополнительный код",
        "one's complement": "обратный код",
        "sign bit": "знаковый бит",
        "carry flag": "флаг переноса",
        "overflow flag": "флаг переполнения",
        "zero flag": "флаг нуля",
        "sign flag": "знаковый флаг",
        "half-carry flag": "флаг полупереноса",
        "program counter": "счётчик команд",
        "stack pointer": "указатель стека",
        "accumulator": "аккумулятор",
        "instruction set": "система команд",
        "opcode": "код операции",
        "operand": "операнд",
        "addressing mode": "режим адресации",
        "immediate addressing": "непосредственная адресация",
        "direct addressing": "прямая адресация",
        "indirect addressing": "косвенная адресация",
        "indexed addressing": "индексная адресация",
        "register pair": "регистровая пара",
        "interrupt": "прерывание",
        "maskable interrupt": "маскируемое прерывание",
        "non-maskable interrupt": "немаскируемое прерывание",
        "subroutine": "подпрограмма",
        "conditional jump": "условный переход",
        "unconditional jump": "безусловный переход",
        "bit manipulation": "битовые операции",
        "shift": "сдвиг",
        "rotate": "циклический сдвиг",
        "arithmetic shift": "арифметический сдвиг",
        "logical shift": "логический сдвиг",
        "fetch": "выборка",
        "decode": "декодирование",
        "execute": "выполнение",
        "bus": "шина",
        "data bus": "шина данных",
        "address bus": "шина адреса",
        "control bus": "шина управления",
        "clock cycle": "тактовый цикл",
        "machine cycle": "машинный цикл",
        "memory-mapped I/O": "ввод-вывод с отображением на память",
        "input/output": "ввод-вывод",
        "handshake": "квитирование",
        "polling": "опрос",
        "DMA": "ПДП (прямой доступ к памяти)",
        "latch": "защёлка",
        "buffer": "буфер",
        "binary-coded decimal": "двоично-десятичный код",
        "BCD": "ДДК",
        "most significant bit": "старший бит",
        "least significant bit": "младший бит",
        "signed": "знаковый",
        "unsigned": "беззнаковый",
        "word": "слово",
        "byte": "байт",
        "nibble": "полубайт",
        "chip": "микросхема",
        "shifter": "схема сдвига",
        "hardware": "аппаратное обеспечение",
        "hardware organization": "аппаратная организация",
        "basic concepts": "основные понятия",
        "basic programming techniques": "основные приёмы программирования",
        "addressing techniques": "методы адресации",
        "application examples": "примеры применения",
        "program development": "разработка программ",
        "instruction format": "формат команды",
        "flowchart": "блок-схема",
        "flowcharting": "составление блок-схем",
        "powers of 2": "степени двойки",
        "input/output devices": "устройства ввода-вывода",
        "input/output techniques": "методы ввода-вывода",
        "data structures": "структуры данных",
        "index register": "индексный регистр",
        "flag register": "регистр флагов",
        "general-purpose register": "регистр общего назначения",
        "refresh register": "регистр регенерации",
        "memory": "память",
        "RAM": "ОЗУ",
        "ROM": "ПЗУ",
        "stack": "стек",
        "queue": "очередь",
        "linked list": "связный список",
        "binary tree": "двоичное дерево",
        "lookup table": "таблица поиска",
        "assembler": "ассемблер",
        "assembly language": "язык ассемблера",
        "compiler": "компилятор",
        "debugger": "отладчик",
        "editor": "редактор",
        "loader": "загрузчик",
        "monitor": "монитор",
        "simulator": "симулятор",
        "D.C. and operating characteristics": "характеристики по постоянному току и эксплуатационные параметры",
        "A.C. characteristics": "динамические характеристики (по переменному току)",
        "pin description": "описание выводов",
        "package configuration": "конфигурация корпуса",
        "test load circuit": "схема испытательной нагрузки",
        "test conditions": "условия испытаний",
        "waveforms": "временные диаграммы",
        "24 Pin DIP": "24-выводной корпус DIP",
        "device select logic": "логика выбора устройства",
        "service request flip-flop": "триггер запроса обслуживания",
    },
}


def _glossary_block(target_lang: str) -> str:
    terms = _GLOSSARY.get(target_lang)
    if not terms:
        return ""
    lines = [f"  {eng} → {loc}" for eng, loc in terms.items()]
    return "Glossary (use these terms):\n" + "\n".join(lines) + "\n\n"


def _build_translate_prompt(
    text: str,
    target_lang: str,
    *,
    glossary: Optional[Dict[str, str]] = None,
    protected_terms: Optional[List[str]] = None,
    retry: bool = False,
) -> str:
    extra = ""
    if glossary:
        glines = [f"  {eng} → {loc}" for eng, loc in sorted(glossary.items())]
        extra += "Book glossary:\n" + "\n".join(glines) + "\n\n"
    if protected_terms:
        extra += (
            "Protected technical terms (keep verbatim, do not translate): "
            + ", ".join(protected_terms)
            + "\n\n"
        )
    if retry:
        return (
            f"Translate the academic text below into {target_lang}.\n"
            "Translate the prose, titles, labels, gloss meanings, and free translations. "
            "Preserve example words in their original language, grammatical gloss codes, "
            "register names, processor names, program code, numbers, symbols, and identifiers. "
            "Keep citations identifiable. Render names "
            f"using {target_lang} conventions where appropriate.\n"
            f"Output only the complete {target_lang} translation with the source formatting.\n\n"
            f"{extra}"
            f"Text:\n{text}"
        )
    return (
        f"You are translating a technical book on computers and programming into {target_lang}.\n"
        "Rules:\n"
        "- Keep instruction mnemonics, register and signal names, numbers, hexadecimal "
        "and binary values, labels and program code exactly as written.\n"
        "- Keep processor names (Z80, 8080, 6502, etc.) exactly as written — never transliterate.\n"
        f"- Use the established {target_lang} terminology of the field.\n"
        "- Do not translate proper names (author names, company names).\n"
        f"- Reply in {target_lang} only. Never reply in Chinese or any other language.\n"
        "- Translate everything and add nothing. Output only the translation: "
        "no notes, quotes or explanations.\n\n"
        f"{_glossary_block(target_lang)}"
        f"{extra}"
        f"Text:\n{text}"
    )


def _build_table_latex_prompt(
    latex_text: str,
    target_lang: str,
    *,
    glossary: Optional[Dict[str, str]] = None,
    protected_terms: Optional[List[str]] = None,
) -> str:
    extra = ""
    if glossary:
        glines = [f"  {eng} → {loc}" for eng, loc in sorted(glossary.items())]
        extra += "Book glossary:\n" + "\n".join(glines) + "\n\n"
    if protected_terms:
        extra += (
            "Protected technical terms (keep verbatim): "
            + ", ".join(protected_terms)
            + "\n\n"
        )
    return (
        f"Translate ONLY the English prose, column headers, parameter names, and conditions inside "
        f"this LaTeX table into {target_lang}.\n"
        "Strict rules:\n"
        "- Preserve ALL LaTeX structure and commands verbatim: \\begin{tabular}, \\end{tabular}, "
        "column specs, \\hline, \\multicolumn, &, \\\\, subscripts/superscripts.\n"
        "- Keep numbers, units, signal names, pin numbers, register names, and symbols unchanged.\n"
        f"- Output ONLY the resulting LaTeX table in {target_lang}, no markdown fences or notes.\n\n"
        f"{_glossary_block(target_lang)}"
        f"{extra}"
        f"Text:\n{latex_text}"
    )


def _build_unit_prompt(
    unit: "Unit",
    target_lang: str,
    *,
    glossary: Optional[Dict[str, str]] = None,
    protected_terms: Optional[List[str]] = None,
    retry: bool = False,
) -> str:
    if unit.kind == "table_latex":
        return _build_table_latex_prompt(
            unit.text, target_lang, glossary=glossary, protected_terms=protected_terms
        )
    prompt = _build_translate_prompt(
        unit.text, target_lang, glossary=glossary, protected_terms=protected_terms, retry=retry,
    )
    if unit.kind == "toc" and split_toc_text(unit.text)[1]:
        return ("This contents entry has a title and a description. Translate both. "
                "Keep them as two paragraphs separated by a blank line.\n\n" + prompt)
    return prompt


_BOOK_TERM_RE = re.compile(r"\b[A-Z][A-Z0-9_-]{1,10}\b")
_STOP_ACRONYMS = frozenset({
    "THE", "AND", "FOR", "NOT", "ALL", "ARE", "BUT", "CAN", "HAS", "HIS", "ITS",
    "MAY", "ONE", "OUT", "SEE", "TWO", "USE", "WHO", "WHY", "HOW", "FROM", "THIS",
    "THAT", "WITH", "HAVE", "WILL", "WHEN", "EACH", "INTO", "ONLY", "OVER", "SUCH",
    "THAN", "THEN", "THEY", "VERY", "WERE", "WHAT", "YOUR", "NOTE", "FIG", "TABLE",
    "SECTION", "CHAPTER", "PAGE", "FIGURE", "EXAMPLE", "YES", "NO",
})


def extract_book_glossary(
    doc: KnowledgeDocument, target_lang: str
) -> Tuple[Dict[str, str], List[str]]:
    """Extract per-book glossary mapping and frequent uppercase technical terms."""
    md = getattr(doc, "metadata", None) or {}
    raw_glossary = md.get("translation_glossary")
    explicit: Dict[str, str] = {}
    if isinstance(raw_glossary, dict):
        for k, v in raw_glossary.items():
            ks, vs = str(k).strip(), str(v).strip()
            if ks and vs:
                explicit[ks] = vs

    counts: Counter[str] = Counter()
    for container in getattr(doc, "root_containers", None) or []:
        for kind, node, _ in _walk(container):
            if kind in ("table_latex", "unknown_text"):
                continue
            txt = source_text(kind, node)
            for tok in _BOOK_TERM_RE.findall(txt):
                if tok in _STOP_ACRONYMS or tok.isdigit():
                    continue
                counts[tok] += 1

    protected = [
        tok for tok, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if cnt >= 4 and tok not in explicit
    ][:35]
    return explicit, protected


# ── source text ─────────────────────────────────────────────────────────────

_WS = re.compile(r"\s+")


def join_lines(lines: Iterable[str]) -> str:
    """Printed lines as one text: a word hyphenated at the end of a line is
    whole again ("in-" + "cremented"), everything else joins with a space."""
    out = ""
    for raw in lines:
        line = _WS.sub(" ", raw or "").strip()
        if not line:
            continue
        if not out:
            out = line
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and line[0].islower():
            out = out[:-1] + line
        else:
            out = f"{out} {line}"
    return out


def _line_text(inline: Any) -> str:
    if isinstance(inline, MathInline):
        return f"${inline.latex_code}$" if inline.latex_code else ""
    out = ""
    for span in getattr(inline, "spans", None) or []:
        text = getattr(span, "text", "") or ""
        # Spans split a line where the style changes and carry their own
        # spaces; only two spans that would glue two words together need one.
        if out and text and out[-1].isalnum() and text[0].isalnum():
            out += " "
        out += text
    return out


def source_text(kind: str, node: Any) -> str:
    if kind == "title":
        return join_lines([node.title or ""])
    if kind == "toc":
        return join_lines([node.entry_text or ""])
    if kind == "caption":
        return join_lines([node.caption_text or ""])
    if kind == "footnote":
        return join_lines([node.text or ""])
    if kind == "bibentry":
        return join_lines([node.raw_text or node.title or ""])
    if kind == "table_latex":
        return str((getattr(node, "metadata", None) or {}).get("latex") or "").strip()
    return join_lines(_line_text(i) for i in (node.inlines or []))


def toc_description(node: TocEntryBlock) -> str:
    """Read the descriptions retained by TocAnalyzer in existing snapshots."""
    return join_lines((node.metadata or {}).get("toc_description") or [])


def split_toc_text(text: str) -> Tuple[str, str]:
    parts = re.split(r"\r?\n[ \t]*\r?\n", text.strip(), maxsplit=1)
    return parts[0], parts[1].strip() if len(parts) == 2 else ""


def _walk(node: Any) -> Iterator[Tuple[str, Any, Optional[int]]]:
    """Translatable nodes in reading order, with their source page for audit."""
    if getattr(node, "is_tombstoned", False):
        return  # RFC 0001 §2.4: tombstoned nodes are excluded from output
    page = _page(node)
    if isinstance(node, ContainerUnit):
        # the container that stands for the document has no heading set,
        # and none to translate (its title a file's name as often)
        if node.title and node.semantic_type != DOCUMENT_CONTAINER:
            yield "title", node, page
        for child in node.children:
            yield from _walk(child)
    elif isinstance(node, ParagraphBlock):
        yield "paragraph", node, page
    elif isinstance(node, UnknownBlock):
        yield "unknown_text", node, page
    elif isinstance(node, TocEntryBlock):
        yield "toc", node, page
    elif isinstance(node, CaptionBlock):
        yield "caption", node, page
    elif isinstance(node, FootnoteBlock):
        yield "footnote", node, page
    elif isinstance(node, BibEntryBlock):
        yield "bibentry", node, page
    elif isinstance(node, ListBlock):
        for item in node.items:
            if not getattr(item, "is_tombstoned", False):
                for child in item.content:
                    yield from _walk(child)
    elif isinstance(node, CalloutBlock):
        for child in node.content:
            yield from _walk(child)
    elif isinstance(node, TableBlock):
        md = getattr(node, "metadata", None) or {}
        grid = getattr(node, "grid", None) or []
        recognized = str(md.get("latex") or "").strip()
        if recognized:
            rec_rows = recognized.count("\\\\")
            if not grid or (len(grid) <= 2 and rec_rows >= len(grid) + 2):
                yield "table_latex", node, page
                return
        _SKIP_MNEMONICS = {
            "VCC", "GND", "STB", "CLR", "INT", "CLK", "OUT", "DS1", "DS2", "MD",
            "DI1", "DO1", "TTL", "MOS", "DIP", "RAM", "ROM", "CPU", "MCU",
        }
        for row in grid:
            for cell in row:
                for child in (getattr(cell, "content", None) or []):
                    if isinstance(child, ParagraphBlock) and not getattr(child, "is_tombstoned", False):
                        txt = source_text("table_cell", child).strip()
                        words = re.findall(r"[A-Za-z]{3,}", txt)
                        if any(w.upper() not in _SKIP_MNEMONICS for w in words):
                            # Legacy snapshots have plain cell strings and no
                            # cell geometry. The table still identifies the page.
                            cell_page = next((p for p in (_page(child), _page(cell), page) if p is not None), None)
                            yield "table_cell", child, cell_page


# ── units ───────────────────────────────────────────────────────────────────

@dataclass
class Unit:
    """What goes to the model in one request. `blocks[0]` carries the
    translation; any further block is text the page break cut off it."""
    kind: str
    blocks: List[Any]
    texts: List[str]
    text: str
    page_index: Optional[int] = None
    attempts: int = 0
    failed_models: Set[str] = field(default_factory=set)

    @property
    def head(self) -> Any:
        return self.blocks[0]


def _page(node: Any) -> Optional[int]:
    vl = getattr(node, "visual_layout", None)
    return getattr(vl, "page_or_screen_index", None) if vl else None


_ENDS_SENTENCE = re.compile(r"[.!?:;)\]\"'»”…]$")


def _continues(prev: Unit, nxt: Unit) -> bool:
    """A break cut a sentence: a column's or a page's end the analysis
    marked (metadata["continues"]), or a page break with the paragraph
    before it ending no sentence and the first after it going on in lower
    case."""
    if prev.kind != "paragraph" or nxt.kind != "paragraph":
        return False
    a, b = prev.blocks[-1], nxt.head
    if isinstance(a, TitlePageBlock) or isinstance(b, TitlePageBlock):
        return False
    # a column's or a page's end the analysis found cut it (ParagraphAnalyzer)
    if (getattr(b, "metadata", None) or {}).get("continues") == a.id:
        return True
    pa, pb = _page(a), _page(b)
    if pa is None or pb != pa + 1:
        return False
    return not _ENDS_SENTENCE.search(prev.text) and nxt.text[:1].islower()


# Nothing to translate without a word: a hex dump ("0100 3E 10") or a lone
# instruction ("LD A,(HL)") goes through as it is.
_WORDLIKE = re.compile(r"[^\W\d_]{3,}")


def collect_units(doc: KnowledgeDocument) -> List[Unit]:
    units: List[Unit] = []
    for container in doc.root_containers:
        for kind, node, page in _walk(container):
            text = source_text(kind, node)
            if kind == "toc" and (description := toc_description(node)):
                text = f"{text}\n\n{description}"
            if not _WORDLIKE.search(text) or is_ocr_no_text_response(text):
                continue
            unit = Unit(kind, [node], [text], text, page_index=page)
            if units and _continues(units[-1], unit):
                prev = units[-1]
                prev.blocks.append(node)
                prev.texts.append(text)
                prev.text = join_lines([prev.text, text])
                continue
            units.append(unit)
    return units


# ── segments ────────────────────────────────────────────────────────────────

def _sha(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def _segment(block: Any, target_lang: str) -> Dict[str, Any]:
    from src.assembler.latex_builder import _lookup_translation_segment

    md = getattr(block, "metadata", None) or {}
    return _lookup_translation_segment(md.get("translations") or {}, target_lang) or {}


def _bbox(block: Any) -> Optional[Dict[str, Any]]:
    vl = getattr(block, "visual_layout", None)
    bb = getattr(vl, "bounding_box", None) if vl else None
    if not bb:
        return None
    return {"page_or_screen_index": getattr(vl, "page_or_screen_index", 0),
            "x0": bb.x0, "y0": bb.y0, "x1": bb.x1, "y1": bb.y1}


def _record_translation(
    block: Any, original: str, translated: str, target_lang: str, *,
    prompt: Optional[str] = None, model: Optional[str] = None,
    agent: Optional[str] = None, merged_with: Optional[List[str]] = None,
) -> None:
    """
    Attach a TranslatedSegment to the block without mutating the source
    (RFC 0021 §2.1, §5.1). Records lineage per RFC 0011: source node id, bbox,
    content hashes, and the model configuration that actually answered.
    """
    from src.analyzers.llm_refinement import OLLAMA_MODEL
    from src.benchmark.metrics import compute_technical_drift

    drift = compute_technical_drift(original, translated)
    seg: Dict[str, Any] = {
        "source_node_id": block.id,
        "target_lang": target_lang,
        "source_text": original,
        "target_text": translated,
        "bbox": _bbox(block),
        "lineage": {"input_hash": _sha(original), "output_hash": _sha(translated)},
        "transformation": {
            "agent_type": "llm_translator",
            "agent": agent,
            "model": model or OLLAMA_MODEL,
            "temperature": 0.0,
            "seed": 42,
            "prompt_hash": _sha(prompt if prompt is not None
                                else _build_translate_prompt(original, target_lang)),
        },
        # RFC 0015 §4: drift above the threshold escalates the segment to a
        # human; HITLManager.flag_desynchronized_nodes turns this into a task.
        "drift": {"protected_token_wer": drift, "escalated": drift > DRIFT_WER_THRESHOLD},
    }
    if merged_with:
        seg["merged_with"] = merged_with
    block.metadata = block.metadata or {}
    block.metadata.setdefault("translations", {})[target_lang] = seg


def _record_merged(block: Any, head: Any, original: str, target_lang: str, prompt: str) -> None:
    """A block whose text went out, and came back, inside its head's unit: it
    points there and renders nothing of its own (latex_builder._translated)."""
    block.metadata = block.metadata or {}
    block.metadata.setdefault("translations", {})[target_lang] = {
        "source_node_id": block.id,
        "target_lang": target_lang,
        "source_text": original,
        "target_text": "",
        "merged_into": head.id,
        "bbox": _bbox(block),
        "lineage": {"input_hash": _sha(original)},
        "transformation": {"agent_type": "llm_translator", "prompt_hash": _sha(prompt)},
    }


def _covers_source(unit: Unit, target_lang: str) -> bool:
    """Check whether a stored review or translation covers the current source unit."""
    seg = _segment(unit.head, target_lang)
    if (seg.get("lineage") or {}).get("input_hash") != _sha(unit.text):
        return False
    if _is_reviewed(seg) and seg.get("disposition") in ("source", "scan"):
        return True
    if not seg.get("target_text"):
        return False
    if unit.kind == "toc" and split_toc_text(unit.text)[1]:
        title, description = split_toc_text(seg["target_text"])
        if not title or not description:
            return False
    if unit.kind == "table_latex":
        valid = _reviewed_table_preserves_values if _is_reviewed(seg) else table_translation_preserves_structure
        if not valid(unit.text, seg["target_text"]):
            return False
    return all(_segment(b, target_lang).get("merged_into") == unit.head.id
               for b in unit.blocks[1:])


def is_translated(
    unit: Unit,
    target_lang: str,
    *,
    glossary: Optional[Dict[str, str]] = None,
    protected_terms: Optional[List[str]] = None,
) -> bool:
    """Reuse a cached translation only with the same source and prompt."""
    if not _covers_source(unit, target_lang):
        return False
    segment = _segment(unit.head, target_lang)
    if _is_reviewed(segment):
        return True
    saved_prompt = (segment.get("transformation") or {}).get("prompt_hash")
    prompt = _build_unit_prompt(
        unit, target_lang, glossary=glossary, protected_terms=protected_terms
    )
    if saved_prompt == _sha(prompt):
        return True
    return saved_prompt == _sha(_build_unit_prompt(
        unit, target_lang, glossary=glossary, protected_terms=protected_terms, retry=True,
    ))


def _is_reviewed(segment: Dict[str, Any]) -> bool:
    return (segment.get("transformation") or {}).get("agent_type") == "editorial_review"


def pending_translation_reviews(doc: KnowledgeDocument, target_lang: str) -> List[Dict[str, Any]]:
    """Identify unresolved units by their current source hash for editorial review."""
    return [
        {"node_id": unit.head.id, "kind": unit.kind, "input_hash": _sha(unit.text),
         "page": unit.page_index + 1 if unit.page_index is not None else None,
         "source_text": unit.text}
        for unit in collect_units(doc) if not _covers_source(unit, target_lang)
    ]


def apply_translation_reviews(
    doc: KnowledgeDocument, target_lang: str, reviews: Dict[str, Dict[str, str]],
) -> None:
    """Apply reviewed translations or explicit source retention to missing units."""
    units = {unit.head.id: unit for unit in collect_units(doc)}
    for node_id, review in reviews.items():
        unit = units.get(node_id)
        if unit is None or _sha(unit.text) != review["input_hash"]:
            raise ValueError(f"Review source has changed for {node_id}")
        if _covers_source(unit, target_lang):
            raise ValueError(f"Segment is already resolved for {node_id}")
        choice = review["disposition"]
        if choice == "translation":
            target = review["target_text"].strip()
            if not target or _WS.sub(" ", target) == _WS.sub(" ", unit.text):
                raise ValueError(f"Review requires a translation for {node_id}")
            if unit.kind == "toc" and split_toc_text(unit.text)[1] and not all(split_toc_text(target)):
                raise ValueError(f"Review requires a title and a description for {node_id}")
            if unit.kind == "table_latex" and not _reviewed_table_preserves_values(unit.text, target):
                raise ValueError(f"Review changed table values for {node_id}")
        elif choice == "scan" and not all(_bbox(block) for block in unit.blocks):
            raise ValueError(f"Review has no source crop for {node_id}")
        elif choice not in ("source", "scan"):
            raise ValueError(f"Unknown review disposition for {node_id}")

    reviewer = Target("Editorial review", "", "editorial_review", "review")
    for node_id, review in reviews.items():
        unit = units[node_id]
        choice = review["disposition"]
        if choice == "translation":
            _record_unit(unit, review["target_text"].strip(), target_lang, "", reviewer)
            _segment(unit.head, target_lang)["transformation"]["agent_type"] = "editorial_review"
        else:
            for block, original in zip(unit.blocks, unit.texts):
                text = unit.text if block is unit.head else original
                _record_translation(block, text, "", target_lang, prompt="", model=reviewer.model, agent=reviewer.name)
                segment = _segment(block, target_lang)
                segment["disposition"] = choice
                segment["transformation"]["agent_type"] = "editorial_review"
                segment["drift"] = {"protected_token_wer": 0.0, "escalated": False}


def _record_unit(unit: Unit, translated: str, target_lang: str, prompt: str, target: "Target") -> None:
    _record_translation(unit.head, unit.text, translated, target_lang, prompt=prompt,
                        model=target.model, agent=target.name,
                        merged_with=[b.id for b in unit.blocks[1:]] or None)
    for block, text in zip(unit.blocks[1:], unit.texts[1:]):
        _record_merged(block, unit.head, text, target_lang, prompt)


# ── is it a translation? ────────────────────────────────────────────────────

_CYRILLIC_TARGETS = {"russian", "ru", "русский", "ukrainian", "uk", "belarusian", "be",
                     "bulgarian", "bg", "serbian", "sr"}
_CYRILLIC = re.compile(r"[а-яёіїєґўА-ЯЁІЇЄҐЎ]")
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
# Prose words: mnemonics and register names are shorter than five letters.
_PROSE_WORD = re.compile(r"[^\W\d_]{5,}")
_QUOTES = (('"', '"'), ("«", "»"), ("“", "”"))
_GLOSSED_QUOTE = re.compile(
    r"(?P<gloss>[^‘“«\n]+?)\s*[‘“«](?P<meaning>[^\n]+)[’”»]\s*(?P<citation>\[[^\[\]\n]+\])?"
)
_GLOSS_TAG = re.compile(
    r"[-=](?:[123]\.[a-z]+|abs|acc|dat|neg|fut|past|prog|top|report|direct)(?!\w)", re.I
)


_SELF_CORRECT = re.compile(
    r"^.*?(?:[—–-]\s*нет,?\s*)?(?:исправление|поправка|точнее|правильнее|корректнее)\s*:\s*",
    re.I | re.S,
)

_TRANSLATION_COMMENTARY = re.compile(
    r"^[ \t]*(?:"
    r"правильное действие\s*:\s*(?:вывести|вернуть)\s+только перевод"
    r"|(?:the )?correct action\s*:\s*(?:output|return)\s+only the translation"
    r"|(?:the )?translation of the (?:title|text) provided is(?=\s*:)"
    r")\b",
    re.I | re.M,
)


def _has_translation_commentary(original: str, translated: str) -> bool:
    return (
        _TRANSLATION_COMMENTARY.search(translated) is not None
        and _TRANSLATION_COMMENTARY.search(original) is None
    )


def discard_translation_commentary(doc: KnowledgeDocument) -> None:
    """Discard saved model instructions and unlink the continuations they covered."""
    rejected = set()
    continuations = []
    for node in walk(doc):
        translations = (getattr(node, "metadata", None) or {}).get("translations")
        if not isinstance(translations, dict):
            continue
        for lang, segment in list(translations.items()):
            if not isinstance(segment, dict):
                continue
            head = segment.get("merged_into")
            if head:
                continuations.append((translations, lang, head))
            elif _has_translation_commentary(segment.get("source_text") or "", segment.get("target_text") or ""):
                target = segment["target_text"]
                marker = _TRANSLATION_COMMENTARY.search(target)
                before, after = target[:marker.start()].strip(), target[marker.end():].strip().lstrip(":").strip()
                if before and before == after:
                    segment["target_text"] = before
                    segment.setdefault("lineage", {})["output_hash"] = _sha(before)
                    continue
                del translations[lang]
                rejected.add((node.id, lang))
    for translations, lang, head in continuations:
        if (head, lang) in rejected:
            del translations[lang]


def _cleaned(reply: str, original: str) -> str:
    text = (reply or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.I | re.S).strip()
    text = re.sub(r"<think>.*$", "", text, flags=re.I | re.S).strip()
    text = re.sub(r"^```\w*\s*|\s*```$", "", text).strip()
    text = re.sub(r"^(?:translation|перевод)\s*:\s*", "", text, flags=re.I).strip()
    if len(original) <= 120 and _SELF_CORRECT.search(text) and not _SELF_CORRECT.search(original):
        candidate = _SELF_CORRECT.sub("", text).strip()
        if candidate:
            text = candidate
    for a, b in _QUOTES:
        if len(text) > 2 and text.startswith(a) and text.endswith(b) \
                and not original.lstrip().startswith(a):
            text = text[1:-1].strip()
    return text


_TABLE_HEADER = re.compile(
    r"^\\begin\{tabular\}\s*(?:\[[^\]]*\]\s*)?\{(?:[^{}]|\{[^{}]*\})*\}"
)
_TABLE_END = r"\end{tabular}"
_TABLE_MARKUP = r"\\(?:[A-Za-z@]+|[^\n])|[&{}$%^_]"
_TABLE_FIXED_TOKENS = re.compile(
    _TABLE_MARKUP + r"|[+−-]?\d+(?:[.,]\d+)*(?:[eE][+−-]?\d+)?"
)
_TABLE_MARKUP_RE = re.compile(_TABLE_MARKUP)


def _table_signature(body: str) -> tuple[list[str], list[bool]]:
    tokens = []
    filled_cells = []
    cell_start = 0
    for match in _TABLE_FIXED_TOKENS.finditer(body):
        token = match.group()
        tokens.append(token)
        if token in {r"\\", r"\tabularnewline", "&"}:
            filled_cells.append(bool(_TABLE_MARKUP_RE.sub("", body[cell_start:match.start()]).strip()))
            cell_start = match.end()
    filled_cells.append(bool(_TABLE_MARKUP_RE.sub("", body[cell_start:]).strip()))
    return tokens, filled_cells


def table_translation_preserves_structure(original: str, translated: str) -> bool:
    """Require the same layout and numeric tokens in the same cells."""
    original, translated = original.strip(), translated.strip()
    before, after = _TABLE_HEADER.match(original), _TABLE_HEADER.match(translated)
    if not before or not after or before.group() != after.group():
        return False
    if not original.endswith(_TABLE_END) or not translated.endswith(_TABLE_END):
        return False
    return _table_signature(original[before.end():-len(_TABLE_END)]) == (
        _table_signature(translated[after.end():-len(_TABLE_END)])
    )


_TABLE_LAYOUT = re.compile(
    r"\\(?:begin\{tabular\}\s*(?:\[[^]]*\]\s*)?\{[^{}]*\}"
    r"|multicolumn\s*\{\d+\}\s*\{[^{}]*\}|cline\s*\{\d+\s*-\s*\d+\})"
)
_TABLE_NUMERIC_DATA = re.compile(r"(?:[+−-]|\$[+−-]\$)?\d+(?:[.,]\d+)*(?:[eE][+-]?\d+)?")


def _reviewed_table_preserves_values(original: str, translated: str) -> bool:
    """Allow editorial layout repairs while retaining the sequence of numeric data."""
    return (
        _TABLE_HEADER.match(translated) is not None
        and translated.endswith(_TABLE_END)
        and _TABLE_NUMERIC_DATA.findall(_TABLE_LAYOUT.sub("", original))
        == _TABLE_NUMERIC_DATA.findall(_TABLE_LAYOUT.sub("", translated))
    )


def _translated_glossed_quote(original: str, translated: str, target_lang: str) -> bool:
    """Translate the free meaning of an example while keeping its interlinear data."""
    source = _GLOSSED_QUOTE.fullmatch(original)
    target = _GLOSSED_QUOTE.fullmatch(translated)
    if source is None or target is None:
        return False
    gloss = source["gloss"]
    return (
        len(gloss.split()) <= 12
        and _GLOSS_TAG.search(gloss) is not None
        and gloss == target["gloss"]
        and source["citation"] == target["citation"]
        and _CYRILLIC.search(target["meaning"]) is not None
        and _rejection(source["meaning"], target["meaning"], target_lang, kind="example_meaning") is None
    )


def _rejection(
    original: str, translated: str, target_lang: str, kind: str = "paragraph"
) -> Optional[str]:
    """Why the reply is not a translation of `original`, or None."""
    if not translated or is_ocr_no_text_response(translated):
        return "empty reply"
    if _has_translation_commentary(original, translated):
        return "reply contains translation commentary"
    if _CJK.search(translated) and not _CJK.search(original):
        return "reply in another script"
    if kind == "toc" and split_toc_text(original)[1]:
        source_title, source_description = split_toc_text(original)
        title, description = split_toc_text(translated)
        if not title or not description:
            return "contents title or description is missing"
        return (_rejection(source_title, title, target_lang)
                or _rejection(source_description, description, target_lang))
    if kind == "table_latex":
        if not table_translation_preserves_structure(original, translated):
            return "table structure or numeric values changed"
        if target_lang.strip().lower() in _CYRILLIC_TARGETS:
            stripped = re.sub(r"\\[A-Za-z]+(?:\{[^}]*\})?", " ", original)
            if len(_PROSE_WORD.findall(stripped)) >= 3 and not _CYRILLIC.search(translated):
                return "reply is not in the target language"
        return None
    if target_lang.strip().lower() in _CYRILLIC_TARGETS:
        if sum(map(len, _PROSE_WORD.findall(original))) >= 10:
            words = _PROSE_WORD.findall(translated)
            cyr = sum(len(w) for w in words if _CYRILLIC.search(w))
            if cyr < 0.5 * max(1, sum(map(len, words))):
                if kind != "paragraph" or not _translated_glossed_quote(original, translated, target_lang):
                    return "reply is not in the target language"
    if len(original) >= 40 and not 0.4 <= len(translated) / len(original) <= 3.5:
        return "reply length out of proportion"
    return None


# ── agents ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Target:
    name: str
    host: str
    model: Optional[str]
    kind: str = "ollama"

    @property
    def gpu(self) -> bool:
        return self.kind != "ollama"


def translation_targets(include_fallback: bool = False) -> List[Target]:
    """Workers for every reachable agent declaring the `translate` role.

    When GPU/openai agents are reachable and `include_fallback=False`, only
    those agents are returned (keeping bulk speed high); when `include_fallback=True`
    (rescue pass), reachable local `ollama` agents are appended after them so
    units missed by cloud models can still complete.
    """
    from src.agents.router import (
        _probe_health,
        _probe_ollama,
        _probe_openai,
        _token_for_agent,
        load_agents,
        probe_managed,
    )

    probe_cache: Dict[Tuple[str, str], Tuple[bool, List[str]]] = {}

    def reachable(a: Dict[str, Any]) -> Tuple[bool, List[str]]:
        kind = a.get("kind", "ollama")
        host = a["host"]
        if kind == "managed":
            ok, health = probe_managed(host)
            # Manager reachable is not Runner ready (RFC 0022 §4.1).
            return ok and health.get("runner") == "up", health.get("tasks") or []
        cache_key = (kind, host.rstrip("/"))
        if cache_key in probe_cache:
            return probe_cache[cache_key]
        if kind == "openai":
            res = _probe_openai(host, _token_for_agent(a))
        elif kind == "multimodel":
            res = _probe_health(host)
        elif kind == "ollama":
            res = _probe_ollama(host)
        else:
            res = (False, [])  # OCR-only agents
        probe_cache[cache_key] = res
        return res

    def target(a: Dict[str, Any], models: List[str]) -> Target:
        return Target(a.get("name") or a["host"], a["host"],
                      a.get("active_model") or (models[0] if models else None),
                      a.get("kind", "ollama"))

    def worker_count(a: Dict[str, Any], t: Target) -> int:
        raw = a.get("workers")
        if raw is not None:
            try:
                return max(1, min(8, int(raw)))
            except (TypeError, ValueError):
                pass
        return GPU_WORKERS if t.gpu else 1

    agents = load_agents()
    gpu: List[Target] = []
    edge: List[Target] = []
    for a in agents:
        if "translate" in (a.get("roles") or []):
            ok, models = reachable(a)
            if ok:
                t = target(a, models)
                n = worker_count(a, t)
                if t.gpu:
                    gpu.extend([t] * n)
                else:
                    edge.extend([t] * n)
    if gpu:
        return (gpu + edge) if include_fallback else gpu
    if edge:
        return edge
    out: List[Target] = []
    for a in agents:
        if a.get("kind", "ollama") == "ollama":
            ok, models = reachable({**a, "kind": "ollama"})
            if ok:
                out.append(target(a, models))
    return out


def _call_target(target: Target, prompt: str) -> Optional[str]:
    if target.gpu:
        from src.agents.router import call_infer
        from src.agents.tasks import Priority
        # One attempt: a timed-out generation goes on running on the Runner,
        # and a retry would queue a copy behind it. The job puts the unit back
        # in the queue itself.
        return call_infer(target.host, "translate", prompt=prompt, kind=target.kind,
                          model=target.model, timeout=GPU_TIMEOUT, attempts=1,
                          priority=int(Priority.BULK), max_new_tokens=GPU_MAX_TOKENS)
    # An explicit host goes straight to that ollama and takes no GPU slot.
    return generate_text(prompt, task="translate", host=target.host,
                         model=target.model, timeout=EDGE_TIMEOUT)


# ── the job ─────────────────────────────────────────────────────────────────

@dataclass
class TranslationStats:
    total: int = 0      # units in the document
    cached: int = 0     # translated before this run
    done: int = 0       # translated by this run
    failed: int = 0     # gave up after MAX_ATTEMPTS
    left: int = 0       # not reached: stopped, or every agent gone

    @property
    def processed(self) -> int:
        return self.cached + self.done + self.failed

    def as_dict(self) -> Dict[str, int]:
        return {"total": self.total, "cached": self.cached, "done": self.done,
                "failed": self.failed, "left": self.left}


def translate_document(
    doc: KnowledgeDocument, target_lang: str, targets: List[Target], *,
    lock: Optional[Any] = None,
    on_progress: Optional[Callable[[TranslationStats], None]] = None,
    stop: Optional[threading.Event] = None,
) -> TranslationStats:
    """Translate every unit not translated yet across the multi-model pool.

    Uses model-aware failover so a unit rejected/failed by one model is routed
    to another model in the pool rather than losing pages.
    """
    from src.agents.router import cooldown_remaining

    units = collect_units(doc)
    book_glossary, protected_terms = extract_book_glossary(doc, target_lang)
    todo = [
        u for u in units
        if not is_translated(u, target_lang, glossary=book_glossary, protected_terms=protected_terms)
    ]
    stats = TranslationStats(total=len(units), cached=len(units) - len(todo))
    if not todo:
        return stats
    if not targets:
        raise RuntimeError("no reachable agent for the translate role")

    lock = lock or threading.Lock()
    stop = stop or threading.Event()
    pending: "queue.Queue[Unit]" = queue.Queue()
    for unit in todo:
        pending.put(unit)
    guard = threading.Lock()
    in_flight = [0]

    def _model_key(t: Target) -> str:
        return f"{t.host.rstrip('/')}|{t.model or ''}"

    alive_models: Dict[str, int] = {}
    for t in targets:
        mk = _model_key(t)
        alive_models[mk] = alive_models.get(mk, 0) + 1
    unit_max_attempts = max(MAX_ATTEMPTS, len(alive_models) + 1)

    def take(model_key: str) -> Tuple[Optional[Unit], bool, bool]:
        """Return (unit, finished, deferred)."""
        with guard:
            try:
                unit = pending.get_nowait()
            except queue.Empty:
                return None, in_flight[0] == 0, False
            if model_key in unit.failed_models:
                has_alternative = any(
                    cnt > 0 and mk not in unit.failed_models
                    for mk, cnt in alive_models.items()
                )
                if has_alternative:
                    pending.put(unit)
                    return None, False, True
            in_flight[0] += 1
            return unit, False, False

    def work(target: Target) -> None:
        mkey = _model_key(target)
        missing_replies = 0
        try:
            while not stop.is_set() and missing_replies < RETIRE_AFTER:
                rem = cooldown_remaining(target.host, target.model)
                if rem > 0:
                    stop.wait(min(rem, 15.0))
                    if stop.is_set():
                        return
                unit, finished, deferred = take(mkey)
                if finished:
                    return
                if deferred:
                    stop.wait(0.05)
                    continue
                if unit is None:
                    stop.wait(0.5)
                    continue
                try:
                    prompt = _build_unit_prompt(
                        unit, target_lang, glossary=book_glossary, protected_terms=protected_terms,
                        retry=unit.attempts > 0,
                    )
                    try:
                        reply = _call_target(target, prompt)
                    except Exception:  # one agent's fault must not end the job
                        log.exception("translate: %s raised", target.name)
                        reply = None
                    # A response that fails validation is local to the unit.
                    # It says nothing about the agent's availability.
                    missing_replies = missing_replies + 1 if reply is None else 0
                    translated = _cleaned(reply or "", unit.text)
                    why = _rejection(unit.text, translated, target_lang, kind=unit.kind) if reply else "no reply"
                    if why is None:
                        with lock:
                            _record_unit(unit, translated, target_lang, prompt, target)
                        with guard:
                            stats.done += 1
                    else:
                        unit.attempts += 1
                        unit.failed_models.add(mkey)
                        log.warning("translate: %s (%s), page %s, attempt %d/%d: %s",
                                    target.name, target.model, _page(unit.head),
                                    unit.attempts, unit_max_attempts, why)
                        if unit.attempts < unit_max_attempts:
                            pending.put(unit)
                        else:
                            with guard:
                                stats.failed += 1
                finally:
                    with guard:
                        in_flight[0] -= 1
                if on_progress:
                    try:
                        on_progress(stats)
                    except Exception:
                        log.exception("translate: progress callback failed")
            if missing_replies >= RETIRE_AFTER:
                log.warning("translate: %s (%s) gave no response %d times in a row, leaving the job",
                            target.name, target.model, missing_replies)
        finally:
            with guard:
                alive_models[mkey] = max(0, alive_models.get(mkey, 1) - 1)

    threads = [threading.Thread(target=work, args=(t,), name=f"translate-{t.name}", daemon=True)
               for t in targets]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stats.left = pending.qsize()
    return stats


def translation_completeness(
    doc: KnowledgeDocument, target_lang: str, *, require_current_prompt: bool = False,
) -> Dict[str, Any]:
    """Audit stored coverage, or count reusable units for a new translation run."""
    units = collect_units(doc)
    if require_current_prompt:
        book_glossary, protected_terms = extract_book_glossary(doc, target_lang)

        def covers(unit: Unit) -> bool:
            return is_translated(unit, target_lang, glossary=book_glossary, protected_terms=protected_terms)
    else:
        def covers(unit: Unit) -> bool:
            return _covers_source(unit, target_lang)

    translated_units = 0
    retained_source = 0
    retained_scan = 0
    models: Set[str] = set()
    missing_by_page: Dict[int, int] = {}
    for u in units:
        if covers(u):
            disposition = _segment(u.head, target_lang).get("disposition")
            if disposition == "source":
                retained_source += 1
                continue
            if disposition == "scan":
                retained_scan += 1
                continue
            translated_units += 1
            model = (_segment(u.head, target_lang).get("transformation") or {}).get("model") or ""
            if model:
                models.add(model)
        else:
            pg = u.page_index
            page_num = (pg + 1) if pg is not None else 0
            missing_by_page[page_num] = missing_by_page.get(page_num, 0) + 1
    total = len(units)
    missing = total - translated_units - retained_source - retained_scan
    pct = round(100.0 * translated_units / total, 2) if total else 100.0
    md = getattr(doc, "metadata", None) or {}
    ocr_pages = set(md.get("ocr_missing_pages") or [])
    from src.assembler.diagram_reconstructor import has_diagram_translation
    from src.assembler.latex_builder import _lookup_translation_segment

    diagrams = {"total": 0, "translated": 0, "verified": 0, "localized": 0, "labels_reviewed": 0,
                "labels_translated": 0, "excluded": 0, "pending": 0}
    diagram_missing_pages = set()
    reviewed_source_regions = 0
    for node in walk(doc):
        if getattr(node, "is_tombstoned", False):
            continue
        node_md = getattr(node, "metadata", None) or {}
        if node_md.get("reviewed_source_region"):
            reviewed_source_regions += 1
        pg = _page(node)
        if node_md.get("needs_ocr"):
            if pg is not None:
                ocr_pages.add(pg + 1)
        if isinstance(node, DiagramBlock):
            diagrams["total"] += 1
            labels = _lookup_translation_segment(node_md.get("diagram_label_localizations") or {}, target_lang)
            if labels is not None:
                diagrams["labels_reviewed"] += 1
            if labels and labels.get("labels"):
                diagrams["localized"] += 1
                diagrams["labels_translated"] += len(labels["labels"])
            if has_diagram_translation(node, target_lang):
                diagrams["translated"] += 1
                diagrams["verified"] += int(bool(node_md.get("diagram_verified")))
            elif node_md.get("diagram_not_a_diagram"):
                diagrams["excluded"] += 1
            else:
                diagrams["pending"] += 1
                if pg is not None:
                    diagram_missing_pages.add(pg + 1)
    return {
        "total": total,
        "translated": translated_units,
        "retained_source": retained_source,
        "retained_scan": retained_scan,
        "missing": missing,
        "coverage_pct": pct if not ocr_pages else None,
        "unit_coverage_pct": pct,
        "complete": missing == 0 and not ocr_pages and diagrams["pending"] == 0,
        "missing_pages": sorted({p for p in missing_by_page if p > 0} | ocr_pages | diagram_missing_pages),
        "missing_by_page": {str(k): missing_by_page[k] for k in sorted(missing_by_page)},
        "ocr_missing_pages": sorted(ocr_pages),
        "diagrams": diagrams,
        "diagram_missing_pages": sorted(diagram_missing_pages),
        "reviewed_source_regions": reviewed_source_regions,
        "models_used": sorted(models),
    }


# ── assembly ────────────────────────────────────────────────────────────────

def assemble_book(doc: KnowledgeDocument, target_lang: str, output_path: str,
                  job_id: str) -> Dict[str, Any]:
    """Render the book with the segments it has; a unit without one keeps its
    source text. Returns completeness and coverage stats."""
    audit = translation_completeness(doc, target_lang)
    _generate_pdf(doc, target_lang, output_path, job_id, page_aware=True, models=audit["models_used"])
    return {
        "units": audit["total"],
        "translated": audit["translated"],
        "retained_source": audit["retained_source"],
        "retained_scan": audit["retained_scan"],
        "missing": audit["missing"],
        "coverage_pct": audit["coverage_pct"],
        "unit_coverage_pct": audit["unit_coverage_pct"],
        "complete": audit["complete"],
        "missing_pages": audit["missing_pages"],
        "ocr_missing_pages": audit["ocr_missing_pages"],
        "diagrams": audit["diagrams"],
        "diagram_missing_pages": audit["diagram_missing_pages"],
        "reviewed_source_regions": audit["reviewed_source_regions"],
        "models_used": audit["models_used"],
    }


def _generate_pdf(
    doc: KnowledgeDocument, target_lang: str, output_path: str, job_id: str,
    page_aware: bool = False, models: Optional[List[str]] = None,
) -> None:
    """
    RFC 0012 / 0021: build a XeLaTeX document from the KRM tree and compile it to
    PDF, then emit book.json + kae.lock with output hashes alongside the PDF.
    """
    import json
    import shutil
    from datetime import datetime, timezone

    from src.assembler.latex_builder import build_latex, compile_xelatex

    out_dir = os.path.dirname(output_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(output_path))[0]
    tex_path = os.path.join(out_dir, f"{base}.tex")

    tex_source = build_latex(doc, target_lang, page_aware=page_aware, asset_dir=out_dir)
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_source)

    pdf_path = compile_xelatex(os.path.abspath(tex_path), out_dir)
    if os.path.abspath(pdf_path) != os.path.abspath(output_path):
        shutil.move(pdf_path, output_path)

    # RFC 0012: reproducibility manifest (book.json) + lock with output hashes.
    from src.analyzers.llm_refinement import OLLAMA_MODEL
    from src.artifacts.store import sha256_file as _sha256_file, write_kap_bundle
    from src.assembler.latex_builder import SOURCE_DATE_EPOCH, toolchain_fingerprint

    lock = {
        "lock_version": "1.0",
        "build_id": f"build-{job_id}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_date_epoch": SOURCE_DATE_EPOCH,
        "target_lang": target_lang,
        "input_artifacts": [{"source_uri": doc.source_uri}],
        "analyzers": {"pdf_extractor": "PdfSourceAdapter"},
        "llm_configuration": {
            "provider": "ollama",
            # The models the segments were actually made with.
            "model": models[0] if models and len(models) == 1 else OLLAMA_MODEL,
            "models": models or [],
            "temperature": 0.0,
            "seed": 42,
        },
        "output_hashes": {
            "latex_pdf": f"sha256:{_sha256_file(output_path)}",
        },
        # RFC 0012 §3.3: which TeX actually produced this PDF — the image installs
        # TeX Live unpinned, so a later rebuild can differ and must be detectable.
        "toolchain": {"xelatex": toolchain_fingerprint()},
    }
    lock_path = os.path.join(out_dir, "kae.lock")
    book_path = os.path.join(out_dir, "book.json")
    with open(lock_path, "w", encoding="utf-8") as f:
        json.dump(lock, f, indent=2)
    with open(book_path, "w", encoding="utf-8") as f:
        json.dump({"title": doc.title, "target_lang": target_lang, "source_uri": doc.source_uri}, f, indent=2)

    # RFC 0013: content-addressed .kap bundle of the assembled artifacts, for
    # offline deployment / dedup. One writer (src/artifacts/store) — the bundle
    # was hand-rolled here and had no reader; kae.lock and build metadata stay
    # out of the content address so identical inputs dedup.
    kap_path = write_kap_bundle(
        out_dir,
        members=[
            (output_path, os.path.basename(output_path)),
            (tex_path, os.path.basename(tex_path)),
            (lock_path, "kae.lock"),
            (book_path, "book.json"),
        ],
        extra_manifest={"created_at": lock["created_at"], "job_id": job_id},
        content_exclude=("kae.lock",),
    )
    log.info("Assembled .kap bundle: %s", kap_path)
