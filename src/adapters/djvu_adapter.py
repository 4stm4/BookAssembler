"""DjVuLibre adapter with physical pages and coordinates from the hidden layer."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from src.adapters.base import AdapterCapabilities, BaseSourceAdapter, SourceAdapterParseError
from src.artifacts.store import sha256_file
from src.krm.identity import derive_source_id
from src.krm.models import (ContainerUnit, KnowledgeDocument, NormalizedRect, ProvenanceInfo,
                            StyledTextSpan, TextLineInline, UnknownBlock, VisualLayout)


def djvu_command(*args: str) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                              check=True, timeout=75).stdout.strip()
    except FileNotFoundError as exc:
        raise SourceAdapterParseError("DJVULIBRE_UNAVAILABLE") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise SourceAdapterParseError("DJVU_DECODE_FAILED") from exc


def djvu_page_count(path: Path) -> int:
    count = int(djvu_command("djvused", "-e", "n", str(path)))
    if count <= 0:
        raise SourceAdapterParseError("DJVU_EMPTY_DOCUMENT")
    return count


def djvu_render_pdf(path: Path, index: int, target: Path) -> None:
    djvu_command("ddjvu", "-format=pdf", f"-page={index + 1}", "-size=2400x2400",
                 str(path), str(target))


_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|[()]|[^\s()]+', re.S)
_ESCAPE = re.compile(rb'\\([0-7]{1,3}|.)', re.S)


def _string(token: str) -> str:
    def replace(match: re.Match[bytes]) -> bytes:
        value = match[1]
        if value.isdigit():
            return bytes([int(value, 8)])
        return {b"n": b"\n", b"r": b"\r", b"t": b"\t"}.get(value, value)

    return _ESCAPE.sub(replace, token[1:-1].encode()).decode("utf-8", errors="replace")


def _tree(data: str) -> list:
    stack: list[list] = [[]]
    for token in _TOKEN.findall(data):
        if token == "(":
            if len(stack) > 16:
                raise SourceAdapterParseError("DJVU_TEXT_DEPTH")
            expression: list = []
            stack[-1].append(expression)
            stack.append(expression)
        elif token == ")":
            if len(stack) == 1:
                raise SourceAdapterParseError("DJVU_TEXT_STRUCTURE")
            stack.pop()
        else:
            stack[-1].append(_string(token) if token.startswith('"') else token)
    if len(stack) != 1:
        raise SourceAdapterParseError("DJVU_TEXT_STRUCTURE")
    return stack[0][0] if stack[0] else []


def hidden_blocks(path: Path, index: int, uri: str, parent_id: str) -> list[UnknownBlock]:
    tree = _tree(djvu_command("djvused", "-u", "-e", f"select {index + 1}; print-txt", str(path)))
    if len(tree) < 6 or tree[0] != "page":
        return []
    lx, ly, rx, ry = map(int, tree[1:5])
    if rx <= lx or ry <= ly:
        return []

    def leaves(node: list):
        for child in node[5:]:
            if isinstance(child, list):
                yield from leaves(child)
            elif child.strip():
                yield child.strip()

    def lines(node: list):
        if node[0] in {"line", "word", "char"} or all(isinstance(item, str) for item in node[5:]):
            text = " ".join(leaves(node))
            if text:
                x0, y0, x1, y1 = map(int, node[1:5])
                raw = ((x0 - lx) / (rx - lx), (ry - y1) / (ry - ly),
                       (x1 - lx) / (rx - lx), (ry - y0) / (ry - ly))
                box = [min(1.0, max(0.0, coordinate)) for coordinate in raw]
                if box[0] < box[2] and box[1] < box[3]:
                    yield text, NormalizedRect(*box)
            return
        for child in node[5:]:
            if isinstance(child, list) and len(child) >= 6:
                yield from lines(child)

    result = []
    for ordinal, (text, box) in enumerate(lines(tree)):
        layout = VisualLayout(box, page_or_screen_index=index)
        result.append(UnknownBlock(
            id=derive_source_id("djvu-text", uri, index, box, text, ordinal),
            parent_container_id=parent_id, visual_layout=layout,
            inlines=[TextLineInline(visual_layout=layout, spans=[StyledTextSpan(text=text, visual_layout=layout)])],
            metadata={"extraction_method": "djvu_hidden_text"},
        ))
    return result


class DjvuSourceAdapter(BaseSourceAdapter):
    def __init__(self) -> None:
        super().__init__(AdapterCapabilities(
            adapter_name="djvu", supported_extensions=["djvu", "djv"],
            supported_mimeTypes=["image/vnd.djvu", "image/x-djvu"],
            provides_visual_layout=True, provides_reading_order=False,
        ))

    def parse(self, stream, source_uri: str, options=None) -> KnowledgeDocument:
        with TemporaryDirectory(prefix="kae-djvu-") as directory:
            path = Path(directory) / "source.djvu"
            with path.open("wb") as target:
                shutil.copyfileobj(stream, target)
            count = djvu_page_count(path)
            provenance = ProvenanceInfo(adapter_name="djvu", source_sha256=sha256_file(path))
            root = ContainerUnit(id=derive_source_id("root-container", source_uri, None, None, ""),
                                 level=1)
            for index in range(min(count, (options or {}).get("max_pages", count))):
                root.children.extend(hidden_blocks(path, index, source_uri, root.id))
            return KnowledgeDocument(source_uri=source_uri, source_type="djvu",
                                     provenance_info=provenance, root_containers=[root],
                                     metadata={"page_count": count})
