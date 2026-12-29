"""Read captioned rules on OCR pages before the text classifiers run."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from statistics import median
import re

import cv2
import numpy as np

from src.analyzers.access import positioned_text
from src.analyzers.table.boxes import BoxCell, BoxGrid, _table_from_box_grid
from src.corpus.local_ocr import read_crop as _read_crop
from src.krm.identity import derive_composite_id
from src.krm.models import ContainerUnit, NormalizedRect, UnknownBlock, VisualLayout
from src.krm.traversal import walk


_CAPTION = re.compile(r"(?:таблица\s+\d+[а-я]?|продолжение(?:\s+таблицы\s+\d+)?)\s*\.?$", re.I)
_ENTRY = re.compile(r"[+−–—-]|[×хx]|[+−–—-]?\d+(?:[,.]\d+)?", re.I)
_RULE_DEBRIS = {"|", "||"}
_CYRILLIC_WORD = re.compile(r"[а-яё]{3,}", re.I)
_DAMAGED_DECIMAL = re.compile(r"\d[0-9,.!/|]{1,9}$")
_DECIMAL = re.compile(r"\d+[,.]\d+$")
_DAMAGED_EQUATION = re.compile(r"a\s*[sS]\s*(?:\d+\s*)?h$")
_EQUATION = re.compile(r"a\s*=\s*(?:\d+h?|h)$")
_NOTE = re.compile(r"^примечани[ея](?:\s*[:.]|$)", re.I)
_SECTION = re.compile(r"^\s*\d+(?:\.\d+)+\.?\s")
_ROW_MARKER = re.compile(r"(?:[IiІlVvХX]{1,4}|[Ии]|[Ww][IiІl]?|1)\.?")


@dataclass(frozen=True)
class Rule:
    at: int
    first: int
    last: int


def _clusters(values, reach):
    result = []
    for value in sorted(values):
        if result and value - result[-1][-1] <= reach:
            result[-1].append(value)
        else:
            result.append([value])
    return result


def _hough(ink, length, gap):
    lines = cv2.HoughLinesP(ink, 1, np.pi / 720, threshold=max(16, round(.72 * length)),
                            minLineLength=length, maxLineGap=gap)
    return [] if lines is None else lines.reshape(-1, 4).tolist()


def _rules(ink, length, gap):
    """Horizontal segments with continuous ink, so text baselines do not count."""
    found = []
    for x0, y0, x1, y1 in _hough(ink, length, gap):
        width = x1 - x0
        if width < length or abs(y1 - y0) > .045 * width:
            continue
        path = ink[np.rint(np.linspace(y0, y1, width + 1)).astype(int), np.arange(x0, x1 + 1)]
        breaks = np.flatnonzero(np.diff(np.r_[0, path, 0]))
        longest = max(breaks[1::2] - breaks[::2], default=0)
        if path.mean() >= .79 and longest >= .32 * width:
            found.append(Rule(round((y0 + y1) / 2), x0, x1))
    return found


def _coverage(rules, first, last):
    end = first
    covered = 0
    for rule in sorted(rules, key=lambda rule: rule.first):
        start, stop = max(end, rule.first), min(last, rule.last)
        if stop > start:
            covered += stop - start
            end = stop
    return covered / (last - first) if last > first else 0


def _body_rails(ink, x0, x1, bottom):
    """Supplement Hough segments with sustained ink in the table body."""
    width = ink.shape[1]
    start = round(.56 * bottom)
    body = ink[start:bottom]
    grown = cv2.dilate(body, np.ones((1, max(3, round(.010 * width)) | 1), np.uint8))
    candidates = []
    for x in np.flatnonzero(grown.mean(axis=0) >= .79):
        if not x0 + .024 * width < x < x1 - .018 * width:
            continue
        edges = np.flatnonzero(np.diff(np.r_[0, grown[:, x], 0]))
        if max(edges[1::2] - edges[::2], default=0) >= .30 * len(body):
            candidates.append(int(x))
    rules = {}
    for cluster in _clusters(candidates, round(.012 * width)):
        x = max(cluster, key=lambda col: body[:, col].mean())
        if body[:, x].mean() < .53:
            continue
        edges = np.flatnonzero(np.diff(np.r_[0, grown[:, x], 0]))
        rules[x] = [Rule(x, start + int(a), start + int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 4]
    return rules


def _horizontal_rules(ink, x0, x1, bottom, page_height):
    """Find broken rules even where no exact straight stroke survives."""
    width = x1 - x0
    minimum = max(24, round(.17 * ink.shape[1]))
    slanted = _rules(ink[:bottom + 1], minimum, ink.shape[1] // 30)
    strip = cv2.dilate(ink[:bottom + 1, x0:x1], np.ones((max(3, round(.007 * page_height)) | 1, 1), np.uint8))
    broken = {}
    for y, row in enumerate(strip):
        edges = np.flatnonzero(np.diff(np.r_[0, row, 0]))
        if not len(edges):
            continue
        spans = list(zip(edges[::2], edges[1::2]))
        first, last = max(spans, key=lambda span: span[1] - span[0])
        covered = row.mean()
        if last - first < minimum or (covered < .61 and last - first < .31 * width):
            continue
        if covered >= .72 and spans[0][0] < .10 * width and spans[-1][1] > .90 * width:
            broken[y] = [Rule(y, x0, x1)]
        else:
            broken[y] = [Rule(y, x0 + a, x0 + b) for a, b in spans if b - a >= minimum]
    for cluster in _clusters(broken, max(2, round(.009 * page_height))):
        strongest = max(cluster, key=lambda y: (sum(rule.last - rule.first for rule in broken[y]),
                                                ink[y, x0:x1].sum()))
        slanted.extend(broken[strongest])
    return slanted


def _grid_axes(ink, caption, stop):
    height, width = ink.shape
    start = max(0, round(caption.y1 * height) - 2)
    top_lines = _hough(ink[start:min(stop, start + round(.047 * height))], round(.53 * width), width // 32)
    top = max((line for line in top_lines if abs(line[3] - line[1]) < .031 * width),
              key=lambda line: line[2] - line[0], default=None)
    if top is None:
        return None
    x0, y0, x1, y1 = top
    angle = np.degrees(np.arctan2(y1 - y0, x1 - x0))
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    straight = cv2.warpAffine(ink, transform, (width, height), flags=cv2.INTER_NEAREST)
    left_pt = transform @ [x0, start + y0, 1]
    right_pt = transform @ [x1, start + y1, 1]
    top_y = round((left_pt[1] + right_pt[1]) / 2)
    x0 = max(0, min(width - 1, round(left_pt[0])))
    x1 = max(x0 + 1, min(width - 1, round(right_pt[0])))
    if not 0 <= top_y < stop:
        return None

    area = straight[top_y:stop]
    rails = _rules(area.T, max(18, round(.043 * height)), width // 38)
    rail_groups = _clusters([rule.at for rule in rails], max(2, round(.012 * width)))
    tracks = [(round(median(group)), [rule for rule in rails if group[0] <= rule.at <= group[-1]])
              for group in rail_groups]
    ends = _clusters([max(rule.last for rule in group) for _, group in tracks], max(3, round(.019 * height)))
    common = max(ends, key=len, default=[])
    if len(common) < 2:
        return None
    bottom = round(median(common))
    columns = {
        x: group for x, group in tracks
        if x0 + .025 * width < x < x1 - .019 * width
        and abs(max(r.last for r in group) - bottom) <= .034 * height
        and _coverage(group, 0, bottom) >= .27
    }
    if len(columns) < 2 or bottom < .065 * height:
        return None
    for x, segments in _body_rails(area, x0, x1, bottom).items():
        if not any(abs(x - known) <= .018 * width for known in columns):
            columns[x] = segments

    horizontal = _horizontal_rules(area, x0, x1, bottom, height)
    long_rules = [rule for rule in horizontal if rule.last - rule.first >= .42 * width]
    x0 = min([x0, *(rule.first for rule in long_rules)])
    x1 = max([x1, *(rule.last for rule in long_rules)])
    bands = {}
    for group in _clusters([r.at for r in horizontal], max(2, round(.008 * height))):
        y = round(median(group))
        if .018 * height < y < bottom - .012 * height:
            joined = [rule for rule in horizontal if group[0] <= rule.at <= group[-1]]
            if _coverage(joined, x0, x1) >= .26:
                bands[y + top_y] = joined
    return straight, transform, top_y, [x0, *sorted(columns), x1], bottom + top_y, columns, bands


def _word_centre(word, shape, transform):
    height, width = shape
    x0, y0, x1, y1 = word["bbox"]
    return tuple(transform @ [(x0 + x1) * width / 2, (y0 + y1) * height / 2, 1])


def _body_rules(words, xs, printed, height):
    """Infer rows only in bands with multiple aligned numeric lines."""
    rows = []
    for entry in sorted(words, key=lambda word: word[2]):
        if rows and entry[2] - rows[-1][0][2] <= .008 * height:
            rows[-1].append(entry)
        else:
            rows.append([entry])
    numeric = []
    for row in rows:
        columns = {bisect_right(xs, x) for w, x, _ in row if _ENTRY.fullmatch(w["text"])}
        if len(columns) >= 3:
            numeric.append(median(y for _, _, y in row))
    virtual = set()
    for lo, hi in zip(printed, printed[1:]):
        dense = [y for y in numeric if lo < y < hi]
        if len(dense) >= 3:
            virtual.update(round((a + b) / 2) for a, b in zip(dense, dense[1:])
                           if .008 * height <= b - a <= .039 * height)
    return virtual


def _labelled_rules(words, xs, printed, height):
    """Separate a faint header rule and prose rows labelled in a narrow column."""
    if len(xs) < 4 or len(printed) < 3 or xs[1] - xs[0] > .18 * (xs[-1] - xs[0]):
        return set(), set()
    header_y = printed[1]
    markers = []
    for word, x, y in sorted(words, key=lambda item: item[2]):
        if not (xs[0] <= x < xs[1] and y > header_y and _ROW_MARKER.fullmatch(word["text"])):
            continue
        nearby = [(other, ox) for other, ox, oy in words if abs(oy - y) <= .011 * height]
        if (any(other is not word and xs[0] <= ox < xs[1] for other, ox in nearby)
                or sum(xs[1] <= ox < xs[2] and bool(_CYRILLIC_WORD.search(other["text"]))
                       for other, ox in nearby) < 2):
            continue
        if not markers or y - markers[-1][1] > .045 * height:
            markers.append((word, y))
    if not markers or not .004 * height <= markers[0][1] - header_y <= .060 * height:
        return set(), set()
    rules = {header_y}
    for word, y in markers[1:]:
        box = word["bbox"]
        boundary = round(y - .66 * (box[3] - box[1]) * height)
        nearest = min(printed, key=lambda rail: abs(rail - boundary))
        rules.add(nearest if abs(nearest - boundary) <= .010 * height else boundary)
    return rules, {id(word) for word, _ in markers}


def _cells(xs, ys, top, columns, bands, virtual, ink):
    """Join adjacent atoms along missing rules, retaining actual cell spans."""
    nr, nc = len(ys) - 1, len(xs) - 1
    used = set()
    reach = max(2, round(.008 * ink.shape[1]))
    vertical_ink = cv2.dilate(ink, np.ones((1, 2 * reach + 1), np.uint8))

    def vertical(row, col):
        x = xs[col]
        stroke = vertical_ink[ys[row]:ys[row + 1], x]
        return (_coverage(columns.get(x, []), ys[row] - top, ys[row + 1] - top) >= .49
                or (x in columns and stroke.size >= 8 and stroke.mean() >= .70))

    def horizontal(row, col):
        return _coverage(bands.get(ys[row], []), xs[col], xs[col + 1]) >= .53

    for r in range(nr):
        for c in range(nc):
            if (r, c) in used:
                continue
            right = c + 1
            while right < nc and (r, right) not in used and not vertical(r, right):
                right += 1
            bottom = r + 1
            while (bottom < nr and ys[bottom] not in virtual
                   and not any(horizontal(bottom, j) or (bottom, j) in used for j in range(c, right))
                   and not any(vertical(bottom, j) for j in range(c + 1, right))
                   and (c == 0 or vertical(bottom, c)) and (right == nc or vertical(bottom, right))):
                bottom += 1
            used.update((i, j) for i in range(r, bottom) for j in range(c, right))
            yield BoxCell(r, c, bottom - r, right - c, (xs[c], ys[r], xs[right], ys[bottom]), None,
                          (r == 0 or any(horizontal(r, j) for j in range(c, right)),
                           any(vertical(i, right) for i in range(r, bottom)),
                           any(horizontal(bottom, j) for j in range(c, right)),
                           any(vertical(i, c) for i in range(r, bottom))))


def _source_box(rect, inverse, shape):
    x0, y0, x1, y1 = rect
    height, width = shape
    corners = np.array([inverse @ [x, y, 1] for x in (x0, x1) for y in (y0, y1)])
    lower = np.clip(corners.min(axis=0) / (width, height), 0, 1)
    upper = np.clip(corners.max(axis=0) / (width, height), 0, 1)
    return NormalizedRect(*lower, *upper)


def _positioned_cell_text(entries, height):
    """Preserve physical reading order within a multi-line cell."""
    lines = []
    for entry in sorted(entries, key=lambda item: item[2]):
        if lines and entry[2] - lines[-1][0][2] <= .007 * height:
            lines[-1].append(entry)
        else:
            lines.append([entry])
    return [positioned_text([word for word, _, _ in sorted(line, key=lambda item: item[1])]) for line in lines]


def _roman_strokes(gray) -> str | None:
    """Distinguish II and III from an OCR ligature using separate upright ink strokes."""
    if not gray.size or min(gray.shape) < 5:
        return None
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    components = sorted((x, y, w, h) for x, y, w, h, area in stats[1:]
                        if area >= 4 and h >= .38 * gray.shape[0])
    if len(components) not in (2, 3):
        return None
    reference = median(h for _, _, _, h in components)
    if (any(not .14 * h <= w <= .59 * h or abs(h - reference) > .23 * reference
            for _, _, w, h in components)
            or max(y + h for _, y, _, h in components) - min(y + h for _, y, _, h in components) > .23 * reference
            or any(not 0 < bx - ax - aw <= .8 * reference for (ax, _, aw, _), (bx, _, _, _) in zip(components, components[1:]))):
        return None
    for x, y, w, h in components:
        crop = ink[y:y + h, x:x + w]
        if not crop.mean(axis=0).max() >= .77:
            return None
    return "I" * len(components)


def _serif_i(gray) -> bool:
    if not gray.size or min(gray.shape) < 5:
        return False
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    if len(stats) < 2:
        return False
    x, y, w, h, area = max(stats[1:], key=lambda component: component[4])
    if h < 7 or w < 3 or not .20 * h <= w <= .60 * h or sum(stats[1:, 4]) - area > .19 * area:
        return False
    glyph = ink[y:y + h, x:x + w]
    edge = max(1, round(h * .22))
    top, foot = glyph[:edge].any(axis=0), glyph[-edge:].any(axis=0)
    stem = glyph[edge:-edge].mean(axis=0) >= .80
    return bool(top.mean() >= .85 and foot.mean() >= .85 and .25 <= stem.mean() <= .78
                and stem[(w - 1) // 2:w // 2 + 1].any())


def _word_crop(word, gray, transform):
    height, width = gray.shape
    x0, y0, x1, y1 = word["bbox"]
    corners = np.array([transform @ [x * width, y * height, 1] for x in (x0, x1) for y in (y0, y1)])
    a, b = np.maximum(0, np.floor(corners.min(axis=0)).astype(int) - 2)
    c, d = np.ceil(corners.max(axis=0)).astype(int) + 2
    return gray[b:d, a:c]


def _read_row_marker(word, gray, transform):
    if word["text"] in {"1.", "l."}:
        return "I" if _serif_i(_word_crop(word, gray, transform)) else None
    if word["text"] not in {"И", "и", "Wi", "WI", "wi"}:
        return None
    return _roman_strokes(_word_crop(word, gray, transform))


def _read_cell(text, box, straight):
    x0, y0, x1, y1 = box.rect
    if min(x1 - x0, y1 - y0) <= 8:
        return text, None
    if y1 - y0 >= 1.65 * (x1 - x0) and len(_CYRILLIC_WORD.findall(text)) < 2:
        crop = straight[y0 + 3:y1 - 3, x0 + 3:x1 - 3]
        for rotation in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            result, score = _read_crop(cv2.rotate(crop, rotation), mode=6, language="rus")
            if score >= 65 and len(_CYRILLIC_WORD.findall(result)) >= 2:
                return result.strip(" |"), "rotated_header"
    elif _DAMAGED_DECIMAL.fullmatch(text) and not _DECIMAL.fullmatch(text) and any(c in text for c in ",./!"):
        crop = straight[y0 + 2:y1 - 2, x0 + 3:x1 - 3]
        result, score = _read_crop(crop, mode=7, language="eng", whitelist="0123456789,.")
        if score >= 78 and _DECIMAL.fullmatch(result):
            return result, "isolated_decimal"
    elif _DAMAGED_EQUATION.fullmatch(text):
        crop = straight[y0 + 2:y1 - 2, x0 + 3:x1 - 3]
        result, score = _read_crop(crop, mode=7, language="eng", whitelist="a=h0123456789")
        if score >= 76 and _EQUATION.fullmatch(result):
            return result, "isolated_equation"
    return text, None


def _confirm_word_equation(word, gray, transform):
    crop = _word_crop(word, gray, transform)
    first, score = _read_crop(crop, mode=7, language="eng", whitelist="a=h0123456789")
    if not _EQUATION.fullmatch(first) or score < 62:
        return None
    second, score2 = _read_crop(crop, mode=10, language="eng", whitelist="a=h0123456789")
    if first == second and (score + score2) / 2 >= 74:
        return first
    return None


def is_scan_table_caption(text: str) -> bool:
    return bool(_CAPTION.fullmatch(text.strip()))


def _mark_table_notes(blocks, bottom):
    """Keep a note below a measured grid in the text flow."""
    following = sorted(((line.visual_layout.bounding_box, block, " ".join(span.text for span in line.spans).strip())
                        for block in blocks if not block.is_tombstoned for line in block.inlines
                        if line.visual_layout and line.visual_layout.bounding_box
                        and line.visual_layout.bounding_box.y0 >= bottom - .004), key=lambda entry: entry[0].y0)
    if not following:
        return
    box, _, text = following[0]
    if box.y0 - bottom > .047 or not _NOTE.match(text):
        return
    last = box.y1
    for box, block, text in following:
        if box.y0 - last > .044 or _SECTION.match(text) or is_scan_table_caption(text):
            break
        block.metadata["scan_table_note"] = True
        last = box.y1


def recover_captioned_tables(doc, gray, page_size):
    """Recover grids below printed captions; leave unmatched OCR lines intact."""
    ink = (gray < 165).astype(np.uint8)
    height, width = ink.shape
    for container in [node for node in walk(doc) if isinstance(node, ContainerUnit) and not node.is_tombstoned]:
        blocks = [node for node in container.children if isinstance(node, UnknownBlock) and not node.is_tombstoned]
        captions = sorted((inline.visual_layout.bounding_box for block in blocks for inline in block.inlines
                           if inline.visual_layout and inline.visual_layout.bounding_box and is_scan_table_caption(
                               " ".join(span.text for span in inline.spans))), key=lambda box: box.y1)
        for index, caption in enumerate(captions):
            stop = round(captions[index + 1].y0 * height) if index + 1 < len(captions) else height
            axes = _grid_axes(ink, caption, stop)
            if axes is None:
                continue
            ink_aligned, transform, top, xs, bottom, columns, bands = axes
            line_words = {}
            covered = []
            for block in blocks:
                if block.is_tombstoned:
                    continue
                for line in block.inlines:
                    words = (line.metadata or {}).get("source_words") or []
                    placed = [(w, *_word_centre(w, gray.shape, transform)) for w in words]
                    if placed and all(xs[0] - 3 <= x <= xs[-1] + 3 and top < y < bottom for _, x, y in placed):
                        line_words[id(line)] = placed
                if any(id(line) in line_words for line in block.inlines):
                    covered.append(block)
            positioned = [entry for entries in line_words.values() for entry in entries]
            if len(positioned) < 12:
                continue
            printed = [top, *sorted(bands), bottom]
            virtual = _body_rules(positioned, xs, printed, height)
            labelled, markers = _labelled_rules(positioned, xs, printed, height)
            virtual.update(labelled)
            ys = sorted(set(printed) | virtual)
            cells = list(_cells(xs, ys, top, columns, bands, virtual, ink_aligned))
            if len(cells) < 4:
                continue
            grid = BoxGrid(xs, ys, cells)
            table = _table_from_box_grid(grid, 0, width, height)
            inverse = cv2.invertAffineTransform(transform)
            table.visual_layout.bounding_box = _source_box((xs[0], top, xs[-1], bottom), inverse, gray.shape)
            table.metadata.update(page_pt=list(page_size), extraction_method="scan_ruled_table")
            by_slot = {(box.row, box.col): box for box in cells}
            straight = cv2.warpAffine(gray, transform, (width, height), borderValue=255)
            for row in table.grid:
                for cell in row:
                    box = by_slot[cell.metadata["grid_row"], cell.metadata["grid_col"]]
                    x0, y0, x1, y1 = box.rect
                    entries = [(w, x, y) for w, x, y in positioned if x0 <= min(xs[-1] - .01, max(xs[0], x)) < x1
                               and y0 <= y < y1 and not (w["text"] in _RULE_DEBRIS and any(
                                   abs(x - rail) <= .009 * width and _coverage(segments, y - top - 4, y - top + 4) >= .65
                                   for rail, segments in columns.items()))]
                    cell.visual_layout.bounding_box = _source_box(box.rect, inverse, gray.shape)
                    if markers:
                        cell_lines = _positioned_cell_text(entries, height)
                        original = " ".join(cell_lines)
                        if len(cell_lines) > 1:
                            cell.metadata["ocr_lines"] = cell_lines
                    else:
                        original = positioned_text([word for word, _, _ in entries])
                    text, reread = _read_cell(original, box, straight)
                    if len(entries) == 1 and reread is None:
                        word = entries[0][0]
                        if id(word) in markers and (roman := _read_row_marker(word, straight, transform)):
                            text, reread = roman, "isolated_roman_label"
                        elif _DAMAGED_EQUATION.fullmatch(original) and (equation := _confirm_word_equation(
                                word, straight, transform)):
                            text, reread = equation, "isolated_word_equation"
                    cell.content[0].inlines[0].spans[0].text = text
                    if reread:
                        cell.metadata["ocr_reread"] = {"method": reread, "original_text": original}
            table.id = derive_composite_id("scan-ruled-table", *(b.id for b in covered), str(index))
            table.parent_container_id = container.id
            table.provenance_info = covered[0].provenance_info
            at = next(i for i, block in enumerate(container.children) if block is covered[0])
            container.children.insert(at, table)
            for block in covered:
                rest = [line for line in block.inlines if id(line) not in line_words]
                if not rest:
                    block.is_tombstoned = True
                    block.metadata["tombstone_reason"] = "merged_into_scan_ruled_table"
                else:
                    boxes = [line.visual_layout.bounding_box for line in rest if line.visual_layout]
                    block.inlines = rest
                    if boxes:
                        rect = NormalizedRect(min(b.x0 for b in boxes), min(b.y0 for b in boxes),
                                              max(b.x1 for b in boxes), max(b.y1 for b in boxes))
                        block.visual_layout = VisualLayout(rect, page_or_screen_index=0)
            _mark_table_notes(blocks, table.visual_layout.bounding_box.y1)
