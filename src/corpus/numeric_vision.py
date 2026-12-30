"""Corroborate numeric cells with a configured local OCR model."""

from html.parser import HTMLParser
import re

import cv2

from src.agents import call_infer
from src.corpus.local_ocr import read_crop


class _Rows(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.row = None
        self.cell = None
        self.table = False
        self.invalid = False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.invalid |= self.table or bool(self.rows)
            self.table = True
        elif tag == "tr" and self.table:
            self.invalid |= self.row is not None
            self.row = []
        elif tag in {"td", "th"} and self.row is not None:
            self.invalid |= self.cell is not None or any(
                key in {"rowspan", "colspan"} and value != "1" for key, value in attrs)
            self.cell = []
        elif self.cell is not None and tag in {"sup", "sub"}:
            self.cell.append("^{" if tag == "sup" else "_{")
        elif self.cell is not None and tag == "br":
            self.cell.append("\n")

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in {"sup", "sub"} and self.cell is not None:
            self.cell.append("}")
        elif tag in {"td", "th"} and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.invalid |= self.cell is not None
            self.rows.append(self.row)
            self.row = None
            self.cell = None
        elif tag == "table":
            self.invalid |= self.row is not None
            self.table = False


def _numeric_rows(text, headers, *, labelled, minimum=.6):
    if not text or len(text) > 10000:
        return None
    parser = _Rows()
    parser.feed(text)
    parser.close()
    length = len(headers) + int(labelled)
    if parser.invalid or parser.table or len(parser.rows) != 2 or any(len(row) != length for row in parser.rows):
        return None
    first = parser.rows[0][int(labelled):]
    if sum(bool(value) for value in headers) < minimum * len(headers):
        return None
    if any(not actual.isdecimal() or (expected and expected != actual)
           for expected, actual in zip(headers, first, strict=True)):
        return None
    if minimum < .6 and (len(first) < 2 or any(int(b) != int(a) + 1 for a, b in zip(first, first[1:]))):
        return None
    return parser.rows


_MARKS = str.maketrans("–—-º⁄", "−−−°/")
_ALLOWED = re.compile(r"[+−]?(?:[0-9]{1,4}(?:[.,/][0-9]{1,4})?|[0-9]{0,4}½)°?(?:[¹²³⁴⁵⁶⁷⁸⁹]\))?")
_RAISED = str.maketrans("123456789", "¹²³⁴⁵⁶⁷⁸⁹")
_NOTE_SUFFIX = re.compile(r"[¹²³⁴⁵⁶⁷⁸⁹]\)$")


def _readings(text, *, mixed=False, prior=""):
    """Keep ambiguous flattened fractions as alternatives until visually corroborated."""
    if not text or len(text) > 80:
        return set()
    text = text.strip().strip("$").replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "").strip()
    if "\n" in text or "\r" in text:
        return set()
    text = re.sub(r"\\(?:mathrm|text)\s*\{\s*([0-9]+)\s*}", r"\1", text).translate(_MARKS)
    text = re.sub(r"<sup>([0-9°]+\)?)</sup>", r"^{\1}", text, flags=re.I)
    text = re.sub(r"<sub>([0-9]+)</sub>", r"_{\1}", text, flags=re.I)
    text = re.sub(r"(?<=\d)\s+1\s*/\s*2", "½", text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"(?:\^\{(?:\\circ|0|o|°)\}|\^(?:\\circ|0|o|°)|⁰)$", "°", text)
    text = re.sub(r"\^\{([1-9])(\))?\}(\))?$", lambda m: m[1].translate(_RAISED) + ")"
                  if m[2] or m[3] else m[0], text)
    # A numeral 1 in a small raised fraction can be transcribed as a
    # prime. Use it only to confirm an independently read mixed half.
    prefix = re.fullmatch(r"([+−]?[0-9]+)½°?", prior)
    if mixed and prefix:
        stem = re.escape(prefix[1])
        text = re.sub(rf"^{stem}(?:\^\{{\\prime\}}|['′])/(?:_\{{?2\}}?|2)(?=°?$)",
                      prefix[1] + "½", text)
    text = re.sub(r"\\(?:d?frac)\{1\}\{2\}|(?:\^\{?1\}?|¹)/(?:_\{?2\}?|₂|2)|_\{?2\}?\^\{?1\}?",
                  "½", text)
    text = re.sub(r"^([+−]?)1/2(°?)$", r"\1½\2", text)
    if not _ALLOWED.fullmatch(text):
        return set()
    variants = {text}
    if match := re.fullmatch(r"([+−]?)([0-9]{1,4})1/2(°?)", text):
        half = f"{match[1]}{match[2]}½{match[3]}"
        return {half} if mixed else variants | {half}
    if mixed and prefix and text == prefix[1] + "/2°":
        return {prior.rstrip("°") + "°"}
    return variants


def _submit(provider, tile, prompt, limit):
    if not tile.size:
        return None
    ok, buffer = cv2.imencode(".png", tile)
    if not ok:
        return None
    return call_infer(provider.url, "ocr", buffer.tobytes(), prompt, kind="ollama", model=provider.model,
                      timeout=180, max_new_tokens=limit)


def _cell_view(gray, box, *, tight):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    margin = max(2, round((.095 if tight else .055) * w))
    top, bottom = (round(.40 * h), round(.85 * h)) if tight else (round(.21 * h), round(.91 * h))
    tile = gray[y0 + top:y0 + bottom, x0 + margin:x1 - margin]
    if not tile.size:
        return tile
    tile = cv2.normalize(tile, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.copyMakeBorder(tile, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)


def _note_view(gray, box):
    tile = _label_view(gray, box)
    return cv2.copyMakeBorder(tile, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)


def _view_of_columns(gray, boxes, start, end):
    columns = [box for row in boxes for box in row[start:end]]
    x0 = min(box[0] for box in columns)
    x1 = max(box[2] for box in columns)
    y0 = min(box[1] for box in columns)
    y1 = max(box[3] for box in columns)
    return gray[y0:y1, x0:x1]


def _agreement(*observations):
    candidates = set().union(*observations)
    counts = {text: sum(text in seen for seen in observations) for text in candidates}
    high = max(counts.values(), default=0)
    best = [text for text, count in counts.items() if count == high]
    return best[0] if high >= 2 and len(best) == 1 else None


def _label(text):
    text = (text or "").strip(" -–—|")
    text = re.sub(r"(?<=[А-Яа-яЁё])-\s+(?=[а-яё])", "", text)
    text = re.sub(r"\s+", " ", text).rstrip(" .·")
    if re.fullmatch(r"[А-Яа-яЁё. ()\-]{4,80}", text) and re.search(r"[А-Яа-яЁё]{3}", text):
        return text
    return ""


def _label_view(gray, box):
    x0, y0, x1, y1 = box
    dx, dy = max(2, round(.02 * (x1 - x0))), max(2, round(.09 * (y1 - y0)))
    return gray[y0 + dy:y1 - dy, x0 + dx:x1 - dx]


def reread_numeric_cells(gray, boxes, values, provider, *, mixed_cells=(), weak_grid=False):
    """Reread a measured grid, checking both printed column identifiers and independent crops."""
    head, body = values
    if not 6 <= len(head) <= 18:
        return {"status": "skipped"}
    unavailable = False

    def request(tile, prompt, limit):
        nonlocal unavailable
        answer = _submit(provider, tile, prompt, limit)
        unavailable |= answer is None
        return answer

    text = request(_view_of_columns(gray, boxes, 0, len(head)), "Table Recognition:", 430)
    rows = _numeric_rows(text, head[1:], labelled=True, minimum=.33 if weak_grid else .6)
    if rows is None:
        return {"status": "unavailable" if text is None else "unmatched_grid"}
    updated = []
    header_updates = []
    compact_views = {}

    def compact(index):
        start = 1 + ((index - 1) // 4) * 4
        end = min(len(head), start + 4)
        if start not in compact_views:
            text = request(_view_of_columns(gray, boxes, start, end), "Table Recognition:", 200)
            compact_views[start] = _numeric_rows(text, head[start:end], labelled=False, minimum=.33)
        part = compact_views[start]
        return (part[0][index - start], part[1][index - start]) if part else (None, None)

    for index, proposal in enumerate(rows[1][1:], start=1):
        args = {"mixed": index in mixed_cells, "prior": body[index]}
        supported = _readings(proposal, **args)
        known_note = _NOTE_SUFFIX.search(body[index])
        if known_note:
            supported = {reading for reading in supported if _NOTE_SUFFIX.search(reading)}
        note_hint = not body[index] and bool(re.search(r"\d[^\n]{0,16}(?:\)|\^\{[1-9]\})$", proposal))
        if ((not supported and not note_hint) or body[index] in supported) and head[index]:
            continue
        number, cell = compact(index)
        if not head[index]:
            expected = rows[0][index]
            confirmed = number == expected
            if number is None:
                tile = _label_view(gray, boxes[0][index])
                native, confidence = read_crop(tile, mode=8, language="eng", whitelist="0123456789")
                confirmed = native == expected and confidence >= 58
                if not confirmed:
                    confirmed = _readings(request(tile, "Text Recognition:", 18)) == {expected}
            if confirmed:
                head[index] = expected
                header_updates.append(index)
        if (not supported and not note_hint) or body[index] in supported:
            continue
        neighboring = _readings(cell, **args)
        if known_note or note_hint:
            neighboring = {reading for reading in neighboring if _NOTE_SUFFIX.search(reading)}
            supported = {reading for reading in supported if _NOTE_SUFFIX.search(reading)}
        value = _agreement(supported, neighboring)
        if not value:
            tight = _note_view(gray, boxes[1][index]) if note_hint else _cell_view(gray, boxes[1][index], tight=True)
            wide = _cell_view(gray, boxes[1][index], tight=False)
            first = _readings(request(tight, "Formula Recognition:", 45), **args)
            second = _readings(request(wide, "Text Recognition:", 45), **args)
            value = _agreement(supported, neighboring, first, second)
        if value and (known_note or note_hint) and not _NOTE_SUFFIX.search(value):
            continue
        if not value:
            continue
        if value != body[index]:
            body[index] = value
            updated.append(index)
    for index, row in enumerate(values):
        proposed = _label(rows[index][0])
        current = _label(row[0])
        if proposed and proposed != current and (current or weak_grid):
            independent = _label(request(_label_view(gray, boxes[index][0]), "Text Recognition:", 50))
            if proposed == independent:
                row[0] = proposed + ("." if row[0].endswith(".") else "")
    audit = {"status": "unavailable" if unavailable else "received", "columns": updated}
    if header_updates:
        audit["header_columns"] = header_updates
    return audit
