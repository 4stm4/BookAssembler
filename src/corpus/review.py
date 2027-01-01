"""Schema and shared mutations for corpus review decisions."""

import re
from dataclasses import dataclass
from statistics import median
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

from src.analyzers.access import positioned_text
from src.corpus.math_layout import exercise_text
from src.corpus.inventory import digest
from src.corpus.line_wrap import render_inline_wraps
from src.corpus.storage import Conflict, Store
from src.corpus.text import nfc, normalize_block

Critical = Literal["numbers", "formula", "orthography", "negation", "layout"]
Reviewer = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
Sha = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
PageKey = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}:(0|[1-9][0-9]{0,8})$")]
Text = Annotated[str, StringConstraints(max_length=50000)]
Note = Annotated[str, StringConstraints(max_length=500)]
_PRINTED_SECTION = re.compile(r"^§\s*\d+[.)]?\s+")
BlockRole = Literal["prose", "heading", "caption", "formula", "table", "code", "exercise", "problem",
                    "answer", "solution", "rule", "definition", "theorem", "proof", "example", "remark"]


def valid_box(bbox):
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < x1 <= 1_000_000 and 0 <= y0 < y1 <= 1_000_000):
        raise ValueError("Expected a nonempty box in millionths of the page")
    return bbox


Box = Annotated[tuple[int, int, int, int], AfterValidator(valid_box)]


class ReviewDecision(BaseModel):
    unit_id: str
    action: Literal["accept", "correct", "exclude"]
    reason: Note = Field(min_length=1)
    text: Text | None = None
    confirmed_against_image: bool
    task: dict[str, Any] | None = None
    role: BlockRole | None = None
    bbox: Box | None = None

    @property
    def edits_structure(self) -> bool:
        return self.role is not None or self.bbox is not None


class ReviewRequest(ReviewDecision):
    expected_revision: int
    reviewer: Reviewer


class GoldRequest(BaseModel):
    unit_id: str
    expected_revision: int
    text: Text
    reviewer: Reviewer
    critical_kind: Critical | None = None
    critical_exact: bool = False


class PageReviewRequest(BaseModel):
    expected_revision: int
    disposition: Literal["blank", "visual_only"]
    reviewer: Reviewer
    reason: Note = Field(min_length=1)
    confirmed_against_image: Literal[True]


class MissingDecision(BaseModel):
    source_sha256: Sha
    page_index: int = Field(ge=0)
    bbox: Box
    text: Text
    critical_kind: Critical | None = None
    confirmed_against_image: Literal[True]


class MissingRequest(MissingDecision):
    expected_revision: int
    reviewer: Reviewer


class WorksheetPage(BaseModel):
    disposition: Literal["", "blank", "visual_only", "has_text", "uncertain"]
    note: Note = ""


class WorksheetGold(BaseModel):
    page_id: PageKey
    text: Text
    category: Critical | Literal["", None] = None
    confirmed: Literal[True]


class Worksheet(BaseModel):
    """Accept the original offline review form and additional structured decisions."""

    model_config = ConfigDict(extra="forbid")
    run_id: str
    source_revision: int = Field(ge=0)
    reviewer: Reviewer
    maps: dict[PageKey, WorksheetPage] = Field(default_factory=dict, max_length=200)
    gold: dict[Sha, WorksheetGold] = Field(default_factory=dict, max_length=2000)
    page_notes: dict[PageKey, Note] = Field(default_factory=dict, max_length=200)
    reviews: list[ReviewDecision] = Field(default_factory=list, max_length=2000)
    missing: list[MissingDecision] = Field(default_factory=list, max_length=2000)
    regions: list[MissingDecision] = Field(default_factory=list, max_length=2000)
    request_id: str | None = Field(default=None, min_length=1, max_length=120)


def page_key(value: str) -> tuple[str, int]:
    sha, index = value.split(":")
    return sha, int(index)


def validate_review(body: ReviewDecision) -> None:
    if body.edits_structure and body.action != "correct":
        raise ValueError("STRUCTURE_REQUIRES_CORRECTION")
    if not body.confirmed_against_image and body.action != "exclude":
        raise ValueError("IMAGE_CONFIRMATION_REQUIRED")
    if body.action == "correct" and not (body.text or "").strip() and (body.text is not None or not body.edits_structure):
        raise ValueError("CORRECTION_TEXT_REQUIRED")
    if not body.reason.strip():
        raise ValueError("REVIEW_REASON_REQUIRED")
    if body.task:
        required = {"ru_norm_v1": {"input", "surfaces"}, "qa_v1": {"question", "answer", "answer_span"},
                    "correction_v1": {"input", "operation"}}
        profile = body.task.get("profile")
        if not isinstance(profile, str) or profile not in required or not required[profile] <= body.task.keys():
            raise ValueError("INVALID_PROFILE_ANNOTATION")
        if profile == "ru_norm_v1":
            surfaces = body.task["surfaces"]
            if (
                not isinstance(body.task["input"], str)
                or not isinstance(surfaces, list) or not surfaces
                or not all(isinstance(s, str) and s for s in surfaces)
            ):
                raise ValueError("INVALID_PROFILE_ANNOTATION")
        elif profile == "qa_v1":
            span = body.task["answer_span"]
            if (
                not isinstance(body.task["question"], str)
                or not isinstance(body.task["answer"], str)
                or not isinstance(span, list) or len(span) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in span)
                or not (0 <= span[0] < span[1])
            ):
                raise ValueError("INVALID_PROFILE_ANNOTATION")
        elif profile == "correction_v1":
            if not isinstance(body.task["input"], str) or not isinstance(body.task["operation"], str):
                raise ValueError("INVALID_PROFILE_ANNOTATION")


def same_reviewer(record: dict, reviewer: dict) -> bool:
    if record.get("reviewer_id") and reviewer.get("reviewer_id"):
        return record["reviewer_id"] == reviewer["reviewer_id"]
    return record.get("reviewer", "").strip().casefold() == reviewer["reviewer"].strip().casefold()


def apply_unit_review(unit, page, run, body: ReviewDecision, reviewer: dict) -> None:
    ref = unit["refs"][0]
    original_box = ref["bbox"]
    bbox = list(body.bbox) if body.bbox is not None else original_box
    role = body.role or unit["role"]
    if body.action != "exclude" and (bbox is None
                                    or page["status"] == "failed" or unit["reason"] == "FIGURE_REQUIRED"):
        raise Conflict("SOURCE_REQUIRES_REPROCESSING")
    if unit.get("gold") and same_reviewer(unit["gold"], reviewer):
        raise Conflict("GOLD_REVIEWER_NOT_INDEPENDENT")
    for anchor in page.get("regional_gold", []):
        region = anchor["refs"][0]["bbox"]
        if same_reviewer(anchor["gold"], reviewer) and any(
                box and intersection(box, region) for box in (original_box, bbox)):
            raise Conflict("GOLD_REVIEWER_NOT_INDEPENDENT")
    updated = nfc(body.text) if body.action == "correct" and body.text is not None else unit["text"]
    if body.action != "exclude" and (not updated.strip() or "\ufffd" in updated or "\x00" in updated):
        raise Conflict("DAMAGED_TEXT")
    transform = {"rule": body.action, "from": unit["text"], "to": updated,
                 **reviewer, "reason": body.reason, "revision": run["revision"] + 1}
    if role != unit["role"]:
        transform.update(role_from=unit["role"], role_to=role)
        unit["role"] = role
        if role != "table":
            unit.pop("table", None)
    if bbox != original_box:
        transform.update(bbox_from=original_box, bbox_to=bbox)
        ref["bbox"] = bbox
        # The OCR line positions and cell grid describe the old region.
        unit["line_geometry"] = []
        unit.pop("table", None)
    if bbox != original_box or updated != unit["text"]:
        unit.pop("footnote_marker", None)
    unit["transforms"].append(transform)
    unit["text"] = updated
    ref["output_span"] = [0, len(updated)]
    unit["reason"] = "REVIEW_EXCLUDED" if body.action == "exclude" else None
    unit["review_state"] = "excluded" if body.action == "exclude" else "image_verified"
    unit["review_revision"] = run["revision"] + 1
    if not body.edits_structure or body.task is not None or updated != transform["from"]:
        unit["task"] = body.task
    unit["unit_id"] = digest(["kae.corpus.unit.v1", unit["refs"], unit["krm_text"], updated,
                              unit["role"], unit["review_revision"]])


def require_assessment_page(run, sha, index):
    if not any(item["sha256"] == sha and index in item["assessment_pages"] for item in run["config"]["selection"]):
        raise Conflict("OUTSIDE_FROZEN_ASSESSMENT")


def apply_gold(unit, page, run, gold: dict, expected_page=None):
    ref = unit["refs"][0]
    address = (ref["source_sha256"], ref["page_index"])
    if expected_page is not None and expected_page != address:
        raise Conflict("GOLD_PAGE_MISMATCH")
    require_assessment_page(run, *address)
    if ref.get("bbox") and any(intersection(ref["bbox"], anchor["refs"][0]["bbox"])
                               for anchor in page.get("regional_gold", [])):
        raise Conflict("REGION_OVERLAPS_GOLD")
    if any(same_reviewer(transform, gold) for transform in unit["transforms"]):
        raise Conflict("GOLD_REVIEWER_NOT_INDEPENDENT")
    unit["gold"] = gold


def build_gold(text, critical_kind, critical_exact, reviewer):
    if critical_kind and not text.strip():
        raise ValueError("CRITICAL_GOLD_TEXT_REQUIRED")
    if "\x00" in text or "\ufffd" in text:
        raise ValueError("DAMAGED_GOLD_TEXT")
    return {"text": nfc(text), "critical_kind": critical_kind, "critical_exact": critical_exact, **reviewer}


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def same_region(a, b):
    return intersection(a, b) * 2 > min(area(a), area(b))


def _covers_unit(region, box):
    return (intersection(region, box) * 5 >= area(box) * 3 > 0
            and min(region[2], box[2]) - max(region[0], box[0]) >= .9 * (box[2] - box[0]))


def _covers_numbered_display(region, box, number):
    return (number is not None and 2 * region[1] <= number[1] + number[3] < 2 * region[3]
            and 2 * region[0] <= number[0] + number[2] < 2 * region[2]
            and min(region[2], box[2]) - max(region[0], box[0]) >= .95 * (box[2] - box[0])
            and intersection(region, box) * 2 >= area(box) > 0)


def has_regional_gold(page, box):
    return bool(box and any(_covers_unit(anchor["refs"][0]["bbox"], box)
                           for anchor in page.get("regional_gold", ())))


def recovered_missing_gold(page):
    """A successful re-extraction can satisfy an existing independent region."""
    resolved = {}
    remaining = []
    for entry in page.get("missing_gold", []):
        candidates = [unit for unit in page["units"] if not unit["reason"]
                      and unit["unit_id"] not in resolved and unit["refs"][0].get("bbox")
                      and same_region(entry["bbox"], unit["refs"][0]["bbox"])
                      and nfc(unit["text"]).strip() == entry["gold"]["text"].strip()
                      and (not unit.get("gold") or unit["gold"]["text"].strip() == entry["gold"]["text"].strip())
                      and not any(same_reviewer(edit, entry["gold"]) for edit in unit["transforms"])]
        if len(candidates) == 1:
            resolved[candidates[0]["unit_id"]] = entry["gold"]
        else:
            remaining.append(entry)
    return resolved, remaining


@dataclass(frozen=True)
class _RegionLine:
    ordinal: int
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    ends_clause: bool


def _right_edge_word(line, following, selected, region):
    words = line["source_words"]
    if len(selected) < 2 or selected[-1] is not words[-2]:
        return None
    tail = words[-1]
    if not tail["text"].strip(".,;:!?)]»").isalpha():
        return None
    left, top, right, bottom = (value * 1_000_000 for value in tail["bbox"])
    edge = region[2]
    height = bottom - top
    previous_end = selected[-1]["bbox"][2] * 1_000_000
    if height <= 0 or right <= left or left - previous_end > height:
        return None
    if left < edge < right and 4 * (edge - left) >= right - left:
        if 2 * (min(bottom, region[3]) - max(top, region[1])) >= height:
            return tail
    if not (left >= edge and previous_end > edge and right - left <= 1.75 * height
            and following and selected[0] is words[0]):
        return None
    # A bracketed aside can continue on a short second line. A narrow
    # right margin on its first line may cut through the last two words.
    # Both ends of the aside must be present before completing the tail.
    start = words[0]["bbox"][0] * 1_000_000
    next_box = [v * 1_000_000 for v in following["bbox"]]
    if (words[0]["text"].startswith("(") and ")" not in line["text"]
            and following["text"].rstrip(" .,!?").endswith(")")
            and abs(next_box[0] - start) <= height and top < next_box[1] <= bottom + 2 * height
            and intersection(next_box, region) >= .8 * area(next_box) and edge - start >= .88 * (right - start)):
        return tail
    return None


def _positioned_region_lines(unit: dict, region: list[int]) -> list[_RegionLine] | None:
    """Read the physical portion of a word-positioned OCR block in a region."""
    lines = unit.get("line_geometry", [])
    if (not any(line.get("source_words") for line in lines)
            or any(t.get("rule") == "correct" and t.get("from") != t.get("to") for t in unit["transforms"])):
        return None
    out = []
    for ordinal, line in enumerate(lines):
        positioned = line.get("source_words", [])
        if not positioned:
            box = [round(value * 1_000_000) for value in line.get("bbox", [])]
            if len(box) != 4 or intersection(box, region) * 10 < area(box) * 9:
                continue
            positioned = [{"text": line["text"], "bbox": line["bbox"]}]
        words = []
        for word in positioned:
            left = round(word["bbox"][0] * 1_000_000)
            right = round(word["bbox"][2] * 1_000_000)
            if (2 * region[0] <= left + right < 2 * region[2]
                    and 2 * (region[2] - region[0]) >= right - left):
                words.append(word)
        if words:
            # Decide where this line starts using only its words inside
            # the horizontal crop. On a sloping scan a short region near
            # either end can sit above or below the rest of the line.
            upper = median((3 * w["bbox"][1] + w["bbox"][3]) / 4 for w in words) * 1_000_000
            if not region[1] <= upper < region[3]:
                continue
            if unit.get("role") == "prose" and line.get("source_words") and not line.get("exercise_layout"):
                following = lines[ordinal + 1] if ordinal + 1 < len(lines) else None
                if tail := _right_edge_word(line, following, words, region):
                    words.append(tail)
            end = words[-1]["text"].rstrip("»”\"')]")
            out.append(_RegionLine(
                ordinal,
                positioned_text(words),
                min(word["bbox"][0] for word in words) * 1_000_000,
                median(word["bbox"][1] for word in words) * 1_000_000,
                max(word["bbox"][2] for word in words) * 1_000_000,
                median(word["bbox"][3] for word in words) * 1_000_000,
                words[-1] is positioned[-1] and end.endswith((".", ";", "?", "!", "…")),
            ))
    return out


def _neighboring_bottom_line(line: _RegionLine, previous: _RegionLine | None,
                             region: list[int], other_regions: list, *, starts_cut_block: bool) -> bool:
    height = line.y1 - line.y0
    adjacent_clause = bool(previous and previous.ends_clause
                           and region[1] <= previous.y0 < line.y0
                           and previous.y1 - .35 * height <= line.y0 <= previous.y1 + height
                           and max(line.x0, previous.x0) < min(line.x1, previous.x1))
    if (starts_cut_block and adjacent_clause and line.x0 >= previous.x0 + height
            and region[3] <= line.y1 + height / 4):
        return True
    if region[3] >= line.y1 - height / 4:
        return False
    # A line whose middle lies beyond the cut can start the next region.
    # Keep it shared when both regions cover its body.
    if region[3] <= line.y0 + height / 2 and _contained_line(
        [line.x0, line.y0, line.x1, line.y1], other_regions
    ):
        return True
    # A clipped continuation may belong to the current region. When a
    # complete line already ends a clause, the clipped start below it is
    # weaker evidence. Check adjacency even across OCR block boundaries.
    return adjacent_clause


def _contained_line(line, regions):
    surface = area(line)
    return surface > 0 and any(region and intersection(line, region) >= .9 * surface for region in regions)


def _wrapped_tail_outside_region(unit, region, other_regions):
    lines = unit.get("line_geometry", [])
    if len(lines) < 2 or not any(item.get("rule") == "ocr_inline_wrap" and item["line"] == len(lines) - 2
                                for item in unit["transforms"]):
        return False
    tail = [round(value * 1_000_000) for value in lines[-1]["bbox"]]
    return region[3] <= (tail[1] + tail[3]) / 2 and _contained_line(tail, other_regions)


def _closer_line_region(line: _RegionLine, region: list[int], other_regions: list) -> bool:
    """Resolve overlapping display-line regions by their vertical centres."""
    height = line.y1 - line.y0
    if height <= 0 or region[3] - region[1] > 3 * height:
        return False
    center = line.y0 + height / 2
    distance = abs((region[1] + region[3]) / 2 - center)
    for box in other_regions:
        if (not box or box[3] - box[1] > 3 * height or not box[1] <= center < box[3]
                or min(box[2], line.x1) - max(box[0], line.x0) < .85 * (line.x1 - line.x0)):
            continue
        if distance - abs((box[1] + box[3]) / 2 - center) >= .3 * height:
            return True
    return False


def _preceding_section_tail(line: _RegionLine, nxt: _RegionLine, top: int) -> bool:
    """A clipped sentence ending can sit just above a run-in section heading."""
    return (line.y0 < top < line.y1 and line.ends_clause and bool(_PRINTED_SECTION.match(nxt.text))
            and 0 <= nxt.y0 - line.y1 <= nxt.y1 - nxt.y0
            and max(line.x0, nxt.x0) < min(line.x1, nxt.x1))


def _positioned_table_region(grid, region):
    lines = []
    for row in grid:
        cells = []
        for cell in row:
            if not (box := cell.get("bbox")) or not (box[0] < box[2] and box[1] < box[3]):
                continue
            # A thin horizontal reference may cover the glyphs while
            # excluding the cell's padding and both of its printed rules.
            text = cell["text"].strip()
            if printed := cell.get("positioned_label_lines"):
                chosen = [item["text"] for item in printed if _table_label_line_in_region(item["bbox"], region)]
                if chosen:
                    cells.append(text if len(chosen) == len(printed) else " ".join(chosen))
                continue
            if not text or not 2 * region[1] <= box[1] + box[3] < 2 * region[3]:
                continue
            overlap = min(box[2], region[2]) - max(box[0], region[0])
            numeric = not any(char.isalpha() for char in text)
            if (numeric and 2 * region[0] <= box[0] + box[2] < 2 * region[2]
                    or overlap >= .9 * (box[2] - box[0])):
                cells.append(text)
        if cells:
            lines.append(" ".join(cells))
    return "\n".join(lines)


def _table_label_line_in_region(box, region):
    overlap = min(box[2], region[2]) - max(box[0], region[0])
    return (2 * region[1] <= box[1] + box[3] < 2 * region[3]
            and overlap >= .9 * (box[2] - box[0]))


def _footnote_marker_in_region(row, region):
    marker = row.get("footnote_marker")
    if marker is None:
        return None
    box = marker["bbox"]
    if (region[2] - region[0] <= 3 * (box[2] - box[0])
            and region[3] - region[1] <= 3 * (box[3] - box[1])
            and intersection(region, box) > .5 * area(box)):
        return marker["text"]
    return None


def _preserved_pdf_reading(page, region):
    """Use source lines only where no assembled block supplied a reading."""
    lines = []
    edited = [unit["refs"][0]["bbox"] for unit in page["units"] if unit["refs"][0].get("bbox") and any(
        edit.get("rule") in {"correct", "exclude"} for edit in unit["transforms"])]
    for line in page.get("pdf_assessment_lines", ()):
        box = line["bbox"]
        if not (2 * region[0] <= box[0] + box[2] < 2 * region[2]
                and 2 * region[1] <= box[1] + box[3] < 2 * region[3]
                and intersection(region, box) * 5 >= 2 * area(box) > 0):
            continue
        if not any(same_region(box, changed) for changed in edited):
            lines.append(line)
    native = [line["bbox"] for line in lines if line["method"] == "pdf_text_layer"]
    lines = [line for line in lines if line["method"] == "pdf_text_layer"
             or not any(same_region(line["bbox"], box) for box in native)]

    def center(line):
        box = line["bbox"]
        return (box[1] + box[3]) / 2

    rows = []
    for line in sorted(lines, key=center):
        if rows:
            first, box = rows[-1][0], line["bbox"]
            first_box = first["bbox"]
            if center(line) - center(first) <= .35 * min(box[3] - box[1], first_box[3] - first_box[1]):
                rows[-1].append(line)
                continue
        rows.append([line])
    text = "\n".join(
        ("\n" if all(line["method"] == "figure_ocr" for line in row) else " ").join(
            line["text"] for line in sorted(row, key=lambda item: item["bbox"][0]))
        for row in rows
    )
    return text, sorted({line["method"] for line in lines})


def _single_native_row(rows, refs):
    if not all(row.get("role") in {"prose", "caption"} and ref.get("extraction_method") == "pdf_text_layer"
               for row, ref in zip(rows, refs, strict=True)):
        return False
    boxes = [ref["bbox"] for ref in refs]
    top = max(box[1] for box in boxes)
    bottom = min(box[3] for box in boxes)
    tight = bottom - top >= .65 * min(box[3] - box[1] for box in boxes)
    return tight and (rows[0]["role"] == "caption" or all(first[2] <= second[0]
                                                        for first, second in zip(boxes, boxes[1:])))


def native_diagram_assessment(unit):
    """Measure an independently assessed figure's labels without exporting the figure as prose."""
    if unit["reason"] == "VISUAL_ONLY" and (text := unit.get("diagram_label_text")):
        return {**unit, "text": text, "source_text": text, "reason": None}
    return unit


def reprocessed_evidence(page):
    """Compare independent scan regions with the current extraction."""
    anchors = [*page.get("reprocessed_gold", ()), *page.get("regional_gold", ())]
    by_id = {row["unit_id"]: row for row in page["units"]}
    occupied = [row["refs"][0]["bbox"] for row in page["units"] if row.get("gold")]
    occupied.extend(entry["bbox"] for entry in page.get("missing_gold", []))
    for anchor in anchors:
        region = anchor["refs"][0].get("bbox")
        regional = anchor.get("regional_reference", False)
        other_regions = occupied + [row["refs"][0].get("bbox") for row in anchors if row is not anchor]
        candidates, figure_dependent, native_diagrams = [], [], []
        previous_line = None
        if region:
            for row in page["units"]:
                ref = row["refs"][0]
                box = ref.get("bbox")
                if not box or row.get("gold"):
                    continue
                if any(same_reviewer(edit, anchor["gold"]) for edit in row["transforms"]):
                    continue
                if row["reason"] == "VISUAL_ONLY":
                    if intersection(region, box) >= .88 * area(box):
                        if reading := row.get("diagram_label_text"):
                            candidates.append((row["unit_id"], reading, reading))
                            native_diagrams.append(row["unit_id"])
                        elif reading := row.get("figure_ocr"):
                            candidates.append((row["unit_id"], reading, reading))
                    continue
                if row["reason"] not in {None, "FIGURE_REQUIRED"} or not row["text"].strip():
                    continue
                if ref.get("extraction_method") == "scan_footnote_ocr":
                    overlap = intersection(region, box)
                    if overlap > .5 * area(box) and not any(
                        other and intersection(other, box) > overlap for other in other_regions
                    ):
                        candidates.append((row["unit_id"], row["text"], row["source_text"]))
                    elif marker := _footnote_marker_in_region(row, region):
                        candidates.append((row["unit_id"], marker, marker))
                    continue
                matches = figure_dependent if row["reason"] == "FIGURE_REQUIRED" else candidates
                grid = row.get("table") if row.get("role") == "table" else None
                # Ink-tight reference frames can be shorter than the font's
                # bounding boxes. Keep complete tables in their tabular form.
                if regional and intersection(region, box) * 10 >= area(box) * 9 and not any(
                    other and intersection(other, box) * 2 > area(box) for other in other_regions
                ):
                    matches.append((row["unit_id"], row["text"], row["source_text"]))
                    continue
                if grid and any(cell.get("bbox") for line in grid for cell in line):
                    if text := _positioned_table_region(grid, region):
                        matches.append((row["unit_id"], text, text))
                    continue
                # Preserve the normal rendered block when an assessment
                # region contains it. Word positions are needed when a
                # small rectangle cuts into a larger OCR paragraph.
                exercise = any(line.get("exercise_layout") for line in row.get("line_geometry", []))
                by_word = (row["refs"][0].get("extraction_method") != "tesseract"
                           or intersection(region, box) * 10 < area(box) * 9
                           or _wrapped_tail_outside_region(row, region, other_regions)
                           or (exercise and (box[0] < region[0] - 4_000 or box[2] > region[2] + 4_000))
                           or any(other and intersection(other, box) * 2 > area(box) for other in other_regions))
                lines = _positioned_region_lines(row, region) if by_word else None
                if lines is not None:
                    if len(lines) > 1 and _preceding_section_tail(lines[0], lines[1], region[1]):
                        lines = lines[1:]
                    texts = []
                    for index, line in enumerate(lines):
                        starts_cut_block = (index == 0 and box[3] - region[3] >= line.y1 - line.y0)
                        if (_neighboring_bottom_line(line, previous_line, region, other_regions,
                                                      starts_cut_block=starts_cut_block)
                                or (exercise and _closer_line_region(line, region, other_regions))):
                            continue
                        texts.append((line.ordinal, line.text))
                        if matches is candidates:
                            previous_line = line
                    if texts:
                        raw = "\n".join(text for _, text in texts)
                        rendered = render_inline_wraps(texts, row["transforms"])
                        problem_wrap = row.get("role") == "problem" and any(
                            t.get("rule") == "ocr_inline_wrap" for t in row["transforms"])
                        part = exercise_text(rendered) if exercise else normalize_block(
                            "\n".join(rendered), soft_lines=problem_wrap or row.get("role") in {"prose", "definition", "theorem", "proof",
                                                              "example", "remark", "rule", "answer", "solution"})
                        matches.append((row["unit_id"], part, raw))
                    continue
                if intersection(region, box) * 10 < area(box) * 9 and not (
                    regional and (_covers_unit(region, box)
                                  or _covers_numbered_display(region, box, row.get("formula_number_bbox")))
                ):
                    continue
                if any(other and intersection(other, box) * 2 > area(box) for other in other_regions):
                    continue
                matches.append((row["unit_id"], row["text"], row["source_text"]))
                if matches is candidates and (positioned := _positioned_region_lines(row, region)):
                    previous_line = positioned[-1]
        reason = None if candidates else "FIGURE_REQUIRED" if figure_dependent else "OCR_MISSING_REGION"
        evidence = candidates or figure_dependent
        native_reference = anchor["refs"][0].get("extraction_method") == "pdf_text_layer"
        if (regional or native_reference) and region and not evidence:
            text, methods = _preserved_pdf_reading(page, region)
            if text:
                yield {**anchor, "reason": None, "text": text, "source_text": text,
                       "reprocessed_unit_ids": [], "source_methods": methods}
                continue
        separator = "\n"
        if region and len(candidates) > 1:
            rows = [by_id[unit_id] for unit_id, _, _ in evidence]
            refs = [row["refs"][0] for row in rows]
            if regional and _single_native_row(rows, refs):
                separator = " "
            elif (refs[0]["bbox"][1] < region[1] and refs[-1]["bbox"][3] > region[3]
                    and all(row.get("role") == "prose" and ref.get("extraction_method") == "tesseract"
                            and not any(line.get("exercise_layout") for line in row.get("line_geometry", []))
                            for row, ref in zip(rows, refs, strict=True))):
                # The anchor begins and ends within paragraphs, so section
                # segmentation between them is not an inline OCR character.
                separator = " "
        yield {**anchor, "reason": reason,
               "text": separator.join(text for _, text, _ in evidence),
               "source_text": "\n".join(raw for _, _, raw in evidence),
               **({"source_methods": ["pdf_vector_diagram"]} if native_diagrams else {}),
               "reprocessed_unit_ids": [unit_id for unit_id, _, _ in evidence]}


def apply_missing_gold(_, page, run, body: MissingDecision, gold: dict):
    require_assessment_page(run, body.source_sha256, body.page_index)
    if page["status"] == "blank" or (page.get("human_page_review") or {}).get("disposition") in {"blank", "visual_only"}:
        raise Conflict("PAGE_REVIEW_CONTRADICTS_GOLD")
    if any(intersection(body.bbox, anchor["refs"][0]["bbox"]) for anchor in page.get("regional_gold", [])):
        raise Conflict("REGION_OVERLAPS_GOLD")
    for unit in page["units"]:
        box = unit["refs"][0].get("bbox")
        if box and (unit["source_text"].strip() or unit.get("gold")) and same_region(body.bbox, box):
            raise Conflict("REGION_OVERLAPS_EXTRACTED_TEXT")
    entries = page.setdefault("missing_gold", [])
    if any(intersection(body.bbox, entry["bbox"]) for entry in entries):
        raise Conflict("REGION_OVERLAPS_MISSING_GOLD")
    entries.append({"bbox": list(body.bbox), "gold": gold})


def apply_regional_gold(page, run, body: MissingDecision, gold: dict):
    require_assessment_page(run, body.source_sha256, body.page_index)
    if page["status"] == "blank" or (page.get("human_page_review") or {}).get("disposition") in {"blank", "visual_only"}:
        raise Conflict("PAGE_REVIEW_CONTRADICTS_GOLD")
    region = list(body.bbox)
    for row in page["units"]:
        box = row["refs"][0].get("bbox")
        if box and intersection(box, region):
            if row.get("gold"):
                raise Conflict("REGION_OVERLAPS_GOLD")
            if any(same_reviewer(edit, gold) for edit in row["transforms"]):
                raise Conflict("GOLD_REVIEWER_NOT_INDEPENDENT")
    anchors = page.setdefault("regional_gold", [])
    occupied = [entry["bbox"] for entry in page.get("missing_gold", ())]
    occupied.extend(anchor["refs"][0]["bbox"] for anchor in (*anchors, *page.get("reprocessed_gold", ())))
    if any(box and intersection(box, region) for box in occupied):
        raise Conflict("REGION_OVERLAPS_GOLD")
    ref = {"source_sha256": body.source_sha256, "page_index": body.page_index, "bbox": region}
    anchors.append({"unit_id": digest(["regional-gold", ref]), "refs": [ref], "gold": gold,
                    "regional_reference": True})


def worksheet_changes(body: Worksheet, reviewer: dict, role: str):
    if ((body.gold or body.missing or body.regions) and role != "evaluator") or (body.reviews and role != "operator"):
        raise PermissionError("CORPUS_ROLE_REQUIRED")
    units = [entry.unit_id for entry in body.reviews]
    if len(set(units)) != len(units):
        raise ValueError("DUPLICATE_REVIEW_UNIT")
    changes = []
    for key, entry in body.maps.items():
        if not entry.note.strip() and entry.disposition:
            raise ValueError("REVIEW_REASON_REQUIRED")
        if not entry.disposition and not entry.note.strip():
            continue

        def map_change(_, page, run, entry=entry):
            if entry.disposition in {"blank", "visual_only"}:
                Store.apply_page_decision(page, {**reviewer, "disposition": entry.disposition,
                                                 "reason": entry.note, "confirmed_against_image": True})
            else:
                page.setdefault("review_notes", []).append({**reviewer, "note": entry.note,
                    "disposition": entry.disposition, "revision": run["revision"] + 1})

        changes.append((page_key(key), map_change))
    for key, note in body.page_notes.items():
        if note.strip():
            def note_change(_, page, run, note=note):
                page.setdefault("review_notes", []).append(
                    {**reviewer, "note": note, "revision": run["revision"] + 1})
            changes.append((page_key(key), note_change))
    for unit_id, entry in body.gold.items():
        gold = build_gold(entry.text, entry.category or None, entry.confirmed, reviewer)
        expected_page = page_key(entry.page_id)
        changes.append((unit_id, lambda unit, page, run, gold=gold, address=expected_page:
                        apply_gold(unit, page, run, gold, address)))
    for entry in body.reviews:
        validate_review(entry)
        changes.append((entry.unit_id, lambda unit, page, run, entry=entry:
                        apply_unit_review(unit, page, run, entry, reviewer)))
    for entry in body.missing:
        if not entry.text.strip():
            raise ValueError("MISSING_GOLD_TEXT_REQUIRED")
        gold = build_gold(entry.text, entry.critical_kind, True, reviewer)
        changes.append(((entry.source_sha256, entry.page_index),
                        lambda unit, page, run, entry=entry, gold=gold:
                        apply_missing_gold(unit, page, run, entry, gold)))
    for entry in body.regions:
        if not entry.text.strip():
            raise ValueError("REGIONAL_GOLD_TEXT_REQUIRED")
        gold = build_gold(entry.text, entry.critical_kind, True, reviewer)
        changes.append(((entry.source_sha256, entry.page_index),
                        lambda _, page, run, entry=entry, gold=gold: apply_regional_gold(page, run, entry, gold)))
    if not changes:
        raise ValueError("EMPTY_REVIEW_BATCH")
    return changes
