"""Source-preserving text assembly, split planning and OCR quality measurements."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from contextlib import ExitStack
from fractions import Fraction

from src.corpus.inventory import digest
from src.corpus.local_ocr import russian_dictionary

SPLITS = ("train", "valid", "test")
_STANDARD = r"(?:ГОСТ|ГОСТ\s+Р)\s+\d+(?:[.\-]\d+)*\s*[-–—]\s*\d{2,4}"
_FOLIO = r"(?:Стр|Cтр|Crp)\.?\s*\d+"
_STANDARD_FOLIO = re.compile(rf"(?:{_FOLIO}\s+{_STANDARD}|{_STANDARD}\s+{_FOLIO})", re.I)
_DASHED_TAIL = re.compile(r"(?<![\w-])([а-яё]{2,22})-$", re.I)
_LOWER_HEAD = re.compile(r"([а-яё]{2,22})(?!\w)", re.I)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


def rejected(reason: str, status: str = "quarantine") -> dict:
    return {"status": status, "reason": reason}


def normalize_block(text: str, soft_lines: bool = False) -> str:
    text = nfc(text)
    return re.sub(r"[ \t]*\n[ \t]*", " ", text) if soft_lines else text


def normalized_join(left: str, right: str, kind: str) -> str:
    if kind == "dehyphenate" and left.endswith("-"):
        return left[:-1] + right
    return left + " " + right


def is_numbered_folio(text: str, box: list[int]) -> bool:
    left, top, right, bottom = box
    return (right - left <= 500000 and (bottom <= 50000 or top >= 950000)
            and bool(_STANDARD_FOLIO.fullmatch(" ".join(text.split()))))


def compose_pages(units: list[dict], *, verified_wraps: dict | None = None) -> list[dict]:
    """Join confirmed continuations, retaining the interval of each source page."""
    with ExitStack() as stack:
        return _compose_pages(units, stack, verified_wraps)


def _compose_pages(units, stack, verified_wraps):
    from copy import deepcopy
    from types import SimpleNamespace

    from src.analyzers.paragraph.rules import continues_across
    from src.krm.models import NormalizedRect

    previous: dict[tuple[str, int], tuple[int, str]] = {}
    output = []
    dictionary_loaded = False
    is_word = None

    def paragraph(row, index):
        return SimpleNamespace(
            visual_layout=SimpleNamespace(page_or_screen_index=index),
            inlines=[
                SimpleNamespace(visual_layout=SimpleNamespace(bounding_box=NormalizedRect(*line["bbox"])),
                                spans=[SimpleNamespace(text=line["text"])]) for line in row["line_geometry"]
            ],
        )

    first_seen = set()
    for unit in units:
        ref = unit["refs"][0]
        key = (ref["source_sha256"], ref["page_index"])
        if unit["role"] == "ephemera" and unit.get("reason") == "EPHEMERA":
            # Folios cannot interrupt a continuation, but stay in source order.
            output.append(unit)
            continue
        if unit["role"] == "prose" and not unit["reason"] and unit.get("line_geometry"):
            preceding = previous.get((key[0], key[1] - 1))
            left = output[preceding[0]] if preceding is not None else None
            if (key not in first_seen and left and left["refs"][-1]["bbox"][3] >= 780000
                    and ref["bbox"][1] <= 220000 and
                    continues_across(paragraph(left, key[1] - 1), paragraph(unit, key[1]))):
                earlier, left_id = preceding
                join = "space"
                if left["text"].endswith("\u00ad"):
                    if len(left["text"]) == 1:
                        previous[key] = len(output), unit["unit_id"]
                        first_seen.add(key)
                        output.append(unit)
                        continue
                    join = "dehyphenate"
                    if verified_wraps is not None:
                        verified_wraps[left_id] = unit["unit_id"]
                elif left["text"].endswith("-"):
                    tail, head = _DASHED_TAIL.search(left["text"]), _LOWER_HEAD.match(unit["text"])
                    if tail and head:
                        if not dictionary_loaded:
                            is_word = stack.enter_context(russian_dictionary())
                            dictionary_loaded = True
                        stem, ending = tail[1].casefold(), head[1].casefold()
                        has_hyphen = bool(is_word and is_word(stem + "-" + ending))
                        has_solid = bool(is_word and is_word(stem + ending))
                        # Tesseract's Russian DAWG accepts both spellings for
                        # ambiguous pairs (e.g. по-этому/поэтому, так-же/также,
                        # из-за/изза); leave those open for image review.
                        if has_hyphen and not has_solid:
                            join = "keep_hyphen"
                        elif has_solid and not has_hyphen:
                            join = "dehyphenate"
                        if verified_wraps is not None and join != "space":
                            verified_wraps[left_id] = unit["unit_id"]
                    if join == "space":
                        previous[key] = len(output), unit["unit_id"]
                        first_seen.add(key)
                        output.append(unit)
                        continue
                merged = deepcopy(left)
                prefix = (left["text"][:-1] if join == "dehyphenate" else left["text"] if join == "keep_hyphen"
                          else left["text"] + " ")
                merged["text"] = prefix + unit["text"]
                if join == "dehyphenate":
                    merged["refs"][-1]["output_span"][1] -= 1
                offset = len(prefix)
                for child_ref in deepcopy(unit["refs"]):
                    child_ref["output_span"] = [start + offset for start in child_ref["output_span"]]
                    merged["refs"].append(child_ref)
                merged["transforms"].extend([{"rule": "page_continuation_" + join, "version": 1,
                                              "offset": offset}, *unit["transforms"]])
                merged["unit_id"] = digest(["kae.corpus.unit.v1", merged["refs"], merged["text"]])
                merged["line_geometry"] = unit["line_geometry"]
                merged["review_state"] = ("image_verified" if all(row["review_state"] == "image_verified"
                                                                  for row in (left, unit)) else "pending")
                flags = sorted(set(left.get("review_flags", []) + unit.get("review_flags", [])))
                if flags:
                    merged["review_flags"] = flags
                else:
                    merged.pop("review_flags", None)
                output[earlier] = merged
                previous[key] = earlier, unit["unit_id"]
                first_seen.add(key)
                continue
            previous[key] = len(output), unit["unit_id"]
        else:
            previous.pop(key, None)
        first_seen.add(key)
        output.append(unit)
    return output


def render(blocks: list[dict], links: list[dict], *, reading_order=None, tombstoned=(),
           visual_only_keys=(), required_visual_available_in_text=True, alternate_reading=None,
           verified=False, line_break=None, orthography=None) -> dict:
    active = {block["key"]: block for block in blocks if block["key"] not in tombstoned}
    excluded = {}
    for key, block in list(active.items()):
        if block["role"] in {"folio", "running_header", "running_footer"}:
            del active[key]
        elif key in visual_only_keys or not required_visual_available_in_text:
            excluded[key] = "FIGURE_REQUIRED"
            del active[key]
    if not active:
        return rejected("FIGURE_REQUIRED" if excluded else "EMPTY_CONTENT")
    order = reading_order if reading_order is not None else list(active)
    order = [key for key in order if key in active]
    if len(order) != len(active) or set(order) != active.keys():
        return rejected("INVALID_READING_ORDER")
    if alternate_reading is not None and not verified:
        original = nfc("\n".join(active[k]["text"] for k in order))
        if original != nfc(alternate_reading):
            return rejected("CRITICAL_MISMATCH")
    successor = {}
    predecessor = {}
    for link in links:
        if link["kind"] != "continues":
            continue
        start, end = link["to"], link["from"]
        if start not in active or end not in active:
            return rejected("ORPHAN_CONTINUATION")
        if start in successor or end in predecessor:
            return rejected("AMBIGUOUS_CONTINUATION")
        successor[start] = (end, link.get("join", "space"))
        predecessor[end] = start
    rendered = []
    sources = []
    for key in order:
        if key in predecessor:
            continue
        text = normalize_block(active[key]["text"], line_break == "soft" and active[key]["role"] != "verse")
        sources.append(key)
        while key in successor:
            key, join = successor[key]
            if key in sources:
                return rejected("READING_CYCLE")
            sources.append(key)
            text = normalized_join(text, normalize_block(active[key]["text"], line_break == "soft"), join)
        rendered.append(text)
    if len(sources) != len(active):
        return rejected("READING_CYCLE")
    text = "\n\n".join(rendered)
    if "\ufffd" in text or "\x00" in text:
        return rejected("DAMAGED_TEXT")
    return {"status": "keep", "text": text, "source_keys": sources,
            **({"excluded": excluded} if excluded else {})}


def auto_collapse(texts: list[str], *, roles=(), different_lesson_ids=False) -> bool:
    return (bool(texts) and len({nfc(text) for text in texts}) == 1
            and not (different_lesson_ids and "exercise" in roles))


def grouped_assignments(must_link: list[list[str]], assignments: dict[str, str]) -> dict:
    parents: dict[str, str] = {}

    def find(name: str) -> str:
        parents.setdefault(name, name)
        while parents[name] != name:
            parents[name] = parents[parents[name]]
            name = parents[name]
        return name

    for left, right in must_link:
        parents[find(left)] = find(right)
    assigned = defaultdict(set)
    for member, split in assignments.items():
        assigned[find(member)].add(split)
    if any(len(splits) > 1 for splits in assigned.values()):
        return rejected("GROUP_LEAK", "blocked")
    return {member: next(iter(assigned[find(member)])) for member in parents if assigned[find(member)]}


def check_lineage(lineage: dict[str, str]) -> dict | None:
    if len(set(lineage.values())) > 1:
        return rejected("DERIVED_LEAK", "blocked")
    return None


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", nfc(text).casefold())


def longest_common_run(left: str, right: str, minimum: int) -> int:
    a, b = words(left), words(right)
    if min(len(a), len(b)) < minimum:
        return 0
    index = defaultdict(list)
    for j in range(len(b) - minimum + 1):
        index[tuple(b[j:j + minimum])].append(j)
    longest = 0
    for i in range(len(a) - minimum + 1):
        for j in index.get(tuple(a[i:i + minimum]), ()):
            if i and j and a[i - 1] == b[j - 1]:
                continue
            size = minimum
            while i + size < len(a) and j + size < len(b) and a[i + size] == b[j + size]:
                size += 1
            longest = max(longest, size)
    return longest


def plan_splits(groups: list[str], *, pinned=None, volumes=None, seed=42,
                targets=(90, 5, 5), required_splits=SPLITS) -> dict:
    required_splits = tuple(required_splits)
    if len(set(groups)) < len(required_splits):
        return rejected("INSUFFICIENT_GROUPS", "blocked")
    pinned = dict(pinned or {})
    if set(pinned) - set(groups) or set(pinned.values()) - set(required_splits):
        return rejected("INVALID_SPLIT_PLAN", "blocked")
    volumes = volumes or {name: 1 for name in groups}
    if len(targets) != len(required_splits) or any(n <= 0 for n in targets):
        return rejected("INVALID_SPLIT_PLAN", "blocked")
    totals = {split: sum(volumes[group] for group, value in pinned.items() if value == split)
              for split in required_splits}
    total = sum(volumes.values())
    empty = set(required_splits) - set(pinned.values())
    remaining = sorted(set(groups) - pinned.keys(), key=lambda group: (-volumes[group], digest([seed, group])))
    if len(remaining) < len(empty):
        return rejected("INSUFFICIENT_GROUPS", "blocked")
    for i, group in enumerate(remaining):
        possible = [split for split in required_splits if split in empty or len(remaining) - i > len(empty)]
        chosen = min(possible, key=lambda candidate: sum(
            abs((totals[split] + (volumes[group] if split == candidate else 0)) * sum(targets) - total * target)
            for split, target in zip(required_splits, targets, strict=True)
        ))
        totals[chosen] += volumes[group]
        empty.discard(chosen)
        pinned[group] = chosen
    return pinned


def edit_distance(reference: str, actual: str) -> int:
    previous = list(range(len(actual) + 1))
    for row, left in enumerate(reference, 1):
        current = [row]
        for col, right in enumerate(actual, 1):
            current.append(min(previous[col] + 1, current[-1] + 1, previous[col - 1] + (left != right)))
        previous = current
    return previous[-1]


def cer(gold: list[str], actual: list[str]) -> dict:
    from itertools import zip_longest

    reference = [nfc(text) for text in gold]
    denominator = sum(map(len, reference))
    if not denominator:
        return rejected("GOLD_INSUFFICIENT", "blocked")
    edits = sum(edit_distance(left, nfc(right))
                for left, right in zip_longest(reference, actual, fillvalue=""))
    return {"edits": edits, "reference_codepoints": denominator}


def quality(*, micro, worst_group, critical_errors, sample_complete) -> dict:
    if not sample_complete or micro[1] <= 0 or worst_group[1] <= 0:
        reason = "GOLD_INSUFFICIENT"
    elif critical_errors:
        reason = "CRITICAL_MISMATCH"
    elif Fraction(*micro) > Fraction(1, 100):
        reason = "CER_HIGH"
    elif Fraction(*worst_group) > Fraction(2, 100):
        reason = "GROUP_CER_HIGH"
    else:
        return {"status": "pass"}
    return rejected(reason, "blocked")
