"""Model-independent corpus recipes and a portable, reversible tokenizer."""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Iterator

from src.corpus.inventory import digest
from src.corpus.text import nfc, rejected

TOKENIZER_KIND = "kae.utf8_dictionary.v1"
SEGMENTS = re.compile(r"\w+|\s+|[^\w\s]", flags=re.UNICODE)
NORMALIZATION_MARKERS = re.compile(r"<SC1>|<extra_id_(\d+)>")
RECIPE_VERSION = 1
PROFILES = ("clm_v1", "mlm_v1", "span_v1", "ru_norm_v1", "correction_v1", "qa_v1")


@dataclass(frozen=True)
class SpecialTokens:
    pad: int = 0
    bos: int = 1
    eos: int = 2
    mask: int = 3
    sentinels: tuple[int, ...] = tuple(range(4, 36))
    ignore_index: int = -100

    def content_exclusions(self) -> set[int]:
        return {self.pad, self.bos, self.eos, self.mask, *self.sentinels}


DEFAULT_SPECIAL = SpecialTokens()
BYTE_OFFSET = 36
WORD_OFFSET = BYTE_OFFSET + 256


class DictionaryTokenizer:
    """Learn frequent UTF-8 segments; encode unseen segments as UTF-8 bytes."""

    def __init__(self, entries: list[str]) -> None:
        if any(not isinstance(word, str) or not word or len(word) > 64
               or SEGMENTS.fullmatch(word) is None for word in entries) or len(set(entries)) != len(entries):
            raise ValueError("INVALID_TOKENIZER")
        try:
            for word in entries:
                word.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("INVALID_TOKENIZER") from exc
        self.entries = tuple(entries)
        self.encoding = {word: WORD_OFFSET + i for i, word in enumerate(entries)}

    @classmethod
    def from_artifact(cls, artifact: dict) -> DictionaryTokenizer:
        if (set(artifact) != {"schema", "entries"} or artifact["schema"] != TOKENIZER_KIND
                or not isinstance(artifact["entries"], list) or len(artifact["entries"]) > 32000):
            raise ValueError("INVALID_TOKENIZER")
        return cls(artifact["entries"])

    def artifact(self) -> dict:
        return {"schema": TOKENIZER_KIND, "entries": list(self.entries)}

    def encode(self, text: str) -> list[int]:
        result = []
        for match in SEGMENTS.finditer(text):
            word = match.group()
            if word in self.encoding:
                result.append(self.encoding[word])
            else:
                result.extend(BYTE_OFFSET + byte for byte in word.encode("utf-8"))
        return result

    def decode(self, ids: Iterable[int]) -> str:
        result = bytearray()
        for token in ids:
            if BYTE_OFFSET <= token < WORD_OFFSET:
                result.append(token - BYTE_OFFSET)
            elif WORD_OFFSET <= token < WORD_OFFSET + len(self.entries):
                result.extend(self.entries[token - WORD_OFFSET].encode("utf-8"))
            else:
                raise ValueError("INVALID_CONTENT_TOKEN")
        return result.decode("utf-8")

    def encode_task(self, text: str, profile: str) -> list[int]:
        if profile != "ru_norm_v1":
            return [*self.encode(text), DEFAULT_SPECIAL.eos]
        tokens = []
        previous = 0
        for match in NORMALIZATION_MARKERS.finditer(text):
            tokens.extend(self.encode(text[previous:match.start()]))
            if match[1] is None:
                tokens.append(DEFAULT_SPECIAL.mask)  # Conditioning marker for this profile.
            else:
                index = int(match[1])
                if index >= len(DEFAULT_SPECIAL.sentinels):
                    raise ValueError("SENTINEL_EXHAUSTED")
                tokens.append(DEFAULT_SPECIAL.sentinels[index])
            previous = match.end()
        return [*tokens, *self.encode(text[previous:]), DEFAULT_SPECIAL.eos]


def fit_tokenizer(rows: Iterable[dict], vocabulary_size: int = 2048) -> tuple[DictionaryTokenizer, list[dict]]:
    if not WORD_OFFSET <= vocabulary_size <= 32000:
        raise ValueError("INVALID_VOCABULARY_SIZE")
    counts: Counter[str] = Counter()
    fitted = []
    for row in rows:
        if row["split"] != "train":
            raise ValueError("TOKENIZER_SPLIT_LEAK")
        text = row["text"]
        fitted.append({"unit_id": row["unit_id"], "text_sha256": digest(text)})
        for match in SEGMENTS.finditer(text):
            segment = match.group()
            if len(segment) <= 64 and (segment in counts or len(counts) < 200_000):
                counts[segment] += 1
    if not fitted:
        raise ValueError("EMPTY_TRAIN")
    ranked = sorted((text for text, count in counts.items() if count > 1 and len(text.encode()) > 1),
                    key=lambda text: (-counts[text] * (len(text.encode()) - 1), text))
    return DictionaryTokenizer(ranked[:vocabulary_size - WORD_OFFSET]), fitted


def clm_windows(content_ids: list[int], window: int, special: SpecialTokens = DEFAULT_SPECIAL) -> Iterator[dict]:
    if not content_ids:
        raise ValueError("EMPTY_CONTENT")
    if not 1 <= window <= 16384:
        raise ValueError("INVALID_WINDOW")
    if any(type(token) is not int or token < 0 or token in special.content_exclusions() for token in content_ids):
        raise ValueError("SPECIAL_IN_CONTENT")
    full = [special.bos, *content_ids, special.eos]
    for start in range(0, len(full) - 1, window):
        stop = min(start + window, len(full) - 1)
        real = stop - start
        yield {"input_ids": full[start:stop] + [special.pad] * (window - real),
               "labels": full[start + 1:stop + 1] + [special.ignore_index] * (window - real),
               "attention_mask": [1] * real + [0] * (window - real)}


def mlm(before: list[int], selected_positions: list[int], actions: list[str],
        random_ids=(), *, special: SpecialTokens = DEFAULT_SPECIAL) -> dict:
    excluded = special.content_exclusions()
    if len(set(selected_positions)) != len(selected_positions) or any(
        not 0 <= i < len(before) or before[i] in excluded for i in selected_positions
    ):
        return rejected("SPECIAL_SELECTED")
    if not selected_positions or len(actions) != len(selected_positions) or actions.count("random") != len(random_ids):
        return rejected("INVALID_ACTIONS")
    labels = [special.ignore_index] * len(before)
    inputs = before.copy()
    random_iter = iter(random_ids)
    for i, action in zip(selected_positions, actions, strict=True):
        labels[i] = before[i]
        if action == "mask":
            inputs[i] = special.mask
        elif action == "random":
            inputs[i] = next(random_iter)
            if inputs[i] in excluded:
                return rejected("INVALID_RANDOM_TOKEN")
        elif action != "keep":
            return rejected("INVALID_ACTIONS")
    return {"input_ids": inputs, "labels": labels, "attention_mask": [int(value != special.pad) for value in before]}


def span(content_ids: list[int], spans: list[list[int]], *, special: SpecialTokens = DEFAULT_SPECIAL) -> dict:
    if not spans or any(len(r) != 2 for r in spans):
        return rejected("INVALID_SPANS")
    previous = 0
    for start, end in spans:
        if not previous <= start < end <= len(content_ids):
            return rejected("INVALID_SPANS")
        previous = end
    if len(special.sentinels) < len(spans) + 1:
        return rejected("SENTINEL_EXHAUSTED")
    if any(value in special.content_exclusions() for value in content_ids):
        return rejected("SPECIAL_IN_CONTENT")
    inputs, targets = [], []
    previous = 0
    for index, (start, end) in enumerate(spans):
        marker = special.sentinels[index]
        inputs.extend(content_ids[previous:start])
        inputs.append(marker)
        targets.extend([marker, *content_ids[start:end]])
        previous = end
    return {"input_ids": [*inputs, *content_ids[previous:], special.eos],
            "target_ids": [*targets, special.sentinels[len(spans)], special.eos]}


def normalization(text: str, gold_full_text: str | None, *, surface=None, surfaces=None) -> dict:
    if not gold_full_text:
        return rejected("AMBIGUOUS_NORMALIZATION")
    text, gold_full_text = nfc(text), nfc(gold_full_text)
    markers = surfaces if surfaces is not None else [surface]
    if not markers or any(not isinstance(item, str) or not item for item in markers):
        return rejected("AMBIGUOUS_NORMALIZATION")
    if len(markers) > len(DEFAULT_SPECIAL.sentinels):
        return rejected("SENTINEL_EXHAUSTED")
    context = []
    end = 0
    for item in markers:
        start = text.find(item, end)
        if start == -1:
            return rejected("NORMALIZATION_SPAN_MISMATCH")
        context.append(text[end:start])
        end = start + len(item)
    context.append(text[end:])
    template = r"([\w\- ]+?)".join(map(re.escape, context))
    match = re.fullmatch(template, gold_full_text)
    if not match or any(not re.search(r"[А-Яа-яЁё]", replacement) for replacement in match.groups()):
        return rejected("NORMALIZATION_CONTEXT_CHANGED")
    if re.search(r"\b(?:школ\w*|отметк\w*|оценк\w*|дневник\w*)\b", text, re.I):
        for prefix, marker, replacement in zip(context[:-1], markers, match.groups(), strict=True):
            if (re.fullmatch(r"[1-5]", marker) and re.search(r"\bодни\s*$", prefix, re.I)
                    and re.fullmatch(r"(?:первые|вторые|третьи|четв[её]ртые|пятые)", replacement, re.I)):
                return rejected("NORMALIZATION_CONTEXT_CHANGED")
    inputs = ["<SC1>"]
    targets = []
    for i, (part, marker, replacement) in enumerate(zip(context[:-1], markers, match.groups(), strict=True)):
        token = f"<extra_id_{i}>"
        inputs.append(f"{part}[{marker}]{token}")
        targets.append(f"{token} {replacement}")
    inputs.append(context[-1])
    return {"input": "".join(inputs), "target": " ".join(targets), "restored_text": gold_full_text}


def correction(source: str, noisy: str, operation: str, verified: bool) -> dict:
    if "_" in source or re.search(r"\b(?:вставьте букву|исправьте ошибку)\b", source, re.I):
        return rejected("INTENTIONAL_GAP")
    if not verified or not source or not noisy or source == noisy:
        return rejected("UNVERIFIED_CORRECTION")
    if operation not in {"synthetic_typo", "reviewed_ocr"}:
        return rejected("UNVERIFIED_CORRECTION")
    return {"input": nfc(noisy), "target": nfc(source)}


def qa(evidence: str, question: str, candidate: str, human_verified: bool, answer_span=None) -> dict:
    chapter = re.compile(r"\bглав\w*\s+(\d+)", re.I)
    source_chapter, target_chapter = chapter.search(evidence), chapter.search(question)
    if source_chapter and target_chapter and source_chapter[1] != target_chapter[1]:
        return rejected("ANSWER_SCOPE_MISMATCH")
    if not human_verified or not candidate or not answer_span:
        return rejected("UNSUPPORTED_ANSWER")
    names = re.findall(r"\b[А-ЯЁ][а-яё]{2,}\b", question)
    later_names = [name for name in names if not question.lstrip().startswith(name)]
    if any(not re.search(r"\b" + re.escape(name[:-1]) + r"[а-яё]*\b", evidence, re.I)
           for name in later_names):
        return rejected("UNSUPPORTED_ANSWER")
    start, end = answer_span
    if not 0 <= start < end <= len(evidence) or evidence[start:end] != candidate:
        return rejected("UNSUPPORTED_ANSWER")
    return {"status": "keep", "answer": candidate}


def recipe_random(seed: int, profile: str, unit_id: str, variant: int = 0) -> random.Random:
    return random.Random(int(digest([seed, profile, RECIPE_VERSION, unit_id, variant]), 16))


def curriculum(rows: list[dict], order: dict[str, list], seed: int) -> list[str]:
    """Reorder the training records without selecting, duplicating or crossing splits."""
    if any(row["split"] != "train" for row in rows):
        raise ValueError("CURRICULUM_SPLIT_LEAK")
    axes = ("grade", "subject", "difficulty", "role")
    if set(order) - set(axes):
        raise ValueError("INVALID_CURRICULUM_AXIS")
    ranks = {axis: {value: i for i, value in enumerate(order[axis])} for axis in axes if axis in order}
    return [row["unit_id"] for row in sorted(rows, key=lambda row: (
        *(rank.get(row.get(axis), len(rank)) for axis, rank in ranks.items()), digest([seed, row["unit_id"]]),
    ))]
