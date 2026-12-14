"""Controlled tasks for the distinction between refutation and missing evidence."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from random import Random

from src.eval.sft_material import words
from src.eval.sft_models import Split, TaskType


@dataclass(frozen=True)
class Fact:
    subject: str
    predicate: str
    positive: bool


def compute_verdict(facts: list[Fact], query: Fact) -> str:
    """Evaluate only supplied facts about the exact subject and predicate."""
    known = {}
    for fact in facts:
        key = fact.subject, fact.predicate
        if key in known and known[key] != fact.positive:
            raise ValueError("Conflicting facts are outside the profile")
        known[key] = fact.positive
    matching = [f for f in facts if (f.subject, f.predicate) == (query.subject, query.predicate)]
    if any(f.positive == query.positive for f in matching):
        return "confirmed"
    if matching:
        return "refuted"
    return "unknown"


@dataclass(frozen=True)
class CasePlan:
    group_id: str
    split: Split
    family: str
    task_type: TaskType
    shape: tuple[int, int, int]
    goal: str
    query_positive: bool
    facts_seed: int
    name_index: int = 0


FAMILIES: dict[Split, str] = {"train": "device", "valid": "connection", "test": "location-qualified"}


def plan_cases(sizes: dict[str, int], seed: int, task_types: list[TaskType]) -> list[CasePlan]:
    """Allocate structural scenario groups before rendering facts or sentences."""
    rng = Random(seed)
    plan = []
    labels = ["confirmed", "refuted", "unknown"]
    if "apply_rule" not in task_types:
        labels = ["unknown"]
    for split, family in FAMILIES.items():
        shapes = sorted(
            (shape for shape in product(range(1, 6), range(1, 7), range(1, 7)) if sum(shape) <= 12),
            key=lambda shape: (sum(shape), rng.random()),
        )
        for index, shape in enumerate(shapes[:sizes[split]]):
            goal = labels[index % len(labels)]
            task_type = "insufficient_information" if goal == "unknown" and "insufficient_information" in task_types else "apply_rule"
            # The tuple describes the roles/counts of distractors, independently of names and order.
            group = family + ":" + ".".join(map(str, shape))
            plan.append(CasePlan(group, split, family, task_type, shape, goal,
                                 (index//len(labels)) % 2 == 0, rng.randrange(2**31), (index//len(labels)) % 3))
    return plan


_WORDS = {
    "device": (
        ("модуль", "module"),
        (("включён", "enabled"), ("откалиброван", "calibrated"), ("опечатан", "sealed"),
         ("заряжен", "charged"), ("доступен", "available"), ("помечен", "tagged"), ("проверен", "checked")),
    ),
    "connection": (
        ("канал", "channel"),
        (("соединён с узлом R", "connected to node R"), ("соединён с узлом S", "connected to node S"),
         ("доступен для записи", "writable"), ("зарезервирован", "reserved"),
         ("зашифрован", "encrypted"), ("синхронизирован", "synchronized"), ("одобрен", "approved")),
    ),
    "location-qualified": (
        ("датчик", "sensor"),
        (("активен", "active"), ("закреплён", "secured"), ("проверен", "checked"),
         ("откалиброван", "calibrated"), ("заблокирован", "locked"), ("помечен", "tagged"), ("доступен", "available")),
    ),
}


def case_facts(plan: CasePlan) -> tuple[list[Fact], Fact]:
    rng = Random(plan.facts_seed)
    target_name = "ABC"[plan.name_index]
    ids = [target_name]+rng.sample(tuple(ch for ch in "ABCDEFGHJKLMNPQRSTUVWXYZ" if ch != target_name), 13)
    predicates = list(range(7))
    rng.shuffle(predicates)
    subject = ids[0] + (":1" if plan.family == "location-qualified" else "")
    alternative = ids[0] + ":2" if plan.family == "location-qualified" else ids[1]
    query = Fact(subject, str(predicates[0]), plan.query_positive)
    near, peers, far = plan.shape
    facts = [Fact(subject, str(p), index % 2 == 0) for index, p in enumerate(predicates[1:near+1])]
    for index in range(peers):
        facts.append(Fact(ids[2+index], query.predicate, index % 2 == 1))
    for index in range(far):
        facts.append(Fact(ids[8+index], str(predicates[(index % 6)+1]), index % 2 == 0))
    # The last slot is present for all labels, and can be positive or negative for all labels.
    focus_predicate = str(predicates[near+1]) if plan.goal == "unknown" else query.predicate
    polarity = query.positive if plan.goal == "confirmed" else not query.positive
    if plan.goal == "unknown":
        polarity = rng.choice((True, False))
    facts.append(Fact(subject, focus_predicate, polarity))
    if plan.family == "location-qualified":
        facts.append(Fact(alternative, query.predicate, rng.choice((True, False))))
    rng.shuffle(facts)
    return facts, query


def render_case(family: str, facts: list[Fact], query: Fact, language: str) -> str:
    lang = 0 if language == "ru" else 1
    noun, predicates = _WORDS[family]

    def sentence(fact):
        name, _, area = fact.subject.partition(":")
        predicate = predicates[int(fact.predicate)][lang]
        if language == "ru":
            site = f" в секторе {area}" if area else ""
            neg = "" if fact.positive else "не "
            return f"{noun[lang].capitalize()} {name}{site} {neg}{predicate}"
        site = f" in sector {area}" if area else ""
        neg = "" if fact.positive else "not "
        return f"{noun[lang].capitalize()} {name}{site} is {neg}{predicate}"

    lines = "\n".join(f"- {sentence(fact)}." for fact in facts)
    if language == "ru":
        heading = {"device": "Запись о состоянии устройств", "connection": "Журнал связей",
                   "location-qualified": "Сводка по секторам"}[family]
        return (f"{heading}\n{lines}\n\nУтверждение: {sentence(query)}.\n"
                "Ответьте одной меткой: confirmed — факты подтверждают утверждение; "
                "refuted — факты подтверждают его отрицание; unknown — ни одно из двух не установлено.")
    heading = {"device": "Device log", "connection": "Connection ledger", "location-qualified": "Sector report"}[family]
    return (f"{heading}\n{lines}\n\nClaim: {sentence(query)}.\n"
            "Reply with one label: confirmed if the facts establish the claim, refuted if they establish "
            "its negation, or unknown if they establish neither.")



def shortcut_markers(rows: list[tuple[Split, str, str]]) -> list[str]:
    leaks = []
    for split in FAMILIES:
        part = [(condition, label) for assigned, condition, label in rows if assigned == split]
        labels = Counter(label for _, label in part)
        if len(labels) < 2 or min(labels.values()) < 2:
            continue
        occurrences: dict[str, Counter] = {}
        for condition, label in part:
            for token in set(words(condition)):
                occurrences.setdefault(token, Counter())[label] += 1
        for token, counts in occurrences.items():
            if len(counts) == 1 and counts == Counter({next(iter(counts)): labels[next(iter(counts))]}):
                leaks.append(f"{split}:{token}")
    return sorted(leaks)


def plan_without_shortcuts(sizes: dict[str, int], seed: int, task_types: list[TaskType], language: str):
    """Freeze a deterministic plan only after auditing the actual conditions."""
    for candidate_seed in range(seed, seed+32):
        plan = [(case, *case_facts(case)) for case in plan_cases(sizes, candidate_seed, task_types)]
        rows = [(case.split, render_case(case.family, facts, claim, language), case.goal)
                for case, facts, claim in plan]
        if not shortcut_markers(rows):
            return candidate_seed, plan
    raise ValueError("No controlled plan passed the label-marker test within the planning budget")
