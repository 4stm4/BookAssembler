"""Tokenizer-independent contract for the Neuralese device-statement profile."""

from typing import Literal, get_args

from pydantic import Field, StrictBool

from src.eval.sft_models import PROFILE, Example, Record, SourceRef
from src.eval.sft_profile import Fact, compute_verdict, render_case

CONTRACT_ID = "fact-claim"
CONTRACT_VERSION = 1
Predicate = Literal["включён", "откалиброван", "опечатан", "заряжен", "доступен", "помечен", "проверен"]
PREDICATES = get_args(Predicate)
Label = Literal["confirmed", "refuted", "unknown"]


class Proposition(Record):
    subject: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,79}$")
    predicate: Predicate
    positive: StrictBool


class FactClaimInput(Record):
    facts: list[Proposition] = Field(max_length=128)
    claim: Proposition


class FactClaimTarget(Record):
    label: Label


class TrainingRecord(Record):
    contract_id: Literal["fact-claim"] = CONTRACT_ID
    contract_version: Literal[1] = CONTRACT_VERSION
    profile: Literal["negation-evidence-v1"] = PROFILE
    example_id: str
    group_id: str
    dataset_id: str
    dataset_version: str
    split: Literal["train"] = "train"
    input: FactClaimInput
    target: FactClaimTarget


def describe_contract() -> dict:
    return {
        "contract_id": CONTRACT_ID, "contract_version": CONTRACT_VERSION, "profile": PROFILE,
        "consumer_feature_schema": "neuralese-static-claims/1",
        "input_schema": FactClaimInput.model_json_schema(), "target_schema": FactClaimTarget.model_json_schema(),
        "row_schema": TrainingRecord.model_json_schema(),
        "semantics": {
            "identity": "The exact pair (subject, predicate) denotes one static Boolean property.",
            "positive": "False asserts the negation of this property, including in a claim.",
            "missing": "No fact for the exact pair means unknown regardless of claim polarity.",
            "confirmed": "A fact for the exact pair agrees with the claim's polarity.",
            "refuted": "A fact for the exact pair has the opposite polarity.",
            "duplicates": "Identical facts have set semantics. Conflicting values for a pair are invalid.",
            "limits": "Russian device predicate vocabulary. No time, contradiction or non-Boolean values.",
            "features": ["same_subject", "same_predicate", "fact_positive", "claim_positive", "observed_row"],
        },
    }


class FrozenFact(Record):
    subject: str
    predicate: str = Field(pattern=r"^[0-6]$")
    positive: StrictBool

    def to_fact(self) -> Fact:
        return Fact(self.subject, self.predicate, self.positive)

    def to_proposition(self) -> Proposition:
        return Proposition(subject=self.subject, predicate=PREDICATES[int(self.predicate)], positive=self.positive)


class FrozenCase(Record):
    facts: list[FrozenFact] = Field(max_length=128)
    query: FrozenFact
    shape: tuple[int, int, int]


def structured_input(verification: dict) -> FactClaimInput:
    case = FrozenCase.model_validate(verification)
    return FactClaimInput(facts=[fact.to_proposition() for fact in case.facts], claim=case.query.to_proposition())


def adapt_formal(example: Example, language: str) -> FactClaimInput:
    """Validate persisted machine facts and their exact legacy rendering."""
    case = FrozenCase.model_validate(example.verification)
    facts, claim = [fact.to_fact() for fact in case.facts], case.query.to_fact()
    if example.family != "device" or example.generation_metadata.method != "formal_template":
        raise ValueError("Unsupported formal example")
    if render_case(example.family, facts, claim, language) != example.input or compute_verdict(facts, claim) != example.target:
        raise ValueError("Machine facts disagree with controlled text or verified target")
    result = structured_input(example.verification)
    if example.semantic_input is not None and FactClaimInput.model_validate(example.semantic_input) != result:
        raise ValueError("Saved semantic input disagrees with verified machine facts")
    return result


def source_key(ref: SourceRef | dict) -> tuple[str, str]:
    if isinstance(ref, SourceRef):
        return ref.pdf_sha256, ref.krm_id
    return ref["pdf_sha256"], ref["krm_id"]


def extraction_flags(state: dict) -> dict:
    """Report affected KRM blocks and count dependencies in accepted train only."""
    accepted = [e for e in state["examples"] if e["split"] == "train" and e["review_status"] == "accepted"]
    flags = []
    for unit in state["material"]:
        if not unit["extraction_issues"]:
            continue
        refs = unit["source_refs"]
        keys = {source_key(ref) for ref in refs}
        flags.append({"material_id": unit["material_id"], "issues": unit["extraction_issues"],
                      "blocks": [{k: ref[k] for k in ("document_id", "krm_id", "pdf_page", "printed_page", "bbox",
                                                       "anchor_verified")} for ref in refs],
                      "dependent_train_count": sum(any(source_key(ref) in keys for ref in e["source_refs"])
                                                   for e in accepted)})
    return {"flagged_units": len(flags), "items": flags}
