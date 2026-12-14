"""Typed records for a versioned, auditable training dataset."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "sft-1.0.0"
PROMPT_VERSION = "book-exercises-1"
PROFILE = "negation-evidence-v1"
Split = Literal["train", "valid", "test"]
TaskType = Literal["explain", "distinguish", "apply_rule", "example_counterexample", "insufficient_information"]
ReviewStatus = Literal["candidate", "needs_review", "accepted", "rejected"]
CheckStatus = Literal["passed", "failed", "pending"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Selection(Record):
    document_id: str = Field(min_length=1, max_length=80)
    section_ids: list[str] = Field(default_factory=list, max_length=40)
    first_page: int | None = Field(default=None, ge=1)
    last_page: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def page_range(self):
        if self.first_page is not None and self.last_page is not None and self.first_page > self.last_page:
            raise ValueError("First page exceeds last page")
        return self


class SplitSizes(Record):
    train: int = Field(default=30, ge=0, le=90)
    valid: int = Field(default=10, ge=0, le=90)
    test: int = Field(default=20, ge=0, le=90)


class DatasetConfig(Record):
    sources: list[Selection] = Field(min_length=1, max_length=12)
    objective: str = Field(min_length=5, max_length=500)
    task_types: list[TaskType] = Field(min_length=1, max_length=5)
    language: Literal["ru", "en"] = "ru"
    model: str = Field(min_length=1, max_length=120)
    profile: Literal["negation-evidence-v1"] | None = None
    seed: int = Field(default=42, ge=0, le=2**31-1)
    split_sizes: SplitSizes = Field(default_factory=SplitSizes)
    candidates_per_unit: int = Field(default=2, ge=1, le=4)
    material_limit: int = Field(default=6, ge=1, le=32)
    temperature: float = Field(default=.2, ge=0, le=1)
    max_tokens: int = Field(default=1600, ge=256, le=4096)

    @model_validator(mode="after")
    def validate_goal(self):
        self.objective = self.objective.strip()
        if len(self.objective) < 5 or len(self.task_types) != len(set(self.task_types)):
            raise ValueError("Provide an objective and distinct task types")
        if self.profile and not {"apply_rule", "insufficient_information"} & set(self.task_types):
            raise ValueError("The formal profile needs apply_rule or insufficient_information")
        return self


class SourceRef(Record):
    document_id: str
    pdf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    title: str
    author: str | None
    edition: str | None
    section: list[str]
    krm_id: str
    pdf_page: int | None = Field(ge=1)
    printed_page: str | None
    bbox: tuple[float, float, float, float] | None
    anchor: str
    anchor_verified: bool
    processing_version: str


class LearningUnit(Record):
    unit_id: str
    concept: str
    applicability: str
    common_errors: list[str] = Field(default_factory=list)
    task_types: list[TaskType]
    source_refs: list[SourceRef]


class Material(Record):
    material_id: str
    text: str
    kind: str
    source_refs: list[SourceRef]
    extraction_issues: list[str] = Field(default_factory=list)
    unit: LearningUnit | None = None


class Generation(Record):
    method: Literal["formal_template", "local_llm"]
    model: str | None = None
    provider: str | None = None
    prompt_version: str | None = None
    prompt_hash: str | None = None
    parameters: dict[str, int | float | str] = Field(default_factory=dict)
    usage: dict[str, int] | None = None


class Check(Record):
    name: str
    status: CheckStatus
    detail: str


class Approval(Record):
    kind: Literal["program", "human"]
    reviewer: str
    basis: str
    time_utc: str | None = None


class Example(Record):
    example_id: str
    dataset_version: str
    task_type: TaskType
    skill_id: str
    input: str
    target: str
    source_refs: list[SourceRef]
    origin_type: Literal["source_exercise", "adaptation", "synthetic_application"]
    source_task_id: str | None = None
    group_id: str
    split: Split
    family: str
    generation_metadata: Generation
    validation_results: list[Check] = Field(default_factory=list)
    review_status: ReviewStatus = "candidate"
    rejection_reasons: list[str] = Field(default_factory=list)
    review: Approval | None = None
    terms: dict[str, str] = Field(default_factory=dict)
    unit: LearningUnit | None = None
    verification: dict | None = None
    semantic_input: dict | None = None


class Candidate(Record):
    task_type: TaskType
    input: str = Field(min_length=12, max_length=5000)
    target: str = Field(min_length=1, max_length=2200)
    evidence: str = Field(min_length=15, max_length=320)
    terms: dict[str, str] = Field(default_factory=dict, max_length=10)


class LessonPlan(Record):
    concept: str = Field(min_length=3, max_length=640)
    applicability: str = Field(min_length=5, max_length=420)
    common_errors: list[str] = Field(min_length=1, max_length=6)
    tasks: list[Candidate] = Field(min_length=1, max_length=4)


class ReviewRequest(Record):
    decision: Literal["accepted", "rejected", "needs_review"]
    reviewer: str = Field(min_length=2, max_length=100)
    basis: str = Field(min_length=8, max_length=1000)
    verified_extraction: bool = False
    verified_source: bool = False
    verified_answer: bool = False
    input: str | None = Field(default=None, min_length=12, max_length=5000)
    target: str | None = Field(default=None, min_length=1, max_length=2200)
