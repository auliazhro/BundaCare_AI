from typing import Annotated, Literal, NotRequired, TypedDict


FEATURES = ("Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate")

# Same strings as the dataset's RiskLevel labels (and model.classes_).
RiskLevel = Literal["low risk", "mid risk", "high risk"]
CarePathway = Literal[
    "rujukan_segera",    # high risk
    "pemantauan_ketat",  # mid risk
    "pemantauan_rutin",  # low risk
    "tinjauan_manual",   # invalid data or uncertain model
]
AdvisorMode = Literal["llm", "template"]

FIRST_NODE = "screening"


def append_trace(current: list[str], update: list[str]) -> list[str]:
    """Append node names; a run restarting at the first node starts a fresh trace.

    Without the restart rule, re-running on the same thread (e.g. in LangGraph
    Studio) would show two runs mixed in one trace.
    """
    if update[:1] == [FIRST_NODE]:
        return list(update)
    return [*current, *update]


def merge_dict(current: dict | None, update: dict | None) -> dict | None:
    """Merge partial dicts from parallel nodes (Agent 3 + Agent 5); None resets."""
    if update is None:
        return None
    return {**(current or {}), **update}


def take_latest(current: object, update: object) -> object:
    """Last write wins, but allows several parallel writers in one step.

    Agent 3 and Agent 5 both write revision_count = previous + 1 in the same step,
    so their values are equal; a plain field would reject the double write.
    """
    return update


class Vitals(TypedDict):
    Age: float
    SystolicBP: float
    DiastolicBP: float
    BS: float
    BodyTemp: float
    HeartRate: float


class Recommendation(TypedDict):
    nutrisi: str
    aktivitas: str
    jadwal_kontrol: str
    rujukan: str
    tanda_bahaya: str


class GuidelineChunk(TypedDict):
    source: str
    text: str


class MaternalState(TypedDict):
    # Agent 1 - screening (Aulia)
    raw_vitals: NotRequired[dict[str, object]]
    vitals: NotRequired[Vitals | None]
    is_valid: NotRequired[bool]
    validation_errors: NotRequired[dict[str, str]]
    validation_warnings: NotRequired[dict[str, str]]

    # Agent 2 - classifier (Irham); see docs/DOKUMENTASI.md section 6.2
    risk_level: NotRequired[RiskLevel | None]
    probabilities: NotRequired[dict[str, float]]
    confidence: NotRequired[float]
    model_info: NotRequired[dict[str, str]]
    needs_review: NotRequired[bool]
    review_reason: NotRequired[str]

    # Pathway nodes: review / emergency / monitoring / routine
    care_pathway: NotRequired[CarePathway]
    alert_message: NotRequired[str | None]

    # Agent 4 - retriever / RAG (Aulia)
    guideline_context: NotRequired[list[GuidelineChunk]]

    # Agent 3 (clinical) + Agent 5 (nutrition) run in parallel; Agent 6 safety check, fallback.
    # recommendation / advisor_modes: each advisor writes its own keys, merged by the reducer.
    recommendation: NotRequired[Annotated[Recommendation | None, merge_dict]]
    advisor_modes: NotRequired[Annotated[dict[str, AdvisorMode] | None, merge_dict]]
    revision_count: NotRequired[Annotated[int, take_latest]]
    safety_passed: NotRequired[bool]
    safety_issues: NotRequired[list[str]]

    # Report + path taken; append_trace appends instead of overwriting
    final_report: NotRequired[dict[str, object]]
    trace: NotRequired[Annotated[list[str], append_trace]]


class ScreeningUpdate(TypedDict):
    vitals: Vitals | None
    is_valid: bool
    validation_errors: dict[str, str]
    validation_warnings: dict[str, str]


ScreeningRoute = Literal["valid", "invalid"]
