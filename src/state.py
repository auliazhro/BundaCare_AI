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

    # Agent 2 - classifier (Irham); contract only, see docs/agent2.md
    risk_level: NotRequired[RiskLevel | None]
    probabilities: NotRequired[dict[str, float]]
    confidence: NotRequired[float]
    model_info: NotRequired[dict[str, str]]
    needs_review: NotRequired[bool]
    review_reason: NotRequired[str]

    # Pathway nodes: review / emergency / monitoring / routine
    care_pathway: NotRequired[CarePathway]
    alert_message: NotRequired[str | None]

    # Agent 4 - retriever (phase 2, optional)
    guideline_context: NotRequired[list[GuidelineChunk]]

    # Agent 3 - advisor, safety check, fallback
    recommendation: NotRequired[Recommendation | None]
    advisor_mode: NotRequired[AdvisorMode]
    revision_count: NotRequired[int]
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
