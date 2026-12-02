from typing import Literal, NotRequired, TypedDict


FEATURES = ("Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate")


class Vitals(TypedDict):
    Age: float
    SystolicBP: float
    DiastolicBP: float
    BS: float
    BodyTemp: float
    HeartRate: float


class MaternalState(TypedDict):
    raw_vitals: NotRequired[dict[str, object]]
    vitals: NotRequired[Vitals | None]
    is_valid: NotRequired[bool]
    validation_errors: NotRequired[dict[str, str]]
    validation_warnings: NotRequired[dict[str, str]]


class ScreeningUpdate(TypedDict):
    vitals: Vitals | None
    is_valid: bool
    validation_errors: dict[str, str]
    validation_warnings: dict[str, str]


ScreeningRoute = Literal["valid", "invalid"]
