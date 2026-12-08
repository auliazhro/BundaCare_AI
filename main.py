"""Run the 5 example scenarios through the graph and print each path."""
from dotenv import load_dotenv

from src.graph import graph


BASE_VITALS = {
    "Age": 25,
    "SystolicBP": 120,
    "DiastolicBP": 80,
    "BS": 7.0,
    "BodyTemp": 98.6,
    "HeartRate": 80,
}

# Representative patient scenarios covering all 5 graph pathways using the trained Agent 2 model.
SCENARIOS = {
    "invalid": {**BASE_VITALS, "HeartRate": 0},
    "uncertain": {
        "Age": 49,
        "SystolicBP": 120,
        "DiastolicBP": 90,
        "BS": 7.2,
        "BodyTemp": 98.0,
        "HeartRate": 77,
    },
    "high": {
        "Age": 35,
        "SystolicBP": 160,
        "DiastolicBP": 100,
        "BS": 13.0,
        "BodyTemp": 98.6,
        "HeartRate": 80,
    },
    "mid": {
        "Age": 23,
        "SystolicBP": 130,
        "DiastolicBP": 70,
        "BS": 7.01,
        "BodyTemp": 98.0,
        "HeartRate": 78,
    },
    "low": {**BASE_VITALS},
}


def run_scenario(raw_vitals: dict) -> dict:
    return graph.invoke({"raw_vitals": raw_vitals})


def main() -> None:
    load_dotenv()  # GROQ_API_KEY / GROQ_MODEL; without them Agent 3 uses templates
    for name, raw_vitals in SCENARIOS.items():
        report = run_scenario(raw_vitals)["final_report"]
        print(f"\n=== Skenario: {name}")
        print("trace       :", " -> ".join(report["trace"]))
        print("risk_level  :", report["risk_level"], f"(confidence {report['confidence']})")
        print("care_pathway:", report["care_pathway"])
        for label, field in (("review     ", "review_reason"), ("alert      ", "alert_message")):
            if report[field]:
                print(f"{label}:", report[field])
        print("advisor_modes:", report["advisor_modes"], "| safety_passed:", report["safety_passed"])
        if report["recommendation"]:
            print("rujukan     :", report["recommendation"]["rujukan"])


if __name__ == "__main__":
    main()
