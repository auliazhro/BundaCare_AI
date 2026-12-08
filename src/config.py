from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"

# Calibrated by Irham from RandomForest held-out test-set evaluation (models/metrics.json):
# At 0.60, 69.9% of cases route automatically (accuracy rises from 62.7% to 70.7%),
# 45.2% of prediction errors are caught for manual review, and 90.9% of high-risk
# cases are safely handled (emergency or review).
CONFIDENCE_THRESHOLD = 0.60

# Advisor <-> safety_check loop limit before falling back to the template.
MAX_REVISIONS = 2

# Agent 3 LLM settings. Model name comes from the GROQ_MODEL env var (no default:
# Groq's model list changes, pick one from the Groq console).
GROQ_TEMPERATURE = 0.2
GROQ_TIMEOUT_SECONDS = 15  # worst case ~30s with one retry; keeps the demo responsive
GROQ_MAX_RETRIES = 1

# Safety check word lists (docs/agent3.md section 5). Matched case-insensitively.
# The group still needs to review these manually.
_MEDICINE = r"\b(?:obat|sirup|vitamin|suplemen)\b"
_AMOUNT = r"(?:\bml\b|x\s*sehari\b)"
DOSAGE_PATTERNS = (
    r"\bmg\b(?!\s*/)",  # "mg" but not the glucose unit "mg/dL"
    r"\btablet\b",
    r"\bkapsul\b",
    r"\bdosis\b",
    # "ml" / "x sehari" only count near a medicine word, so "makan 3x sehari"
    # or "200 ml susu" stay allowed.
    rf"{_MEDICINE}[^.]{{0,40}}{_AMOUNT}",
    rf"{_AMOUNT}[^.]{{0,40}}{_MEDICINE}",
)
DIAGNOSIS_PHRASES = ("anda menderita", "didiagnosis", "pasti mengalami")
REFERRAL_KEYWORDS = ("segera", "puskesmas", "rumah sakit", "dokter", "bidan")

# Numbers with these units, or a blood-pressure pair like "140/90", must match the
# patient's own vitals. Anything else is treated as an invented clinical threshold.
CLINICAL_NUMBER_PATTERN = r"(\d+(?:[.,]\d+)?)\s*(?:mmhg|mmol/l|mg/dl|bpm|°\s*[fc]|derajat)"
BLOOD_PRESSURE_PATTERN = r"\b(\d{2,3})\s*/\s*(\d{2,3})\b"

DISCLAIMER = (
    "Hasil ini adalah skrining awal berbasis data dan bukan diagnosis medis. "
    "Keputusan klinis tetap di tangan tenaga kesehatan."
)
