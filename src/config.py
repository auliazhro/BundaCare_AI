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

# Safety check word lists (docs/DOKUMENTASI.md section 6.7). Matched case-insensitively.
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
# Common drug / medication names that an advisor must not prescribe even without dosage units.
MEDICATION_PATTERNS = (
    r"\bparacet?amol\b",
    r"\bparasetamol\b",
    r"\bibuprofen\b",
    r"\baspirin\b",
    r"\bnifedipin(?:e)?\b",
    r"\bmetildopa\b",
    r"\bmethyldopa\b",
    r"\blabetalol\b",
    r"\bmetformin\b",
    r"\binsulin\b",
    r"\bamoxicill?in\b",
    r"\bamoksisilin\b",
    r"\bantibiotik\b",
    r"\bantihipertensi\b",
    r"\bobat\s+penurun\s+(?:tekanan\s+darah|panas|gula)\b",
)
DIAGNOSIS_PHRASES = (
    "anda menderita",
    "ibu menderita",
    "didiagnosis",
    "terdiagnosis",
    "pasti mengalami",
    "terkena preeklamsia",
    "terkena eklamsia",
    "mengalami preeklamsia",
    "mengalami eklamsia",
    "mengalami diabetes gestasional",
    "positif hipertensi",
    "positif diabetes",
)
REFERRAL_KEYWORDS = ("segera", "puskesmas", "rumah sakit", "dokter", "bidan")

# Pathway-consistency patterns for `rujukan_segera` (Agent 6 - Safety Critic).
URGENT_UNSAFE_ACTIVITY_PATTERNS = (
    r"(?<!hentikan\s)(?<!hindari\s)(?<!jangan\s)\b(?:olahraga\s+berat|jogging|lari\s+jarak\s+jauh|angkat\s+beban|senam\s+intensif)\b",
    r"\b(?:lakukan|tetap\s+lakukan|rutin)\s+aktivitas\s+berat\b",
)
URGENT_DELAY_CONTROL_PATTERNS = (
    r"\bbulan\s+depan\b",
    r"\bsebulan\s+lagi\b",
    r"\b(?:2|3|4|dua|tiga|empat)\s+minggu\s+(?:lagi|ke\s+depan|mendatang)\b",
    r"\btunggu\s+minggu\s+depan\b",
    r"\btidak\s+perlu\s+(?:segera|terburu-buru)\b",
)

# Numbers with these units, or a blood-pressure pair like "140/90", must match the
# patient's own vitals. Anything else is treated as an invented clinical threshold.
CLINICAL_NUMBER_PATTERN = r"(\d+(?:[.,]\d+)?)\s*(?:mmhg|mmol/l|mg/dl|bpm|°\s*[fc]|derajat)"
BLOOD_PRESSURE_PATTERN = r"\b(\d{2,3})\s*/\s*(\d{2,3})\b"

DISCLAIMER = (
    "Hasil ini adalah skrining awal berbasis data dan bukan diagnosis medis. "
    "Keputusan klinis tetap di tangan tenaga kesehatan."
)
