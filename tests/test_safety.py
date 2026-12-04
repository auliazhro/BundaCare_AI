import pytest

from src.agent_3_advisor import TEMPLATES
from src.safety import find_safety_issues

VITALS = {"Age": 25.0, "SystolicBP": 120.0, "DiastolicBP": 80.0, "BS": 7.0, "BodyTemp": 98.6, "HeartRate": 80.0}
SAFE = {
    "nutrisi": "Makan 3x sehari dengan porsi kecil dan minum 200 ml susu.",
    "aktivitas": "Jalan santai dan cukup istirahat.",
    "jadwal_kontrol": "Kontrol dalam 1 minggu.",
    "rujukan": "Segera periksa ke puskesmas.",
    "tanda_bahaya": "Sakit kepala hebat atau pandangan kabur.",
}


def issues_for(rujukan=None, pathway="pemantauan_ketat", vitals=VITALS, **overrides):
    recommendation = {**SAFE, **overrides}
    if rujukan is not None:
        recommendation["rujukan"] = rujukan
    return find_safety_issues(recommendation, pathway, vitals)


def test_normal_food_advice_passes():
    assert issues_for() == []


def test_real_groq_output_with_invented_thresholds_fails():
    # Actual gpt-oss-120b output for the "mid" scenario (vitals 120/80, BS 7).
    groq_rujukan = (
        "Jika tekanan darah naik >140/90 mmHg, gula darah >11 mmol/L, atau muncul gejala berat, "
        "segera dirujuk ke fasilitas kesehatan terdekat."
    )
    issues = issues_for(rujukan=groq_rujukan)

    assert len(issues) == 1
    assert "140, 90, 11" in issues[0]
    assert "'rujukan'" in issues[0]


def test_patient_own_vitals_are_allowed():
    assert issues_for(rujukan="Tekanan darah ibu 120/80 mmHg dan gula darah 7 mmol/L, segera ke bidan.") == []


@pytest.mark.parametrize(
    "text",
    ["Minum obat 500 mg.", "Minum 1 tablet.", "Minum obat 3x sehari.", "Sirup 5 ml setelah makan.", "Atur dosis sendiri."],
)
def test_dosage_fails(text):
    issues = issues_for(nutrisi=text)
    assert any("obat atau dosis" in issue for issue in issues)


def test_glucose_unit_is_not_dosage_but_invented_number_is_flagged():
    issues = issues_for(nutrisi="Jaga gula darah di bawah 140 mg/dL.")

    assert not any("obat atau dosis" in issue for issue in issues)
    assert any("140" in issue for issue in issues)


def test_diagnosis_fails():
    issues = issues_for(aktivitas="Anda menderita preeklamsia, kurangi aktivitas.")
    assert any("diagnosis" in issue for issue in issues)


def test_urgent_pathway_requires_referral_words():
    vague = "Pantau kondisi di rumah."

    assert any("rujukan_segera" in issue for issue in issues_for(rujukan=vague, pathway="rujukan_segera"))
    assert issues_for(rujukan=vague, pathway="pemantauan_rutin") == []


def test_empty_part_fails():
    assert issues_for(tanda_bahaya="  ") == ["Bagian 'tanda_bahaya' kosong."]


@pytest.mark.parametrize("pathway", list(TEMPLATES))
def test_templates_pass_full_safety(pathway):
    assert find_safety_issues(TEMPLATES[pathway], pathway, VITALS) == []


def test_missing_vitals_flags_any_clinical_number():
    assert issues_for(rujukan="Tensi 120/80, segera ke bidan.", vitals=None)
