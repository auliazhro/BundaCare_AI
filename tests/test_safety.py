import pytest

from src.agent_3_advisor import TEMPLATES
from src.safety import find_safety_issues, group_issues_by_agent
from src.support_nodes import safety_check_node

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


@pytest.mark.parametrize(
    "text",
    [
        "Minum paracetamol jika demam.",
        "Konsumsi nifedipin untuk menurunkan tekanan darah.",
        "Gunakan insulin sebelum makan.",
        "Sebaiknya konsumsi antibiotik.",
    ],
)
def test_medication_names_without_dosage_fail(text):
    issues = issues_for(nutrisi=text)
    assert any("obat atau dosis" in issue for issue in issues)


@pytest.mark.parametrize(
    "text",
    [
        "Ibu menderita hipertensi berat.",
        "Pasien mengalami preeklamsia, segera periksa.",
        "Hasil menunjukkan positif diabetes gestasional.",
    ],
)
def test_expanded_diagnosis_phrases_fail(text):
    issues = issues_for(rujukan=text)
    assert any("diagnosis" in issue for issue in issues)


def test_guideline_context_numbers_are_allowed_while_invented_numbers_still_fail():
    guidelines = [
        {"source": "Buku KIA", "text": "Rujuk bila tekanan darah mencapai 140/90 mmHg."}
    ]
    allowed_text = "Sesuai pedoman, tekanan darah 140/90 mmHg perlu segera dirujuk ke puskesmas."
    invented_text = "Jika tekanan darah 140/90 mmHg atau gula darah 11 mmol/L, segera ke puskesmas."

    assert find_safety_issues({**SAFE, "rujukan": allowed_text}, "pemantauan_ketat", VITALS, guidelines) == []

    issues = find_safety_issues({**SAFE, "rujukan": invented_text}, "pemantauan_ketat", VITALS, guidelines)
    assert len(issues) == 1
    assert "11" in issues[0]
    assert "140" not in issues[0]


def test_urgent_pathway_rejects_strenuous_activity_and_delayed_control():
    issues = issues_for(
        pathway="rujukan_segera",
        aktivitas="Lakukan olahraga berat dan jogging agar bugar.",
        jadwal_kontrol="Kontrol kembali bulan depan di puskesmas.",
    )
    assert any("aktivitas" in issue and "rujukan_segera" in issue for issue in issues)
    assert any("jadwal_kontrol" in issue and "rujukan_segera" in issue for issue in issues)


def test_urgent_pathway_allows_stopping_heavy_activity():
    issues = issues_for(
        pathway="rujukan_segera",
        aktivitas="Hentikan aktivitas berat dan segera istirahat.",
        jadwal_kontrol="Pemeriksaan ulang dilakukan hari ini juga.",
    )
    assert issues == []


def test_group_issues_by_agent_routes_clinical_and_nutrition_separately():
    issues = issues_for(
        nutrisi="Minum paracetamol setiap pagi.",
        rujukan="Anda menderita hipertensi, segera ke dokter.",
    )
    grouped = group_issues_by_agent(issues)

    assert len(grouped["nutrition_advisor"]) == 1
    assert "'nutrisi'" in grouped["nutrition_advisor"][0]
    assert len(grouped["clinical_advisor"]) == 1
    assert "'rujukan'" in grouped["clinical_advisor"][0]


def test_safety_check_node_passes_guideline_context():
    state = {
        "recommendation": {
            **SAFE,
            "rujukan": "Tekanan darah 140/90 mmHg sesuai pedoman harus segera ke puskesmas.",
        },
        "care_pathway": "rujukan_segera",
        "vitals": VITALS,
        "guideline_context": [
            {"source": "Pedoman ANC", "text": "Batas rujukan hipertensi adalah 140/90 mmHg."}
        ],
    }
    result = safety_check_node(state)

    assert result["safety_passed"] is True
    assert result["safety_issues"] == []
    assert result["trace"] == ["safety_check"]
