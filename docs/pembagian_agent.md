# Pembagian Tugas & Penjelasan 6 Agent — BundaCare AI (MaternalCare MAS)

**Kelompok:** From AI to AI  
**Anggota:**
- **Aulia Az Zahra** (`102062430013`) — Data Specialist, Lead Agent 1 & Agent 4 (RAG)
- **Irham Rusydiharjo** (`102062400054`) — AI Engineer, Lead Agent 2 & Agent 6 (Safety Critic)
- **Vincent Nathanael Ivanto** (`102062400014`) — MAS Orchestrator, Lead Agent 3, Agent 5 & UI

Dokumen ini merupakan lanjutan dari *Rencana Proyek Tugas Besar AI* dan selaras dengan kontrak state pada `docs/arsitektur.md`. Penomoran **Agent 1, Agent 2, dan Agent 3** dipertahankan utuh, lalu diperluas dengan **Agent 4, Agent 5, dan Agent 6** sehingga setiap anggota bertanggung jawab atas **2 agent**.

---

## 1. Ringkasan Matriks 6 Agent

| Agent | Nama Node | Jenis AI / Teknologi | Pemilik | File Utama | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Agent 1** | `screening` | Rule-based Validation | Aulia | `src/nodes.py`, `scripts/eda.py` | Selesai |
| **Agent 2** | `classifier` | AI Service (Random Forest ML) | Irham | `train_model.py`, `src/agent_2_classifier.py`, `models/` | Selesai |
| **Agent 3** | `clinical_advisor` | LLM (Groq) — *Paralel* | Vincent | `src/agent_3_advisor.py` | Perlu penyesuaian paralel + RAG |
| **Agent 4** | `retriever` | RAG (Pedoman Klinis Maternal) | Aulia | `knowledge/`, `src/agent_4_retriever.py` | Baru |
| **Agent 5** | `nutrition_advisor` | LLM (Groq) — *Paralel* | Vincent | `src/agent_5_nutrition.py` | Baru |
| **Agent 6** | `safety_check` | Guardrail Critic + Cyclic Loop | Irham | `src/safety.py`, `src/support_nodes.py` | Pondasi ada, siap upgrade |

*Node pendukung orkestrasi (non-agent):* `review_node`, `emergency_node`, `monitoring_node`, `routine_node`, `fallback_node`, dan `report_node` pada `src/support_nodes.py` serta router pada `src/routing.py`.

---

## 2. Diagram Alur Orkestrasi 6 Agent

Sistem menggabungkan empat pola orkestrasi LangGraph: **Sequential**, **Conditional Routing**, **Parallel Fan-Out/Fan-In**, dan **Cyclic Verification Loop**.

```mermaid
flowchart TD
    S([START]) --> A1["Agent 1: Screening & Validation"]
    A1 -->|invalid| RV["review_node"]
    A1 -->|valid| A2["Agent 2: Risk Classifier (ML)"]
    A2 -->|uncertain / error| RV
    A2 -->|high risk| EM["emergency_node"]
    A2 -->|mid risk| MO["monitoring_node"]
    A2 -->|low risk| RO["routine_node"]
    EM --> A4["Agent 4: Guideline Retriever (RAG)"]
    MO --> A4
    RO --> A4
    A4 --> A3["Agent 3: Clinical & Referral Advisor (LLM)"]
    A4 --> A5["Agent 5: Nutrition & Lifestyle Advisor (LLM)"]
    A3 --> A6["Agent 6: Safety Critic & Verifier"]
    A5 --> A6
    A6 -->|lolos| RP["report_node"]
    A6 -->|"gagal, revisi < 2"| A3
    A6 -->|"gagal, revisi < 2"| A5
    A6 -->|"gagal, revisi = 2"| FB["fallback_node"]
    FB --> RP
    RV --> RP
    RP --> E([END])
```

---

## 3. Penjelasan Lengkap Setiap Agent

### Agent 1 — Data Screening & Validation Agent (`screening`)
- **Pemilik:** Aulia Az Zahra
- **Jenis:** Rule-based Validation
- **File:** `src/nodes.py` (`screen_data`, `route_screening`), `scripts/eda.py`, `tests/test_aulia.py`
- **Input State:** `raw_vitals` (`Age`, `SystolicBP`, `DiastolicBP`, `BS`, `BodyTemp`, `HeartRate`)
- **Output State:** `vitals`, `is_valid`, `validation_errors`, `validation_warnings`, `trace`
- **Tugas Utama:**
  1. Memeriksa kelengkapan keenam atribut, memastikan tipe data numerik positif dan hingga, serta mengonversi ke `float` tanpa mengubah satuan asli dataset.
  2. Memvalidasi nilai terhadap batas operasional (`OPERATING_RANGES`) dan konsistensi klinis `SystolicBP > DiastolicBP`.
  3. Menghasilkan flag indikator klinis (`validation_warnings`), misalnya tekanan darah ≥ 140/90 mmHg, demam ≥ 100,4 °F, hipotermia < 95 °F, atau detak jantung di luar 63–115 bpm, tanpa menolak data yang valid.
- **Batasan:** Tidak melakukan prediksi risiko dan tidak memberikan diagnosis.
- **Alur Berikutnya:** Jika `valid` → **Agent 2**; jika `invalid` → `review_node` (`tinjauan_manual`).

---

### Agent 2 — Risk Classification AI Service Agent (`classifier`)
- **Pemilik:** Irham Rusydiharjo
- **Jenis:** AI Service (Machine Learning — `Pipeline(StandardScaler + RandomForestClassifier)`)
- **File:** `train_model.py`, `src/agent_2_classifier.py`, `models/model.pkl`, `models/metrics.json`, `tests/test_agent2.py`
- **Input State:** `vitals`
- **Output State:** `risk_level`, `probabilities`, `confidence`, `model_info`, `needs_review`, `review_reason` (jika gagal muat), `trace`
- **Tugas Utama:**
  1. Memuat model klasifikasi terlatih (`models/model.pkl`) sekali melalui cache (`@lru_cache`).
  2. Melakukan inferensi kelas risiko (`low risk`, `mid risk`, `high risk`) beserta distribusi probabilitas dan nilai `confidence`.
  3. Menangani kegagalan model secara aman (tanpa *exception*) dengan mengembalikan `needs_review=True` agar dialihkan ke tinjauan manual.
- **Batasan:** Tidak memvalidasi input mentah dan tidak menerapkan `CONFIDENCE_THRESHOLD` secara langsung (pemeriksaan ambang dilakukan oleh router `route_risk`).
- **Alur Berikutnya:** Jika `needs_review=True` atau `confidence < 0.60` → `review_node`; selain itu diarahkan ke `emergency_node` (`high risk`), `monitoring_node` (`mid risk`), atau `routine_node` (`low risk`).

---

### Agent 4 — Guideline Retriever Agent / RAG (`retriever`)
- **Pemilik:** Aulia Az Zahra
- **Jenis:** Retrieval-Augmented Generation (RAG)
- **File:** `knowledge/`, `src/agent_4_retriever.py`, `tests/test_retriever.py`
- **Input State:** `care_pathway`, `risk_level`, `validation_warnings`, `vitals`
- **Output State:** `guideline_context` (daftar `{"source": ..., "text": ...}`), `trace`
- **Tugas Utama:**
  1. Mengelola korpus pedoman kesehatan maternal resmi (mis. ringkasan Buku KIA, Pedoman Pelayanan Antenatal / ANC Kemenkes RI, dan panduan WHO) pada folder `knowledge/`.
  2. Menyusun query kontekstual berdasarkan jalur perawatan (`care_pathway`) dan indikator klinis yang muncul pada `validation_warnings` (mis. hipertensi kehamilan, hiperglikemia, atau demam).
  3. Mengambil potongan pedoman paling relevan untuk menjadi landasan faktual (*grounding*) bagi Agent 3 dan Agent 5 agar mengurangi risiko halusinasi LLM.
- **Batasan:** Hanya mengambil dan menyusun konteks pedoman; tidak menulis rekomendasi akhir ke pasien.
- **Alur Berikutnya:** Fan-out **paralel** ke **Agent 3** dan **Agent 5**.

---

### Agent 3 — Clinical Advisory & Referral Agent (`clinical_advisor`)
- **Pemilik:** Vincent Nathanael Ivanto
- **Jenis:** LLM Agent (Groq API + Structured Output / Fallback Template)
- **File:** `src/agent_3_advisor.py`, `tests/test_agent3.py`
- **Input State:** `vitals`, `risk_level`, `care_pathway`, `validation_warnings`, `alert_message`, `guideline_context`, `safety_issues` (saat revisi)
- **Output State:** bagian klinis `recommendation` (`jadwal_kontrol`, `rujukan`, `tanda_bahaya`), `advisor_mode`, `revision_count`, `trace`
- **Tugas Utama:**
  1. Menyusun rekomendasi klinis non-diagnosis berupa jadwal kontrol kehamilan, arahan rujukan fasilitas kesehatan (bidan/puskesmas/rumah sakit), dan daftar tanda bahaya yang harus diwaspadai.
  2. Mengacu pada `guideline_context` dari Agent 4 dan mematuhi tingkat urgensi `care_pathway` (khususnya arahan rujukan segera pada `rujukan_segera`).
  3. Melakukan perbaikan output apabila menerima umpan balik `safety_issues` dari Agent 6.
- **Batasan:** Tidak meresepkan dosis obat, tidak memberikan diagnosis medis, dan tidak menangani detail menu nutrisi/aktivitas (ditangani Agent 5).
- **Alur Berikutnya:** Fan-in ke **Agent 6 (`safety_check`)**.

---

### Agent 5 — Nutrition & Lifestyle Advisory Agent (`nutrition_advisor`)
- **Pemilik:** Vincent Nathanael Ivanto
- **Jenis:** LLM Agent (Groq API — berjalan **paralel** dengan Agent 3)
- **File:** `src/agent_5_nutrition.py`, `tests/test_agent5.py`
- **Input State:** `vitals`, `risk_level`, `care_pathway`, `validation_warnings`, `guideline_context`, `safety_issues` (saat revisi)
- **Output State:** bagian gaya hidup `recommendation` (`nutrisi`, `aktivitas`), `trace`
- **Tugas Utama:**
  1. Berjalan secara paralel bersama Agent 3 untuk menyusun panduan nutrisi kehamilan dan rekomendasi aktivitas fisik/istirahat yang sesuai dengan kondisi fisiologis pasien (mis. pola makan rendah natrium untuk tekanan darah tinggi atau pengendalian indeks glikemik untuk gula darah tinggi).
  2. Mengacu pada pedoman resmi dari `guideline_context` (Agent 4) tanpa mencantumkan dosis obat atau suplemen spesifik.
  3. Memperbaiki bagian `nutrisi`/`aktivitas` jika ada catatan pelanggaran dari Agent 6.
- **Batasan:** Tidak memberikan instruksi rujukan darurat atau diagnosis klinis.
- **Alur Berikutnya:** Fan-in ke **Agent 6 (`safety_check`)**.

---

### Agent 6 — Safety Critic & Verification Agent (`safety_check`)
- **Pemilik:** Irham Rusydiharjo
- **Jenis:** Clinical Guardrail Critic (Rule-based Audit + Cyclic Revision Controller)
- **File:** `src/safety.py`, `safety_check_node` & `fallback_node` di `src/support_nodes.py`, `tests/test_safety.py`
- **Input State:** `recommendation` (gabungan Agent 3 & Agent 5), `care_pathway`, `vitals`, `guideline_context`, `revision_count`
- **Output State:** `safety_passed`, `safety_issues`, `trace`
- **Tugas Utama:**
  1. Mengaudit kelengkapan kelima bagian rekomendasi (`nutrisi`, `aktivitas`, `jadwal_kontrol`, `rujukan`, `tanda_bahaya`).
  2. Memblokir rekomendasi yang melanggar keamanan klinis: pencantuman dosis obat (`mg`, `tablet`, `kapsul`, `ml` obat), klaim diagnosis (`anda menderita`, `didiagnosis`), angka klinis karangan yang tidak sesuai tanda vital pasien, serta memastikan kata kunci rujukan wajib muncul pada jalur `rujukan_segera`.
  3. Mengendalikan **cyclic revision loop**: jika audit gagal dan `revision_count < MAX_REVISIONS (2)`, mengembalikan `safety_issues` agar Agent 3 & Agent 5 merevisi output; jika gagal setelah 2 revisi, mengalihkan ke `fallback_node` (template klinis aman terverifikasi).
- **Batasan:** Tidak memproduksi rekomendasi baru dari awal; bertindak sebagai pengawas mutu dan pengendali keselamatan akhir sebelum `report_node`.
- **Alur Berikutnya:** `lolos` → `report_node`; `gagal (revisi < 2)` → revisi ke Agent 3 & Agent 5; `gagal (revisi = 2)` → `fallback_node` → `report_node`.

---

## 4. Ringkasan Tanggung Jawab per Anggota Kelompok

### Aulia Az Zahra (`102062430013`)
- **Agent:** Agent 1 (`screening`) + Agent 4 (`retriever` / RAG)
- **Deliverable Kode:** `src/nodes.py`, `scripts/eda.py`, `knowledge/`, `src/agent_4_retriever.py`, `tests/test_aulia.py`, `tests/test_retriever.py`
- **Deliverable Laporan:** Bab 1 (Latar Belakang & Studi Kasus) dan Bab 2 (Analisis Data, Preprocessing & Basis Pengetahuan RAG)

### Irham Rusydiharjo (`102062400054`)
- **Agent:** Agent 2 (`classifier` / ML AI Service) + Agent 6 (`safety_check` / Safety Critic)
- **Deliverable Kode:** `train_model.py`, `src/agent_2_classifier.py`, `models/model.pkl`, `models/metrics.json`, `src/safety.py`, `safety_check_node`/`fallback_node` di `src/support_nodes.py`, `tests/test_agent2.py`, `tests/test_safety.py`
- **Deliverable Laporan:** Bab 3 (Metodologi Pelatihan Model AI, Hasil Evaluasi, Kalibrasi Confidence & Guardrail Keselamatan — draf awal di `docs/bab3_agent2.md`)

### Vincent Nathanael Ivanto (`102062400014`)
- **Agent:** Agent 3 (`clinical_advisor`) + Agent 5 (`nutrition_advisor`, paralel) + Orkestrasi MAS & UI
- **Deliverable Kode:** `src/agent_3_advisor.py`, `src/agent_5_nutrition.py`, `src/state.py`, `src/graph.py`, `src/routing.py`, `langgraph.json`, `app.py` (Streamlit), `tests/test_agent3.py`, `tests/test_agent5.py`, `tests/test_graph.py`
- **Deliverable Laporan:** Bab 4 (Arsitektur Multi-Agent System 6 Agent, Visualisasi LangSmith Studio & Antarmuka Pengguna)

---

## 5. Catatan Kontrak State untuk Fan-Out / Fan-In Paralel

Agar **Agent 3** dan **Agent 5** dapat berjalan paralel tanpa saling menimpa field `recommendation` di LangGraph:
- Opsi yang direkomendasikan di `src/state.py`: tambahkan reducer penggabungan dictionary pada field `recommendation` (misalnya `merge_recommendation`), **atau** simpan output sementara ke `clinical_recommendation` (Agent 3) dan `nutrition_recommendation` (Agent 5) lalu gabungkan di awal Agent 6 (`safety_check`).
- Perubahan skema pada `src/state.py` disepakati terlebih dahulu oleh ketiga anggota sebelum di-commit ke branch `main`.
