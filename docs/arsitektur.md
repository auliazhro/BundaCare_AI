# Arsitektur BundaCare AI — Multi-Agent System (LangGraph)

Dokumen acuan bersama untuk orkestrasi. Semua anggota memakai **nama field State dan nama node di dokumen ini**. Perubahan nama field diumumkan dulu di grup sebelum di-commit.

## 1. Ringkasan

BundaCare AI membantu **skrining awal risiko kehamilan** dari 6 tanda vital (dataset UCI Maternal Health Risk). Pengguna sasaran: bidan atau kader posyandu *(asumsi, perlu disepakati kelompok)*. Sistem **bukan alat diagnosis**: setiap output memuat disclaimer.

| Komponen | Jenis | Pemilik | File |
| --- | --- | --- | --- |
| Agent 1 – Screening | Agen rule-based | Aulia | `src/nodes.py` (`screen_data`, `route_screening`) |
| Agent 2 – Classifier | Agen AI service (model ML) | Irham | `src/agent_2_classifier.py`, `train_model.py` |
| Agent 3 – Advisor | Agen LLM (Groq) | Vincent | `src/agent_3_advisor.py` |
| Agent 4 – Guideline Retriever | Agen RAG *(fase 2, opsional)* | Vincent / disepakati | `src/agent_4_retriever.py` |
| Node pendukung | Node rule-based | Vincent | `src/support_nodes.py` |
| Router (conditional edges) | Fungsi routing | Vincent | `src/routing.py` |
| Graf | StateGraph | Vincent | `src/graph.py` |

## 2. Alur graf (sesuai kode di `src/graph.py`)

Agent 3 dan Agent 5 jalan paralel (fan-out), lalu digabung di Agent 6 (fan-in). Revisi hanya menjalankan ulang advisor yang bagiannya bermasalah.

```mermaid
flowchart TD
    S([START]) --> A1[Agent 1: screening]
    A1 -->|invalid| RV[review_node]
    A1 -->|valid| A2[Agent 2: classifier]
    A2 -->|uncertain / error| RV
    A2 -->|high risk| EM[emergency_node]
    A2 -->|mid risk| MO[monitoring_node]
    A2 -->|low risk| RO[routine_node]
    EM & MO & RO --> A3[Agent 3: clinical_advisor]
    EM & MO & RO --> A5[Agent 5: nutrition_advisor]
    A3 --> SC[Agent 6: safety_check]
    A5 --> SC
    SC -->|lolos| RP[report_node]
    SC -->|"gagal, putaran < 2 (hanya agent yang salah)"| A3
    SC -->|"gagal, putaran < 2 (hanya agent yang salah)"| A5
    SC -->|gagal, putaran = 2| FB[fallback_node]
    FB --> RP
    RV --> RP
    RP --> E([END])
```

**Agent 4 (retriever, belum ada di kode):** disisipkan di antara node jalur dan kedua advisor. Agent 3 dan Agent 5 sudah membaca `guideline_context`, jadi selain edge itu tidak ada yang berubah.

```mermaid
flowchart LR
    EM[emergency/monitoring/routine] --> RT[Agent 4: retriever] --> A3[Agent 3] & A5[Agent 5]
```

## 3. Aturan routing

| Router | Setelah node | Kondisi | Tujuan |
| --- | --- | --- | --- |
| `route_screening` (sudah ada, milik Aulia) | `screening` | `is_valid` False atau `vitals` None | `review` |
| | | valid | `classifier` |
| `route_risk` | `classifier` | `needs_review` True (model error) atau `confidence < CONFIDENCE_THRESHOLD` | `review` |
| | | `risk_level == "high risk"` | `emergency` |
| | | `risk_level == "mid risk"` | `monitoring` |
| | | `risk_level == "low risk"` | `routine` |
| `route_safety` | `safety_check` | `safety_passed` True | `report` |
| | | gagal dan `revision_count < MAX_REVISIONS` | advisor yang bagiannya bermasalah (`clinical_advisor` dan/atau `nutrition_advisor`, lewat `group_issues_by_agent`); keduanya kalau masalahnya tidak menyebut bagian |
| | | gagal dan `revision_count >= MAX_REVISIONS` | `fallback` |

Konstanta di `src/config.py`:
- `CONFIDENCE_THRESHOLD = 0.6` (nilai sementara; final ditetapkan Irham dari hasil evaluasi)
- `MAX_REVISIONS = 2`

## 4. Kontrak State (`src/state.py`)

Field fase Agent 1 **sudah ada** dan tidak diubah. Field lain ditambahkan ke `MaternalState`, semuanya `NotRequired`.

| Field | Tipe | Ditulis oleh | Keterangan |
| --- | --- | --- | --- |
| `raw_vitals` | `dict[str, object]` | input | 6 kolom CSV, satuan asli (°F untuk suhu) |
| `vitals` | `Vitals \| None` | Agent 1 | data bersih (float) atau None |
| `is_valid` | `bool` | Agent 1 | |
| `validation_errors` | `dict[str, str]` | Agent 1 | per kolom |
| `validation_warnings` | `dict[str, str]` | Agent 1 | indikator klinis yang perlu ditinjau (tidak menolak data) |
| `risk_level` | `RiskLevel \| None` | Agent 2 | `"low risk"`, `"mid risk"`, `"high risk"` (sama persis dengan label dataset) |
| `probabilities` | `dict[str, float]` | Agent 2 | key = 3 label di atas, total ≈ 1 |
| `confidence` | `float` | Agent 2 | probabilitas kelas terpilih |
| `model_info` | `dict[str, str]` | Agent 2 | nama model, versi/tanggal training, `"DUMMY"` kalau masih stub |
| `needs_review` | `bool` | Agent 2 / router | True kalau model ragu atau gagal dimuat |
| `review_reason` | `str` | Agent 2 / `review_node` | alasan dikirim ke review |
| `care_pathway` | `CarePathway` | node jalur | `"rujukan_segera"`, `"pemantauan_ketat"`, `"pemantauan_rutin"`, `"tinjauan_manual"` |
| `alert_message` | `str \| None` | `emergency_node` | hanya untuk high risk |
| `guideline_context` | `list[dict[str, str]]` | Agent 4 (fase 2) | `{"source": ..., "text": ...}` |
| `recommendation` | `Annotated[Recommendation \| None, merge_dict]` | Agent 3 (`jadwal_kontrol`, `rujukan`, `tanda_bahaya`) + Agent 5 (`nutrisi`, `aktivitas`) / `fallback_node` (5 key) | reducer `merge_dict` menggabungkan bagian dari dua agent paralel; `None` me-reset |
| `advisor_modes` | `Annotated[dict[str, str] \| None, merge_dict]` | Agent 3 / Agent 5 / `fallback_node` | per agent, misalnya `{"clinical_advisor": "llm", "nutrition_advisor": "template"}`. Menggantikan `advisor_mode` |
| `safety_passed` | `bool` | `safety_check_node` | |
| `safety_issues` | `list[str]` | `safety_check_node` | dikirim balik ke Agent 3 / Agent 5 (dipilah `group_issues_by_agent`) sebagai umpan balik revisi |
| `revision_count` | `Annotated[int, take_latest]` | Agent 3 / Agent 5 | jumlah putaran advisor. Kedua agent menulis nilai lama + 1 di langkah yang sama; `take_latest` mengizinkan penulisan ganda itu |
| `final_report` | `dict[str, object]` | `report_node` | output akhir untuk UI |
| `trace` | `Annotated[list[str], append_trace]` | semua node | jejak node yang dilewati, untuk demo dan laporan. Urutan dua agent paralel bisa tertukar |

Setiap node **hanya mengembalikan field yang ia tulis** (partial update), dan menambahkan nama dirinya ke `trace`, misalnya `{"trace": ["classifier"]}`.

## 5. Tanggung jawab node pendukung (`src/support_nodes.py`)

| Node | Tugas | Output |
| --- | --- | --- |
| `review_node` | Data invalid atau model ragu. Tidak memanggil Advisor. | `care_pathway="tinjauan_manual"`, `review_reason` |
| `emergency_node` | High risk. Pesan peringatan berbasis `validation_warnings` + `risk_level`, tanpa diagnosis. | `care_pathway="rujukan_segera"`, `alert_message` |
| `monitoring_node` | Mid risk | `care_pathway="pemantauan_ketat"` |
| `routine_node` | Low risk | `care_pathway="pemantauan_rutin"` |
| `safety_check_node` | Cek rule-based output Agent 3 (lihat `agent3.md` bagian 5) | `safety_passed`, `safety_issues` |
| `fallback_node` | Revisi habis. Isi `recommendation` dengan template aman per `care_pathway`. | `recommendation`, `advisor_modes` (keduanya `"template"`) |
| `report_node` | Gabungkan semua field + disclaimer | `final_report` |

## 6. Struktur repo target

```text
BundaCare_AI/
├── data/Maternal Health Risk Data Set.csv
├── models/                     # model.pkl + metrics.json (Irham)
├── knowledge/                  # dokumen pedoman untuk RAG (fase 2)
├── docs/                       # arsitektur.md, agent2.md, agent3.md
├── scripts/eda.py
├── src/
│   ├── state.py                # diperluas sesuai bagian 4
│   ├── config.py
│   ├── nodes.py                # Agent 1 (Aulia)
│   ├── agent_2_classifier.py   # Agent 2 (Irham)
│   ├── agent_3_advisor.py      # Agent 3 (Vincent)
│   ├── agent_4_retriever.py    # Agent 4 (fase 2)
│   ├── support_nodes.py
│   ├── routing.py
│   └── graph.py
├── tests/
├── train_model.py              # Irham
├── app.py                      # Streamlit (setelah MVP)
├── langgraph.json
├── requirements.txt
├── .env.example
└── .gitignore
```

## 7. Tahapan

1. **MVP:** graf lengkap jalan di terminal dan `langgraph dev`. Agent 2 boleh masih stub, Agent 3 boleh masih mode template.
2. **Integrasi:** `model.pkl` asli dari Irham, Agent 3 pakai Groq.
3. **Fase 2 (opsional):** Agent 4 Retriever + `knowledge/`.
4. **UI:** Streamlit (input tunggal + batch CSV).
5. **Finalisasi:** semua jalur dites, screenshot LangSmith Studio, laporan.

## 8. Catatan terbuka

- Ada dua implementasi Agent 1 di repo (`src/nodes.py` dan `src/agent_1_screening.py`) dengan nama field berbeda. Arsitektur ini memakai `src/nodes.py`. Aulia memutuskan nasib file yang satunya.
- Versi Python tim perlu disamakan. Modul praktikum menyarankan 3.11 atau 3.12, sementara cache di repo menunjukkan Python 3.15.
- Target pengguna (bidan/kader) masih asumsi.
