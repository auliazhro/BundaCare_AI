# BundaCare AI — Dokumentasi Teknis

Sistem multi-agent (LangGraph) untuk skrining awal risiko kehamilan dari 6 tanda vital.
Dokumen ini menggabungkan dan menggantikan `arsitektur.md`, `agent2.md`, `agent3.md`,
`pembagian_agent.md`, dan `README_AGENT_1.md`. Isinya mengikuti kode di branch `main`.

Draf laporan ada terpisah di [`docs/laporan/`](laporan/).

## Daftar isi
1. [Ringkasan proyek](#1-ringkasan-proyek)
2. [Tim dan pembagian tugas](#2-tim-dan-pembagian-tugas)
3. [Struktur repo](#3-struktur-repo)
4. [Arsitektur graf](#4-arsitektur-graf)
5. [Kontrak state](#5-kontrak-state)
6. [Detail agent dan node](#6-detail-agent-dan-node)
7. [Dataset dan model (Agent 2)](#7-dataset-dan-model-agent-2)
8. [Konfigurasi](#8-konfigurasi)
9. [Menjalankan dan menguji](#9-menjalankan-dan-menguji)
10. [Keterbatasan dan catatan terbuka](#10-keterbatasan-dan-catatan-terbuka)

---

## 1. Ringkasan proyek

| | |
|---|---|
| Mata kuliah | Artificial Intelligence (Tugas Besar), kelompok **From AI to AI** |
| Domain | Kesehatan ibu hamil: skrining awal risiko kehamilan |
| Pengguna sasaran | Bidan dan kader posyandu *(asumsi kelompok)* |
| Dataset | [UCI Maternal Health Risk](https://archive.ics.uci.edu/dataset/863/maternal+health+risk): `Age`, `SystolicBP`, `DiastolicBP`, `BS` (mmol/L), `BodyTemp` (°F), `HeartRate` → `RiskLevel` (low/mid/high risk) |
| Teknologi | LangGraph, LangChain, scikit-learn, Groq (`openai/gpt-oss-120b`), TF-IDF RAG, Streamlit, LangSmith |

Sistem ini **bukan alat diagnosis**. Setiap laporan memuat disclaimer:

> Hasil ini adalah skrining awal berbasis data dan bukan diagnosis medis. Keputusan klinis tetap di tangan tenaga kesehatan.

Bobot penilaian: kompleksitas orkestrasi MAS 40%, ketepatan solusi 20%, kesesuaian instruksi 20%, keberhasilan fungsional 20%.

---

## 2. Tim dan pembagian tugas

| Anggota | Agent | Kode utama | Laporan |
|---|---|---|---|
| **Aulia Az Zahra** (102062430013) | Agent 1 Screening, Agent 4 Retriever (RAG) | `src/nodes.py`, `src/agent_4_retriever.py`, `knowledge/`, `scripts/eda.py` | Bab 1–2 |
| **Irham Rusydiharjo** (102062400054) | Agent 2 Classifier (ML), Agent 6 Safety Critic | `src/agent_2_classifier.py`, `scripts/train_model.py`, `models/`, `src/safety.py` | Bab 3 |
| **Vincent Nathanael Ivanto** (102062400014) | Agent 3 Clinical Advisor, Agent 5 Nutrition Advisor, orkestrasi, UI | `src/agent_3_advisor.py`, `src/agent_5_nutrition.py`, `src/graph.py`, `src/routing.py`, `src/state.py`, `app.py` | Bab 4 |

| Agent | Node | Jenis |
|---|---|---|
| Agent 1 | `screening` | Validasi rule-based |
| Agent 2 | `classifier` | AI service (Random Forest) |
| Agent 3 | `clinical_advisor` | LLM (Groq), paralel |
| Agent 4 | `retriever` | RAG TF-IDF atas pedoman |
| Agent 5 | `nutrition_advisor` | LLM (Groq), paralel |
| Agent 6 | `safety_check` | Guardrail rule-based + pengendali loop revisi |

Perubahan kontrak bersama (`src/state.py`, nama node) disepakati bertiga sebelum masuk `main`.

---

## 3. Struktur repo

```text
BundaCare_AI/
├── app.py                  # UI Streamlit bertahap (sambutan, peran, isi data, hasil + chat, cara kerja agent, CSV)
├── main.py                 # demo CLI: 5 skenario jalur
├── langgraph.json          # entry LangSmith Studio (graph: bundacare)
├── requirements.txt        # Python 3.13
├── .env.example            # GROQ_* dan LANGSMITH_*
├── .streamlit/config.toml  # tema UI
├── frontend/               # CSS, maskot bergerak, dan penggambar diagram alur
├── alur_agent/             # komponen diagram agent yang bisa diklik
├── simulasi_puskesmas/     # komponen 3D (Three.js lokal) di halaman cara kerja agent
├── data/                   # dataset UCI (CSV)
├── knowledge/              # korpus pedoman untuk Agent 4 (jangan digabung: dibaca per file)
├── models/                 # model.pkl + metrics.json (hasil scripts/train_model.py)
├── docs/
│   ├── DOKUMENTASI.md      # dokumen ini
│   └── laporan/            # draf bab laporan
├── scripts/
│   ├── eda.py              # profil dataset + hasil skrining per baris
│   └── train_model.py      # training & evaluasi Agent 2
├── src/
│   ├── state.py            # kontrak state + reducer
│   ├── config.py           # konstanta (ambang, pola safety, Groq)
│   ├── graph.py            # StateGraph
│   ├── routing.py          # 3 router conditional edge
│   ├── support_nodes.py    # review/emergency/monitoring/routine/safety_check/fallback/report
│   ├── nodes.py            # Agent 1
│   ├── agent_2_classifier.py
│   ├── agent_3_advisor.py
│   ├── agent_4_retriever.py
│   ├── agent_5_nutrition.py
│   ├── safety.py           # aturan Agent 6
│   ├── agent_7_chat.py     # node chatbot keluhan
│   ├── chat_graph.py       # graf chatbot
│   ├── simulation.py       # catatan node -> adegan simulasi
│   └── llm.py              # pemanggilan Groq bersama (Agent 3, 5 & 7)
└── tests/                  # pytest (conftest mematikan Groq agar tes offline)
```

---

## 4. Arsitektur graf

Empat pola orkestrasi: **sequential**, **conditional routing** (3 router), **paralel fan-out/fan-in**, dan **loop revisi siklik**.

```mermaid
flowchart TD
    S([START]) --> A1[Agent 1: screening]
    A1 -->|invalid| RV[review]
    A1 -->|valid| A2[Agent 2: classifier]
    A2 -->|ragu / gagal| RV
    A2 -->|high risk| EM[emergency]
    A2 -->|mid risk| MO[monitoring]
    A2 -->|low risk| RO[routine]
    EM & MO & RO --> A4[Agent 4: retriever]
    A4 --> A3[Agent 3: clinical_advisor]
    A4 --> A5[Agent 5: nutrition_advisor]
    A3 --> A6[Agent 6: safety_check]
    A5 --> A6
    A6 -->|lolos| RP[report]
    A6 -->|"gagal, putaran < 2 (hanya agent yang salah)"| A3
    A6 -->|"gagal, putaran < 2 (hanya agent yang salah)"| A5
    A6 -->|gagal, putaran = 2| FB[fallback]
    FB --> RP
    RV --> RP
    RP --> E([END])
```

### Router

| Router | Setelah | Kondisi → tujuan |
|---|---|---|
| `route_screening` (Agent 1) | `screening` | `is_valid` dan `vitals` ada → `classifier`; selain itu → `review` |
| `route_risk` | `classifier` | `needs_review`, label tak dikenal, atau `confidence` < `CONFIDENCE_THRESHOLD` (juga NaN/None) → `review`; `high risk` → `emergency`; `mid risk` → `monitoring`; `low risk` → `routine` |
| `route_safety` | `safety_check` | lolos → `report`; `revision_count` ≥ `MAX_REVISIONS` → `fallback`; selain itu → advisor yang bagiannya bermasalah (lewat `group_issues_by_agent`), atau keduanya kalau masalahnya tidak menyebut bagian |

**Paralel:** Agent 3 dan Agent 5 jalan bersamaan setelah Agent 4. `safety_check` berjalan sekali setelah keduanya selesai. Saat revisi hanya satu advisor yang dijalankan ulang, dan bagian advisor lain yang sudah lolos dipertahankan.

**Jejak:** setiap node menambah namanya ke `trace`, misalnya
`screening → classifier → emergency → retriever → clinical_advisor → nutrition_advisor → safety_check → report`.
Urutan dua advisor paralel bisa tertukar.

---

## 5. Kontrak state

`MaternalState` (`src/state.py`). Semua field `NotRequired`. Setiap node hanya mengembalikan field yang ia tulis.

| Field | Tipe / reducer | Ditulis oleh | Keterangan |
|---|---|---|---|
| `raw_vitals` | `dict[str, object]` | input | 6 kolom CSV, satuan asli (suhu °F) |
| `vitals` | `Vitals \| None` | Agent 1 | data bersih (float) atau None |
| `is_valid` | `bool` | Agent 1 | |
| `validation_errors` | `dict[str, str]` | Agent 1 | pesan per kolom |
| `validation_warnings` | `dict[str, str]` | Agent 1 | indikator klinis, tidak menolak data |
| `risk_level` | `"low risk" \| "mid risk" \| "high risk" \| None` | Agent 2 | sama dengan label dataset |
| `probabilities` | `dict[str, float]` | Agent 2 | 3 label, total ≈ 1 |
| `confidence` | `float` | Agent 2 | probabilitas kelas terpilih |
| `model_info` | `dict[str, str]` | Agent 2 | nama model, tanggal training |
| `needs_review` | `bool` | Agent 2 | True kalau model gagal |
| `review_reason` | `str` | Agent 2 / `review` | alasan tinjauan manual |
| `care_pathway` | `rujukan_segera \| pemantauan_ketat \| pemantauan_rutin \| tinjauan_manual` | node jalur | |
| `alert_message` | `str \| None` | `emergency` | hanya high risk |
| `guideline_context` | `list[{source, text}]` | Agent 4 | dibaca Agent 3, 5, 6 |
| `recommendation` | `Recommendation \| None`, reducer `merge_dict` | Agent 3 (3 bagian) + Agent 5 (2 bagian) / `fallback` | `nutrisi`, `aktivitas`, `jadwal_kontrol`, `rujukan`, `tanda_bahaya` |
| `advisor_modes` | `dict[str, "llm" \| "template"]`, reducer `merge_dict` | Agent 3, 5 / `fallback` | mode per agent |
| `revision_count` | `int`, reducer `take_latest` | Agent 3, 5 | jumlah putaran advisor; dua penulis paralel menulis nilai sama |
| `safety_passed` | `bool` | Agent 6 | |
| `safety_issues` | `list[str]` | Agent 6 | umpan balik revisi, tiap pesan menyebut bagiannya |
| `final_report` | `dict` | `report` | output akhir untuk UI/CLI |
| `trace` | `list[str]`, reducer `append_trace` | semua node | dimulai ulang tiap run baru |

`screening` me-reset field hasil run sebelumnya (`PER_RUN_RESET` di `graph.py`), jadi run ulang di thread yang sama (misalnya LangSmith Studio) tidak mewarisi hasil lama.

Konfigurasi per run: `graph.invoke(input, config={"configurable": {"use_llm": False}})` memaksa Agent 3 dan 5 memakai template (dipakai batch CSV di UI).

---

## 6. Detail agent dan node

### 6.1 Agent 1 — Screening (`src/nodes.py`)
- Memeriksa kelengkapan 6 fitur, menerima angka atau teks numerik, mengubahnya ke `float`, dan mensyaratkan nilai positif dan hingga. Satuan tidak dikonversi.
- **Batas operasional** (menolak input): `Age` 10–70 tahun, `SystolicBP` 60–240 mmHg, `DiastolicBP` 40–150 mmHg, `BS` 2–35 mmol/L, `BodyTemp` 94–106 °F, `HeartRate` 40–180 bpm, serta sistolik harus lebih besar dari diastolik. Ini cek kewajaran, bukan rentang normal.
- **Indikator klinis** (`validation_warnings`, tidak menolak): tekanan darah ≥ 140/90 (berat ≥ 160/110), suhu < 95 °F atau ≥ 100,4 °F, detak jantung di luar 63–115 bpm, dan catatan bahwa `BS` butuh konteks puasa/setelah makan.
- Sumber: [UCI](https://archive.ics.uci.edu/dataset/863/maternal+health+risk), [Green et al. 2020](https://pubmed.ncbi.nlm.nih.gov/32028507/), [AHA/ACC 2025](https://www.jacc.org/doi/10.1016/j.jacc.2025.05.007), [ADA](https://diabetes.org/living-with-diabetes/pregnancy), [NHS Hypothermia](https://www.nhs.uk/conditions/hypothermia/).
- Tes: `tests/test_agent1.py`. Profil dataset: `python -m scripts.eda`.

### 6.2 Agent 2 — Classifier (`src/agent_2_classifier.py`)
- Memuat `models/model.pkl` (Pipeline scaler + model) sekali lewat cache, lalu memprediksi `risk_level`, `probabilities` (label dari `model.classes_`), dan `confidence`.
- Model hilang atau gagal → tidak raise; mengembalikan `needs_review=True` + `review_reason`, sehingga graf mengarah ke `review`.
- Tidak menerapkan ambang sendiri; ambang diterapkan `route_risk`. Detail training di bagian 7.

### 6.3 Node jalur (`src/support_nodes.py`)
| Node | Output |
|---|---|
| `review` | `care_pathway="tinjauan_manual"`, `review_reason` (data invalid / model gagal / keyakinan rendah) |
| `emergency` | `care_pathway="rujukan_segera"`, `alert_message` |
| `monitoring` | `care_pathway="pemantauan_ketat"` |
| `routine` | `care_pathway="pemantauan_rutin"` |
| `report` | `final_report`: input, hasil validasi, hasil model, jalur, peringatan, rekomendasi, mode advisor, hasil safety, trace, disclaimer |

### 6.4 Agent 4 — Retriever / RAG (`src/agent_4_retriever.py`)
- Korpus: `knowledge/*.md`, dipecah per bagian `## Judul`. Baris `Sumber: ...` menjadi sumber kutipan.
- Query dibangun dari `care_pathway`, `risk_level`, `validation_warnings`, dan `vitals`. Pencarian memakai TF-IDF + cosine similarity, top-k = 4, tanpa API eksternal.
- Kalau korpus kosong atau gagal, mengembalikan satu pedoman umum (`FALLBACK_GUIDELINE`).
- Output: `guideline_context = [{"source": ..., "text": ...}]`. Hanya menyusun konteks, tidak menulis saran.
- Tes: `tests/test_retriever.py`.

### 6.5 Agent 3 — Clinical Advisor (`src/agent_3_advisor.py`)
- Menulis `jadwal_kontrol`, `rujukan`, `tanda_bahaya`.
- Groq (`ChatGroq` + structured output) lewat `src/llm.py`. Tanpa `GROQ_API_KEY`/`GROQ_MODEL`, saat Groq error, atau saat state rusak → template statis per jalur (`TEMPLATES`, juga dipakai Agent 5 dan `fallback`).
- Prompt memuat jalur perawatan, risiko + keyakinan, tanda vital beserta satuan, indikator klinis, peringatan darurat, pedoman Agent 4 beserta sumber, dan masalah dari Agent 6 yang menyangkut bagiannya.
- Larangan di prompt: diagnosis pasti, nama obat/dosis, angka ambang yang tidak ada di data pasien atau pedoman.

### 6.6 Agent 5 — Nutrition Advisor (`src/agent_5_nutrition.py`)
- Menulis `nutrisi` dan `aktivitas`, paralel dengan Agent 3, dengan pola Groq + fallback yang sama.
- Diet khusus hanya boleh berasal dari pedoman Agent 4; tanpa pedoman hanya saran gizi seimbang umum. Jalur `rujukan_segera`: hanya saran istirahat dan pendampingan keluarga.

### 6.7 Agent 6 — Safety Critic (`src/safety.py`, `safety_check` di `support_nodes.py`)
Aturan rule-based (pola di `src/config.py`):
1. Kelima bagian rekomendasi terisi.
2. Tidak ada nama obat atau pola dosis (`mg`, `tablet`, `kapsul`, `dosis`; `ml`/`x sehari` hanya dekat kata obat, sehingga "makan 3x sehari" tetap boleh).
3. Tidak ada frasa diagnosis ("anda menderita", "didiagnosis", "mengalami preeklamsia", ...).
4. Tidak ada angka klinis karangan: angka bersatuan klinis atau pola tensi harus sama dengan tanda vital pasien atau tertulis di pedoman Agent 4. Aturan ini ditambahkan setelah uji nyata Groq mengarang ambang "140/90 mmHg, gula darah 11 mmol/L".
5. Jalur `rujukan_segera`: bagian rujukan wajib menyebut fasilitas kesehatan, aktivitas berat dilarang, dan kontrol tidak boleh ditunda.

Gagal → `safety_issues` dikirim balik ke advisor yang bersangkutan, maksimal 2 putaran, lalu `fallback` mengganti rekomendasi dengan template aman.

### 6.8 Agent 7 — Chat Orchestrator (`src/agent_7_chat.py`, graf `src/chat_graph.py`)
Graf kedua (`bundacare_chat` di `langgraph.json`) untuk **keluhan khusus setelah skrining**. Alurnya: ibu mengisi form tanda vital → graf skrining (Agent 1–6) menampilkan hasil → sesi chat dibuka. UI mengirim `final_report` sekali sebagai `last_report`; chat tidak menjalankan ulang skrining dan tidak menerima angka vital.

```python
chat.invoke({"messages": [("user", teks)], "last_report": final_report}, config)  # pesan pertama
chat.invoke({"messages": [("user", teks)]}, config)                               # pesan berikutnya
```

```mermaid
flowchart TD
    S([START]) --> R[router]
    R -->|kata tanda bahaya| D[darurat] --> E([END])
    R -->|keluhan / pertanyaan| C[cari_pedoman] --> J[jawab] --> CJ[cek_jawaban]
    CJ -->|gagal aturan Agent 6, maks 1x| J
    CJ --> E
```

- **router**: berbasis aturan. Kata tanda bahaya Buku KIA tanpa negasi (perdarahan, kejang, ketuban pecah, nyeri ulu hati *hebat*, ...; "tidak ada perdarahan" tidak dihitung) → `darurat`; selain itu → `tanya`. Keluhan umum seperti nyeri ulu hati setelah makan atau kaki bengkak saat lama berdiri sengaja tidak dianggap darurat.
- **darurat**: balasan template rujukan segera + nomor 119, tanpa LLM.
- **cari_pedoman**: TF-IDF atas `knowledge/*.md` dengan pertanyaan sebagai query (top 3). Keluhan umum diambil dari `knowledge/keluhan_umum_kehamilan.md` (WHO ANC 2016 Bab D).
- **jawab**: Groq menjawab hanya dari potongan pedoman + riwayat 6 pesan + hasil skrining; `relevan=false` → jawaban "belum tercakup pedoman". Tanpa Groq → kutip pedoman teratas.
- **cek_jawaban**: aturan Agent 6 (obat/dosis, diagnosis, angka karangan). Gagal → revisi 1x → masih gagal → template.

Di Streamlit, chat muncul di bawah hasil skrining pada halaman hasil. `app.py` menyimpan percakapan di `session_state["visit"]` dan mengirim seluruhnya setiap giliran, jadi tidak memakai checkpointer. Skrining baru memulai percakapan baru.

Coba di terminal (tanpa hasil skrining): `python -m src.chat_graph`.

### 6.9 Simulasi puskesmas (`src/simulation.py`, `simulasi_puskesmas/`)
Halaman "Cara kerja agent" punya diagram alur yang bisa diklik (`alur_agent/`) dan simulasi 3D yang memutar ulang pemeriksaan terakhir. Ibu duduk menunggu, sedangkan petugas yang mengantar berkas antar-loket. Setelah hasil keluar, ibu pindah sekali ke ruang konsultasi (Agent 7). Di langkah itu ada kotak keluhan yang dijawab graf chat yang sama dengan halaman hasil.

Untuk kasus `emergency`, semua agent menyelesaikan datanya dulu sampai loket hasil, lalu ibu naik ambulans dan dibawa ke UGD. Adegan ambulans hanya di simulasi. Urutan node di graf tidak berubah.

| Tempat | Node |
|---|---|
| Pintu masuk | input form |
| Skrining data | `screening` |
| Analisis risiko | `classifier` |
| Triase (lampu merah / kuning / hijau / oranye) | `emergency` / `monitoring` / `routine` / `review` |
| Rak pedoman | `retriever` |
| Poli KIA dan Poli gizi | `clinical_advisor` dan `nutrition_advisor` (bersamaan) |
| Verifikasi | `safety_check`, `fallback` |
| Loket hasil | `report` |
| Ambulans ke UGD | setelah `report` jika jalurnya `emergency`, atau tanda bahaya di chat |
| Konsultasi | percakapan terakhir dengan Agent 7 |

- `run_with_events` menjalankan graf sekali dengan `graph.stream` dan mencatat output tiap node sesuai urutan. Revisi terlihat sebagai adegan tersendiri.
- `build_scenes` mengubah catatan itu menjadi daftar adegan. Node yang tidak berjalan tidak punya adegan. Adegan terakhir selalu ruang konsultasi; jawabannya hanya muncul kalau Ibu sudah bertanya di chat.
- `simulasi_puskesmas/` adalah komponen Streamlit: `world.js` (ruang dan gerakan), `main.js` (pemutaran dan panel). Three.js r160 (lisensi MIT) disimpan lokal, jadi simulasi tidak butuh internet.

---

## 7. Dataset dan model (Agent 2)

Training: `python -m scripts.train_model` → `models/model.pkl` + `models/metrics.json`.

| Tahap data | Baris |
|---|---|
| Dataset mentah | 1.014 |
| Setelah buang duplikat persis | 452 (562 duplikat) |
| Konflik label (35 kombinasi fitur) | 36 baris dibuang; kebijakan: label paling berisiko menang |
| Ditolak batas Agent 1 | 1 |
| **Data final** | **415** (low 203 · mid 100 · high 112), train 332 · test 83, stratified, `random_state=42` |

Duplikat wajib dibuang sebelum split: akurasi Random Forest turun dari 85,1% (bocor) ke ±66% setelah dedup.

**Perbandingan model (5-fold CV pada data train):**

| Model | Akurasi | Macro F1 | Recall high risk |
|---|---|---|---|
| Logistic Regression | 61,4% | 0,582 | 66,7% |
| **Random Forest (dipilih)** | 67,5% | 0,637 | **81,1%** |
| SVM | 69,0% | 0,626 | 80,0% |

Kriteria pemilihan: **recall high risk tertinggi**, karena melewatkan ibu berisiko tinggi lebih berbahaya daripada salah alarm.

**Test set:** akurasi 62,7%, macro F1 0,616, recall high risk 77,3%, presisi high risk 85,0%.

**Ambang keyakinan `CONFIDENCE_THRESHOLD = 0.60`** (dikalibrasi di test set): 69,9% kasus dirouting otomatis (akurasinya naik dari 62,7% ke 70,7%), 45,2% prediksi salah tertangkap ke tinjauan manual, dan 90,9% kasus high risk tertangani aman (darurat atau tinjauan).

Rincian lengkap dan pembahasan: [`docs/laporan/bab3_agent2.md`](laporan/bab3_agent2.md).

---

## 8. Konfigurasi

**`.env`** (salin dari `.env.example`, jangan di-commit):

| Variabel | Fungsi |
|---|---|
| `GROQ_API_KEY`, `GROQ_MODEL` | wajib keduanya agar Agent 3/5 memakai LLM; model yang dipakai: `openai/gpt-oss-120b` |
| `LANGSMITH_API_KEY`, `LANGSMITH_TRACING`, `LANGSMITH_PROJECT` | trace ke LangSmith. Kalau tracing `true` tapi key kosong, muncul error 401 (tidak mengganggu hasil) |

**`src/config.py`:** `CONFIDENCE_THRESHOLD` (0.60), `MAX_REVISIONS` (2), `GROQ_TEMPERATURE` (0.2), `GROQ_TIMEOUT_SECONDS` (15), `GROQ_MAX_RETRIES` (1), pola safety, dan `DISCLAIMER`.

---

## 9. Menjalankan dan menguji

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt        # pertama kali bisa > 10 menit
copy .env.example .env                 # lalu isi key

python main.py                         # 5 skenario jalur di terminal
streamlit run app.py                   # UI di http://localhost:8501
langgraph dev                          # graf di LangSmith Studio
pytest -q                              # semua tes (offline, tanpa Groq)
python -m scripts.eda                  # profil dataset
python -m scripts.train_model          # latih ulang model (menimpa models/)
```

Jalankan semua perintah dari root proyek.

---

## 10. Keterbatasan dan catatan terbuka

**Keterbatasan:**
- Dataset kecil (415 baris bersih), berasal dari Bangladesh, suhu dalam °F, dan ada label yang bertentangan. Akurasi model ±63–68%.
- Aturan safety berbasis regex: angka yang ditulis dengan kata ("sebelas") atau saran yang kurang tepat secara klinis tanpa kata terlarang tidak tertangkap.
- Korpus pedoman masih ringkasan pendek; kualitas saran LLM bergantung pada cakupannya.

**Catatan terbuka:**
- Simulasi puskesmas memutar ulang hasil setelah graf selesai, bukan tampilan langsung saat agen bekerja.
- Chatbot: pencarian TF-IDF memakai salinan logika Agent 4 (`retrieve_for_question`) dan pengecekan memakai `find_safety_issues` dengan jawaban ditaruh di satu slot. Rapikan ke `agent_4_retriever.py` / `safety.py` setelah Aulia & Irham setuju.
- Chatbot tanpa Groq tidak bisa mendeteksi pertanyaan di luar topik (skor TF-IDF tidak membedakannya); dengan Groq ditolak lewat `relevan=false`.
- Knowledge base: 12 potongan lama + 7 keluhan umum (WHO ANC 2016) di `keluhan_umum_kehamilan.md`. Keluhan dari Buku KIA 2024 (pusing, susah tidur, keputihan, sering buang air kecil, dll.) belum ditambahkan. Ringkasan perlu dicek Aulia terhadap halaman sumber.
- Retrieval skrining Agent 4 kadang ikut mengambil satu potongan keluhan (contoh: `rujukan_segera` dengan vital normal → "Mual dan Muntah" di peringkat 4, karena sama-sama memuat "tanda bahaya kehamilan"). Opsi: Agent 4 melewati file keluhan — keputusan Aulia.
- Saran garam dari Groq ("hindari makanan tinggi garam"): dibiarkan, atau mengikuti pedoman?
- Bagian `tanda_bahaya` dari Groq kadang berisi angka tanda vital pasien, bukan gejala; prompt Agent 3 perlu dipertegas.
- Agent 6: pola "jangan lakukan olahraga berat" masih dianggap pelanggaran; setelah fallback laporan menulis `safety_passed: False`; fallback mengganti kelima bagian, termasuk yang sudah lolos.
