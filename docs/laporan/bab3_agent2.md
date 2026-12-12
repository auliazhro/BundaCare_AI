# Bab 3 — Metodologi Pelatihan Model AI, Hasil Evaluasi & Guardrail Keselamatan (Agent 2 & Agent 6)

**Penanggung Jawab:** Irham Rusydiharjo (AI Engineer, Lead Agent 2 & Agent 6)  
**Artefak:** `scripts/train_model.py`, `src/agent_2_classifier.py`, `models/model.pkl`, `models/metrics.json`, `src/safety.py`, `tests/test_agent2.py`, `tests/test_safety.py`

---

## 3.1 Penyiapan Data dan Kebijakan Pembersihan

Dataset yang digunakan adalah *Maternal Health Risk Dataset* dari UCI Machine Learning Repository (`data/Maternal Health Risk Data Set.csv`) dengan 6 fitur klinis (`Age`, `SystolicBP`, `DiastolicBP`, `BS`, `BodyTemp`, `HeartRate`) dan target `RiskLevel` (`low risk`, `mid risk`, `high risk`).

Tahapan pembersihan dilakukan sebelum pembagian data (*train/test split*) untuk mencegah kebocoran data (*data leakage*):

1. **Deduplikasi baris persis (`drop_duplicates()`):**
   - Dari **1.014 baris** awal, terdapat **562 baris duplikat persis** sehingga tersisa **452 baris unik**.
   - Tanpa deduplikasi, data identik akan muncul di data latih sekaligus data uji dan menghasilkan akurasi semu (~85%). Seluruh metrik resmi dilaporkan setelah deduplikasi.
2. **Kebijakan penyelesaian konflik label:**
   - Dari 452 baris unik, ditemukan **35 kombinasi fitur identik dengan `RiskLevel` berbeda** (36 baris ekstra).
   - Diterapkan kebijakan **konservatif klinis (`highest_risk_wins`)**: untuk kombinasi tanda vital identik, label dengan tingkat risiko tertinggi dipertahankan (`high risk > mid risk > low risk`). Pertimbangannya adalah keselamatan pasien: meremehkan kasus berisiko tinggi lebih berbahaya daripada kehati-hatian berlebih pada tahap skrining awal.
3. **Penyelarasan dengan batas operasional Agent 1 (`OPERATING_RANGES`):**
   - Baris yang akan ditolak oleh Agent 1 (`src/nodes.py`) dibuang dari data pelatihan (termasuk pengecekan `SystolicBP > DiastolicBP`). Langkah ini membuang **1 baris unik** dengan `HeartRate = 7 bpm`.
4. **Data final dan pembagian stratified:**
   - Total data bersih: **415 baris** (`low risk`: 203, `mid risk`: 100, `high risk`: 112).
   - Dibagi dengan *stratified split* 80/20 (`random_state=42`): **332 data latih** dan **83 data uji**.

---

## 3.2 Perbandingan Model (5-Fold Stratified Cross-Validation)

Tiga algoritma klasifikasi dibandingkan pada data latih (332 baris) menggunakan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Masing-masing dibungkus dalam satu `sklearn.pipeline.Pipeline` berisi `StandardScaler` dan classifier dengan `class_weight="balanced"`:

| Model | CV High-Risk Recall (Metrik Utama) | CV High-Risk Precision | CV Macro F1 | CV Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 66,67% (±12,17%) | 70,72% (±5,31%) | 58,18% (±3,50%) | 61,44% (±3,16%) |
| **Random Forest (Terpilih)** | **81,11% (±5,67%)** | **78,92% (±5,98%)** | **63,65% (±3,38%)** | 67,46% (±2,58%) |
| SVM (RBF, `probability=True`) | 80,00% (±9,03%) | 78,72% (±3,60%) | 62,62% (±3,63%) | **68,99% (±2,65%)** |

### Alasan Pemilihan Model
Meskipun SVM memiliki rata-rata akurasi CV sedikit lebih tinggi (68,99% vs 67,46%), **Random Forest** dipilih sebagai model produksi karena:
1. Mencapai **recall kelas `high risk` tertinggi** (81,11% vs 80,00%) dengan variansi antar-fold jauh lebih rendah (±5,67% vs ±9,03%).
2. Mencapai **Macro F1 tertinggi** (63,65% vs 62,62%), menunjukkan keseimbangan performa lintas kelas lebih baik.
3. Dalam konteks skrining kesehatan maternal, *false negative* pada `high risk` (ibu berisiko tinggi yang tidak terdeteksi) memiliki konsekuensi klinis paling serius dibanding *false alarm*.

Pipeline terpilih (`StandardScaler` + `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)`) dilatih ulang pada seluruh 332 data latih dan diekspor ke `models/model.pkl`.

---

## 3.3 Evaluasi pada Held-Out Test Set (83 Baris)

### Metrik Per Kelas

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `low risk` | 67,50% | 65,85% | 66,67% | 41 |
| `mid risk` | 34,78% | 40,00% | 37,21% | 20 |
| `high risk` | **85,00%** | **77,27%** | **80,95%** | 22 |
| **Accuracy** | — | — | **62,65%** | 83 |
| **Macro Avg** | 62,43% | 61,04% | 61,61% | 83 |
| **Weighted Avg** | 64,25% | 62,65% | 63,36% | 83 |

### Confusion Matrix (Baris = Aktual, Kolom = Prediksi)

| Aktual \ Prediksi | `low risk` | `mid risk` | `high risk` |
| :--- | :---: | :---: | :---: |
| **`low risk`** | 27 | 13 | 1 |
| **`mid risk`** | 10 | 8 | 2 |
| **`high risk`** | 3 | 2 | **17** |

Model paling kuat dalam mengenali kasus `high risk` (F1 80,95%, recall 77,27%), sedangkan kelas `mid risk` merupakan kelas paling tumpang tindih dengan `low risk` (10 sampel `mid risk` terprediksi `low risk` dan 13 sampel `low risk` terprediksi `mid risk`).

---

## 3.4 Kalibrasi Ambang Confidence (`CONFIDENCE_THRESHOLD`)

Dalam arsitektur LangGraph (`src/routing.py`), prediksi dengan `confidence < CONFIDENCE_THRESHOLD` tidak diteruskan ke jalur otomatis, melainkan dialihkan ke `review_node` (`tinjauan_manual`). Berikut hasil analisis sebaran confidence pada 83 data uji:

| Threshold | Auto-Routed | Masuk Review | Akurasi Kasus Auto-Routed | Error Tertangkap Review | High-Risk Aman (Emergency / Review) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0,45 | 97,6% (81) | 2,4% (2) | 64,20% | 6,5% (2/31) | 77,3% (17/22) |
| 0,50 | 95,2% (79) | 4,8% (4) | 65,82% | 12,9% (4/31) | 81,8% (18/22) |
| 0,55 | 81,9% (68) | 18,1% (15) | 69,12% | 32,3% (10/31) | 86,4% (19/22) |
| **0,60 (Dipilih)** | **69,9% (58)** | **30,1% (25)** | **70,69%** | **45,2% (14/31)** | **90,9% (20/22)** |
| 0,65 | 62,7% (52) | 37,3% (31) | 73,08% | 54,8% (17/31) | 90,9% (20/22) |
| 0,70 | 43,4% (36) | 56,6% (47) | 88,89% | 87,1% (27/31) | 95,5% (21/22) |

**Keputusan (`CONFIDENCE_THRESHOLD = 0.60` pada `src/config.py`):**
- Pada ambang `0,60`, proporsi kasus `high risk` yang tertangani secara aman (langsung `emergency_node` atau tertangkap `review_node`) meningkat dari **77,3% menjadi 90,9% (20/22)**.
- Hampir separuh kesalahan prediksi (**45,2%**) tersaring ke tinjauan manual, sehingga akurasi jalur otomatis naik dari **62,65% menjadi 70,69%**.
- Menaikkan ambang ke `0,65` tidak menambah keamanan `high risk` (tetap 90,9%), sementara menaikkan beban tinjauan manual ke 37,3%. Oleh karena itu, `0,60` menjadi titik keseimbangan optimal.

---

## 3.5 Integrasi Node Agent 2 dan Pengujian

Node `classify_risk` pada `src/agent_2_classifier.py` memuat `models/model.pkl` sekali melalui `@lru_cache`, menyusun input menjadi `pandas.DataFrame` satu baris mengikuti urutan `src.state.FEATURES`, dan memetakan probabilitas secara dinamis dari `model.classes_`. Jika file model tidak tersedia atau rusak, node tidak memunculkan *exception* melainkan mengembalikan `risk_level=None`, `needs_review=True`, dan `review_reason="Model klasifikasi tidak tersedia"` agar graf otomatis mengarahkan ke `review_node`.

Seluruh pengujian unit pada `tests/test_agent2.py` (7 kasus uji: kontrak output, sanity check `high risk`, fallback model hilang/rusak, input `vitals` kosong, dan verifikasi cache model) serta integrasi graf (`tests/test_graph.py`) telah lulus.

---

## 3.6 Guardrail Keselamatan Klinis (Agent 6 — Safety Critic)

Untuk memastikan rekomendasi yang dihasilkan agen berbasis LLM aman bagi ibu hamil dan tidak melampaui batas skrining awal, **Agent 6 (`safety_check`)** pada `src/safety.py` dan `src/support_nodes.py` mengaudit seluruh 5 bagian rekomendasi (`nutrisi`, `aktivitas`, `jadwal_kontrol`, `rujukan`, `tanda_bahaya`) sebelum laporan akhir dibuat:

1. **Kelengkapan struktur:** Menolak bagian rekomendasi yang kosong atau tidak bertipe teks.
2. **Larangan obat dan dosis:** Memblokir satuan dosis (`mg`, `tablet`, `kapsul`, `dosis`, `ml` obat) maupun penyebutan nama obat klinis umum kehamilan (`paracetamol`, `nifedipin`, `metildopa`, `labetalol`, `metformin`, `insulin`, `aspirin`, `antibiotik`, dll.) meskipun tanpa satuan dosis.
3. **Larangan klaim diagnosis medis:** Memblokir frasa diagnosis pasti seperti *"anda menderita"*, *"didiagnosis"*, *"mengalami preeklamsia"*, atau *"positif diabetes"*.
4. **Verifikasi angka klinis & dukungan RAG:** Mendeteksi angka klinis karangan yang tidak ada pada `vitals` pasien. Angka klinis hanya diizinkan apabila cocok dengan tanda vital pasien atau dikutip secara sah dari `guideline_context` (Agent 4 RAG).
5. **Konsistensi jalur `rujukan_segera`:** Pada kasus `high risk`, bagian `rujukan` wajib menyebut rujukan segera ke fasilitas/tenaga kesehatan, bagian `aktivitas` tidak boleh menyarankan olahraga berat, dan `jadwal_kontrol` tidak boleh menyarankan penundaan pemeriksaan (mis. *"bulan depan"* atau *"4 minggu lagi"*).
6. **Cyclic revision loop & fallback aman:** Jika audit gagal dan `revision_count < 2`, `safety_issues` dikirim kembali ke agen penasihat untuk diperbaiki (tersedia pula helper `group_issues_by_agent` untuk pemisahan revisi paralel Agent 3 dan Agent 5). Jika tetap gagal setelah 2 revisi, graf otomatis beralih ke `fallback_node` (template klinis terverifikasi).

Seluruh 26 pengujian keselamatan pada `tests/test_safety.py` serta keseluruhan suite proyek (**77/77 tests**) telah lulus tanpa error.

---

## 3.7 Keterbatasan Model

1. **Ukuran dataset kecil setelah deduplikasi:** Hanya 415 sampel unik (83 data uji), sehingga generalisasi terutama pada kelas `mid risk` (support uji = 20) masih terbatas.
2. **Konteks geografis dan populasi:** Data berasal dari rumah sakit dan klinik pedesaan di Bangladesh; distribusi demografis dan klinis dapat berbeda jika diterapkan di fasilitas kesehatan Indonesia tanpa kalibrasi ulang.
3. **Satuan dan kelengkapan fitur klinis:** Suhu tubuh (`BodyTemp`) memakai derajat Fahrenheit (°F) dan gula darah (`BS`) memakai mmol/L tanpa informasi konteks pengukuran (puasa vs sewaktu). Selain itu, variabel obstetri penting seperti usia kehamilan, paritas, proteinuria, dan riwayat preeklamsia tidak tersedia dalam dataset.
4. **Peran sistem:** Model hanya ditujukan sebagai **alat bantu skrining awal**, bukan alat diagnosis medis; keputusan klinis tetap berada di tangan tenaga kesehatan.
