# Agent 2 — Risk Classifier (AI Service)

**Pemilik:** Irham · **File:** `train_model.py`, `src/agent_2_classifier.py`, `models/`
Baca `arsitektur.md` bagian 4 untuk kontrak State lengkap.

## 1. Tugas

Menerima `vitals` yang sudah divalidasi Agent 1, lalu memprediksi `risk_level` beserta probabilitasnya dengan model klasifikasi scikit-learn. Agent 2 **tidak** memvalidasi input (itu tugas Agent 1) dan **tidak** memberi rekomendasi.

## 2. Kondisi dataset (hasil pengecekan)

| Temuan | Angka |
| --- | --- |
| Total baris | 1.014 |
| Baris unik setelah `drop_duplicates()` | 452 (562 duplikat persis) |
| Distribusi setelah dedup | low 234 · high 112 · mid 106 |
| Kombinasi fitur identik dengan label berbeda | 35 |
| Nilai tidak wajar | HeartRate 7 bpm (2 baris), Age < 13 (39 baris) |
| Akurasi Random Forest, 5-fold CV, data asli | 85,1% (bocor karena duplikat) |
| Akurasi Random Forest, 5-fold CV, setelah dedup | 65,9% |

Kesimpulannya: **wajib dedup sebelum split**. Laporkan angka setelah dedup sebagai angka resmi.

## 3. Training (`train_model.py`)

1. Baca `data/Maternal Health Risk Data Set.csv`.
2. `drop_duplicates()`. Untuk 35 kombinasi fitur yang labelnya bertentangan, pilih satu kebijakan dan tulis di laporan. Contoh: buang semuanya, atau pakai label paling berisiko.
3. Buang baris yang akan ditolak Agent 1 (pakai `OPERATING_RANGES` dari `src/nodes.py`), supaya data training sama dengan data yang lolos ke Agent 2.
4. Fitur = `src.state.FEATURES` (urutan wajib sama). Target = `RiskLevel`.
5. Stratified train/test split 80/20, `random_state=42`.
6. Bandingkan minimal 3 model dengan `StratifiedKFold(5)` di data train: Logistic Regression, Random Forest, SVM (`probability=True`). Pakai `class_weight="balanced"` kalau tersedia.
7. Simpan sebagai satu `sklearn.pipeline.Pipeline` (scaler + model) supaya preprocessing tidak tertinggal: `models/model.pkl` (joblib).
8. Simpan `models/metrics.json`: nama model, tanggal, akurasi CV, classification report test set, confusion matrix, dan **recall kelas `high risk`**.

**Metrik utama: recall `high risk`.** Melewatkan ibu berisiko tinggi lebih berbahaya daripada salah alarm. Kalau perlu, pilih model dengan recall high risk terbaik meskipun akurasinya sedikit lebih rendah, dan jelaskan alasannya di laporan.

## 4. Node (`src/agent_2_classifier.py`)

```python
def classify_risk(state: MaternalState) -> dict:
    ...
```

**Input yang dibaca:** `state["vitals"]` (dict 6 fitur, float).

**Output (partial update):**

| Field | Contoh |
| --- | --- |
| `risk_level` | `"high risk"` |
| `probabilities` | `{"low risk": 0.08, "mid risk": 0.17, "high risk": 0.75}` |
| `confidence` | `0.75` |
| `model_info` | `{"name": "RandomForest", "trained_at": "2026-12-05", "mode": "model"}` |
| `needs_review` | `False` |
| `trace` | `["classifier"]` |

**Aturan:**
- Muat model **sekali** (cache di level modul atau `functools.lru_cache`), jangan setiap pemanggilan.
- Bentuk input sebagai `pandas.DataFrame` satu baris dengan kolom sesuai `FEATURES`, supaya nama kolom cocok dengan saat training.
- Label probabilitas diambil dari `model.classes_`, bukan ditulis manual.
- Kalau `model.pkl` tidak ada atau gagal dimuat: **jangan raise**. Kembalikan `risk_level=None`, `needs_review=True`, `review_reason="Model klasifikasi tidak tersedia"`. Graf akan mengarahkan ke `review_node`.
- Agent 2 tidak menerapkan `CONFIDENCE_THRESHOLD`. Itu tugas router `route_risk`. Agent 2 cukup melaporkan `confidence`.

## 5. Stub sementara (dibuat oleh Vincent untuk MVP)

Sampai `model.pkl` siap, `classify_risk` boleh berupa stub dengan `model_info={"mode": "DUMMY"}`. Stub membaca `state["raw_vitals"]["_dummy_risk"]` kalau ada (untuk mengetes tiap jalur), selain itu mengembalikan `mid risk` dengan confidence 0.7. Irham mengganti isi fungsi ini **tanpa mengubah nama fungsi dan nama field output**.

## 6. Ambang confidence

Setelah training, Irham mengusulkan nilai `CONFIDENCE_THRESHOLD` (default 0.6) berdasarkan sebaran confidence di test set. Contoh pertimbangan: berapa persen prediksi salah yang punya confidence di bawah ambang. Nilai final ditulis di `src/config.py`.

## 7. Tes (`tests/test_agent2.py`)

- Output selalu punya `risk_level`, `probabilities` (3 key, total ≈ 1), dan `confidence` antara 0 dan 1.
- `confidence == max(probabilities.values())`.
- Model hilang → `needs_review=True`, tidak raise.
- Input dari baris CSV ber-label `high risk` yang jelas (misalnya SystolicBP 140, BS 15) diprediksi `high risk`. Ini *sanity check*, bukan tolok ukur akurasi.

## 8. Laporan (Bab 3)

Isi minimal: kebijakan dedup dan label bertentangan, perbandingan model (tabel CV), confusion matrix test set, recall per kelas, alasan pemilihan model, ambang confidence, dan keterbatasan (data kecil, dari Bangladesh, suhu dalam °F).
