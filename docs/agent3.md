# Agent 3 — Clinical Advisor (LLM) + Safety Check + Agent 4 Retriever

**Pemilik:** Vincent · **File:** `src/agent_3_advisor.py`, `src/support_nodes.py` (`safety_check_node`, `fallback_node`), `src/agent_4_retriever.py` (fase 2)
Baca `arsitektur.md` bagian 4 untuk kontrak State lengkap.

## 1. Tugas

Menyusun rekomendasi tindak lanjut yang **sesuai jalur perawatan** (`care_pathway`) untuk bidan atau kader. Agent 3 **tidak** mendiagnosis, **tidak** menyebut obat atau dosis, dan **tidak** mengubah `risk_level` dari Agent 2.

## 2. Input yang dibaca

| Field | Dipakai untuk |
| --- | --- |
| `vitals` | konteks nilai tanda vital |
| `validation_warnings` | indikator yang perlu disorot (misal tekanan darah ≥140/90) |
| `risk_level`, `confidence` | tingkat risiko dari model |
| `care_pathway` | menentukan nada dan isi saran |
| `alert_message` | kalau high risk, rekomendasi harus konsisten dengan peringatan |
| `safety_issues`, `revision_count` | umpan balik saat revisi |
| `guideline_context` | fase 2: satu-satunya sumber isi saran |

## 3. Output

```python
{
    "recommendation": {
        "nutrisi": "...",
        "aktivitas": "...",
        "jadwal_kontrol": "...",
        "rujukan": "...",
        "tanda_bahaya": "...",   # gejala yang harus segera dibawa ke fasilitas kesehatan
    },
    "advisor_mode": "llm",       # atau "template"
    "revision_count": 1,
    "trace": ["advisor"],
}
```

## 4. Implementasi `advisor_node`

- LLM: `ChatGroq` dari `langchain-groq`. Nama model dibaca dari env `GROQ_MODEL` (cek model yang tersedia di console Groq), `temperature=0.2`.
- Output terstruktur: `llm.with_structured_output(Recommendation)` dengan Pydantic model berisi 5 field di atas (string, bahasa Indonesia).
- **System prompt wajib memuat aturan:**
  1. Peran: asisten untuk bidan/kader, bukan pengganti tenaga kesehatan.
  2. Dilarang: diagnosis pasti, nama obat, dosis, angka target klinis yang tidak ada di input atau konteks.
  3. Wajib sesuai `care_pathway`: `rujukan_segera` → `rujukan` menyarankan segera ke puskesmas atau dokter kandungan; `pemantauan_ketat` → kontrol lebih sering daripada biasa; `pemantauan_rutin` → kontrol rutin sesuai jadwal.
  4. Fase 2: gunakan hanya informasi dari `guideline_context`, sebutkan sumbernya, dan tulis "tidak dibahas dalam pedoman" bila perlu.
  5. Kalau ada `safety_issues`, perbaiki semua poin itu.
- `revision_count` = nilai lama + 1.
- **Mode template:** kalau `GROQ_API_KEY` tidak ada, atau pemanggilan LLM/parsing gagal, isi `recommendation` dari template statis per `care_pathway` dan set `advisor_mode="template"`. Graf tidak boleh crash (keberhasilan fungsional bernilai 20%). Template yang sama dipakai `fallback_node`.

## 5. `safety_check_node` (rule-based, bukan agen)

Hanya memeriksa hal yang bisa dicek tanpa pengetahuan klinis:

| Aturan | Gagal kalau |
| --- | --- |
| Kelengkapan | salah satu dari 5 key kosong |
| Konsistensi jalur | `care_pathway == "rujukan_segera"` tapi `rujukan` tidak memuat kata seperti "segera", "puskesmas", "rumah sakit", "dokter", "bidan" |
| Larangan dosis | ada pola dosis (`mg`, `tablet`, `kapsul`, `dosis`; `ml` dan `x sehari` hanya kalau berdekatan dengan kata obat/sirup/vitamin/suplemen, supaya "makan 3x sehari" atau "200 ml susu" tetap boleh) |
| Larangan diagnosis | ada frasa diagnosis pasti seperti "Anda menderita", "didiagnosis", "pasti mengalami" |
| Angka klinis karangan | ada angka bersatuan klinis (`mmHg`, `mmol/L`, `mg/dL`, `bpm`, `°F/°C`) atau pola tensi `140/90` yang tidak sama dengan tanda vital pasien. Ditambahkan setelah uji nyata: Groq menulis ambang ">140/90 mmHg, gula darah >11 mmol/L" yang tidak ada di input. |

Output: `safety_passed`, `safety_issues` (list pesan yang jelas, dipakai Agent 3 untuk revisi), `trace`.
Implementasi: `src/safety.py` (`find_safety_issues`), dipanggil `safety_check_node`.
Daftar kata dan pola disimpan di `src/config.py` supaya mudah diubah, dan perlu dicek ulang manual oleh kelompok.

## 6. `report_node`

`final_report` berisi: ringkasan input, hasil validasi (error/warning), hasil model (`risk_level`, `confidence`, `model_info`), `care_pathway`, `alert_message`, `recommendation`, `advisor_mode`, `safety_passed`, `trace`, dan disclaimer tetap:

> Hasil ini adalah skrining awal berbasis data dan bukan diagnosis medis. Keputusan klinis tetap di tangan tenaga kesehatan.

Untuk jalur `tinjauan_manual`, `recommendation` boleh None dan laporan menampilkan `review_reason`.

## 7. Agent 4 — Guideline Retriever (fase 2, opsional)

Hanya dikerjakan kalau kelompok sudah punya dokumen pedoman resmi.

- **Basis pengetahuan:** `knowledge/*.md`, potongan pedoman resmi (misalnya Buku KIA atau pedoman pemeriksaan kehamilan) yang disalin dan dicek kelompok. Setiap file mencantumkan sumber dan halaman di baris pertama.
- **Retrieval tanpa API tambahan:** chunk per paragraf, indeks TF-IDF (`sklearn.feature_extraction.text.TfidfVectorizer`), ambil top-k (k=4) berdasarkan query yang dibangun dari `care_pathway`, `risk_level`, dan kunci `validation_warnings`.
- **Output:** `guideline_context = [{"source": ..., "text": ...}, ...]`, `trace=["retriever"]`.
- **Integrasi graf:** edge dari `emergency_node`, `monitoring_node`, `routine_node` diarahkan ke `retriever`, lalu `retriever → advisor`. Advisor beralih ke aturan prompt nomor 4.
- **Kalau hasil retrieval kosong:** Advisor memakai mode template, bukan mengarang.

## 8. Tes

- `tests/test_agent3.py`: mode template mengembalikan 5 key untuk setiap `care_pathway`, tanpa API key.
- `tests/test_safety.py`: teks berisi "500 mg" gagal; `rujukan_segera` tanpa kata rujukan gagal; output template lolos.
- `tests/test_graph.py`: jalankan graf untuk 5 skenario (invalid, uncertain, high, mid, low) memakai stub Agent 2 (`_dummy_risk`) dan mode template. Cek `trace` sesuai jalur dan `final_report` selalu ada.
- Satu skenario revisi: paksa `safety_check` gagal dua kali → harus berakhir di `fallback` lalu `report`.
