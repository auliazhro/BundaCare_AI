# Agent 1 — Data Screening & Clinical Validation (Aulia)

## File yang disertakan

```text
TubesAI_MaternalCare_AI/
├── src/
│   └── agent_1_screening.py
└── tests/
    └── test_aulia.py
```

`src/state.py`, `src/nodes.py`, dan `tests/test_nodes.py` tidak ditimpa.

## Tanggung jawab Agent 1

1. Memeriksa enam field wajib.
2. Mengonversi nilai menjadi `float`.
3. Menolak nilai kosong, non-numerik, NaN, dan Infinity.
4. Memeriksa batas operasional input.
5. Memeriksa hubungan tekanan darah sistolik dan diastolik.

Agent 1 tidak melakukan klasifikasi risiko, diagnosis, atau rekomendasi klinis.

## Field input

`raw_data` berisi `Age`, `SystolicBP`, `DiastolicBP`, `BS`, `BodyTemp`, dan `HeartRate`.

## Batas operasional proyek

| Fitur | Minimum | Maksimum | Satuan |
|---|---:|---:|---|
| Age | 10 | 70 | tahun |
| SystolicBP | 60 | 240 | mmHg |
| DiastolicBP | 40 | 150 | mmHg |
| BS | 2.0 | 35.0 | mmol/L |
| BodyTemp | 94.0 | 106.0 | °F |
| HeartRate | 40 | 180 | bpm |

**Penting:** batas ini merupakan batas operasional pemeriksaan kewajaran input,
bukan rentang normal klinis dan bukan kriteria diagnosis. Interpretasi klinis
dapat bergantung pada usia kehamilan, waktu pengukuran, kondisi pasien, serta
satuan yang benar. Verifikasi satuan `BS` pada file dataset kelompok sebelum
integrasi.

## Output Agent 1

Node mengembalikan `cleaned_data`, `is_valid`, dan `validation_notes`.
Jika seluruh pemeriksaan lolos, `cleaned_data` berisi enam nilai float.
Jika terdapat pelanggaran, `cleaned_data` bernilai `None`.

## Menjalankan pengujian

Dari root repository:

```powershell
python -m unittest discover -s tests -p "test_aulia.py" -v
```

Atau:

```powershell
python tests/test_aulia.py
```

Delapan pengujian mencakup data valid, heart rate nol, relasi tekanan darah
tidak valid, field hilang, nilai non-numerik, nilai di luar batas, string
kosong, dan pemeriksaan bahwa `raw_data` tidak dimodifikasi.

## Integrasi Shared State

Gunakan `src/state.py` sebagai shared state kelompok. Pastikan `PatientState`
memiliki field `cleaned_data`, `is_valid`, dan `validation_notes`. Modul ini
akan mencoba mengimpor `PatientState` dari `.state`; jika belum tersedia,
modul memakai fallback type schema agar pengujian Agent 1 tetap dapat berjalan.
Jangan membuat shared state kedua saat integrasi akhir.

## Contoh pemanggilan

```python
from src.agent_1_screening import screening_agent_node

state = {
    "raw_data": {
        "Age": 25,
        "SystolicBP": 120,
        "DiastolicBP": 80,
        "BS": 7.0,
        "BodyTemp": 98.6,
        "HeartRate": 80,
    }
}

result = screening_agent_node(state)
print(result)
```
