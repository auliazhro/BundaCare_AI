# MaternalCare MAS — Agent 1

Struktur awal untuk skrining data tanda vital sebelum klasifikasi risiko oleh Agent 2.

```text
data/
  Maternal Health Risk Data Set.csv
scripts/
  eda.py                           # Profil dataset dan hasil skrining per baris
src/
  __init__.py
  nodes.py                         # Node skrining dan fungsi routing
  state.py                         # Skema TypedDict dan urutan fitur
README.md
```

## Menjalankan EDA

Dari root proyek dengan Python 3.11 atau lebih baru, jalankan:

```powershell
python -m scripts.eda
```

Skrip memakai pustaka standar Python dan membuka CSV dalam mode baca. Hasilnya mencakup distribusi target, duplikat persis, rentang observasi, serta jumlah baris yang lolos dan gagal skrining. CSV saat ini memiliki 1.014 baris dan 562 baris duplikat persis setelah kemunculan pertama. Nilai minimum `HeartRate` adalah 7 bpm dan perlu ditinjau saat penyiapan data. Min–maks CSV adalah statistik deskriptif. Ambang klinis masih perlu ditetapkan bersama tim sebelum dipakai dalam validasi.

## Kontrak Agent 1 untuk LangGraph

`src.state.MaternalState` adalah skema awal *shared state*. `src.nodes.screen_data` menerima `raw_vitals` dengan enam nama kolom CSV, dalam satuan tahun, mmHg, mmol/L, °F, dan bpm sesuai atributnya.

```python
from src.nodes import route_screening, screen_data
from src.state import MaternalState

state: MaternalState = {
    "raw_vitals": {
        "Age": 25,
        "SystolicBP": 130,
        "DiastolicBP": 80,
        "BS": " 15 ",
        "BodyTemp": 98,
        "HeartRate": 86,
    },
}
state.update(screen_data(state))
print(route_screening(state), state["vitals"])
```

Node memeriksa kelengkapan, menerima angka atau teks numerik, mengubahnya menjadi `float`, mensyaratkan nilai positif dan hingga, serta memeriksa bahwa tekanan sistolik lebih besar dari diastolik. Input memakai satuan CSV dan diteruskan tanpa konversi satuan atau scaling.

- Batas operasional yang digunakan untuk menolak input: `Age` 10-70 tahun, `SystolicBP` 60-240 mmHg, `DiastolicBP` 40-150 mmHg, `BS` 2-35 mmol/L, `BodyTemp` 94-106 °F, dan `HeartRate` 40-180 bpm. Batas ini adalah pemeriksaan kewajaran operasional, bukan rentang normal atau diagnosis.
- Indikator klinis dalam batas operasional disimpan di `validation_warnings` dan tidak membatalkan data: tekanan darah mulai 140/90 mmHg (berat mulai 160/110 mmHg), suhu di bawah 95 °F atau mulai 100.4 °F, dan denyut jantung di luar 63-115 bpm. Interpretasi denyut jantung bergantung pada konteks klinis dan usia kehamilan. Nilai `BS` selalu disertai catatan bahwa interpretasinya memerlukan konteks puasa atau setelah makan.
- Sumber yang ditetapkan untuk batas dan indikator: [UCI Maternal Health Risk Dataset](https://archive.ics.uci.edu/dataset/863/maternal+health+risk), [Green et al. (2020)](https://pubmed.ncbi.nlm.nih.gov/32028507/), [AHA/ACC 2025 Guideline](https://www.jacc.org/doi/10.1016/j.jacc.2025.05.007), [American Diabetes Association](https://diabetes.org/living-with-diabetes/pregnancy), dan [NHS Hypothermia](https://www.nhs.uk/conditions/hypothermia/).

- `valid` berarti Agent 2 dapat membaca `vitals` dan mengambil fitur sesuai urutan `src.state.FEATURES`. `RiskLevel` adalah label dataset dan tidak diteruskan sebagai fitur.
- `invalid` menghasilkan `vitals=None` dan `validation_errors` berisi pesan per kolom. `validation_warnings` berisi indikator yang perlu ditinjau tanpa menolak input. Di graf kelompok, arahkan rute `invalid` ke hasil validasi untuk koreksi input.

Tim dapat mendaftarkan `screen_data` sebagai node pada `StateGraph(MaternalState)` dan memakai `route_screening` pada `add_conditional_edges`.

## Tes Agent 1

Jalankan tes validasi dari root proyek:

```powershell
python -m unittest discover -s tests -v
```
