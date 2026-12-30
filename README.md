# BundaCare AI

Sistem multi-agent (LangGraph) untuk **skrining awal risiko kehamilan** dari 6 tanda vital: usia, tekanan darah, gula darah, suhu, dan detak jantung. Ditujukan untuk bidan dan kader posyandu. **Bukan alat diagnosis.**

Tugas Besar Artificial Intelligence, kelompok *From AI to AI*: Aulia Az Zahra, Irham Rusydiharjo, Vincent Nathanael Ivanto.

## Alur 6 agent

```text
Agent 1 Screening → Agent 2 Classifier (Random Forest) → jalur darurat / pemantauan / rutin
  → Agent 4 Retriever (RAG pedoman) → Agent 3 Klinis ∥ Agent 5 Nutrisi (Groq, paralel)
  → Agent 6 Safety Critic → laporan  (gagal: revisi agent yang salah, maks 2 putaran, lalu template aman)
```

Data tidak valid atau model ragu langsung diarahkan ke tinjauan manual.

## Daftar agent

| Agent | Tugas | Node di graf | File kode | Pemilik |
|---|---|---|---|---|
| **Agent 1** | Skrining & validasi tanda vital | `screening` | `src/nodes.py` | Aulia |
| **Agent 2** | Klasifikasi risiko (Random Forest) | `classifier` | `src/agent_2_classifier.py` (+ `scripts/train_model.py`, `models/`) | Irham |
| **Agent 3** | Saran klinis & rujukan (Groq) | `clinical_advisor` | `src/agent_3_advisor.py` | Vincent |
| **Agent 4** | Pencari pedoman / RAG | `retriever` | `src/agent_4_retriever.py` (+ `knowledge/`) | Aulia |
| **Agent 5** | Saran nutrisi & aktivitas (Groq) | `nutrition_advisor` | `src/agent_5_nutrition.py` | Vincent |
| **Agent 6** | Pemeriksa keamanan + loop revisi | `safety_check` | `src/safety.py` (node di `src/support_nodes.py`) | Irham |
| **Agent 7** | Chatbot keluhan setelah skrining: router darurat / tanya-jawab RAG | `router`, `jawab`, `cek_jawaban` (graf `bundacare_chat`) | `src/agent_7_chat.py`, `src/chat_graph.py` | Vincent |

Bukan agent (node pendukung & orkestrasi): `review`, `emergency`, `monitoring`, `routine`, `fallback`, `report` di `src/support_nodes.py`; router di `src/routing.py`; graf di `src/graph.py`; kontrak state di `src/state.py`.

## Menjalankan

Butuh **Python 3.13**. Semua perintah dijalankan dari root proyek.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # isi GROQ_API_KEY, GROQ_MODEL (dan LANGSMITH_* bila perlu)

streamlit run app.py            # tampilan web: http://localhost:8501
python -m src.chat_graph        # chatbot keluhan di terminal
python main.py                  # demo 5 skenario di terminal
langgraph dev                   # visualisasi graf di LangSmith Studio
pytest -q                       # tes (offline, tanpa Groq)
```

Tanpa key Groq sistem tetap jalan: Agent 3 dan 5 memakai template saran yang aman, dan chat mengutip pedoman langsung.

## Struktur

| Folder | Isi |
|---|---|
| `src/` | state, graf, router, dan kode tiap agent |
| `frontend/` | gaya, maskot bergerak, dan diagram alur untuk `app.py` |
| `alur_agent/` | komponen diagram agent yang bisa diklik |
| `simulasi_puskesmas/` | komponen simulasi 3D di halaman "Cara kerja agent" |
| `tests/` | pytest |
| `scripts/` | `eda.py` (profil dataset), `train_model.py` (latih model Agent 2) |
| `data/` · `models/` · `knowledge/` | dataset UCI · model terlatih · korpus pedoman untuk RAG |
| `docs/` | **[DOKUMENTASI.md](docs/DOKUMENTASI.md)** (arsitektur, kontrak state, detail agent, model) dan `laporan/` (draf bab) |

Dokumentasi lengkap: [docs/DOKUMENTASI.md](docs/DOKUMENTASI.md).
