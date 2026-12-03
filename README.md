<div align="center">

# 🛰️ AeroSentinel AI
### Intelligent Drone Security Analyst

**YOLO sees. Gemini explains. Rules decide. You verify.**

<img src="https://img.shields.io/badge/Python-3.10%2B-0b1220?style=for-the-badge&logo=python&logoColor=3776AB" />
<img src="https://img.shields.io/badge/YOLOv8-Ultralytics-0b1220?style=for-the-badge&logoColor=22d3ee" />
<img src="https://img.shields.io/badge/Gemini-Vision-0b1220?style=for-the-badge&logo=googlegemini&logoColor=8E75B2" />
<img src="https://img.shields.io/badge/LangChain-Agent-0b1220?style=for-the-badge&logo=langchain&logoColor=34d399" />
<img src="https://img.shields.io/badge/Streamlit-Dashboard-0b1220?style=for-the-badge&logo=streamlit&logoColor=FF4B4B" />
<img src="https://img.shields.io/badge/SQLite-0b1220?style=for-the-badge&logo=sqlite&logoColor=44a8e0" />
<img src="https://img.shields.io/badge/ChromaDB-0b1220?style=for-the-badge&logoColor=fbbf24" />
<img src="https://img.shields.io/badge/tests-95%20passing-0b1220?style=for-the-badge&logoColor=34d399" />

<br/><br/>

<a href="https://aerosentinel-ai-drone.streamlit.app/"><img src="https://img.shields.io/badge/🚀%20Live%20App-Open%20on%20Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live App on Streamlit" /></a>
&nbsp;
<a href="https://www.loom.com/share/6c8ec9d503184444ba285b168524c682"><img src="https://img.shields.io/badge/🎬%20Demo%20Video-Watch%20on%20Loom-625DF5?style=for-the-badge&logo=loom&logoColor=white" alt="Demo Video on Loom" /></a>

<br/><br/>

<img src="screenshots/overview1.png" width="100%" alt="Operations overview" />

</div>

## 🎯 What is it?

A docked drone patrols a warehouse. Each image it captures is a **frame** with an ID, timestamp, camera zone and telemetry. AeroSentinel detects objects, adds scene context, logs evidence-backed events, raises **deterministic security alerts**, and lets you ask questions in plain English. Every answer cites frame IDs and timestamps.

Built for the FlytBase AI Engineer assignment. **Image-based by design:** no live drone link, no video.

> 🔒 **Advisory only.** The agent's tools are read-only. It recommends human verification; it never controls a drone or contacts anyone.

## 📸 Screenshots

| | |
|---|---|
| <img src="screenshots/overview1.png" /> **Overview:** KPIs and activity timeline | <img src="screenshots/overview2.png" /> **Overview:** highest-priority open alerts |
| <img src="screenshots/overview3.png" /> **Overview:** recent security events | <img src="screenshots/image_analysis1.png" /> **Image Analysis:** original vs YOLO-annotated |
| <img src="screenshots/image_analysis2.png" /> **Image Analysis:** detections with confidence | <img src="screenshots/event_intelligence1.png" /> **Event Intelligence:** date, time, object, zone filters |
| <img src="screenshots/event_intelligence2.png" /> **Event Intelligence:** evidence image and association | <img src="screenshots/security_alerts1.png" /> **Security Alerts:** severity, rule explanation, evidence |
| <img src="screenshots/ai_assistant1.png" /> **AI Assistant:** answers cite frame IDs | <img src="screenshots/telemetry_monitor1.png" /> **Telemetry Monitor:** battery, altitude, status |
| <img src="screenshots/telemetry_monitor2.png" /> **Telemetry Monitor:** thresholds and flight path | <img src="screenshots/reports1.png" /> **Reports:** summary and charts |
| <img src="screenshots/reports2.png" /> **Reports:** alert statistics, CSV and PDF export | |

## ✨ Features

| | Feature | Details |
|---|---|---|
| 🖼️ | **Safe ingestion** | JPG/JPEG/PNG; format, size and decode checks; SHA-256 de-duplication; unique frame IDs; 4 camera zones |
| 🎯 | **YOLO detection** | person, car, truck, bus, bicycle, motorcycle with boxes and confidence; low-confidence flagged |
| 🧠 | **Gemini scene analysis** | Structured JSON: description, objects, activities, concerns, uncertainties. Never sees YOLO output, so disagreements are visible |
| 📦 | **Evidence package** | Original, annotated image, `detections.json`, `description.json` per frame |
| 🗂️ | **Frame-by-frame index** | SQLite: frames, telemetry, detections, events, alerts, associations. Search by ID, time, object, zone, type |
| 🧬 | **Semantic memory** | ChromaDB recall; hits are re-read from SQLite (never the sole source of truth) |
| 🚨 | **7 deterministic rules** | Restricted zone, loitering, repeated vehicle, night activity, low battery, unsafe altitude, telemetry loss |
| ✅ | **Alert lifecycle** | De-duplicated; acknowledge, resolve, re-open; resolved alerts are never silently re-opened |
| 🤖 | **Tool-calling agent** | 7 read-only LangChain tools; offline keyword-router fallback (labelled in the UI) |
| 📊 | **Reports** | Session summary, CSV exports, PDF report |

## 🏗️ Architecture

```mermaid
flowchart LR
  U[Frames + time, zone, telemetry] --> I[Ingestion]
  I --> Y[YOLO: what and where]
  I --> G[Gemini: context]
  Y --> F[Python fusion]
  G --> F
  F --> DB[(SQLite: truth)]
  F --> V[(ChromaDB)]
  F --> E[Evidence files]
  DB --> R[Rule engine → alerts]
  DB --> T[Read-only tools] --> A[LangChain agent]
  V --> T
  R --> UI[Streamlit]
  A --> UI
```

| Component | Does | Never does |
|---|---|---|
| YOLO | class, box, confidence | interpret the scene |
| Gemini | describe context, flag uncertainty | create object events |
| Python | validate, cross-check, apply rules | trust a model blindly |
| Agent | read stored records, cite evidence | act in the real world |

**Wording rule:** a still image shows *presence*, not entry, exit, intent or identity. Loitering needs ≥3 frames over ≥2 min; "repeated vehicle" is worded as appearance similarity, not identity.

## 🚀 Quick start

Python 3.10+. PyTorch is large (about 1–5 GB).

```bash
git clone <your-repo-url> && cd aerosentinel
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # add GEMINI_API_KEY (Windows: copy)
python main.py demo --fresh                         # process the sample scenario (real YOLO)
streamlit run dashboard/app.py                      # http://localhost:8501
```

No key? Everything runs except Gemini descriptions and LLM answers; the UI says so. Use **Image Analysis → Upload & process** for your own frames.

| Command | Purpose |
|---|---|
| `python main.py ask "Show all truck observations"` | Ask the agent from the CLI |
| `python main.py summary` | JSON session summary |
| `python main.py reset` | Wipe DB, evidence, vectors |
| `pytest -q` | Full suite (~95 tests, 1–2 min) |

Config lives in `.env` (never committed): `GEMINI_API_KEY`, `GEMINI_VISION_MODEL`, `GEMINI_AGENT_MODEL`, `YOLO_WEIGHTS`, `EMBEDDING_BACKEND`. Rule thresholds are fields of `config.Settings`.

## 🧪 Testing

~95 pytest tests: ingestion, vision, events, rules, indexing, memory, agent tools, pipeline and every dashboard page (Streamlit `AppTest`), including **real YOLO inference**. Ground-truth labels live in a separate file and are read only by `src/utils/evaluation.py`; a test enforces the pipeline never reads them. Results: `docs/test_results.txt`.

## ⚠️ Honest status

| ✅ Verified | ⚠️ Know before relying on it |
|---|---|
| Ingestion, YOLO, events, 7 rules, alerts, SQLite, ChromaDB, 7 dashboard pages, CSV/PDF | Gemini Vision and Gemini tool-calling need live verification with your key (tests use stubs) |
| Offline agent answering from the database | Bundled demo frames are derived from two stock photos, not aerial footage |
| | Association is colour/shape similarity, not tracking or identity |
| | Counts are per-frame observations, not unique objects |
| | LangGraph not used; no authentication; YOLOv8n may miss small or dark objects |

Screenshots above come from a run on the author's own aerial warehouse frames.

## 📁 Structure

```text
config.py  main.py  requirements.txt  .env.example
src/ingestion · vision · telemetry · event_processing · indexing
    memory · alerts · agent · reports · utils    service.py
dashboard/   app.py · theme.py · views/ (7 pages)
tests/  docs/ (report, architecture, demo script)  data/  models/  screenshots/
```

Full details: [`docs/technical_report.pdf`](docs/technical_report.pdf) · [`docs/architecture.png`](docs/architecture.png) · 

## 🤖 AI-assisted development

Designed and built with Claude (Anthropic) as an AI pair-programmer, guided by the author's brief; the code, tests and report were AI-generated and then run, verified and reviewed. Runtime AI: YOLOv8n and, with a key, Gemini. Rules and alert logic are deterministic Python.

## 👩‍💻 Developer

**Shabreen Taj** · AI/ML developer and B.Tech CSE student

[![GitHub](https://img.shields.io/badge/GitHub-taj--shabreen-0b1220?style=for-the-badge&logo=github)](https://github.com/taj-shabreen) [![Portfolio](https://img.shields.io/badge/Portfolio-pshabreentaj.com-0b1220?style=for-the-badge)](https://pshabreentaj.com) [![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0b1220?style=for-the-badge&logo=linkedin)](https://linkedin.com/in/shabreen-taj77)

## 🔗 Links

<div align="center">

<a href="https://aerosentinel-ai-drone.streamlit.app/"><img src="https://img.shields.io/badge/🚀%20Try%20the%20Live%20App-aerosentinel--ai--drone.streamlit.app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live App on Streamlit" /></a>

<a href="https://www.loom.com/share/6c8ec9d503184444ba285b168524c682"><img src="https://img.shields.io/badge/🎬%20Watch%20the%20Demo-Loom%20Walkthrough-625DF5?style=for-the-badge&logo=loom&logoColor=white" alt="Demo Video on Loom" /></a>

</div>

<div align="center">If this helped, a ⭐ is appreciated.</div>
