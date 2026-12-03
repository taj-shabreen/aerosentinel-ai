# AeroSentinel AI - Intelligent Drone Security Analyst

Image-based prototype of a drone security analyst for a monitored warehouse site (FlytBase AI Engineer assignment).
Every uploaded image is one **simulated drone camera frame** with a frame ID, timestamp, drone ID, camera zone and telemetry.
There is no live drone integration and no video processing.

![architecture](docs/architecture.png)

**Division of labour:** YOLO detects objects - Gemini describes context - Python validates, fuses and applies deterministic
rules - SQLite is the source of truth - ChromaDB helps semantic recall - the agent reads data through read-only tools.

## Status: what is implemented vs not

| Area | Status |
|---|---|
| Ingestion (JPG/JPEG/PNG, size/format/decode checks, unique IDs, SHA-256 de-dup, zones, telemetry) | Implemented, unit-tested |
| YOLO detection (person, car, truck, bus, bicycle, motorcycle) + annotated images + evidence folder | Implemented, tested with **real YOLOv8n** |
| Gemini Vision structured JSON analysis (configurable model, retries, missing-key handling) | Implemented; unit-tested with stubs. **Not run against the live API in the build environment (no network to Google). Test it with your key.** |
| Event extraction, YOLO-vs-Gemini cross-check | Implemented, tested |
| Object association | Appearance similarity (colour histogram + shape). Not tracking, not identity |
| SQLite index + ChromaDB memory | Implemented, tested |
| 7 deterministic rules, alert dedupe, acknowledge / resolve | Implemented, tested |
| LangChain agent with 7 tools | Implemented. Tool loop tested with a scripted model; **live Gemini tool calling is untested here** |
| Offline agent fallback (keyword router calling the same tools) | Implemented and clearly labelled in the UI; not an LLM |
| Streamlit dashboard (7 pages), CSV + PDF reports | Implemented; every page tested with Streamlit `AppTest` (not visually inspected in a browser) |
| LangGraph orchestration | **Not used** (a bounded LangChain tool loop is used instead) |
| Video, live drone link, real tracking, authentication, multi-site | Not implemented (see Limitations) |

## Quick start

Requires Python 3.10+ (developed on 3.12). Disk: PyTorch is large (about 1-5 GB depending on your platform).

```bash
unzip aerosentinel.zip && cd aerosentinel
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # Windows: copy .env.example .env  (then add GEMINI_API_KEY)
python main.py demo --fresh          # builds + processes the sample scenario (real YOLO)
streamlit run dashboard/app.py       # open http://localhost:8501
```

`models/yolov8n.pt` is bundled; if it is missing, Ultralytics downloads it on first use (needs internet).
Without `GEMINI_API_KEY` everything runs except Gemini scene descriptions and LLM-based agent answers; the UI says so.

### Commands
| Command | Purpose |
|---|---|
| `python main.py demo [--fresh]` | Build sample scenario, ingest, process, run rules, print evaluation vs. separate ground truth |
| `python main.py ask "Show all truck observations"` | Ask the agent from the CLI |
| `python main.py summary [--date 2026-12-02]` | JSON session summary |
| `python main.py info` | Show configuration status (never prints the key) |
| `python main.py reset` | Wipe DB, evidence, vector store |
| `streamlit run dashboard/app.py` | Dashboard |
| `pytest -q` | All tests (about 95; dashboard tests take about a minute; `pytest -m "not yolo"` skips the real-YOLO test) |

### Configuration (`.env`, never committed)
`GEMINI_API_KEY`, `GEMINI_VISION_MODEL`, `GEMINI_AGENT_MODEL`, `YOLO_WEIGHTS`, `YOLO_CONF`, `EMBEDDING_BACKEND` (`hash` offline default or
`chroma_default`, which downloads a MiniLM model), `AEROSENTINEL_DATA_DIR`. Rule thresholds are fields of `config.Settings`.
Gemini model names change over time: if the default is rejected, set another vision-capable model in `.env`.

## The sample scenario
`python main.py demo` creates 8 frames across Main Gate, Parking Area, Loading Bay and Restricted Zone (night patrol 00:00-00:04 and
day patrol 14:00-14:40), plus 81 simulated telemetry samples with an altitude spike, a 7-minute link loss and a draining battery.
**Honest caveat:** the images are derived (flip / brightness / crop / contrast) from two generic Ultralytics sample photos
(`data/sample_sources/`), not from aerial warehouse footage. They exercise the pipeline on real pixels; they are not a benchmark.
Ground-truth labels are in `data/scenarios/warehouse_demo_ground_truth.json`, read only by `src/utils/evaluation.py`.
Replace the frames with your own images (upload them on the Image Analysis page) for a meaningful demonstration.

## Project layout
```
config.py  main.py  requirements.txt  .env.example
src/ingestion/        validation, frame IDs, scenario builder/runner
src/vision/           YOLO detector + annotation, Gemini provider, models
src/telemetry/        telemetry model, validation, deterministic simulator
src/event_processing/ event extraction, appearance association
src/indexing/         SQLite repository (frames, telemetry, detections, events, alerts, associations)
src/memory/           ChromaDB semantic memory
src/alerts/           rule engine, alert manager
src/agent/            read-only tools, LangChain agent (+ offline fallback)
src/reports/          summary, CSV, PDF
src/service.py        orchestration facade
dashboard/            Streamlit app, custom CSS theme, 7 views
tests/                pytest suite
docs/                 architecture, technical report (PDF), demo script, test results
data/                 images, telemetry, scenarios, evidence, demo frames, sample sources
```

## Design decisions (short)
* **Separate model responsibilities.** Gemini never sees YOLO output, so the signals are independent and Python can flag disagreements. Gemini cannot create object events.
* **Conservative language.** A still image shows presence, not entry/exit, intent, identity or repeated visits. Loitering needs >= 3 frames over >= 2 minutes; "repeated vehicle" needs a `possible_match` appearance link across frames >= 5 minutes apart and is worded as similarity.
* **SQLite is the truth.** Vector hits are re-read from SQLite; structured filters never depend on embeddings.
* **Rules are code, not prompts.** Deterministic, configurable, deduplicated by a stable key; resolved alerts are never re-opened by the engine.
* **Advisory only.** Tools are read-only; alerts carry a recommended human verification action.
* **Graceful degradation.** Bad files, missing key, API errors, low-confidence detections and missing telemetry are handled and surfaced, not hidden.

## Limitations
Demo data is not real aerial imagery; Gemini and LangChain-Gemini paths need live verification with your key; appearance association is crude
(colour/shape) and cannot distinguish similar vehicles; counts are per-frame observations, not unique objects; YOLOv8n is a small general model
and may miss small or dark objects; the hash embedding is lexical, not deeply semantic; no authentication, no multi-user concurrency control.

## Submission checklist (from the assignment)
Private GitHub repo + add `assignments@flytbase.com`; README (this file); design artifacts (`docs/architecture.*`); testing docs
(`docs/test_results.txt`, report); PDF report (`docs/technical_report.pdf`); screen recordings **with voiceover** (follow `docs/demo_script.md`).
Record the demo yourself with your own Gemini key, and edit the report's AI-assistance paragraph to match how you actually worked.
