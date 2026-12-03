# Demo script (about 8 minutes, narrate over a screen recording)

**Setup (before recording):** `python main.py reset`, then `streamlit run dashboard/app.py`.
Optional: set `GEMINI_API_KEY` in `.env` to show scene descriptions and LLM tool-calling.

1. **Intro (30s).** "AeroSentinel is an image-based drone security analyst. Each image is a simulated drone frame with time, zone and telemetry. YOLO detects, Gemini adds context, Python fuses and applies deterministic rules, SQLite is the source of truth."
2. **Architecture (45s).** Show `docs/architecture.png`. Stress the YOLO / Gemini / Python separation and that the agent is read-only.
3. **Overview, empty state (15s).** Show the empty state, click **Load sample scenario**. Watch the progress bar (real YOLO inference per frame).
4. **Overview (45s).** KPIs, activity timeline, zone chart, recent events, top alerts. Point out all numbers come from SQLite.
5. **Image Analysis (90s).** Open *Review processed frames*; pick the 14:00 Parking frame. Original vs annotated, YOLO table (confidence, low-confidence flag), Gemini tab (shows the "no key" message, or the scene JSON if a key is set), extracted events, telemetry match. Then pick the 14:25 Restricted Zone frame: show "no telemetry matched". Optionally upload your own images and process them (manual telemetry mode).
6. **Event Intelligence (60s).** Filter Object=person, Location=Main Gate; use the time-of-day slider for night hours; open an event to see evidence image and association table. Explain associations are appearance similarity, never identity. Try a semantic query ("bus parking").
7. **Security Alerts (90s).** Walk the severities: restricted-zone (high), potential loitering (needs 3 frames over 2 min), night activity, repeated vehicle (similarity wording), low battery, unsafe altitude, telemetry loss. Open details: rule, evidence frames, recommended human action. **Acknowledge**, then **Resolve**; press **Re-run rules** to show no duplicates and no re-opening.
8. **AI Assistant (90s).** Click the example questions. Expand *Tool calls* to show which tools ran; show cited frame IDs and evidence thumbnails. Ask something with no data ("show motorcycle observations") to show it says none exist. Mention the mode banner (Gemini+LangChain vs offline router).
9. **Telemetry Monitor (30s).** Battery with warning/critical lines, altitude spike, the 14:22-14:29 gap warning.
10. **Reports (30s).** Summary, charts, download CSV and the PDF.
11. **Tests and honesty (45s).** In a terminal run `pytest -q`. State the limits: demo images are derived from two stock photos; Gemini needs your key; similarity is not identity.
