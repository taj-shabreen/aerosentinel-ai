# Architecture

![architecture](architecture.png)

```mermaid
flowchart LR
  U[Uploaded frames + time/zone/telemetry] --> I[Ingestion: validate, dedupe, frame ID]
  I --> Y[YOLO: objects + boxes]
  I --> G[Gemini Vision: scene JSON]
  Y --> F[Python fusion: events, association]
  G --> F
  T[Telemetry stream] --> F
  F --> DB[(SQLite)]
  F --> V[(ChromaDB)]
  F --> E[Evidence folder]
  DB --> R[Rule engine -> alerts]
  DB --> TL[Agent tools, read-only]
  V --> TL
  TL --> A[LangChain agent]
  R --> UI[Streamlit dashboard]
  A --> UI
  DB --> UI
```

## Separation of responsibilities
| Component | Does | Never does |
|---|---|---|
| YOLO | class, bounding box, confidence | scene interpretation |
| Gemini | scene description, concerns, uncertainties (does not see YOLO output) | create detections/events for objects |
| Python | validation, cross-check, events, associations, rules, alert lifecycle | call models for decisions |
| SQLite | source of truth for all facts | - |
| ChromaDB | semantic recall helper; hits re-read from SQLite | act as sole source of truth |
| Agent | read-only tool calls, grounded answers | control drones, contact anyone, change alerts |

## Data model (SQLite)
`frames`, `telemetry`, `detections`, `events`, `alerts`, `associations` (see `src/indexing/repository.py`).
Ground-truth labels live only in `data/scenarios/*_ground_truth.json` and are read solely by `src/utils/evaluation.py`.
