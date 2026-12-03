"""Drone Security Analyst agent.

Mode 1 (needs GEMINI_API_KEY): LangChain tool calling with Gemini - the model chooses tools, a
bounded loop executes them against SQLite/Chroma and feeds results back until it writes the answer.
Mode 2 (no key / LLM failure): a deterministic keyword router calls the SAME tools and formats
the stored records. Mode 2 is explicitly labelled in the UI - it is not an LLM.

Safety: tools are read-only; the agent can recommend, never act."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from config import Settings, VEHICLE_CLASSES
from src.agent.tools import SecurityTools, build_langchain_tools, normalize_zone
from src.utils.logging_setup import get_logger, log

logger = get_logger("agent")
MAX_STEPS = 6
OFFLINE = "offline_rules"

SYSTEM_PROMPT = """You are AeroSentinel, a Drone Security Analyst assistant for a monitored warehouse site.
Rules you must follow:
1. Answer ONLY from data returned by your tools. Call tools before answering any factual question.
   If tools return nothing, say that no matching records exist. Never invent frames, objects, times or numbers.
2. Always cite evidence as frame IDs and timestamps (e.g. FRM-20261202-140000-801E8B at 2026-12-02T14:00:00).
3. Counts are per-frame observations, not unique objects. Do not claim two observations are the same vehicle/person,
   or claim entry/exit, repeated visits or identity, unless a tool result explicitly supports it - and even then call it
   'visually similar' / 'possible match'.
4. You are advisory only. You cannot control drones, contact authorities or take physical action. For alerts,
   recommend human verification steps.
5. Be concise. Use short lists with frame IDs. Mention low-confidence detections and uncertainty.
Dataset context: {context}"""


@dataclass
class AgentAnswer:
    answer: str
    mode: str                                   # gemini_langchain | offline_rules
    tool_calls: list = field(default_factory=list)
    error: Optional[str] = None


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


class SecurityAgent:
    def __init__(self, tools: SecurityTools, settings: Settings, llm=None):
        self.tools, self.settings = tools, settings
        self._lc_tools = build_langchain_tools(tools)
        self._tool_map = {t.name: t for t in self._lc_tools}
        self._llm = llm
        self._llm_error: Optional[str] = None
        if self._llm is None and settings.has_gemini_key:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                self._llm = ChatGoogleGenerativeAI(model=settings.gemini_agent_model,
                                                   google_api_key=settings.gemini_api_key, temperature=0)
            except Exception as e:
                self._llm_error = f"{type(e).__name__}: {e}"
                log(logger, 40, "could not create Gemini chat model", error=self._llm_error)

    @property
    def mode(self) -> str:
        return "gemini_langchain" if self._llm is not None else "offline_rules"

    # ------------------------------------------------------------------ public
    def ask(self, question: str, history: Optional[list[dict]] = None) -> AgentAnswer:
        question = (question or "").strip()
        if not question:
            return AgentAnswer("Please enter a question.", self.mode)
        if self._llm is not None:
            try:
                return self._ask_llm(question, history or [])
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:300]}"
                log(logger, 40, "LLM agent failed; using offline router", error=err)
                out = self._ask_offline(question, history or [])
                out.error = f"Gemini agent unavailable ({err}); answered by deterministic fallback."
                return out
        out = self._ask_offline(question, history or [])
        out.error = self._llm_error
        return out

    # --------------------------------------------------------------- LLM mode
    def _ask_llm(self, question: str, history: list[dict]) -> AgentAnswer:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
        bound = self._llm.bind_tools(self._lc_tools)
        msgs = [SystemMessage(content=SYSTEM_PROMPT.format(context=self.tools.dataset_context()))]
        for h in history[-8:]:
            msgs.append(HumanMessage(content=h["content"]) if h["role"] == "user" else AIMessage(content=h["content"]))
        msgs.append(HumanMessage(content=question))
        trace: list[dict] = []
        for _ in range(MAX_STEPS):
            ai = bound.invoke(msgs)
            msgs.append(ai)
            calls = getattr(ai, "tool_calls", None) or []
            if not calls:
                return AgentAnswer(_text(ai.content).strip() or "No answer produced.", self.mode, trace)
            for c in calls:
                name, args = c["name"], c.get("args", {}) or {}
                tool = self._tool_map.get(name)
                try:
                    result = tool.invoke(args) if tool else {"error": f"Unknown tool {name}"}
                except Exception as e:
                    result = {"error": f"{type(e).__name__}: {e}"}
                trace.append({"tool": name, "args": args, "result_count": result.get("count") if isinstance(result, dict) else None})
                msgs.append(ToolMessage(content=json.dumps(result, default=str)[:30000], tool_call_id=c["id"], name=name))
        return AgentAnswer("I could not finish within the tool-call limit; please narrow the question.", self.mode, trace)

    # ----------------------------------------------------------- offline mode
    def _call(self, trace: list, name: str, **kw) -> dict:
        res = getattr(self.tools, name)(**kw)
        trace.append({"tool": name, "args": kw, "result_count": res.get("count") if isinstance(res, dict) else None})
        return res

    @staticmethod
    def _fmt(e: dict) -> str:
        conf = f", conf {e['confidence']:.2f}" if e.get("confidence") is not None else ""
        low = " (LOW CONFIDENCE)" if e.get("low_confidence") else ""
        return f"- `{e['frame_id']}` @ {e['timestamp']} - {e['category']} in {e['zone']}{conf}{low}"

    def _ask_offline(self, question: str, history: list[dict]) -> AgentAnswer:
        q = question.lower()
        if len(q.split()) <= 6 and re.search(r"\b(them|those|it|that|there)\b", q):  # tiny follow-up support
            prev = next((h["content"].lower() for h in reversed(history) if h["role"] == "user"), "")
            q = f"{prev} {q}"
        trace: list = []
        T = self.tools
        if not T.repo.list_frames():
            return AgentAnswer("No frames have been processed yet. Run the sample scenario or upload images first.",
                               OFFLINE, trace)
        m = re.search(r"frm-\d{8}-\d{6}-[0-9a-f]{6}", q)
        zone = next((v for k, v in (("restricted", "Restricted Zone"), ("gate", "Main Gate"), ("parking", "Parking Area"),
                                    ("loading", "Loading Bay")) if k in q), None)
        cat = next((c for c in ("truck", "bus", "motorcycle", "bicycle", "car") if re.search(rf"\b{c}s?\b", q)), None)
        if m:
            d = self._call(trace, "get_frame_details", frame_id=m.group(0).upper())
            if not d["found"]:
                return AgentAnswer(d["message"], OFFLINE, trace)
            lines = [f"**{d['frame_id']}** - {d['camera_zone']} at {d['timestamp']} (status: {d['status']}, Gemini: {d['gemini_status']})"]
            lines += [f"- {x['class']} {x['confidence']:.2f}{' (low confidence)' if x['low_confidence'] else ''}" for x in d["detections"]]
            lines.append(f"- Telemetry: {d['telemetry'] or 'none matched'}")
            return AgentAnswer("\n".join(lines), OFFLINE, trace)
        if re.search(r"summar|overview|session|report", q):
            s = self._call(trace, "generate_session_summary")
            return AgentAnswer(
                f"**Session summary** ({s['date']}): {s['frames_total']} frames ({s['first_frame']} to {s['last_frame']}), "
                f"{s['object_observations']} object observations {s['by_category']}, {s['alerts_total']} alerts "
                f"{s['alerts_by_severity']}. Battery {s['battery_max']}% -> min {s['battery_min']}%; altitude max {s['altitude_max']} m.\n"
                f"_{s['note']}_", OFFLINE, trace)
        if re.search(r"battery|altitude|telemetry|drone status|position", q):
            t = self._call(trace, "get_telemetry_history")
            if not t["count"]:
                return AgentAnswer(t["message"], OFFLINE, trace)
            return AgentAnswer(
                f"Telemetry {t['from']} to {t['to']} ({t['count']} samples): battery {t['battery_first']}% -> {t['battery_last']}% "
                f"(min {t['battery_min']}%), altitude {t['altitude_min']}-{t['altitude_max']} m, last status `{t['last_status']}`. "
                f"Anomalous samples: {len(t['anomalous_samples'])}.", OFFLINE, trace)
        if re.search(r"suspicious|alert|concern|threat|unusual|loiter|anomal", q):
            a = self._call(trace, "get_security_alerts", status=None)
            if not a["count"]:
                return AgentAnswer("No alerts are recorded.", OFFLINE, trace)
            lines = [f"**{a['count']} alert(s)** (from deterministic rules):"]
            for x in a["alerts"][:12]:
                lines.append(f"- [{x['severity'].upper()}] {x['rule']} @ {x['timestamp']} ({x['location']}) - frames "
                             f"{', '.join(x['evidence_frames']) or 'n/a'} - {x['status']}")
            return AgentAnswer("\n".join(lines), OFFLINE, trace)
        if re.search(r"how many vehicle|number of vehicle|vehicles (were )?detected", q):
            r = self._call(trace, "search_events", object_category="vehicle")
            return AgentAnswer(
                f"{r['count']} vehicle observation(s) {r['count_by_category'] or ''} across {len(r['frames'])} frame(s). "
                f"These are per-frame detections, not unique vehicles.\n" + "\n".join(self._fmt(e) for e in r["records"][:15]),
                OFFLINE, trace)
        if re.search(r"repeat|same vehicle|vehicle history|return", q) or (cat and re.search(r"histor", q)):
            v = self._call(trace, "get_vehicle_history", vehicle_type=cat)
            lines = [f"{v['count']} vehicle observation(s) in frames {', '.join(v['frames']) or 'none'}."]
            for l in v["appearance_similarity_links"][:10]:
                lines.append(f"- {l['frames'][0]} -> {l['frames'][1]}: {l['category']} appearance similarity {l['similarity']} ({l['label']})")
            lines.append(f"_{v['caveat']}_")
            return AgentAnswer("\n".join(lines), OFFLINE, trace)
        if cat:
            r = self._call(trace, "search_events", object_category=cat, camera_zone=zone)
            if not r["count"]:
                return AgentAnswer(f"No {cat} observations are stored.", OFFLINE, trace)
            return AgentAnswer(f"{r['count']} {cat} observation(s):\n" + "\n".join(self._fmt(e) for e in r["records"]),
                               OFFLINE, trace)
        if zone:
            z = self._call(trace, "get_zone_activity", camera_zone=zone)
            people = re.search(r"anyone|person|people|someone", q)
            if not z["frames"]:
                return AgentAnswer(f"No activity recorded in {zone}.", OFFLINE, trace)
            lines = [f"**{zone}**: {z['object_observations']} object observation(s) {z['count_by_category']} in "
                     f"{len(z['frames'])} frame(s)."]
            if people and not z["count_by_category"].get("person"):
                lines.append("No people were detected there.")
            lines += [self._fmt(e) for e in z["events"] if e["type"] == "object_observed"][:15]
            lines += [f"- Alert {a['alert_id']} [{a['severity']}] {a['rule']}" for a in z["related_alerts"]]
            return AgentAnswer("\n".join(lines), OFFLINE, trace)
        r = self._call(trace, "search_events", query=question)
        if not r["count"]:
            return AgentAnswer("No matching records found.", OFFLINE, trace)
        return AgentAnswer("Closest stored events (semantic search, then re-read from the database):\n" +
                           "\n".join(self._fmt(e) for e in r["records"][:10]), OFFLINE, trace)
