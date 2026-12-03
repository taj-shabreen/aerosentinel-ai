import re
import streamlit as st
from dashboard import theme
from dashboard.state import get_agent, img

EXAMPLES = ["How many vehicles were detected today?", "Show all truck observations.", "What happened near the main gate?",
            "Was anyone observed in the restricted zone?", "Show potential suspicious activities.",
            "What was the drone battery level?", "Summarize today's monitoring session."]


def render(svc):
    theme.page_header("AI Security Assistant", "Answers are produced by calling read-only tools over the stored database. It cannot control drones or contact anyone.")
    agent = get_agent(svc)
    if agent.mode == "gemini_langchain":
        theme.note(f"Mode: <b>Gemini + LangChain tool calling</b> ({theme.esc(svc.settings.gemini_agent_model)}).", "ok")
    else:
        theme.note("Mode: <b>offline deterministic router</b> (no Gemini key). It calls the same tools and formats stored records; "
                   "it is not a language model and handles only keyword-style questions.")
    if svc.repo.counts()["frames"] == 0:
        st.caption("No data yet - load the sample scenario from the sidebar.")
        return
    msgs = st.session_state.setdefault("chat", [])
    cols = st.columns(4)
    for i, q in enumerate(EXAMPLES):
        if cols[i % 4].button(q, key=f"ex{i}", width="stretch"):
            st.session_state["pending_q"] = q
    if st.button("Clear conversation"):
        st.session_state["chat"] = []; st.rerun()
    for m in msgs:
        _show(svc, m)
    q = st.chat_input("Ask about detections, alerts, zones or telemetry...") or st.session_state.pop("pending_q", None)
    if q:
        user = {"role": "user", "content": q}
        msgs.append(user); _show(svc, user)
        with st.chat_message("assistant"):
            with st.spinner("Querying stored evidence..."):
                hist = [{"role": m["role"], "content": m["content"]} for m in msgs[:-1]]
                ans = agent.ask(q, hist)
        m = {"role": "assistant", "content": ans.answer, "mode": ans.mode, "tools": ans.tool_calls, "error": ans.error}
        msgs.append(m)
        _show(svc, m)


def _show(svc, m):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] != "assistant":
            return
        if m.get("error"):
            st.caption(f"Note: {m['error']}")
        if m.get("tools"):
            with st.expander(f"Tool calls ({len(m['tools'])}) - mode: {m['mode']}"):
                for t in m["tools"]:
                    st.code(f"{t['tool']}({', '.join(f'{k}={v!r}' for k, v in t['args'].items())}) -> count={t['result_count']}", language="python")
        ids = list(dict.fromkeys(re.findall(r"FRM-\d{8}-\d{6}-[0-9A-F]{6}", m["content"], flags=re.I)))[:4]
        frames = [f for f in (svc.repo.get_frame(i.upper()) for i in ids) if f]
        if frames:
            with st.expander("Evidence frames"):
                for col, f in zip(st.columns(len(frames)), frames):
                    with col:
                        img(f["annotated_path"] or f["stored_path"], f"{f['frame_id']}\n{f['timestamp']}")
