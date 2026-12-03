"""Custom CSS + small HTML components (all dynamic text is HTML-escaped)."""
from __future__ import annotations
import html
import streamlit as st

SEV_COLOR = {"critical": "#f87171", "high": "#fb923c", "medium": "#fbbf24", "low": "#38bdf8", "info": "#94a3b8"}
STATUS_COLOR = {"open": "#f87171", "acknowledged": "#fbbf24", "resolved": "#34d399"}

CSS = """
<style>
:root{--bg:#0a1324;--panel:#111d33;--panel2:#16263f;--line:#22314d;--text:#e2e8f0;--mute:#8aa0bd;
--cyan:#22d3ee;--green:#34d399;--amber:#fbbf24;--red:#f87171;}
html,body,[data-testid="stAppViewContainer"]{background:var(--bg);color:var(--text);}
[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.6rem;padding-bottom:3rem;max-width:1400px;}
h1,h2,h3,h4{letter-spacing:-.01em;font-weight:650;color:#f1f5f9;}
h1{font-size:1.6rem;margin-bottom:.1rem;} h2{font-size:1.2rem;} h3{font-size:1.02rem;}
[data-testid="stSidebar"]{background:#080f1d;border-right:1px solid var(--line);}
[data-testid="stSidebar"] .brand{padding:.4rem .2rem 1rem .2rem;border-bottom:1px solid var(--line);margin-bottom:.8rem;}
.brand .name{font-size:1.15rem;font-weight:700;color:#f8fafc;letter-spacing:.02em;}
.brand .name span{color:var(--cyan);} .brand .tag{font-size:.72rem;color:var(--mute);text-transform:uppercase;letter-spacing:.12em;}
.page-sub{color:var(--mute);font-size:.9rem;margin:0 0 1.1rem 0;}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;height:100%;}
.kpi .lbl{font-size:.7rem;text-transform:uppercase;letter-spacing:.1em;color:var(--mute);}
.kpi .val{font-size:1.75rem;font-weight:700;line-height:1.25;color:#f8fafc;}
.kpi .sub{font-size:.76rem;color:var(--mute);}
.kpi.accent{border-top:2px solid var(--cyan);} .kpi.ok{border-top:2px solid var(--green);}
.kpi.warn{border-top:2px solid var(--amber);} .kpi.crit{border-top:2px solid var(--red);}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:.68rem;font-weight:650;letter-spacing:.06em;
text-transform:uppercase;border:1px solid currentColor;}
.card{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--cyan);border-radius:10px;
padding:14px 16px;margin-bottom:10px;}
.card .top{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:6px;}
.card .title{font-weight:650;color:#f1f5f9;} .card .meta{color:var(--mute);font-size:.78rem;}
.card .body{font-size:.88rem;color:#cbd5e1;line-height:1.45;}
.pill{display:inline-block;background:#0c1830;border:1px solid var(--line);border-radius:6px;padding:1px 7px;
font:500 .72rem ui-monospace,monospace;color:#9ed8ee;margin:2px 4px 2px 0;}
.note{background:#0f1f38;border:1px solid var(--line);border-left:3px solid var(--amber);border-radius:8px;
padding:10px 14px;font-size:.85rem;color:#cbd5e1;margin:.4rem 0 1rem 0;}
.note.info{border-left-color:var(--cyan);} .note.ok{border-left-color:var(--green);} .note.bad{border-left-color:var(--red);}
.status-row{display:flex;justify-content:space-between;font-size:.78rem;color:var(--mute);padding:3px 0;}
.status-row b{color:var(--text);font-weight:600;}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:8px;}
.stButton>button,.stDownloadButton>button{border-radius:8px;border:1px solid var(--line);background:var(--panel2);color:var(--text);}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--cyan);color:var(--cyan);}
button[kind="primary"]{background:#0e7490!important;border-color:#0e7490!important;color:#fff!important;}
[data-baseweb="tab-list"]{gap:4px;} [data-baseweb="tab"]{height:38px;}
hr{border-color:var(--line);}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def page_header(title: str, sub: str = "") -> None:
    st.markdown(f"<h1>{esc(title)}</h1><div class='page-sub'>{esc(sub)}</div>", unsafe_allow_html=True)


def kpi(label: str, value, sub: str = "", tone: str = "accent") -> str:
    return (f"<div class='kpi {tone}'><div class='lbl'>{esc(label)}</div><div class='val'>{esc(value)}</div>"
            f"<div class='sub'>{esc(sub)}&nbsp;</div></div>")


def kpi_row(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        c.markdown(kpi(*it), unsafe_allow_html=True)


def badge(text: str, color: str) -> str:
    return f"<span class='badge' style='color:{color}'>{esc(text)}</span>"


def note(text: str, kind: str = "") -> None:
    st.markdown(f"<div class='note {kind}'>{text}</div>", unsafe_allow_html=True)


def alert_card(a: dict) -> str:
    c = SEV_COLOR.get(a["severity"], "#94a3b8")
    frames = "".join(f"<span class='pill'>{esc(f)}</span>" for f in a["evidence_frames"]) or "<span class='meta'>none</span>"
    return (f"<div class='card' style='border-left-color:{c}'><div class='top'>"
            f"{badge(a['severity'], c)}{badge(a['status'], STATUS_COLOR.get(a['status'], '#94a3b8'))}"
            f"<span class='title'>{esc(a['event_type'].replace('_', ' ').title())}</span>"
            f"<span class='meta'>{esc(a['alert_id'])} &middot; {esc(a['timestamp'])} &middot; {esc(a['location'])}</span></div>"
            f"<div class='body'>{esc(a['explanation'])}</div>"
            f"<div style='margin-top:6px'><span class='meta'>Evidence: </span>{frames}</div></div>")
