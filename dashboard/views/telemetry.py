import altair as alt
import pandas as pd
import streamlit as st
from dashboard import theme
from src.telemetry.models import anomalies_for_row
from src.utils.timeutils import parse_ts


def render(svc):
    theme.page_header("Telemetry Monitor", "Battery, altitude, status and position from the stored telemetry stream.")
    drones = svc.repo.drone_ids()
    rows = svc.repo.telemetry_between()
    if not rows:
        st.caption("No telemetry stored - load the sample scenario or enter telemetry with uploaded frames.")
        return
    drone = st.selectbox("Drone", drones)
    df = pd.DataFrame(svc.repo.telemetry_between(drone))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    last, s = df.iloc[-1], svc.settings
    batt = last["battery_pct"]
    tone = "crit" if batt <= s.battery_critical_pct else "warn" if batt <= s.battery_warning_pct else "ok"
    theme.kpi_row([("Battery", f"{batt:.0f}%", "latest sample", tone), ("Altitude", f"{last['altitude_m']:.0f} m", "latest sample", "accent"),
                   ("Status", str(last["status"]).replace("_", " "), "latest sample", "accent"),
                   ("Position", f"{last['latitude']:.5f}", f"lon {last['longitude']:.5f}", "accent"),
                   ("Samples", len(df), f"{df['timestamp'].min():%d %b %H:%M} - {df['timestamp'].max():%H:%M}", "accent")])
    st.write("")
    c1, c2 = st.columns(2)
    thr = lambda v, col: alt.Chart(pd.DataFrame({"y": [v]})).mark_rule(strokeDash=[5, 4], color=col).encode(y="y:Q")
    with c1:
        st.subheader("Battery (%)")
        b = alt.Chart(df).mark_line(color="#22d3ee", point=True).encode(x=alt.X("timestamp:T", title=None), y=alt.Y("battery_pct:Q", scale=alt.Scale(domain=[0, 100])),
                                                                     tooltip=["timestamp:T", "battery_pct", "status"])
        st.altair_chart(b + thr(s.battery_warning_pct, "#fbbf24") + thr(s.battery_critical_pct, "#f87171"), width="stretch")
    with c2:
        st.subheader("Altitude (m)")
        a = alt.Chart(df).mark_line(color="#34d399", point=True).encode(x=alt.X("timestamp:T", title=None), y="altitude_m:Q",
                                                                    tooltip=["timestamp:T", "altitude_m", "status"])
        st.altair_chart(a + thr(s.altitude_max_m, "#f87171"), width="stretch")
    st.subheader("Flight path (simulated coordinates)")
    st.altair_chart(alt.Chart(df).mark_circle(size=60).encode(
        x=alt.X("longitude:Q", scale=alt.Scale(zero=False)), y=alt.Y("latitude:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("timestamp:T", legend=None, scale=alt.Scale(scheme="teals")), tooltip=["timestamp:T", "latitude", "longitude", "altitude_m"]
    ).properties(height=260), width="stretch")
    st.subheader("Warnings")
    warns = []
    recs = df.to_dict("records")
    for r in recs:
        r["timestamp"] = r["timestamp"].strftime("%Y-%m-%dT%H:%M:%S")
        for p in anomalies_for_row(r):
            warns.append((r["timestamp"], "Abnormal / missing data", p))
    for x, y in zip(recs, recs[1:]):
        gap = (parse_ts(y["timestamp"]) - parse_ts(x["timestamp"])).total_seconds()
        if gap > s.telemetry_gap_s and x["status"] not in ("docked", "landed"):
            warns.append((x["timestamp"], "Telemetry gap", f"No data for {gap/60:.1f} min while '{x['status']}'"))
    for r in recs:
        if r["battery_pct"] is not None and r["battery_pct"] <= s.battery_critical_pct:
            warns.append((r["timestamp"], "Battery critical", f"{r['battery_pct']:.0f}%")); break
    for r in recs:
        if r["altitude_m"] is not None and r["altitude_m"] > s.altitude_max_m and r["status"] not in ("docked", "landed"):
            warns.append((r["timestamp"], "Unsafe altitude", f"{r['altitude_m']:.0f} m > {s.altitude_max_m:.0f} m")); break
    if warns:
        st.dataframe(pd.DataFrame(warns, columns=["timestamp", "type", "detail"]), width="stretch", hide_index=True)
    else:
        theme.note("No missing or abnormal telemetry detected.", "ok")
    with st.expander("Historical telemetry"):
        st.dataframe(df.drop(columns=["id"]), width="stretch", hide_index=True)
