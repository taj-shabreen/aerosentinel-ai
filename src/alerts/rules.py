"""Deterministic security rule engine.

Every rule is a pure function of data already stored in SQLite (events, telemetry, associations).
No model is consulted. Wording is deliberately conservative: still images show *presence*,
not entry/exit, intent, identity or repeated visits."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import timedelta
from itertools import groupby
from typing import Callable

from config import FLYING_STATUSES, VEHICLE_CLASSES, Settings
from src.indexing.repository import Repository
from src.utils.timeutils import is_night, parse_ts

RULE_CATALOG = {
    "restricted_zone_activity": "Person/vehicle detected in the Restricted Zone (critical if at night).",
    "potential_loitering": "Person detections in the same zone across >= N frames spanning >= T seconds.",
    "repeated_vehicle_observation": "Visually similar vehicle appearance in >= 2 frames separated by >= T seconds.",
    "night_activity": "Person/vehicle detected outside the Restricted Zone during night hours.",
    "low_battery": "Drone battery at/below warning or critical threshold.",
    "unsafe_altitude": "Airborne drone above max or below min safe altitude.",
    "telemetry_loss": "Gap in the telemetry stream, or a frame with no matching telemetry.",
}
ACTION = {
    "restricted_zone_activity": "Review the evidence frame(s) and check against the authorised-access schedule; if unexpected, a human operator should decide on escalation.",
    "potential_loitering": "Review the listed frames in sequence; a human should confirm whether the same person is present and whether it is authorised activity.",
    "repeated_vehicle_observation": "Compare the vehicle crops in the listed frames manually (and plate/ID if legible) before treating them as the same vehicle.",
    "night_activity": "Check the shift/delivery schedule for this time and zone; verify the evidence frame.",
    "low_battery": "Operator should consider scheduling a return-to-dock/recharge. (The system cannot control the drone.)",
    "unsafe_altitude": "Operator should check flight plan and altitude limits for this mission. (The system cannot control the drone.)",
    "telemetry_loss": "Verify the drone data link/logging; treat position data for the affected frames as unreliable.",
}


def alert_id_for(key: str) -> str:
    return "ALR-" + hashlib.sha1(key.encode()).hexdigest()[:8].upper()


def _mk(rule, key, severity, ts, location, explanation, frames, event_type=None):
    return {"alert_id": alert_id_for(key), "dedupe_key": key, "severity": severity,
            "event_type": event_type or rule, "timestamp": ts, "location": location,
            "explanation": explanation, "evidence_frames": sorted(set(frames)), "rule": rule,
            "recommended_action": ACTION[rule]}


def _runs(rows, pred):
    """Consecutive rows satisfying pred -> list of runs."""
    runs, cur = [], []
    for r in rows:
        if pred(r):
            cur.append(r)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    return runs


class RuleEngine:
    def __init__(self, repo: Repository, settings: Settings, enabled: set[str] | None = None):
        self.repo, self.s = repo, settings
        self.enabled = set(enabled) if enabled is not None else set(RULE_CATALOG)

    def evaluate(self) -> list[dict]:
        fns: dict[str, Callable[[], list[dict]]] = {
            "restricted_zone_activity": self._restricted, "potential_loitering": self._loitering,
            "repeated_vehicle_observation": self._repeated_vehicle, "night_activity": self._night,
            "low_battery": self._battery, "unsafe_altitude": self._altitude, "telemetry_loss": self._telemetry_loss}
        out: list[dict] = []
        for name, fn in fns.items():
            if name in self.enabled:
                out.extend(fn())
        return out

    # ---------------------------------------------------------------- helpers
    def _obj_events(self):
        return self.repo.search_events(event_type="object_observed", include_low_confidence=False,
                                       min_confidence=self.s.rule_min_confidence, limit=None)

    @staticmethod
    def _summ(events) -> str:
        counts: dict[str, int] = {}
        for e in events:
            counts[e["object_category"]] = counts.get(e["object_category"], 0) + 1
        return ", ".join(f"{n} {c}" for c, n in sorted(counts.items()))

    def _frames_in_span(self, drone_id, t0, t1, pad_s: int = 0) -> list[str]:
        a = (parse_ts(t0) - timedelta(seconds=pad_s)).strftime("%Y-%m-%dT%H:%M:%S")
        b = (parse_ts(t1) + timedelta(seconds=pad_s)).strftime("%Y-%m-%dT%H:%M:%S")
        return [f["frame_id"] for f in self.repo.list_frames(start=a, end=b) if f["drone_id"] == drone_id]

    # ------------------------------------------------------------------ rules
    def _restricted(self):
        out = []
        evs = [e for e in self._obj_events() if e["camera_zone"] == "Restricted Zone"]
        for fid, grp in groupby(sorted(evs, key=lambda e: e["frame_id"]), key=lambda e: e["frame_id"]):
            g = list(grp); ts = g[0]["timestamp"]
            night = is_night(ts, self.s.night_start_hour, self.s.night_end_hour)
            out.append(_mk("restricted_zone_activity", f"restricted:{fid}", "critical" if night else "high", ts,
                           "Restricted Zone",
                           f"{self._summ(g)} detected by YOLO in the Restricted Zone in frame {fid} at {ts}"
                           f"{' (night hours)' if night else ''}. This shows visual presence only; whether the "
                           f"activity is authorised cannot be determined from the image.", [fid]))
        return out

    def _loitering(self):
        out = []
        persons = [e for e in self._obj_events() if e["object_category"] == "person"]
        for zone, zev in groupby(sorted(persons, key=lambda e: (e["camera_zone"], e["timestamp"])),
                                 key=lambda e: e["camera_zone"]):
            by_frame: dict[str, list] = {}
            for e in zev:
                by_frame.setdefault(e["frame_id"], []).append(e)
            frames = sorted(by_frame.items(), key=lambda kv: kv[1][0]["timestamp"])
            clusters, cur = [], []
            for fid, evs in frames:
                t = parse_ts(evs[0]["timestamp"])
                if cur and (t - parse_ts(cur[-1][1][0]["timestamp"])).total_seconds() > self.s.loiter_max_gap_s:
                    clusters.append(cur); cur = []
                cur.append((fid, evs))
            if cur:
                clusters.append(cur)
            for cl in clusters:
                t0, t1 = cl[0][1][0]["timestamp"], cl[-1][1][0]["timestamp"]
                span = (parse_ts(t1) - parse_ts(t0)).total_seconds()
                if len(cl) >= self.s.loiter_min_observations and span >= self.s.loiter_min_span_s:
                    night = is_night(t1, self.s.night_start_hour, self.s.night_end_hour)
                    sev = "high" if (zone == "Restricted Zone" or night) else "medium"
                    fids = [f for f, _ in cl]
                    out.append(_mk("potential_loitering", f"loiter:{zone}:{fids[0]}", sev, t1, zone,
                                   f"Potential loitering: person detections in {zone} in {len(cl)} separate frames "
                                   f"over {span/60:.1f} min ({t0[11:19]} to {t1[11:19]}){', during night hours' if night else ''}. "
                                   f"Inferred from multiple time-stamped observations; it cannot be confirmed from "
                                   f"still images that the same individual is present throughout.", fids))
        return out

    def _repeated_vehicle(self):
        assocs = [a for a in self.repo.list_associations(VEHICLE_CLASSES) if a["confidence_label"] == "possible_match"]
        parent: dict[str, str] = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x

        info: dict[str, tuple] = {}
        sims: dict[tuple, float] = {}
        for a in assocs:
            parent[find(a["detection_a"])] = find(a["detection_b"])
            info[a["detection_a"]] = (a["frame_a"], a["ts_a"], a["zone_a"], a["category"])
            info[a["detection_b"]] = (a["frame_b"], a["ts_b"], a["zone_b"], a["category"])
            sims[(a["frame_a"], a["frame_b"])] = a["similarity"]
        comps: dict[str, list[str]] = {}
        for d in list(parent):
            comps.setdefault(find(d), []).append(d)
        out = []
        for members in comps.values():
            obs = sorted({info[m][:3] + (info[m][3],) for m in members}, key=lambda x: x[1])
            frames = [o[0] for o in obs]
            if len(set(frames)) < 2:
                continue
            span = (parse_ts(obs[-1][1]) - parse_ts(obs[0][1])).total_seconds()
            if span < self.s.repeat_min_gap_s:
                continue
            cat = obs[0][3]
            sev = "medium" if any(o[2] == "Restricted Zone" for o in obs) else "low"
            lst = "; ".join(f"{o[0]} ({o[2]}, {o[1][11:19]})" for o in obs)
            out.append(_mk("repeated_vehicle_observation", f"repeat:{cat}:{frames[0]}", sev, obs[-1][1],
                           ", ".join(dict.fromkeys(o[2] for o in obs)),
                           f"A visually similar {cat} appears in {len(set(frames))} frames over {span/60:.0f} min: {lst}. "
                           f"This is appearance similarity (colour/shape), not verified identity; entry/exit and "
                           f"repeated visits cannot be established from still images alone.", frames))
        return out

    def _night(self):
        out = []
        evs = [e for e in self._obj_events()
               if e["camera_zone"] != "Restricted Zone" and e["object_category"] != "bicycle"
               and is_night(e["timestamp"], self.s.night_start_hour, self.s.night_end_hour)]
        for fid, grp in groupby(sorted(evs, key=lambda e: e["frame_id"]), key=lambda e: e["frame_id"]):
            g = list(grp); ts = g[0]["timestamp"]
            out.append(_mk("night_activity", f"night:{fid}", "medium", ts, g[0]["camera_zone"],
                           f"{self._summ(g)} detected in {g[0]['camera_zone']} at {ts[11:19]}, within night hours "
                           f"({self.s.night_start_hour}:00-{self.s.night_end_hour}:00).", [fid]))
        return out

    def _drone_rows(self):
        rows = self.repo.telemetry_between()
        return {d: list(g) for d, g in groupby(sorted(rows, key=lambda r: (r["drone_id"], r["timestamp"])),
                                               key=lambda r: r["drone_id"])}

    def _battery(self):
        out = []
        for drone, rows in self._drone_rows().items():
            known = [r for r in rows if r["battery_pct"] is not None]
            for run in _runs(known, lambda r: r["battery_pct"] <= self.s.battery_warning_pct):
                low = min(r["battery_pct"] for r in run)
                crit = low <= self.s.battery_critical_pct
                t0, t1 = run[0]["timestamp"], run[-1]["timestamp"]
                out.append(_mk("low_battery", f"battery:{drone}:{t0}", "critical" if crit else "medium", t0, drone,
                               f"Drone {drone} battery fell to {low:.0f}% (first at/below {self.s.battery_warning_pct:.0f}% "
                               f"at {t0}; {'critical threshold ' + format(self.s.battery_critical_pct, '.0f') + '% reached' if crit else 'warning level'}).",
                               self._frames_in_span(drone, t0, t1)))
        return out

    def _altitude(self):
        out = []
        for drone, rows in self._drone_rows().items():
            bad = lambda r: (r["altitude_m"] is not None and r["status"] in FLYING_STATUSES and
                             (r["altitude_m"] > self.s.altitude_max_m or r["altitude_m"] < self.s.altitude_min_m))
            for run in _runs(rows, bad):
                t0, t1 = run[0]["timestamp"], run[-1]["timestamp"]
                hi = max(r["altitude_m"] for r in run)
                lo = min(r["altitude_m"] for r in run)
                desc = (f"{hi:.0f} m exceeds the {self.s.altitude_max_m:.0f} m limit" if hi > self.s.altitude_max_m
                        else f"{lo:.0f} m is below the {self.s.altitude_min_m:.0f} m minimum")
                out.append(_mk("unsafe_altitude", f"altitude:{drone}:{t0}", "high", t0, drone,
                               f"Drone {drone} altitude {desc} between {t0[11:19]} and {t1[11:19]} ({len(run)} samples). "
                               f"Evidence frames are those captured within 2 min of the breach.",
                               self._frames_in_span(drone, t0, t1, pad_s=120)))
        return out

    def _telemetry_loss(self):
        out, gaps = [], []
        for drone, rows in self._drone_rows().items():
            for a, b in zip(rows, rows[1:]):
                gap = (parse_ts(b["timestamp"]) - parse_ts(a["timestamp"])).total_seconds()
                # a gap only matters if the drone was last seen airborne (docked/landed gaps are normal)
                if gap > self.s.telemetry_gap_s and a["status"] in FLYING_STATUSES:
                    gaps.append((drone, a["timestamp"], b["timestamp"]))
                    out.append(_mk("telemetry_loss", f"telgap:{drone}:{a['timestamp']}",
                                   "high", a["timestamp"], drone,
                                   f"No telemetry from {drone} for {gap/60:.1f} min ({a['timestamp'][11:19]} to "
                                   f"{b['timestamp'][11:19]}); last status '{a['status']}'. Position for frames in this "
                                   f"window is unknown.", self._frames_in_span(drone, a["timestamp"], b["timestamp"])))
        for e in self.repo.search_events(event_type="telemetry_missing", limit=None):
            f = self.repo.get_frame(e["frame_id"])
            covered = any(d == f["drone_id"] and t0 <= f["timestamp"] <= t1 for d, t0, t1 in gaps)
            if not covered:
                out.append(_mk("telemetry_loss", f"telmissing:{e['frame_id']}", "low", e["timestamp"], f["camera_zone"],
                               f"Frame {e['frame_id']} ({e['timestamp']}) has no matching telemetry; drone position unknown.",
                               [e["frame_id"]]))
        return out
