from __future__ import annotations
from datetime import datetime
from typing import Union

ISO = "%Y-%m-%dT%H:%M:%S"


def parse_ts(value: Union[str, datetime]) -> datetime:
    """Parse ISO-like timestamps; returns naive datetime (site-local simulated time)."""
    if isinstance(value, datetime):
        return value.replace(tzinfo=None, microsecond=0)
    v = str(value).strip().replace(" ", "T")
    for fmt in (ISO, "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            return datetime.strptime(v, fmt).replace(microsecond=0)
        except ValueError:
            continue
    raise ValueError(f"Unrecognised timestamp: {value!r}")


def iso(value: Union[str, datetime]) -> str:
    return parse_ts(value).strftime(ISO)


def is_night(ts: Union[str, datetime], start_hour: int, end_hour: int) -> bool:
    h = parse_ts(ts).hour
    return h >= start_hour or h < end_hour
