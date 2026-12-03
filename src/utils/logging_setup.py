"""Structured (JSON-lines) logging to console + rotating file."""
from __future__ import annotations
import json, logging, logging.handlers, sys
from datetime import datetime, timezone
from pathlib import Path

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        extra = getattr(record, "ctx", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(logs_dir=None, level: int = logging.INFO) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    root = logging.getLogger("aerosentinel")
    root.setLevel(level)
    root.propagate = False
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(JsonFormatter())
    root.addHandler(sh)
    if logs_dir:
        try:
            Path(logs_dir).mkdir(parents=True, exist_ok=True)
            fh = logging.handlers.RotatingFileHandler(Path(logs_dir) / "aerosentinel.log",
                                                      maxBytes=2_000_000, backupCount=3)
            fh.setFormatter(JsonFormatter())
            root.addHandler(fh)
        except OSError:
            pass
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"aerosentinel.{name}")


def log(logger: logging.Logger, level: int, msg: str, **ctx) -> None:
    logger.log(level, msg, extra={"ctx": ctx})
