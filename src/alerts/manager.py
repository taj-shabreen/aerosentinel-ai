"""Alert lifecycle: de-duplicated creation, acknowledgement and resolution.
The system only RECOMMENDS human verification; it never acts in the real world."""
from __future__ import annotations

from datetime import datetime

from config import Settings
from src.alerts.rules import RuleEngine
from src.indexing.repository import Repository
from src.utils.logging_setup import get_logger, log

logger = get_logger("alerts")


class AlertManager:
    def __init__(self, repo: Repository, settings: Settings):
        self.repo, self.settings = repo, settings

    @staticmethod
    def _now() -> str:
        return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

    def run_rules(self, enabled: set[str] | None = None) -> dict:
        candidates = RuleEngine(self.repo, self.settings, enabled).evaluate()
        stats = {"created": 0, "updated": 0, "unchanged": 0, "evaluated": len(candidates)}
        for c in candidates:
            stats[self.repo.upsert_alert(c, self._now())] += 1
        log(logger, 20, "rules evaluated", **stats)
        return stats

    def acknowledge(self, alert_id: str, note: str | None = None) -> bool:
        return self.repo.set_alert_status(alert_id, "acknowledged", self._now(), note)

    def resolve(self, alert_id: str, note: str | None = None) -> bool:
        return self.repo.set_alert_status(alert_id, "resolved", self._now(), note)

    def reopen(self, alert_id: str) -> bool:
        return self.repo.set_alert_status(alert_id, "open", self._now())
