from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Optional


def app_data_dir() -> Path:
    # macOS: ~/Library/Application Support/...
    base = Path.home() / "Library" / "Application Support" / "mcd-coupon-bot"
    base.mkdir(parents=True, exist_ok=True)
    return base


def today_yyyy_mm_dd() -> str:
    return date.today().isoformat()


@dataclass
class ScanState:
    last_notified_date: Optional[str] = None
    last_scan_at: Optional[str] = None
    last_scan_summary: Optional[str] = None
    last_scan_raw_text: Optional[str] = None

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ScanState":
        p = path or (app_data_dir() / "state.json")
        if not p.exists():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            last_notified_date=data.get("last_notified_date"),
            last_scan_at=data.get("last_scan_at"),
            last_scan_summary=data.get("last_scan_summary"),
            last_scan_raw_text=data.get("last_scan_raw_text"),
        )

    def save(self, path: Optional[Path] = None) -> None:
        p = path or (app_data_dir() / "state.json")
        payload: Dict[str, Any] = {
            "last_notified_date": self.last_notified_date,
            "last_scan_at": self.last_scan_at,
            "last_scan_summary": self.last_scan_summary,
            "last_scan_raw_text": self.last_scan_raw_text,
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def mark_scanned(self, *, summary: str, raw_text: str) -> None:
        self.last_scan_at = datetime.now().isoformat(timespec="seconds")
        self.last_scan_summary = summary
        self.last_scan_raw_text = raw_text

    def mark_notified_today(self) -> None:
        self.last_notified_date = today_yyyy_mm_dd()


