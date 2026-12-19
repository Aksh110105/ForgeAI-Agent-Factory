"""Date and time utility tool."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict


def get_current_date(days_offset: int = 0) -> Dict[str, Any]:
    """Return the current UTC date/time, optionally offset by ``days_offset`` days."""
    now = datetime.now(timezone.utc) + timedelta(days=int(days_offset))
    return {
        "iso_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date": now.strftime("%Y-%m-%d"),
        "weekday": now.strftime("%A"),
        "days_offset": int(days_offset),
    }
