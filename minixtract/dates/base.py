"""DateCandidate dataclass (kept separate to avoid import cycles)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DateCandidate:
    iso_date: str | None = None       # YYYY-MM-DD
    iso_time: str | None = None       # HH:MM[:SS] (+ZZ:ZZ when known)
    precision: str = "day"            # day | month | year
    calendar: str = "gregorian"       # gregorian | jalali | hijri
    approximate: bool = False         # tabular Hijri conversion may differ from observation by a day
    relative: bool = False            # "2 hours ago" style — not an absolute date
    score: float = 0.0                # parser confidence 0..1
    raw: str = ""                     # matched text
    rule: str = ""                    # which rule produced it
    year_only_hint: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def iso_datetime(self) -> str | None:
        if not self.iso_date:
            return None
        return f"{self.iso_date}T{self.iso_time}" if self.iso_time else self.iso_date

    def to_dict(self) -> dict:
        return {
            "iso_date": self.iso_date, "iso_time": self.iso_time, "precision": self.precision,
            "calendar": self.calendar, "approximate": self.approximate, "relative": self.relative,
            "score": self.score, "raw": self.raw, "rule": self.rule,
        }
