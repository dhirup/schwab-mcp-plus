"""Regular US equity session windows for start-stamped intraday candles."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd

EASTERN = ZoneInfo("America/New_York")
CALENDAR = "XNYS"


@dataclass(frozen=True)
class SessionWindow:
    opened: dt.datetime
    closed: dt.datetime
    first_bar: dt.datetime
    last_bar: dt.datetime
    expected_bars: int


@lru_cache(maxsize=1)
def _calendar_schedule() -> pd.DataFrame:
    try:
        import exchange_calendars
    except ImportError:
        raise ValueError("US equity session calendar unavailable. Install the technical analysis extra (ta).") from None

    return exchange_calendars.get_calendar(CALENDAR).schedule


def session_windows(start: dt.datetime, last_bar_start: dt.datetime, step: dt.timedelta) -> list[SessionWindow]:
    """Return grid-aligned bars inside the requested bounds and regular sessions."""
    if last_bar_start < start:
        return []
    first_day = pd.Timestamp(start.astimezone(EASTERN).date())
    last_day = pd.Timestamp(last_bar_start.astimezone(EASTERN).date())
    schedule = _calendar_schedule()
    if schedule.empty or first_day < schedule.index[0] or last_day > schedule.index[-1]:
        raise ValueError("US equity session hours are unavailable for the requested dates in the XNYS calendar.")

    windows = []
    for row in schedule.loc[first_day:last_day].itertuples():
        opened, closed = row.open, row.close
        if (
            not isinstance(opened, dt.datetime)
            or not isinstance(closed, dt.datetime)
            or opened.tzinfo is None
            or closed.tzinfo is None
            or opened >= closed
        ):
            raise ValueError("US equity session hours are invalid in the XNYS calendar.")
        # Start and end are inclusive bar labels. The bar itself must fit
        # entirely within the exchange's half-open regular session.
        first_offset = max(0, -((opened - start) // step))
        last_offset = (min(last_bar_start, closed - step) - opened) // step
        if last_offset >= first_offset:
            windows.append(
                SessionWindow(
                    opened,
                    closed,
                    opened + first_offset * step,
                    opened + last_offset * step,
                    last_offset - first_offset + 1,
                )
            )
    return windows


def filter_session_candles(frame: pd.DataFrame, windows: list[SessionWindow], step: dt.timedelta) -> pd.DataFrame:
    """Keep only scheduled regular bars, including when Schwab returns extras."""
    if frame.empty or not windows:
        return frame.iloc[:0]
    parts = []
    for window in windows:
        session = frame.loc[window.first_bar : window.last_bar]
        if not session.empty:
            offsets = session.index.to_series() - window.opened
            parts.append(session.loc[(offsets % step).eq(dt.timedelta())])
    return pd.concat(parts) if parts else frame.iloc[:0]
