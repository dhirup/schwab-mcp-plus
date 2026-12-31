"""Regression fixtures for the live regular-session and history failures."""

from __future__ import annotations

import datetime as dt
import math
import statistics
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pandas as pd
import pytest
from conftest import make_ctx, run
from schwab.client import AsyncClient

from schwab_mcp.context import SchwabContext
from schwab_mcp.tools.technical import _sessions, base, fibonacci, overlays, volatility
from schwab_mcp.tools.utils import JSONType, SchwabAPIError

STEP = dt.timedelta(minutes=5)
UTC = dt.timezone.utc
EARLY_OPEN = dt.datetime(2026, 12, 24, 14, 30, tzinfo=UTC)
EARLY_CLOSE = dt.datetime(2026, 12, 24, 18, tzinfo=UTC)
SATURDAY = dt.datetime(2026, 12, 26, 18, tzinfo=UTC)


@pytest.fixture(autouse=True)
def freeze_as_of(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base, "_now", lambda: SATURDAY)


def _candles(opened: dt.datetime, count: int) -> list[dict[str, Any]]:
    rows = []
    for i in range(count):
        close = 100 + opened.day / 10 + i / 50 + math.sin(i / 4) / 10
        rows.append(
            {
                "datetime": int((opened + i * STEP).timestamp() * 1000),
                "high": close + 0.4,
                "low": close - 0.2,
                "close": close,
                "volume": 100 + 2 * i,
            }
        )
    return rows


def _stamp(value: int) -> dt.datetime:
    return dt.datetime.fromtimestamp(value / 1000, tz=UTC)


class HistoryAPI:
    def __init__(self, candles: list[dict[str, Any]]) -> None:
        self.candles = candles
        self.requests: list[httpx.QueryParams] = []
        self.reject: Callable[[int, dt.timedelta], bool] = lambda attempt, span: False
        self.reject_status = 400
        self.ignore_bounds = False

    def respond(self, request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/marketdata/v1/pricehistory"
        params = request.url.params
        self.requests.append(params)
        assert params["periodType"] == "day"
        assert params["frequencyType"] == "minute"
        assert params["frequency"] == "5"
        assert params["needExtendedHoursData"] == "false"
        assert "period" not in params
        start, end = int(params["startDate"]), int(params["endDate"])
        if self.reject(len(self.requests), _stamp(end) - _stamp(start)):
            return httpx.Response(
                self.reject_status, json={"error_code": "INVALID_ARGUMENT", "debug": "private-marker"}
            )
        rows = [row for row in self.candles if self.ignore_bounds or start <= row["datetime"] <= end]
        return httpx.Response(200, json={"symbol": "SPY", "candles": rows, "empty": not rows})

    async def invoke(self, tool: Callable[..., Awaitable[JSONType]], **kwargs: Any) -> dict[str, Any]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(self.respond)) as http:
            ctx: SchwabContext = make_ctx(AsyncClient("mock-key", http, enforce_enums=True))
            result = await tool(ctx, "SPY", interval="5m", **kwargs)
        assert isinstance(result, dict)
        return result


def test_early_close_vwap_excludes_boundary_and_reports_complete_session() -> None:
    rows = _candles(EARLY_OPEN, 78)
    api = HistoryAPI(rows)
    api.ignore_bounds = True  # The observed provider ignored both bounds and the extended-hours flag.
    exact = run(api.invoke(overlays.vwap, start=EARLY_OPEN.isoformat(), end=EARLY_CLOSE.isoformat(), points=5))
    before = run(
        api.invoke(
            overlays.vwap,
            start=EARLY_OPEN.isoformat(),
            end=(EARLY_CLOSE - dt.timedelta(seconds=1)).isoformat(),
            points=5,
        )
    )

    assert exact["candles"] == before["candles"] == 42
    assert exact["values"] == before["values"]
    assert exact["values"][-1]["timestamp"] == "2026-12-24T17:55:00+00:00"
    for i, result in enumerate(exact["values"], start=37):
        prefix = rows[: i + 1]
        expected = sum((r["high"] + r["low"] + r["close"]) / 3 * r["volume"] for r in prefix)
        assert result["vwap"] == pytest.approx(expected / sum(r["volume"] for r in prefix), rel=0, abs=5.01e-7)
        assert result["complete_from_open"] is True
    assert exact["history"]["latest_session"]["expected_bars"] == 42
    assert exact["history"]["session_calendar"] == "XNYS"
    assert "warnings" not in exact["history"]


def test_session_vwap_bands_match_weighted_population_variance_and_reset_at_open() -> None:
    prior_open = EARLY_OPEN - dt.timedelta(days=1)
    prior = _candles(prior_open, 78)
    early = _candles(EARLY_OPEN, 43)
    early[0]["volume"] = 0
    early[3]["volume"] = 0
    api = HistoryAPI(prior + early)
    api.ignore_bounds = True
    dates = {"start": prior_open.isoformat(), "end": EARLY_CLOSE.isoformat(), "points": 120}
    result = run(api.invoke(overlays.vwap, upper_multiplier=2, lower_multiplier=1.5, **dates))
    plain = run(api.invoke(overlays.vwap, **dates))

    assert result["history"] == plain["history"]
    assert result["bands"] == {
        "variance": "volume_weighted_population",
        "upper_multiplier": 2.0,
        "lower_multiplier": 1.5,
    }
    assert result["values"][78]["timestamp"] == (EARLY_OPEN + STEP).isoformat()
    assert result["values"][78]["std_dev"] == 0
    assert result["values"][79]["std_dev"] == result["values"][80]["std_dev"]
    assert result["values"][-1]["timestamp"] == (EARLY_CLOSE - STEP).isoformat()
    assert result["history"]["latest_session"]["expected_bars"] == 42

    index = 0
    for session in (prior, early[:42]):
        for end in range(1, len(session) + 1):
            sample = [((bar["high"] + bar["low"] + bar["close"]) / 3, bar["volume"]) for bar in session[:end]]
            weight = math.fsum(volume for _, volume in sample)
            if not weight:
                continue
            mean = math.fsum(price * volume for price, volume in sample) / weight
            deviation = math.sqrt(math.fsum(volume * (price - mean) ** 2 for price, volume in sample) / weight)
            row = result["values"][index]
            assert {key: row[key] for key in ("timestamp", "vwap", "complete_from_open")} == plain["values"][index]
            assert row["complete_from_open"] is True
            assert row["std_dev"] == pytest.approx(deviation, rel=0, abs=5.01e-7)
            assert row["upper_band"] == pytest.approx(mean + 2 * deviation, rel=0, abs=5.01e-7)
            assert row["lower_band"] == pytest.approx(mean - 1.5 * deviation, rel=0, abs=5.01e-7)
            index += 1
    assert index == len(result["values"]) == len(plain["values"])


def test_session_vwap_bands_keep_partial_history_warnings_and_stable_small_deviations() -> None:
    rows = _candles(EARLY_OPEN, 5)
    first, invalid, last = rows[1], rows[2], rows[4]
    first.update(high=1e12, low=1e12, close=1e12, volume=100)
    invalid.update(high=1, low=2, close=1.5, volume=1e9)
    last.update(high=1e12 + 0.25, low=1e12 + 0.25, close=1e12 + 0.25, volume=100)
    api = HistoryAPI([first, invalid, last])
    result = run(
        api.invoke(
            overlays.vwap,
            start=EARLY_OPEN.isoformat(),
            end=(EARLY_OPEN + 4 * STEP).isoformat(),
            lower_multiplier=0,
        )
    )

    assert result["bands"]["upper_multiplier"] == 2
    assert result["values"][-1] == {
        "timestamp": (EARLY_OPEN + 4 * STEP).isoformat(),
        "vwap": 1e12 + 0.125,
        "std_dev": 0.125,
        "upper_band": 1e12 + 0.375,
        "lower_band": 1e12 + 0.125,
        "complete_from_open": False,
    }
    assert len(result["values"]) == 2
    assert result["history"]["latest_session"]["usable_bars"] == 2
    assert any("partial values" in warning for warning in result["history"]["warnings"])


@pytest.mark.parametrize("length, expected", [(3, 739.592471), (5, 739.516478)])
def test_rolling_vwap_preserves_live_reference_and_excludes_early_close(length: int, expected: float) -> None:
    data = [
        (739.925, 739.380, 739.520, 320976),
        (739.540, 738.865, 739.115, 769967),
        (739.320, 739.050, 739.220, 390694),
        (739.540, 738.870, 739.471, 849134),
        (740.220, 739.110, 740.110, 1848955),
    ]
    rows = _candles(EARLY_OPEN, 43)
    for row, (high, low, close, volume) in zip(rows[37:42], data, strict=True):
        row.update(high=high, low=low, close=close, volume=volume)
    result = run(
        HistoryAPI(rows).invoke(
            overlays.vwap, start=EARLY_OPEN.isoformat(), end=EARLY_CLOSE.isoformat(), length=length, points=1
        )
    )
    assert result["values"] == [{"timestamp": "2026-12-24T17:55:00+00:00", "vwap": expected}]


def test_full_and_truncated_vwap_report_actual_window_requirements() -> None:
    opened = EARLY_OPEN - dt.timedelta(days=1)
    all_bars = _candles(opened, 78)
    full = run(
        HistoryAPI(all_bars).invoke(
            overlays.vwap, start=opened.isoformat(), end=(opened + 78 * STEP).isoformat(), points=79
        )
    )
    assert full["history"]["latest_session"]["expected_bars"] == 78
    assert full["history"]["returned_points"] == 78
    assert full["history"]["warnings"] == ["Only 78 of 79 requested output points could be computed."]

    truncated = run(
        HistoryAPI(all_bars[:2]).invoke(
            overlays.vwap, start=opened.isoformat(), end=(opened + 3 * STEP).isoformat(), points=2
        )
    )
    assert truncated["history"]["latest_session"]["expected_bars"] == 4  # Inclusive historical bar-start label.
    assert truncated["history"]["warnings"] == [
        "Latest regular session has 2 of 4 expected candles in the requested window."
    ]


def test_holiday_candles_are_rejected_without_fabricating_a_session() -> None:
    holiday_open = EARLY_OPEN + dt.timedelta(days=1)
    with pytest.raises(ValueError, match="No completed XNYS regular-session bars are scheduled"):
        run(
            HistoryAPI(_candles(holiday_open, 78)).invoke(
                overlays.vwap, start=holiday_open.isoformat(), end=(holiday_open + 78 * STEP).isoformat()
            )
        )


def test_intraday_fibonacci_confirms_at_bar_close_and_excludes_early_close_extras() -> None:
    opened = EARLY_CLOSE - 6 * STEP
    candles = _candles(opened, 7)
    for candle, (high, low) in zip(
        candles, [(110, 100), (105, 95), (111, 100), (120, 104), (113, 103), (119, 104), (135, 89)], strict=True
    ):
        candle.update(high=high, low=low, close=(high + low) / 2)
    api = HistoryAPI(candles)
    api.ignore_bounds = True
    at_confirmation = EARLY_CLOSE - STEP
    with pytest.raises(ValueError, match="No confirmed swing"):
        run(
            api.invoke(
                fibonacci.fibonacci_levels,
                lookback=7,
                confirmation_bars=1,
                end=(at_confirmation - dt.timedelta(seconds=1)).isoformat(),
            )
        )

    confirmed = run(
        api.invoke(fibonacci.fibonacci_levels, lookback=7, confirmation_bars=1, end=at_confirmation.isoformat())
    )
    later = run(
        api.invoke(fibonacci.fibonacci_levels, lookback=7, confirmation_bars=1, end=(EARLY_CLOSE + STEP).isoformat())
    )
    assert confirmed["direction"] == "up"
    assert confirmed["available_at"] == at_confirmation.isoformat()
    assert later["direction"] == "down"
    assert later["available_at"] == EARLY_CLOSE.isoformat()
    assert later["anchors"]["low"]["price"] == 103
    assert later["anchors"]["high"]["price"] == 120
    assert later["selection"]["last_bar"] == (EARLY_CLOSE - STEP).isoformat()
    assert later["history"]["session_calendar"] == "XNYS"


def test_explicit_regular_range_omits_a_bar_forming_at_the_current_time(monkeypatch: pytest.MonkeyPatch) -> None:
    now = EARLY_OPEN + dt.timedelta(minutes=12)
    monkeypatch.setattr(base, "_now", lambda: now)
    api = HistoryAPI(_candles(EARLY_OPEN, 4))
    api.ignore_bounds = True
    result = run(api.invoke(overlays.vwap, start=EARLY_OPEN.isoformat(), end=now.isoformat(), points=2))
    assert result["candles"] == result["history"]["latest_session"]["expected_bars"] == 2
    assert result["values"][-1]["timestamp"] == "2026-12-24T14:35:00+00:00"
    assert "warnings" not in result["history"]


def test_unknown_calendar_hours_fail_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_sessions, "_calendar_schedule", pd.DataFrame)
    with pytest.raises(ValueError, match="session hours are unavailable"):
        run(HistoryAPI([]).invoke(overlays.vwap, start=EARLY_OPEN.isoformat(), end=EARLY_CLOSE.isoformat()))


def _december_history() -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    sessions = [
        _candles(EARLY_OPEN.replace(day=day), 42 if day == 24 else 78) for day in (14, 15, 16, 17, 18, 21, 22, 23, 24)
    ]
    extras = (
        _candles(EARLY_CLOSE, 36) + _candles(EARLY_OPEN.replace(day=25), 78) + _candles(EARLY_OPEN.replace(day=26), 42)
    )
    return [row for session in sessions for row in session] + extras, sessions


@pytest.mark.parametrize("method", ["close_to_close", "log_returns", "parkinson"])
def test_weekend_default_volatility_uses_only_scheduled_bars_and_matches_reference(method: str) -> None:
    rows, sessions = _december_history()
    api = HistoryAPI(rows)
    default = run(api.invoke(volatility.historical_volatility, period=20, method=method))
    assert _stamp(int(api.requests[0]["endDate"])) == SATURDAY
    for lookback in (100, 390):
        custom = run(
            api.invoke(volatility.historical_volatility, period=20, method=method, percentile_lookback=lookback)
        )
        assert custom["percentile_reference"]["observations"] == lookback
        assert default["bar_vol"] == custom["bar_vol"]
    assert default["percentile_reference"]["observations"] == 390
    assert default["percentile_reference"]["end"] == "2026-12-24T17:55:00+00:00"
    assert default["annualize_factor"] == 19656

    latest = sessions[-1]
    if method == "parkinson":
        squared = [math.log(r["high"] / r["low"]) ** 2 for r in latest[-20:]]
        expected = math.sqrt(sum(squared) / (20 * 4 * math.log(2)))
    else:
        closes = [r["close"] for r in latest[-21:]]
        ratios = [b / a for a, b in zip(closes[:-1], closes[1:], strict=True)]
        expected = statistics.stdev(math.log(r) if method == "log_returns" else r - 1 for r in ratios)
    assert default["bar_vol"] == pytest.approx(expected * 100, rel=0, abs=5.01e-7)
    assert default["annualized_vol"] == round(expected * math.sqrt(19656) * 100, 2)

    bounded = run(
        api.invoke(
            volatility.historical_volatility,
            period=20,
            method=method,
            start=EARLY_OPEN.replace(day=21).isoformat(),
            end=EARLY_CLOSE.isoformat(),
        )
    )
    assert bounded["candles"] == 3 * 78 + 42
    assert bounded["percentile_reference"]["end"] == default["percentile_reference"]["end"]
    assert "warning" in bounded["percentile_reference"]


@pytest.mark.parametrize("status", [400, 200])
def test_volatility_retries_a_rejected_automatic_range_with_a_shorter_one(status: int) -> None:
    api = HistoryAPI(_december_history()[0])
    api.reject = lambda attempt, span: span > dt.timedelta(days=9)
    api.reject_status = status
    result = run(api.invoke(volatility.historical_volatility))
    assert result["history"]["fetch_attempts"] == len(api.requests) == 2
    assert int(api.requests[1]["startDate"]) > int(api.requests[0]["startDate"])
    assert result["percentile_reference"]["observations"] < 390
    assert "warning" in result["percentile_reference"]
    assert any("Schwab rejected" in warning for warning in result["history"]["warnings"])


@pytest.mark.parametrize("reject_wider", [True, False])
def test_volatility_preserves_best_sample_when_history_stops_progressing(reject_wider: bool) -> None:
    api = HistoryAPI(_candles(EARLY_OPEN, 42))
    api.reject = lambda attempt, span: reject_wider and attempt > 1
    result = run(api.invoke(volatility.historical_volatility))
    assert len(api.requests) == 2
    assert result["candles"] == 42
    assert result["percentile_reference"]["observations"] == 22
    assert "warning" in result["percentile_reference"]


def test_volatility_empty_and_rejected_history_fails_with_safe_diagnostics() -> None:
    empty = HistoryAPI([])
    with pytest.raises(ValueError, match="found 0 usable candles, need at least 21"):
        run(empty.invoke(volatility.historical_volatility))
    assert len(empty.requests) == 2

    rejected = HistoryAPI([])
    rejected.reject = lambda attempt, span: True
    with pytest.raises(ValueError, match="Schwab rejected an attempted range") as exc:
        run(rejected.invoke(volatility.historical_volatility))
    assert "private-marker" not in str(exc.value)
    assert len(rejected.requests) == 4
    with pytest.raises(ValueError, match="Try a shorter start/end range"):
        run(
            rejected.invoke(volatility.historical_volatility, start=EARLY_OPEN.isoformat(), end=EARLY_CLOSE.isoformat())
        )


def test_volatility_does_not_retry_or_expose_authentication_errors() -> None:
    api = HistoryAPI([])
    api.reject = lambda attempt, span: True
    api.reject_status = 401
    with pytest.raises(SchwabAPIError, match="Check the Schwab connection") as exc:
        run(api.invoke(volatility.historical_volatility))
    assert len(api.requests) == 1
    assert "private-marker" not in str(exc.value)
