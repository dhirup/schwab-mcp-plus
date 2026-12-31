"""Native Schwab monthly pivots and calendar-boundary regressions."""

from __future__ import annotations

import datetime as dt
from typing import Any

import httpx
import pytest
from conftest import make_ctx, run
from mcp.server.mcpserver import MCPServer
from schwab.client import AsyncClient

from schwab_mcp.tools.technical import base, overlays


def _candle(timestamp: str, high: float, low: float, close: float) -> dict[str, Any]:
    return {"datetime": _epoch(timestamp), "open": (high + low) / 2, "high": high, "low": low, "close": close}


def _epoch(timestamp: str) -> int:
    return int(dt.datetime.fromisoformat(timestamp).timestamp() * 1000)


class _MonthlyHistory:
    def __init__(self) -> None:
        self.candles = [
            _candle("2026-09-01T05:00:00+00:00", 363.70, 262.32, 275.71),
            _candle("2026-10-01T05:00:00+00:00", 358.03, 277.31, 341.09),
            _candle("2026-11-01T05:00:00+00:00", 366.47, 263.70, 270.54),
            _candle("2026-12-01T06:00:00+00:00", 400, 200, 310),
            _candle("2027-01-01T06:00:00+00:00", 999, 1, 500),
        ]
        self.requests: list[httpx.QueryParams] = []

    def respond(self, request: httpx.Request) -> httpx.Response:
        assert request.method == "GET" and request.url.path == "/marketdata/v1/pricehistory"
        params = request.url.params
        self.requests.append(params)
        assert params["periodType"] == "year" and params["frequencyType"] == "monthly" and params["frequency"] == "1"
        assert "period" not in params
        # Schwab can return candles for destination months even when their OHLC is outside our bounds.
        return httpx.Response(200, json={"symbol": "INTU", "candles": self.candles})

    async def invoke(self, **kwargs: Any) -> dict[str, Any]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(self.respond)) as http:
            result = await overlays.pivot_points(make_ctx(AsyncClient("mock-key", http)), "INTU", **kwargs)
        assert isinstance(result, dict)
        return result


@pytest.fixture(autouse=True)
def _freeze_now(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base, "_now", lambda: dt.datetime(2027, 1, 2, tzinfo=dt.timezone.utc))


def test_monthly_fibonacci_uses_previous_completed_month_even_when_schwab_returns_current_ohlc() -> None:
    api = _MonthlyHistory()
    result = run(api.invoke(interval="1mo", method="fibonacci", end="2026-12-15", points=1))

    assert result["values"] == [
        {
            "timestamp": "2026-12-01T05:00:00+00:00",
            "pivot_month": "2026-12",
            "reference_month": "2026-11",
            "reference_start_month": "2026-11",
            "PP": 300.236667,
            "R1": 339.494807,
            "R2": 363.748527,
            "R3": 403.006667,
            "S1": 260.978527,
            "S2": 236.724807,
            "S3": 197.466667,
        }
    ]
    assert result["history"]["candle_policy"] == "completed_calendar_months"
    assert result["candles"] == result["history"]["usable_bars"] == 1
    assert int(api.requests[0]["startDate"]) == _epoch("2026-11-01T00:00:00-04:00")
    assert int(api.requests[0]["endDate"]) == _epoch("2026-11-30T23:59:59.999-05:00")


def test_monthly_pivots_roll_at_eastern_month_boundary_and_need_no_target_candle() -> None:
    api = _MonthlyHistory()
    api.candles.pop()  # No January candle yet, as on the New Year's Day market holiday.
    before = run(api.invoke(interval="1MO", end="2027-01-01T04:59:59Z", points=1))
    after = run(api.invoke(interval="1mo", end="2027-01-01T05:00:00Z", points=1))

    assert before["values"][0]["reference_month"] == "2026-11"
    assert after["values"][0]["reference_month"] == "2026-12"
    assert after["values"][0]["pivot_month"] == "2027-01"
    assert after["values"][0]["PP"] == pytest.approx((400 + 200 + 310) / 3)


def test_monthly_lookback_uses_consecutive_month_extremes_and_prior_close() -> None:
    api = _MonthlyHistory()
    result = run(api.invoke(interval="1mo", end="2026-12-24", start="2026-09-18", lookback=2, points=2))

    assert [row["pivot_month"] for row in result["values"]] == ["2026-11", "2026-12"]
    last = result["values"][-1]
    assert last["reference_start_month"] == "2026-10"
    assert last["PP"] == pytest.approx((366.47 + 263.70 + 270.54) / 3)
    assert result["candles"] == 3
    assert int(api.requests[0]["startDate"]) == _epoch("2026-09-01T00:00:00-04:00")


@pytest.mark.parametrize("lookback, missing", [(1, 2), (2, 1)])
def test_monthly_pivots_do_not_substitute_older_candles_for_missing_prior_months(lookback: int, missing: int) -> None:
    api = _MonthlyHistory()
    api.candles.pop(missing)
    with pytest.raises(ValueError, match=rf"require {lookback} consecutive completed"):
        run(api.invoke(interval="1mo", start="2026-09-01", end="2026-12-24", lookback=lookback, points=2))


def test_monthly_demark_uses_window_extremes_and_previous_month_open_and_close() -> None:
    api = _MonthlyHistory()
    api.candles[1].update(high=375, low=250)
    result = run(api.invoke(interval="1mo", method="demark", lookback=2, end="2026-12-24", points=1))
    row = result["values"][0]
    # November closes below its open, so DeMark doubles the low in X.
    weighted = 375 + 2 * 250 + 270.54
    assert row["reference_start_month"] == "2026-10"
    assert row["PP"] == pytest.approx(weighted / 4)
    assert row["R1"] == pytest.approx(weighted / 2 - 250)
    assert row["S1"] == pytest.approx(weighted / 2 - 375)


def test_monthly_schema_preserves_minute_alias_and_daily_thinkorswim_scope() -> None:
    assert base.normalize_interval("1M") == "1m"
    api = _MonthlyHistory()
    with pytest.raises(ValueError, match="requires interval='1d'"):
        run(api.invoke(interval="1mo", method="thinkorswim"))
    assert not api.requests
    server = MCPServer(name="monthly-pivots")
    overlays.register(server, allow_write=False)
    tool = next(tool for tool in run(server.list_tools()) if tool.name == "pivot_points")
    assert "1mo" in tool.input_schema["properties"]["interval"]["description"]
