"""Independent price and timing checks for Fibonacci levels."""

from __future__ import annotations

import datetime as dt
from typing import Any

import httpx
import pytest
from conftest import make_ctx, run
from mcp.server.mcpserver import MCPServer

from schwab_mcp.tools.technical import fibonacci, register


def test_manual_retracement_and_extensions_for_intu_down_swing() -> None:
    result = run(
        fibonacci.fibonacci_levels(
            make_ctx(object()),
            "intu",
            swing_high=483.16,
            swing_low=252.84,
            swing_high_at="2026-01-02",
            swing_low_at="2026-11-30T16:00:00-05:00",
            extension_ratios=[1.618, 1.272, 1.618],
        )
    )

    assert isinstance(result, dict)
    assert result["symbol"] == "INTU"
    assert result["direction"] == "down"
    assert result["selection"]["method"] == "manual"
    assert result["anchors"]["high"] == {
        "price": 483.16,
        "timestamp": "2026-01-02T00:00:00+00:00",
        "confirmed_at": None,
    }
    assert result["anchors"]["low"]["timestamp"] == "2026-11-30T21:00:00+00:00"
    assert [row["price"] for row in result["retracements"]] == [
        252.84,
        307.19552,
        340.82224,
        368.0,
        395.17776,
        433.87152,
        483.16,
    ]
    assert result["extensions"] == [{"ratio": 1.272, "price": 190.19296}, {"ratio": 1.618, "price": 110.50224}]


def test_manual_up_swing_defaults_and_optional_extensions() -> None:
    ctx = make_ctx(object())
    result = run(fibonacci.fibonacci_levels(ctx, "SPY", swing_high=150, swing_low=100))
    no_extensions = run(fibonacci.fibonacci_levels(ctx, "SPY", swing_high=150, swing_low=100, extension_ratios=[]))
    assert isinstance(result, dict) and isinstance(no_extensions, dict)
    assert result["direction"] == "up"
    assert result["retracements"][1] == {"ratio": 0.236, "price": 138.2}
    assert result["extensions"][0] == {"ratio": 1.272, "price": 163.6}
    assert no_extensions["extensions"] == []


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"swing_low": 10}, "require both"),
        ({"swing_low": 10, "swing_high": 10}, "swing_high > swing_low"),
        ({"swing_low": 10, "swing_high": float("nan")}, "must be finite"),
        ({"swing_low": 10, "swing_high": 15, "lookback": 20}, "only to automatic"),
        ({"swing_high_at": "2025-01-06", "lookback": 20}, "require both manual"),
        ({"swing_low": 10, "swing_high": 15, "swing_high_at": "bad"}, "ISO 8601"),
        ({"swing_low": 10, "swing_high": 15, "swing_high_at": "2025-01-06", "swing_low_at": "2025-01-06"}, "distinct"),
        (
            {
                "swing_low": 10,
                "swing_high": 15,
                "swing_high_at": "2025-01-06",
                "swing_low_at": "2025-01-07",
                "direction": "up",
            },
            "conflicts",
        ),
        ({"swing_low": 10, "swing_high": 15, "extension_ratios": [1]}, "greater than 1"),
        ({"swing_low": 10, "swing_high": 15, "extension_ratios": [float("inf")]}, "finite numbers"),
        ({"swing_low": 1, "swing_high": 1e308, "extension_ratios": [2]}, "numeric range"),
        ({"confirmation_bars": 0, "lookback": 20}, "confirmation_bars"),
        ({"confirmation_bars": 3, "lookback": 7}, "at least 8"),
        ({}, "require lookback"),
    ],
)
def test_invalid_fibonacci_requests_fail_without_a_market_data_call(arguments: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        run(fibonacci.fibonacci_levels(make_ctx(object()), "SPY", **arguments))


class _DailyHistory:
    def __init__(self) -> None:
        candles = [
            (6, 110, 102),
            (7, 105, 95),
            (8, 111, 101),
            (9, 120, 105),
            (10, 113, 104),
            (13, 108, 98),
            (14, 115, 101),
            (15, 130, 103),
        ]
        self.candles = [
            {
                "datetime": int(dt.datetime(2025, 1, day, 5, tzinfo=dt.timezone.utc).timestamp() * 1000),
                "high": high,
                "low": low,
            }
            for day, high, low in candles
        ]

    async def get_price_history_every_day(
        self, symbol: str, *, start_datetime: dt.datetime, end_datetime: dt.datetime
    ) -> httpx.Response:
        # Return all rows to verify local as-of and lookback filtering even when the provider ignores bounds.
        return httpx.Response(
            200,
            json={"symbol": symbol, "candles": self.candles},
            request=httpx.Request("GET", "https://api.schwabapi.com/marketdata/v1/pricehistory"),
        )


def test_automatic_swing_requires_the_confirmation_candle_to_close() -> None:
    ctx = make_ctx(_DailyHistory())
    with pytest.raises(ValueError, match="No confirmed swing"):
        run(fibonacci.fibonacci_levels(ctx, "SPY", lookback=8, confirmation_bars=1, end="2025-01-10T19:59:59-05:00"))
    result = run(
        fibonacci.fibonacci_levels(ctx, "SPY", lookback=8, confirmation_bars=1, end="2025-01-10T20:00:00-05:00")
    )

    assert isinstance(result, dict)
    assert result["direction"] == "up"
    assert result["anchors"] == {
        "low": {"price": 95.0, "timestamp": "2025-01-07T05:00:00+00:00", "confirmed_at": "2025-01-09T01:00:00+00:00"},
        "high": {"price": 120.0, "timestamp": "2025-01-09T05:00:00+00:00", "confirmed_at": "2025-01-11T01:00:00+00:00"},
    }
    assert result["available_at"] == result["as_of"] == "2025-01-11T01:00:00+00:00"
    assert result["history"]["usable_bars"] == 5
    assert result["history"]["warnings"]


def test_automatic_selection_filters_direction_and_lookback_and_ignores_unconfirmed_extreme() -> None:
    ctx = make_ctx(_DailyHistory())
    end = "2025-01-15T23:00:00-05:00"
    latest = run(fibonacci.fibonacci_levels(ctx, "SPY", lookback=8, confirmation_bars=1, end=end))
    latest_up = run(fibonacci.fibonacci_levels(ctx, "SPY", lookback=8, confirmation_bars=1, direction="up", end=end))

    assert isinstance(latest, dict) and isinstance(latest_up, dict)
    assert latest["selection"]["method"] == "latest_confirmed_swing"
    assert latest["direction"] == "down" and latest["anchors"]["low"]["price"] == 98
    assert latest_up["direction"] == "up" and latest_up["anchors"]["low"]["price"] == 95
    assert latest["anchors"]["high"]["price"] == latest_up["anchors"]["high"]["price"] == 120
    with pytest.raises(ValueError, match="No confirmed swing"):
        run(fibonacci.fibonacci_levels(ctx, "SPY", lookback=4, confirmation_bars=1, end=end))


def test_default_confirmation_requires_two_later_completed_candles() -> None:
    ctx = make_ctx(_DailyHistory())
    with pytest.raises(ValueError, match="No confirmed swing"):
        run(fibonacci.fibonacci_levels(ctx, "SPY", lookback=8, end="2025-01-15T19:59:59-05:00"))
    result = run(fibonacci.fibonacci_levels(ctx, "SPY", lookback=8, end="2025-01-15T20:00:00-05:00"))

    assert isinstance(result, dict)
    assert result["direction"] == "down"
    assert result["selection"]["confirmation_bars"] == 2
    assert result["anchors"]["low"]["timestamp"] == "2025-01-13T05:00:00+00:00"
    assert result["anchors"]["low"]["confirmed_at"] == "2025-01-16T01:00:00+00:00"


@pytest.mark.parametrize("high, low", [(120, 90), (111, 105), (120, 121)])
def test_automatic_selection_excludes_outside_bars_plateaus_and_invalid_prices(high: int, low: int) -> None:
    client = _DailyHistory()
    client.candles[3].update(high=high, low=low)
    with pytest.raises(ValueError, match="No confirmed swing"):
        run(
            fibonacci.fibonacci_levels(
                make_ctx(client),
                "SPY",
                lookback=8,
                confirmation_bars=1,
                end="2025-01-10T20:00:00-05:00",
            )
        )


def test_fibonacci_levels_registers_read_only_separately_from_pivot_points() -> None:
    server = MCPServer(name="fibonacci")
    register(server, allow_write=True)
    tools = {tool.name: tool for tool in run(server.list_tools())}

    assert "pivot_points" in tools
    tool = tools["fibonacci_levels"]
    assert tool.annotations is not None and tool.annotations.read_only_hint
    assert tool.input_schema["required"] == ["symbol"]
