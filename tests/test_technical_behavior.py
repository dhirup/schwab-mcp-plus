from __future__ import annotations

import datetime
import math
from typing import Any

import httpx
import pytest
from conftest import make_ctx, run

from schwab_mcp.tools.technical import moving_average, overlays, trend, volatility


def test_moving_average_normalizes_candles_and_returns_real_indicator_values() -> None:
    """Sort and coerce Schwab candles before real SMA/EMA calculation and output."""
    candles = [
        {
            "datetime": 1704326400000,
            "open": 9.25,
            "high": 15.25,
            "low": 9.0,
            "close": "15.00",
            "volume": 1300,
        },
        {
            "datetime": 1704067200000,
            "open": 9.5,
            "high": 10.5,
            "low": 9.0,
            "close": "10.00",
            "volume": 1000,
        },
        {
            "datetime": 1704499200000,
            "open": 14.0,
            "high": 20.5,
            "low": 13.75,
            "close": "20.00",
            "volume": 1500,
        },
        {
            "datetime": 1704240000000,
            "open": 11.75,
            "high": 12.0,
            "low": 8.75,
            "close": "9.00",
            "volume": 1200,
        },
        {
            "datetime": 1704153600000,
            "open": 10.25,
            "high": 12.5,
            "low": 10.0,
            "close": "12.00",
            "volume": 1100,
        },
        {
            "datetime": 1704412800000,
            "open": 15.25,
            "high": 16.0,
            "low": 13.5,
            "close": "14.00",
            "volume": 1400,
        },
    ]

    class PriceHistoryClient:
        """Fake only the external Schwab price-history endpoint."""

        def __init__(self) -> None:
            self.requests: list[tuple[str, datetime.datetime, datetime.datetime]] = []

        async def get_price_history_every_day(
            self,
            symbol: str,
            *,
            start_datetime: datetime.datetime,
            end_datetime: datetime.datetime,
        ) -> httpx.Response:
            self.requests.append((symbol, start_datetime, end_datetime))
            return httpx.Response(
                200,
                json={"symbol": symbol, "candles": candles},
                request=httpx.Request("GET", "https://api.schwabapi.com/marketdata/v1/pricehistory"),
            )

    client = PriceHistoryClient()
    ctx = make_ctx(client)
    start = "2024-01-01T00:00:00+00:00"
    end = "2024-01-06T00:00:00+00:00"

    result = run(
        moving_average.moving_average(
            ctx,
            "MSFT",
            length=3,
            start=start,
            end=end,
            points=10,
        )
    )

    assert isinstance(result, dict)
    assert result["symbol"] == "MSFT"
    assert result["interval"] == "1d"
    assert result["start"] == "2024-01-01T00:00:00+00:00"
    assert result["end"] == "2024-01-06T00:00:00+00:00"
    assert result["candles"] == 6
    assert result["length"] == 3

    # pandas-ta uses the initial three-close SMA to seed its EMA. The later
    # values below follow alpha=2/(3+1); the serializer rounds to six decimals.
    # Half a unit at that precision (0.5e-6) allows rounding only, with no
    # relative tolerance.
    expected = [
        ("2024-01-03T00:00:00+00:00", 31 / 3, 31 / 3),
        ("2024-01-04T00:00:00+00:00", 12, 38 / 3),
        ("2024-01-05T00:00:00+00:00", 38 / 3, 40 / 3),
        ("2024-01-06T00:00:00+00:00", 49 / 3, 50 / 3),
    ]
    values = result["values"]
    assert len(values) == 4  # The first two rows are SMA warm-up rows.
    assert [row["timestamp"] for row in values] == [row[0] for row in expected]
    assert all(set(row) == {"timestamp", "sma_3", "ema_3"} for row in values)

    for row, (_, sma, ema) in zip(values, expected, strict=True):
        assert row["sma_3"] == pytest.approx(sma, rel=0, abs=0.5e-6)
        assert row["ema_3"] == pytest.approx(ema, rel=0, abs=0.5e-6)

    limited = run(
        moving_average.moving_average(
            ctx,
            "MSFT",
            length=3,
            start=start,
            end=end,
            points=2,
        )
    )
    assert isinstance(limited, dict)
    assert limited["values"] == values[-2:]
    assert client.requests == [
        (
            "MSFT",
            datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc),
            datetime.datetime(2024, 1, 6, tzinfo=datetime.timezone.utc),
        ),
        (
            "MSFT",
            datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc),
            datetime.datetime(2024, 1, 6, tzinfo=datetime.timezone.utc),
        ),
    ]


def _candle(timestamp: str, close: float | str) -> dict[str, Any]:
    return {"datetime": int(datetime.datetime.fromisoformat(timestamp).timestamp() * 1000), "close": close}


class _RangeHistoryClient:
    def __init__(self, candles: list[dict[str, Any]], *, enforce_range: bool = True) -> None:
        self.candles = candles
        self.enforce_range = enforce_range
        self.requests: list[tuple[datetime.datetime, datetime.datetime]] = []

    async def _fetch(
        self, symbol: str, *, start_datetime: datetime.datetime, end_datetime: datetime.datetime
    ) -> httpx.Response:
        self.requests.append((start_datetime, end_datetime))
        start_ms, end_ms = start_datetime.timestamp() * 1000, end_datetime.timestamp() * 1000
        candles = [row for row in self.candles if not self.enforce_range or start_ms <= row["datetime"] <= end_ms]
        return httpx.Response(
            200,
            json={"symbol": symbol, "candles": candles},
            request=httpx.Request("GET", "https://api.schwabapi.com/marketdata/v1/pricehistory"),
        )

    get_price_history_every_day = _fetch
    get_price_history_every_minute = _fetch
    get_price_history_every_week = _fetch


@pytest.fixture
def adx_candles() -> list[dict[str, Any]]:
    candles = []
    for day, (high, low, close) in enumerate(
        [(11, 9, 10), (14, 12, 13), (13, 10, 11), (15, 12, 14), (14, 13, 13.5), (15, 12, 13)], start=1
    ):
        candle = _candle(f"2024-03-0{day}T00:00:00+00:00", close)
        candle.update(high=high, low=low)
        candles.append(candle)
    return candles


def test_simple_adx_averages_true_range_directional_movement_and_dx(adx_candles: list[dict[str, Any]]) -> None:
    ctx = make_ctx(_RangeHistoryClient(adx_candles))
    result = run(trend.adx(ctx, "SPY", length=2, start="2024-03-01", end="2024-03-06", average_type="simple"))

    # The two-bar DX values are 20, 0, 100, 0. On day four, the two
    # true ranges are 3 and 4, and the averaged directional moves are both 1.
    assert isinstance(result, dict)
    assert result["average_type"] == "simple"
    assert result["values"] == [
        {"timestamp": "2024-03-04T00:00:00+00:00", "ADX_2": 10.0, "DMP_2": 28.571429, "DMN_2": 28.571429},
        {"timestamp": "2024-03-05T00:00:00+00:00", "ADX_2": 50.0, "DMP_2": 40.0, "DMN_2": 0.0},
        {"timestamp": "2024-03-06T00:00:00+00:00", "ADX_2": 50.0, "DMP_2": 0.0, "DMN_2": 0.0},
    ]


def test_wilders_adx_remains_the_default(adx_candles: list[dict[str, Any]]) -> None:
    ctx = make_ctx(_RangeHistoryClient(adx_candles))
    default = run(trend.adx(ctx, "SPY", length=2, start="2024-03-01", end="2024-03-04", points=1))
    explicit = run(
        trend.adx(ctx, "SPY", length=2, start="2024-03-01", end="2024-03-04", points=1, average_type="wilders")
    )

    # Wilder's running totals on day four are 6.5 for true range and
    # 2.75 and 1.0 for the directional moves. The first two DX values seed ADX.
    assert default == explicit
    assert isinstance(default, dict)
    assert default["average_type"] == "wilders"
    assert default["values"] == [
        {"timestamp": "2024-03-04T00:00:00+00:00", "ADX_2": 30.47619, "DMP_2": 42.307692, "DMN_2": 15.384615}
    ]


@pytest.mark.parametrize("half_range", [0, 1])
def test_simple_adx_returns_zero_without_directional_movement(half_range: int) -> None:
    candles = [_candle(f"2024-03-{day}T05:00:00+00:00", 100) for day in range(11, 15)]
    for candle in candles:
        candle.update(high=100 + half_range, low=100 - half_range)

    result = run(
        trend.adx(
            make_ctx(_RangeHistoryClient(candles)), "SPY", length=2, points=1, end="2024-03-15", average_type="simple"
        )
    )

    assert isinstance(result, dict)
    assert result["values"] == [{"timestamp": "2024-03-14T05:00:00+00:00", "ADX_2": 0.0, "DMP_2": 0.0, "DMN_2": 0.0}]
    assert result["history"]["target_bars"] == 4


def test_simple_adx_rejects_history_shorter_than_warmup(adx_candles: list[dict[str, Any]]) -> None:
    ctx = make_ctx(_RangeHistoryClient(adx_candles))
    with pytest.raises(ValueError, match="found 3 usable candles, need at least 4"):
        run(trend.adx(ctx, "SPY", length=2, start="2024-03-01", end="2024-03-03", average_type="simple"))


def test_adx_rejects_unsupported_average_type() -> None:
    client = _RangeHistoryClient([])
    with pytest.raises(ValueError, match="average_type must be 'wilders' or 'simple'"):
        run(trend.adx(make_ctx(client), "SPY", average_type="exponential"))
    assert not client.requests


def test_rolling_vwap_keeps_empty_candle_positions_through_the_fetcher() -> None:
    candles = []
    for day, price in enumerate((10, 20, None, 40, 50), start=11):
        timestamp = f"2024-03-{day}T00:00:00+00:00"
        row = _candle(timestamp, price if price is not None else 0)
        if price is None:
            del row["close"]
        else:
            row.update(high=price, low=price, volume=1)
        candles.append(row)
    result = run(
        overlays.vwap(
            make_ctx(_RangeHistoryClient(candles)), "MSFT", length=2, points=5, end="2024-03-16T01:00:00+00:00"
        )
    )

    assert isinstance(result, dict)
    assert result["candles"] == 5
    assert result["history"]["usable_bars"] == 4
    assert [row["vwap"] for row in result["values"]] == [15, 45]


def test_moving_average_widens_daily_history_for_requested_points() -> None:
    # A sparse equity with missing Wednesdays and no July 4 trading.
    first = datetime.date(2025, 3, 1)
    dates = [first + datetime.timedelta(days=offset) for offset in range(129)]
    candles = [
        _candle(f"{date}T00:00:00+00:00", 100 + offset)
        for offset, date in enumerate(dates)
        if date.weekday() in (0, 1, 3, 4) and date != datetime.date(2025, 7, 4)
    ]
    client = _RangeHistoryClient(candles)
    result = run(
        moving_average.moving_average(make_ctx(client), "MSFT", length=5, points=30, end="2025-07-08T01:00:00+00:00")
    )

    assert isinstance(result, dict)
    assert len(client.requests) == 2
    assert client.requests[1][0] < client.requests[0][0]
    assert client.requests[1][1] == client.requests[0][1]
    assert result["history"]["minimum_bars"] == 5
    assert result["history"]["target_bars"] == 59
    assert result["history"]["usable_bars"] >= 59
    assert result["history"]["returned_points"] == result["history"]["requested_points"] == 30
    assert "warnings" not in result["history"]
    assert result["values"][-1]["sma_5"] == pytest.approx(sum(row["close"] for row in candles[-5:]) / 5, abs=1e-6)


def test_historical_volatility_automatically_fetches_daily_reference_history() -> None:
    first = datetime.date(2024, 1, 1)
    dates = [first + datetime.timedelta(days=offset) for offset in range(425)]
    candles = [
        _candle(f"{date}T00:00:00+00:00", 100 + offset / 10 + math.sin(offset))
        for offset, date in enumerate(dates)
        if date.weekday() < 5
    ]
    client = _RangeHistoryClient(candles)
    result = run(volatility.historical_volatility(make_ctx(client), "MSFT", end="2025-03-01T02:00:00+00:00"))

    assert isinstance(result, dict)
    assert result["period"] == 20
    assert result["history"]["minimum_bars"] == 21
    assert result["history"]["target_bars"] == 272
    reference = result["percentile_reference"]
    assert reference["lookback"] == reference["observations"] == 252
    assert reference["end"] == "2025-02-28T00:00:00+00:00"
    assert "warning" not in reference


def test_moving_average_widens_intraday_history_across_market_closures() -> None:
    candles = [_candle(f"2025-07-02T15:{minute:02d}:00+00:00", 70 + minute) for minute in range(20)]
    candles += [
        _candle("2025-07-03T15:00:00+00:00", 90),
        _candle("2025-07-07T14:00:00+00:00", 100),
        _candle("2025-07-07T14:01:00+00:00", "inf"),
        _candle("2025-07-07T14:03:00+00:00", 500),
        _candle("2025-07-07T14:02:00+00:00", 102),
        _candle("2025-07-07T14:03:00+00:00", 104),
        _candle("2025-07-07T14:04:00+00:00", 1000),  # still forming at end
    ]
    client = _RangeHistoryClient(candles)
    result = run(
        moving_average.moving_average(
            make_ctx(client), "MSFT", interval="1m", length=2, points=3, end="2025-07-07T14:04:30+00:00"
        )
    )

    assert isinstance(result, dict)
    assert len(client.requests) == 2
    assert result["history"]["candle_policy"] == "completed_only"
    assert result["history"]["usable_bars"] == 24
    assert result["values"][-1]["timestamp"] == "2025-07-07T14:03:00+00:00"
    assert result["values"][-1]["sma_2"] == 103


def test_explicit_indicator_range_stays_fixed_and_reports_short_history() -> None:
    candles = [_candle(f"2025-07-0{day}T00:00:00+00:00", 100 + day) for day in range(1, 6)]
    client = _RangeHistoryClient(candles, enforce_range=False)
    start = "2025-07-02T00:00:00+00:00"
    end = "2025-07-03T00:00:00+00:00"
    result = run(moving_average.moving_average(make_ctx(client), "MSFT", length=2, points=4, start=start, end=end))

    assert isinstance(result, dict)
    assert client.requests == [(datetime.datetime.fromisoformat(start), datetime.datetime.fromisoformat(end))]
    assert result["candles"] == 2
    assert result["values"] == [{"timestamp": end, "sma_2": 102.5, "ema_2": 102.5}]
    assert result["history"]["returned_points"] == 1
    assert result["history"]["warnings"]


@pytest.mark.parametrize(
    "price_source, average_type, range_average_type, multiplier, expected",
    [
        ("hl2", "sma", "sma", 1.5, (12.5, 17.75, 7.25)),
        ("hl2", "wma", "wilders", 2.0, (12.833333, 20.333333, 5.333333)),
        ("close", "ema", "ema", 1.5, (13.055556, 18.805556, 7.305556)),
    ],
)
def test_keltner_channels_independently_average_price_and_true_range(
    adx_candles: list[dict[str, Any]],
    price_source: Any,
    average_type: Any,
    range_average_type: Any,
    multiplier: float,
    expected: tuple[float, float, float],
) -> None:
    ctx = make_ctx(_RangeHistoryClient(adx_candles))
    result = run(
        overlays.keltner_channels(
            ctx,
            "SPY",
            length=2,
            multiplier=multiplier,
            price_source=price_source,
            average_type=average_type,
            true_range_average_type=range_average_type,
            start="2024-03-01",
            end="2024-03-04",
            points=1,
        )
    )
    # The three true ranges after the initial candle are 4, 3, and 4.
    # The last two HL2 values are 11.5 and 13.5. Closing prices are 10, 13, 11, 14.
    assert isinstance(result, dict)
    assert result["values"] == [
        {
            "timestamp": "2024-03-04T00:00:00+00:00",
            "middle": expected[0],
            "upper": expected[1],
            "lower": expected[2],
        }
    ]
    assert result["history"]["returned_points"] == 1
    assert result["history"]["minimum_bars"] == 3
    assert result["true_range_average_type"] == range_average_type


@pytest.mark.parametrize("half_range", [0, 1])
def test_keltner_channels_default_warmup_and_band_width(half_range: int) -> None:
    candles = []
    for minute in range(21):
        candle = _candle(f"2025-07-07T14:{minute:02d}:00+00:00", 100)
        candle.update(high=100 + half_range, low=100 - half_range)
        candles.append(candle)
    result = run(
        overlays.keltner_channels(
            make_ctx(_RangeHistoryClient(candles)), "SPY", interval="1m", end="2025-07-07T15:00:00+00:00"
        )
    )

    assert isinstance(result, dict)
    assert result["length"] == 20 and result["multiplier"] == 2.0
    assert result["average_type"] == "ema" and result["true_range_average_type"] == "wilders"
    assert result["values"] == [
        {
            "timestamp": "2025-07-07T14:20:00+00:00",
            "middle": 100,
            "upper": 100 + 4 * half_range,
            "lower": 100 - 4 * half_range,
        }
    ]
    assert result["history"]["fetch_attempts"] == 2
    assert result["history"]["warnings"]


def test_keltner_channels_supports_one_bar_with_ohlc4(adx_candles: list[dict[str, Any]]) -> None:
    for candle in adx_candles:
        candle["open"] = 13
    result = run(
        overlays.keltner_channels(
            make_ctx(_RangeHistoryClient(adx_candles)),
            "SPY",
            length=1,
            multiplier=1.5,
            price_source="ohlc4",
            average_type="ema",
            true_range_average_type="wma",
            start="2024-03-03",
            end="2024-03-04",
            points=1,
        )
    )
    assert isinstance(result, dict)
    assert result["values"] == [{"timestamp": "2024-03-04T00:00:00+00:00", "middle": 13.5, "upper": 19.5, "lower": 7.5}]


@pytest.mark.parametrize("method, r3, s3", [("thinkorswim", 747.39, 730.59), ("standard", 745.91, 733.31)])
def test_daily_pivots_use_prior_session_across_holiday_weekend(method: str, r3: float, s3: float) -> None:
    prior = _candle("2026-12-24T05:00:00+00:00", 740.23)
    prior.update(high=740.47, low=736.27)
    next_session = "2026-12-28T05:00:00+00:00"
    active = _candle(next_session, 738.00)
    active.update(high=739.00, low=737.00)
    client = _RangeHistoryClient([prior, active])

    result = run(
        overlays.pivot_points(
            make_ctx(client),
            "SPY",
            method=method,
            start="2026-12-24T00:00:00+00:00",
            end="2026-12-28T18:00:00+00:00",
            points=1,
        )
    )

    assert isinstance(result, dict)
    assert result["method"] == method
    assert result["values"] == [
        {
            "timestamp": next_session,
            "PP": 738.99,
            "R1": 741.71,
            "S1": 737.51,
            "R2": 743.19,
            "S2": 734.79,
            "R3": r3,
            "S3": s3,
        }
    ]


@pytest.mark.parametrize("empty", [True, False])
def test_indicator_stops_when_widening_adds_no_usable_bars(empty: bool) -> None:
    candles = [] if empty else [_candle(f"2025-07-0{day}T00:00:00+00:00", 100 + day) for day in (2, 3)]
    client = _RangeHistoryClient(candles)
    request = moving_average.moving_average(
        make_ctx(client), "MSFT", length=2, points=5, end="2025-07-05T01:00:00+00:00"
    )

    if empty:
        with pytest.raises(ValueError, match="found 0 usable candles, need at least 2"):
            run(request)
    else:
        result = run(request)
        assert isinstance(result, dict)
        assert result["history"]["warnings"]
        assert result["history"]["returned_points"] == 1
    assert len(client.requests) == 2


def test_large_intraday_window_respects_the_automatic_history_cap() -> None:
    client = _RangeHistoryClient([])

    with pytest.raises(ValueError, match="found 0 usable candles, need at least 1000000000"):
        run(moving_average.moving_average(make_ctx(client), "MSFT", interval="1m", length=10**9))

    assert len(client.requests) == 1
    start, end = client.requests[0]
    assert end - start == datetime.timedelta(days=30)


def test_improving_but_sparse_intraday_history_stops_after_four_requests() -> None:
    candles = [
        _candle(f"2025-{date}T14:00:00+00:00", close)
        for date, close in [("07-07", 104), ("07-01", 103), ("06-25", 102), ("06-12", 101)]
    ]
    client = _RangeHistoryClient(candles)
    result = run(
        moving_average.moving_average(
            make_ctx(client), "MSFT", interval="1m", length=2, end="2025-07-08T15:00:00+00:00"
        )
    )

    assert isinstance(result, dict)
    assert [end - start for start, end in client.requests] == [datetime.timedelta(days=n) for n in (4, 8, 16, 30)]
    assert result["history"]["usable_bars"] == 4
    assert result["history"]["warnings"]


@pytest.mark.parametrize(
    ("interval", "dates", "end", "last"),
    [
        ("1d", ("07-02", "07-03", "07-07"), "07-07T18:00:00", "07-03"),
        ("1w", ("06-23", "06-30", "07-07"), "07-11T18:00:00", "06-30"),
    ],
)
def test_automatic_lookback_omits_forming_daily_and_weekly_candles(
    interval: str, dates: tuple[str, ...], end: str, last: str
) -> None:
    client = _RangeHistoryClient(
        [_candle(f"2025-{date}T00:00:00+00:00", 100 + offset) for offset, date in enumerate(dates)]
    )
    result = run(
        moving_average.moving_average(
            make_ctx(client), "MSFT", interval=interval, length=2, points=1, end=f"2025-{end}+00:00"
        )
    )

    assert isinstance(result, dict)
    assert result["values"][-1]["timestamp"] == f"2025-{last}T00:00:00+00:00"


@pytest.mark.parametrize("points", [0, -1])
def test_indicator_rejects_nonpositive_points_before_fetching(points: int) -> None:
    client = _RangeHistoryClient([])
    with pytest.raises(ValueError, match="points must be a positive integer"):
        run(moving_average.moving_average(make_ctx(client), "MSFT", points=points))
    assert not client.requests


@pytest.mark.parametrize("indicator", ["ema", "macd"])
def test_recursive_indicators_converge_against_longer_history(indicator: str) -> None:
    first = datetime.date(2024, 10, 1)
    dates = [first + datetime.timedelta(days=offset) for offset in range(280)]
    candles = [
        _candle(f"{date}T00:00:00+00:00", 100 + offset / 10 + 3 * math.sin(offset / 5))
        for offset, date in enumerate(dates)
        if date.weekday() < 5
    ]
    end = "2025-07-08T01:00:00+00:00"
    start = "2024-10-01T00:00:00+00:00"
    ctx = make_ctx(_RangeHistoryClient(candles))
    if indicator == "ema":
        short = run(moving_average.moving_average(ctx, "MSFT", length=8, end=end))
        reference = run(moving_average.moving_average(ctx, "MSFT", length=8, start=start, end=end))
        columns = ("ema_8",)
    else:
        short = run(trend.macd(ctx, "MSFT", fast_length=4, slow_length=8, signal_length=12, end=end))
        reference = run(trend.macd(ctx, "MSFT", fast_length=4, slow_length=8, signal_length=12, start=start, end=end))
        columns = ("MACD_4_8_12", "MACDs_4_8_12", "MACDh_4_8_12")

    assert isinstance(short, dict) and isinstance(reference, dict)
    assert short["history"]["usable_bars"] < reference["history"]["usable_bars"]
    assert "warnings" not in short["history"]
    # Compare the same SMA-seeded implementation with substantially more history.
    for row, expected in zip(short["values"], reference["values"], strict=True):
        assert row["timestamp"] == expected["timestamp"]
        for column in columns:
            assert row[column] == pytest.approx(expected[column], rel=0, abs=5e-5)


def test_atr_automatic_warmup_converges_against_longer_history() -> None:
    first = datetime.date(2024, 10, 1)
    dates = [first + datetime.timedelta(days=offset) for offset in range(280)]
    sessions = [date for date in dates if date.weekday() < 5]
    candles = []
    for day, session in enumerate(sessions):
        half_range = 5 if day < len(sessions) - 100 else 1
        candle = _candle(f"{session}T05:00:00+00:00", 100)
        candle.update(high=100 + half_range, low=100 - half_range)
        candles.append(candle)
    client = _RangeHistoryClient(candles)
    ctx = make_ctx(client)
    end = f"{sessions[-1] + datetime.timedelta(days=1)}T05:00:00+00:00"
    short = run(trend.atr(ctx, "SPY", end=end, points=1))
    long = run(trend.atr(ctx, "SPY", start=f"{first}T05:00:00+00:00", end=end, points=1))

    assert isinstance(short, dict) and isinstance(long, dict)
    # The full history seeds at 10 and then decays toward 2 for 100 bars.
    # The automatic window lies entirely in the low-range regime and seeds at 2.
    timestamp = f"{sessions[-1]}T05:00:00+00:00"
    expected = round(2 + 8 * (13 / 14) ** 100, 6)
    assert short["values"] == [{"timestamp": timestamp, "atr_14": 2.0}]
    assert long["values"] == [{"timestamp": timestamp, "atr_14": expected}]
    assert 0 < expected - 2.0 < 0.005
    assert 90 <= short["candles"] < 100
    assert long["candles"] == len(sessions)
    assert "warnings" not in short["history"]
    assert len(client.requests) == 2


def test_atr_reports_usable_value_when_intraday_provider_cannot_fill_warmup() -> None:
    candles = [_candle(f"2025-07-07T14:{minute:02d}:00+00:00", 100) for minute in range(15)]
    for candle in candles:
        candle.update(high=101, low=99)
    client = _RangeHistoryClient(candles)

    result = run(trend.atr(make_ctx(client), "SPY", interval="1m", end="2025-07-07T15:00:00+00:00", points=1))

    assert isinstance(result, dict)
    assert result["values"] == [{"timestamp": "2025-07-07T14:14:00+00:00", "atr_14": 2.0}]
    assert result["history"]["warnings"] == ["Warm-up and output history target not met: 15 of 90 usable candles."]
    assert [end - start for start, end in client.requests] == [datetime.timedelta(days=days) for days in (4, 8)]
