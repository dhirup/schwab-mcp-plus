import datetime
import logging
import math
from types import SimpleNamespace
from typing import Any, cast

import pandas as pd
import pytest
from conftest import run
from mcp.server.mcpserver import MCPServer
from schwab.client import AsyncClient

from schwab_mcp.context import SchwabContext
from schwab_mcp.tools.technical import (
    base,
    momentum,
    moving_average,
    overlays,
    trend,
    volatility,
)
from schwab_mcp.tools.technical._sessions import session_windows


def run_tool(coro) -> dict[str, Any]:
    result = run(coro)
    assert isinstance(result, dict)
    return cast(dict[str, Any], result)


def _patch_price_frame(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    frame: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    """Patch a technical module to return the supplied price frame."""

    async def fake_fetch(
        ctx: SchwabContext,
        symbol: str,
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Return the test price frame and its metadata."""
        return frame, metadata

    monkeypatch.setattr(module, "fetch_price_frame", fake_fetch)


def _patch_empty_price_frame(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    *,
    end: str,
) -> None:
    """Patch a technical module to return an empty price frame."""

    async def fake_fetch(
        ctx: SchwabContext,
        symbol: str,
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Return empty price data with standard test metadata."""
        metadata = {
            "symbol": symbol,
            "interval": "1d",
            "start": None,
            "end": end,
            "bars_requested": None,
            "empty": True,
            "candles_returned": 0,
        }
        return pd.DataFrame(), metadata

    monkeypatch.setattr(module, "fetch_price_frame", fake_fetch)


def _patch_moving_average(
    monkeypatch: pytest.MonkeyPatch,
    frame: pd.DataFrame,
    metadata: dict[str, Any],
    *,
    min_periods: int = 1,
    expected_context: SchwabContext | None = None,
) -> None:
    """Patch moving-average data fetching and SMA/EMA calculations."""

    async def fake_fetch(
        ctx: SchwabContext,
        symbol: str,
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Return moving-average test data and validate the first call."""
        assert kwargs["bars"] >= 0
        if expected_context is not None:
            assert ctx is expected_context
            assert symbol == "HOOD"
            assert kwargs["interval"] == "1d"
        return frame, metadata

    def fake_sma(series: pd.Series, *, length: int) -> pd.Series:
        """Calculate the test simple moving average."""
        return cast(pd.Series, series.rolling(length, min_periods=min_periods).mean())

    def fake_ema(series: pd.Series, *, length: int) -> pd.Series:
        """Calculate the test exponential moving average."""
        return cast(pd.Series, series.ewm(span=length, adjust=False).mean())

    monkeypatch.setattr(base, "fetch_price_frame", fake_fetch)
    monkeypatch.setattr(
        moving_average,
        "pandas_ta",
        SimpleNamespace(sma=fake_sma, ema=fake_ema),
    )


def _patch_atr(monkeypatch: pytest.MonkeyPatch, frame: pd.DataFrame, metadata: dict[str, Any]) -> None:
    """Patch ATR data fetching and calculation for indicator tests."""

    _patch_price_frame(monkeypatch, base, frame, metadata)

    def fake_atr(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        *,
        length: int,
    ) -> pd.Series:
        """Return deterministic ATR values for the supplied index."""
        return pd.Series([1.0 + idx for idx in range(len(close))], index=close.index)

    monkeypatch.setattr(
        trend,
        "pandas_ta",
        SimpleNamespace(
            atr=fake_atr,
            adx=lambda *args, **kwargs: None,
            macd=lambda *args, **kwargs: None,
        ),
    )


@pytest.fixture
def dummy_ctx() -> SchwabContext:
    ctx = SimpleNamespace()
    ctx.options = SimpleNamespace(get_option_chain=object())
    return cast(SchwabContext, ctx)


@pytest.fixture
def price_data():
    index = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC")
    frame = pd.DataFrame({"close": [10, 11, 12, 13, 14, 15]}, index=index)
    start_dt = cast(pd.Timestamp, index[0])
    end_dt = cast(pd.Timestamp, index[-1])
    metadata = {
        "symbol": "HOOD",
        "interval": "1d",
        "start": start_dt.to_pydatetime().isoformat(),
        "end": end_dt.to_pydatetime().isoformat(),
        "bars_requested": None,
        "empty": False,
        "candles_returned": len(frame),
    }
    return frame, metadata


@pytest.fixture
def ohlcv_data():
    index = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [10, 10.5, 11, 12, 13, 14],
            "high": [11, 11.5, 12, 13, 14, 15],
            "low": [9, 9.5, 10, 11, 12, 13],
            "close": [10, 11, 12, 13, 14, 15],
            "volume": [100, 120, 140, 160, 180, 200],
        },
        index=index,
    )
    start_dt = cast(pd.Timestamp, index[0])
    end_dt = cast(pd.Timestamp, index[-1])
    metadata = {
        "symbol": "HOOD",
        "interval": "1d",
        "start": start_dt.to_pydatetime().isoformat(),
        "end": end_dt.to_pydatetime().isoformat(),
        "bars_requested": None,
        "empty": False,
        "candles_returned": len(frame),
    }
    return frame, metadata


def test_moving_average_returns_sma_and_ema(monkeypatch, dummy_ctx, price_data):
    """Return both simple and exponential moving-average values."""
    frame, metadata = price_data
    _patch_moving_average(monkeypatch, frame, metadata, expected_context=dummy_ctx)

    result = run_tool(moving_average.moving_average(dummy_ctx, "HOOD", length=3, points=2))

    assert result["symbol"] == "HOOD"
    assert result["interval"] == "1d"
    assert result["candles"] == len(frame)
    assert result["length"] == 3

    values = result["values"]
    assert len(values) == 2
    expected_sma = frame["close"].rolling(3, min_periods=1).mean().tail(2).to_numpy()
    expected_ema = frame["close"].ewm(span=3, adjust=False).mean().tail(2).to_numpy()
    for row, sma_value, ema_value in zip(values, expected_sma, expected_ema):
        assert row["timestamp"].endswith("+00:00")
        assert row["sma_3"] == pytest.approx(float(sma_value))
        assert row["ema_3"] == pytest.approx(float(ema_value))


def test_moving_average_drops_rows_missing_either_series(monkeypatch, dummy_ctx, price_data):
    """Drop rows where either moving-average series is unavailable."""
    frame, metadata = price_data
    _patch_moving_average(monkeypatch, frame, metadata, min_periods=3)

    result = run_tool(moving_average.moving_average(dummy_ctx, "HOOD", length=3, points=10))

    values = result["values"]
    assert len(values) == len(frame) - 2  # first two rows lack sma_3
    for row in values:
        assert "sma_3" in row
        assert "ema_3" in row


def test_moving_average_defaults_to_default_points(monkeypatch, dummy_ctx, price_data):
    """Use the default point limit without reducing indicator coverage."""
    frame, metadata = price_data
    _patch_moving_average(monkeypatch, frame, metadata)

    result = run_tool(moving_average.moving_average(dummy_ctx, "HOOD", length=5))

    values = result["values"]
    assert len(values) == base.DEFAULT_POINTS
    last_sma = frame["close"].rolling(5, min_periods=1).mean().iloc[-1]
    last_ema = frame["close"].ewm(span=5, adjust=False).mean().iloc[-1]
    assert values[-1]["sma_5"] == pytest.approx(float(last_sma))
    assert values[-1]["ema_5"] == pytest.approx(float(last_ema))


def test_rsi_returns_expected_values(monkeypatch, dummy_ctx, price_data):
    frame, metadata = price_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    def fake_rsi(series, *, length):
        return pd.Series(
            [40.0 + idx for idx in range(len(series))],
            index=series.index,
        )

    monkeypatch.setattr(base, "fetch_price_frame", fake_fetch)
    monkeypatch.setattr(
        momentum,
        "pandas_ta",
        SimpleNamespace(rsi=fake_rsi),
    )

    result = run_tool(momentum.rsi(dummy_ctx, "HOOD", length=5, points=3))

    values = result["values"]
    assert len(values) == 3
    assert values[-1]["rsi_5"] == pytest.approx(40.0 + len(frame) - 1)


def test_rsi_rejects_short_length(dummy_ctx):
    with pytest.raises(ValueError):
        run(momentum.rsi(dummy_ctx, "HOOD", length=1))


def test_stoch_returns_expected_values(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    def fake_stoch(high, low, close, *, k, d, smooth_k):
        values = pd.DataFrame(
            {
                "STOCHk": pd.Series([40.0, 50.0, 60.0, 70.0, 80.0, 90.0], index=close.index),
                "STOCHd": pd.Series([35.0, 45.0, 55.0, 65.0, 75.0, 85.0], index=close.index),
            }
        )
        return values

    monkeypatch.setattr(base, "fetch_price_frame", fake_fetch)
    monkeypatch.setattr(
        momentum,
        "pandas_ta",
        SimpleNamespace(
            stoch=fake_stoch,
            rsi=momentum.pandas_ta.rsi if hasattr(momentum.pandas_ta, "rsi") else fake_stoch,
        ),
    )

    result = run_tool(momentum.stoch(dummy_ctx, "HOOD", k_length=5, d_length=3, smooth_k=3, points=3))

    values = result["values"]
    assert len(values) == 3
    for row in values:
        assert set(row.keys()) == {"timestamp", "STOCHk", "STOCHd"}


def test_vwap_returns_series(monkeypatch, dummy_ctx, ohlcv_data):
    """Return VWAP values for the requested number of points."""
    frame, metadata = ohlcv_data
    _patch_price_frame(monkeypatch, overlays, frame, metadata)

    result = run_tool(overlays.vwap(dummy_ctx, "HOOD", length=5, points=2))

    values = result["values"]
    assert len(values) == 2
    recent = frame.tail(5)
    typical = (recent["high"] + recent["low"] + recent["close"]) / 3
    assert values[-1]["vwap"] == pytest.approx((typical * recent["volume"]).sum() / recent["volume"].sum())
    assert result["mode"] == "rolling"
    assert result["price_basis"] == "hlc3"


def test_vwap_requires_positive_volume(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data
    frame = frame.copy()
    frame["volume"] = 0

    _patch_price_frame(monkeypatch, overlays, frame, metadata)
    with pytest.raises(ValueError, match="no positive volume"):
        run(overlays.vwap(dummy_ctx, "HOOD", length=5))


def _vwap_frame(
    times: list[str], prices: list[float], volumes: list[float], interval: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = pd.DataFrame(
        {"high": prices, "low": prices, "close": prices, "volume": volumes}, index=pd.to_datetime(times, utc=True)
    )
    return frame, {"symbol": "HOOD", "interval": interval, "start": None, "end": None, "candles_returned": len(frame)}


def test_vwap_length_counts_zero_volume_bars_in_rolling_windows(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext
) -> None:
    frame, metadata = _vwap_frame([f"2024-03-{day:02d}" for day in range(11, 15)], [10, 20, 30, 40], [1, 0, 3, 2], "1d")
    _patch_price_frame(monkeypatch, overlays, frame, metadata)

    two = run_tool(overlays.vwap(dummy_ctx, "HOOD", length=2, points=5))
    three = run_tool(overlays.vwap(dummy_ctx, "HOOD", length=3, points=5))

    assert [row["vwap"] for row in two["values"]] == [10, 30, 34]
    assert [row["vwap"] for row in three["values"]] == [25, 34]
    assert three["values"][0]["timestamp"] == "2024-03-13T00:00:00+00:00"


def test_vwap_incomplete_or_zero_weight_windows_are_omitted(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext
) -> None:
    frame, metadata = _vwap_frame(
        [f"2024-03-{day:02d}" for day in range(11, 17)],
        [10, 20, 30, float("nan"), 50, 60],
        [0, 0, 1, float("nan"), 1, 1],
        "1d",
    )
    _patch_price_frame(monkeypatch, overlays, frame, metadata)
    result = run_tool(overlays.vwap(dummy_ctx, "HOOD", length=2, points=5))

    assert [row["vwap"] for row in result["values"]] == [30, 55]
    assert result["history"]["returned_points"] == 2
    assert result["history"]["warnings"]


def test_session_vwap_resets_at_eastern_open_across_daylight_saving(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext
) -> None:
    frame, metadata = _vwap_frame(
        [
            "2024-03-08T14:30:00Z",
            "2024-03-08T14:35:00Z",
            "2024-03-08T21:00:00Z",
            "2024-03-11T13:25:00Z",
            "2024-03-11T13:30:00Z",
            "2024-03-11T13:35:00Z",
        ],
        [10, 30, 1000, 1000, 50, 70],
        [1, 3, 9, 9, 1, 3],
        "5m",
    )

    async def fake_fetch(ctx: SchwabContext, symbol: str, **kwargs: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
        assert kwargs["extended_hours"] is False
        assert kwargs["bars"] == 78 + 4 - 1
        windows = session_windows(
            datetime.datetime.fromisoformat("2024-03-08T14:30:00+00:00"),
            datetime.datetime.fromisoformat("2024-03-11T13:35:00+00:00"),
            datetime.timedelta(minutes=5),
        )
        return frame.iloc[[0, 1, 4, 5]], {**metadata, "session_windows": windows}

    monkeypatch.setattr(overlays, "fetch_price_frame", fake_fetch)
    result = run_tool(overlays.vwap(dummy_ctx, "HOOD", interval="5m", points=4))

    assert [row["vwap"] for row in result["values"]] == [10, 25, 50, 65]
    assert all(row["complete_from_open"] for row in result["values"])
    assert result["mode"] == "session"
    assert result["anchor"] == "session_open"
    assert result["session_timezone"] == "America/New_York"
    assert result["session"] == "us_equity_regular"
    assert result["values"][-2]["timestamp"] == "2024-03-11T13:30:00+00:00"


def test_session_vwap_reports_missing_open_and_gaps(monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext) -> None:
    frame, metadata = _vwap_frame(
        ["2024-03-11T13:30:00Z", "2024-03-11T13:40:00Z", "2024-03-12T13:35:00Z"],
        [10, 30, 50],
        [1, 3, 2],
        "5m",
    )
    metadata["session_windows"] = session_windows(
        datetime.datetime.fromisoformat("2024-03-11T13:30:00+00:00"),
        datetime.datetime.fromisoformat("2024-03-12T13:35:00+00:00"),
        datetime.timedelta(minutes=5),
    )
    _patch_price_frame(monkeypatch, overlays, frame, metadata)
    result = run_tool(overlays.vwap(dummy_ctx, "HOOD", interval="5m"))

    assert [row["vwap"] for row in result["values"]] == [10, 25, 50]
    assert [row["complete_from_open"] for row in result["values"]] == [True, False, False]
    assert any("partial values" in warning for warning in result["history"]["warnings"])


def test_pivot_points_returns_levels(monkeypatch, dummy_ctx, ohlcv_data):
    """Return standard pivot levels for the requested number of points."""
    # pandas_ta_classic has no pivot_points implementation (confirmed empty on
    # 0.3.59), so this indicator is computed directly rather than delegated —
    # no pandas_ta monkeypatch needed here, unlike the other overlay tools.
    frame, metadata = ohlcv_data

    _patch_price_frame(monkeypatch, base, frame, metadata)

    result = run_tool(overlays.pivot_points(dummy_ctx, "HOOD", method="standard", lookback=1, points=2))

    values = result["values"]
    assert len(values) == 2
    assert {"timestamp", "PP", "R1", "S1", "R2", "S2", "R3", "S3"}.issubset(values[-1].keys())

    high = frame["high"].shift(1)
    low = frame["low"].shift(1)
    close = frame["close"].shift(1)
    expected_pp = ((high + low + close) / 3).dropna().tail(2).to_numpy()
    for row, expected in zip(values, expected_pp):
        assert row["PP"] == pytest.approx(float(expected))


def test_pivot_points_rejects_unknown_method(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    monkeypatch.setattr(base, "fetch_price_frame", fake_fetch)

    with pytest.raises(ValueError, match="Unsupported pivot method"):
        run(overlays.pivot_points(dummy_ctx, "HOOD", method="bogus"))


@pytest.mark.parametrize("interval, lookback", [("1w", None), ("5m", None), ("1d", 2)])
def test_thinkorswim_pivots_require_daily_single_bar(
    dummy_ctx: SchwabContext, interval: str, lookback: int | None
) -> None:
    with pytest.raises(ValueError, match="requires interval='1d' and a lookback of one prior bar"):
        run(overlays.pivot_points(dummy_ctx, "SPY", method="thinkorswim", interval=interval, lookback=lookback))


def test_pivot_points_demark_requires_open_column(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data
    frame = frame.drop(columns=["open"])

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    monkeypatch.setattr(base, "fetch_price_frame", fake_fetch)

    with pytest.raises(ValueError, match="open"):
        run(overlays.pivot_points(dummy_ctx, "HOOD", method="demark"))


def test_bollinger_bands_returns_values(monkeypatch, dummy_ctx, price_data):
    frame, metadata = price_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    def fake_bbands(series, *, length, std, mamode):
        data = pd.DataFrame(
            {
                "BBL": series - 1,
                "BBM": series,
                "BBU": series + 1,
            }
        )
        return data

    monkeypatch.setattr(base, "fetch_price_frame", fake_fetch)
    monkeypatch.setattr(
        overlays,
        "pandas_ta",
        SimpleNamespace(
            bbands=fake_bbands,
            vwap=lambda *args, **kwargs: None,
            pivot_points=lambda *args, **kwargs: None,
        ),
    )

    result = run_tool(overlays.bollinger_bands(dummy_ctx, "HOOD", length=3, points=2))

    values = result["values"]
    assert len(values) == 2
    last = values[-1]
    assert {"timestamp", "BBL", "BBM", "BBU"}.issubset(last.keys())


def test_macd_returns_expected_values(monkeypatch, dummy_ctx, price_data):
    frame, metadata = price_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    def fake_macd(series, *, fast, slow, signal):
        data = pd.DataFrame(
            {
                "MACD": pd.Series(range(len(series)), index=series.index),
                "MACDs": pd.Series(range(len(series)), index=series.index) + 1,
            }
        )
        return data

    monkeypatch.setattr(base, "fetch_price_frame", fake_fetch)
    monkeypatch.setattr(
        trend,
        "pandas_ta",
        SimpleNamespace(
            macd=fake_macd,
            atr=lambda *args, **kwargs: None,
            adx=lambda *args, **kwargs: None,
        ),
    )

    result = run_tool(trend.macd(dummy_ctx, "HOOD", fast_length=5, slow_length=10, signal_length=3, points=3))

    values = result["values"]
    assert len(values) == 3
    assert {"timestamp", "MACD", "MACDs"}.issubset(values[-1].keys())


def test_atr_returns_series(monkeypatch, dummy_ctx, ohlcv_data):
    """Return deterministic ATR values for the requested points."""
    frame, metadata = ohlcv_data
    _patch_atr(monkeypatch, frame, metadata)

    result = run_tool(trend.atr(dummy_ctx, "HOOD", length=4, points=2))

    values = result["values"]
    assert len(values) == 2
    assert values[-1]["atr_4"] == pytest.approx(1.0 + len(frame) - 1)


def test_adx_returns_frame(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    def fake_adx(high, low, close, *, length):
        return pd.DataFrame(
            {
                "ADX": pd.Series([20, 22, 24, 26, 28, 30], index=close.index),
                "DMP": pd.Series([15, 16, 17, 18, 19, 20], index=close.index),
                "DMN": pd.Series([10, 11, 12, 13, 14, 15], index=close.index),
            }
        )

    monkeypatch.setattr(base, "fetch_price_frame", fake_fetch)
    monkeypatch.setattr(
        trend,
        "pandas_ta",
        SimpleNamespace(
            adx=fake_adx,
            atr=lambda *args, **kwargs: None,
            macd=lambda *args, **kwargs: None,
        ),
    )

    result = run_tool(trend.adx(dummy_ctx, "HOOD", length=5, points=2))

    values = result["values"]
    assert len(values) == 2
    assert {"timestamp", "ADX", "DMP", "DMN"}.issubset(values[-1].keys())


def test_historical_volatility_close_to_close(monkeypatch, dummy_ctx, price_data):
    frame, metadata = price_data

    async def fake_fetch(ctx, symbol, **kwargs):
        assert kwargs["interval"] == "1d"
        return frame, metadata

    monkeypatch.setattr(volatility, "fetch_price_frame", fake_fetch)

    period = 3
    result = run_tool(
        volatility.historical_volatility(
            dummy_ctx,
            "HOOD",
            period=period,
            method="close_to_close",
        )
    )

    returns = frame["close"].pct_change().dropna()
    vol_series = returns.rolling(window=period, min_periods=period).std().dropna()
    daily_vol = vol_series.iloc[-1]
    percentile = (vol_series < daily_vol).sum() / len(vol_series) * 100.0

    assert result["symbol"] == "HOOD"
    assert result["candles"] == metadata["candles_returned"]
    assert result["method"] == "close_to_close"
    assert result["period"] == period
    assert result["daily_vol"] == pytest.approx(round(daily_vol * 100.0, 2))
    assert result["weekly_vol"] == pytest.approx(round(daily_vol * math.sqrt(5) * 100.0, 2))
    assert result["annualized_vol"] == pytest.approx(round(daily_vol * math.sqrt(252) * 100.0, 2))
    assert result["percentile_rank"] == pytest.approx(round(percentile, 1))


@pytest.mark.parametrize("override", [None, 100])
def test_historical_volatility_scales_weekly_bars(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext, override: int | None
) -> None:
    index = pd.date_range("2024-01-05", periods=4, freq="W-FRI", tz="UTC")
    frame = pd.DataFrame({"close": [100, 101, 99.99, 102.9897]}, index=index)
    metadata = {"symbol": "HOOD", "interval": "1w", "start": None, "end": None, "candles_returned": len(frame)}
    _patch_price_frame(monkeypatch, volatility, frame, metadata)

    result = run_tool(
        volatility.historical_volatility(dummy_ctx, "HOOD", period=2, interval="1w", annualize_factor=override)
    )

    first_bar_vol_pct = math.sqrt(2)
    latest_bar_vol_pct = 2 * math.sqrt(2)
    annual_scale = math.sqrt(52 if override is None else override)
    assert result["interval"] == "1w"
    assert result["annualize_factor"] == (52 if override is None else override)
    assert result["annualize_factor_overridden"] is (override is not None)
    assert result["bar_vol"] == pytest.approx(round(latest_bar_vol_pct, 6))
    assert result["daily_vol"] == round(latest_bar_vol_pct / math.sqrt(5), 2)
    assert result["weekly_vol"] == round(latest_bar_vol_pct, 2)
    assert result["monthly_vol"] == round(latest_bar_vol_pct * math.sqrt(21 / 5), 2)
    assert result["annualized_vol"] == round(latest_bar_vol_pct * annual_scale, 2)
    assert result["min_vol"] == round(first_bar_vol_pct * annual_scale, 2)
    assert result["max_vol"] == result["annualized_vol"]
    assert result["mean_vol"] == round((first_bar_vol_pct + latest_bar_vol_pct) / 2 * annual_scale, 2)
    assert result["percentile_rank"] == 50.0
    assert result["percentile_reference"]["lookback"] == 52


@pytest.mark.parametrize(
    "short_lookback, short_start", [(1, "2024-01-11T00:00:00+00:00"), (2, "2024-01-10T00:00:00+00:00")]
)
def test_historical_volatility_reference_window_controls_rank_and_summary(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext, short_lookback: int, short_start: str
) -> None:
    # The two-return estimates in units of 1/sqrt(2) are 4, 4, 0, 0, 1, 1.
    index = pd.date_range("2024-01-02", periods=8, freq="B", tz="UTC")
    frame = pd.DataFrame({"close": [100, 100, 500, 500, 500, 500, 1000, 1000]}, index=index)
    metadata = {"symbol": "HOOD", "interval": "1d", "start": None, "end": None, "candles_returned": len(frame)}
    _patch_price_frame(monkeypatch, volatility, frame, metadata)

    long = run_tool(
        volatility.historical_volatility(dummy_ctx, "HOOD", period=2, percentile_lookback=6, annualize_factor=1)
    )
    short = run_tool(
        volatility.historical_volatility(
            dummy_ctx, "HOOD", period=2, percentile_lookback=short_lookback, annualize_factor=1
        )
    )

    latest_pct = 100 / math.sqrt(2)
    assert long["period"] == short["period"] == 2
    assert long["daily_vol"] == short["daily_vol"] == round(latest_pct, 2)
    assert long["percentile_rank"] == 33.3  # Two estimates below the latest, including neither tie.
    assert short["percentile_rank"] == 0.0  # All observations equal the latest.
    assert long["hv_percentile"] == long["percentile_rank"]
    assert short["hv_percentile"] == short["percentile_rank"]
    assert long["hv_rank"] == 25.0
    assert short["hv_rank"] is None
    assert long["min_vol"] == 0.0
    assert long["max_vol"] == round(4 * latest_pct, 2)
    assert long["mean_vol"] == round(5 / 3 * latest_pct, 2)
    assert short["min_vol"] == short["max_vol"] == short["mean_vol"] == round(latest_pct, 2)
    assert long["percentile_reference"] == {
        "kind": "realized_volatility",
        "lookback": 6,
        "observations": 6,
        "start": "2024-01-04T00:00:00+00:00",
        "end": "2024-01-11T00:00:00+00:00",
        "definitions": {
            "hv_percentile": "100 × count(reference < latest) / count(reference)",
            "hv_rank": "100 × (latest - min(reference)) / (max(reference) - min(reference))",
        },
    }
    assert short["percentile_reference"]["start"] == short_start
    assert "equal" in short["percentile_reference"]["hv_rank_unavailable_reason"]


def test_historical_volatility_reports_short_reference_with_explicit_history(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext, price_data: tuple[pd.DataFrame, dict[str, Any]]
) -> None:
    frame, metadata = price_data

    async def fake_fetch(ctx: SchwabContext, symbol: str, **kwargs: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
        assert kwargs["bars"] == 6
        assert kwargs["start"] == "2024-01-01"
        return frame, metadata

    monkeypatch.setattr(volatility, "fetch_price_frame", fake_fetch)
    result = run_tool(
        volatility.historical_volatility(
            dummy_ctx, "HOOD", period=3, bars=6, start="2024-01-01", percentile_lookback=10
        )
    )
    reference = result["percentile_reference"]
    assert reference["lookback"] == 10
    assert reference["observations"] == 3
    assert reference["start"] == "2024-01-04T00:00:00+00:00"
    assert reference["end"] == "2024-01-06T00:00:00+00:00"
    assert "3 of 10" in reference["warning"]


@pytest.mark.parametrize("lookback", [0, -1])
def test_historical_volatility_rejects_invalid_reference_lookback(dummy_ctx: SchwabContext, lookback: int) -> None:
    with pytest.raises(ValueError, match="percentile_lookback must be a positive integer"):
        run(volatility.historical_volatility(dummy_ctx, "HOOD", percentile_lookback=lookback))


@pytest.mark.parametrize("method", ["close_to_close", "log_returns"])
def test_historical_volatility_scales_intraday_and_excludes_gaps(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    index = pd.to_datetime(["2024-03-08 20:50", "2024-03-08 20:55", "2024-03-11 13:30", "2024-03-11 13:35"], utc=True)
    candles = [
        {"datetime": int(timestamp.timestamp() * 1000), "close": close}
        for timestamp, close in zip(index, (100, 101, 200, 198), strict=True)
    ]
    fetcher = object()
    ctx = cast(
        SchwabContext,
        SimpleNamespace(
            price_history=SimpleNamespace(get_price_history=fetcher, PriceHistory=AsyncClient.PriceHistory)
        ),
    )

    async def fake_call(func: Any, symbol: str, **kwargs: Any) -> dict[str, Any]:
        assert func is fetcher
        assert symbol == "HOOD"
        assert kwargs["need_extended_hours_data"] is False
        return {"symbol": symbol, "candles": candles}

    monkeypatch.setattr(base, "call", fake_call)

    result = run_tool(
        volatility.historical_volatility(
            ctx, "HOOD", period=2, interval="5m", method=method, start="2024-03-08", end="2024-03-12"
        )
    )

    spread = 0.02 if method == "close_to_close" else math.log(1.01) - math.log(0.99)
    bar_vol_pct = spread / math.sqrt(2) * 100
    assert result["bar_vol"] == pytest.approx(round(bar_vol_pct, 6))
    assert result["daily_vol"] == round(bar_vol_pct * math.sqrt(78), 2)
    assert result["weekly_vol"] == round(bar_vol_pct * math.sqrt(78 * 5), 2)
    assert result["monthly_vol"] == round(bar_vol_pct * math.sqrt(78 * 21), 2)
    assert result["annualize_factor"] == 78 * 252
    assert result["annualized_vol"] == round(bar_vol_pct * math.sqrt(78 * 252), 2)
    assert "390 minutes" in result["session_basis"]
    assert result["history"]["target_bars"] == 397
    assert result["percentile_reference"]["lookback"] == 390
    assert result["percentile_reference"]["observations"] == 1
    assert "1 of 390" in result["percentile_reference"]["warning"]


@pytest.mark.parametrize(
    ("method", "column", "value"),
    [("close_to_close", "close", 0.0), ("log_returns", "close", float("inf")), ("parkinson", "low", float("nan"))],
)
def test_historical_volatility_rejects_invalid_prices(
    monkeypatch: pytest.MonkeyPatch,
    dummy_ctx: SchwabContext,
    ohlcv_data: tuple[pd.DataFrame, dict[str, Any]],
    method: str,
    column: str,
    value: float,
) -> None:
    frame, metadata = ohlcv_data
    frame[column] = frame[column].astype(float)
    frame.loc[frame.index[-1], column] = value
    _patch_price_frame(monkeypatch, volatility, frame, metadata)

    with pytest.raises(ValueError, match="positive, finite prices"):
        run(volatility.historical_volatility(dummy_ctx, "HOOD", period=2, method=method))


def test_historical_volatility_parkinson(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    monkeypatch.setattr(volatility, "fetch_price_frame", fake_fetch)

    period = 4
    result = run_tool(
        volatility.historical_volatility(
            dummy_ctx,
            "HOOD",
            period=period,
            method="parkinson",
        )
    )

    working = frame[["high", "low"]].dropna()
    hl_ratio = (working["high"] / working["low"]).map(math.log)
    hl_ratio_sq = hl_ratio.pow(2)
    rolling_sum = hl_ratio_sq.rolling(window=period, min_periods=period).sum()
    vol_series = (rolling_sum / (period * 4.0 * math.log(2.0))).pow(0.5).dropna()
    daily_vol = vol_series.iloc[-1]

    assert result["method"] == "parkinson"
    assert result["daily_vol"] == pytest.approx(round(daily_vol * 100.0, 2))
    assert result["annualized_vol"] == pytest.approx(round(daily_vol * math.sqrt(252) * 100.0, 2))
    assert result["regime"] in {
        "very_low",
        "low",
        "normal",
        "elevated",
        "high",
        "extreme",
    }


def test_historical_volatility_validates_inputs(monkeypatch, dummy_ctx, price_data):
    frame, metadata = price_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame.iloc[:2], metadata

    monkeypatch.setattr(volatility, "fetch_price_frame", fake_fetch)

    with pytest.raises(ValueError):
        run(
            volatility.historical_volatility(
                dummy_ctx,
                "HOOD",
                period=5,
                method="close_to_close",
            )
        )


def test_expected_move_fetches_atm_from_option_chain(monkeypatch, dummy_ctx):
    chain_payload = {
        "underlyingPrice": 100.0,
        "callExpDateMap": {
            "2024-11-15:28": {
                "100.0": [
                    {
                        "mark": 2.5,
                        "bid": 2.4,
                        "ask": 2.6,
                    }
                ],
                "105.0": [
                    {
                        "mark": 1.5,
                    }
                ],
            }
        },
        "putExpDateMap": {
            "2024-11-15:28": {
                "100.0": [
                    {
                        "mark": 2.0,
                        "bid": 1.9,
                        "ask": 2.1,
                    }
                ]
            }
        },
    }

    async def fake_call(func, *args, **kwargs):
        assert func is dummy_ctx.options.get_option_chain
        assert args == ("HOOD",)
        assert kwargs["include_underlying_quote"] is True
        return chain_payload

    async def fail_fetch(*args, **kwargs):  # pragma: no cover
        raise AssertionError("fetch_price_frame should not be invoked")

    monkeypatch.setattr(volatility, "call", fake_call)
    monkeypatch.setattr(volatility, "fetch_price_frame", fail_fetch)

    result = run_tool(volatility.expected_move(dummy_ctx, "HOOD"))

    assert result["call_price"] == pytest.approx(2.5)
    assert result["put_price"] == pytest.approx(2.0)
    assert result["expected_move"] == pytest.approx(4.5)
    assert result["underlying_price"] == pytest.approx(100.0)
    assert result["expected_move_percent"] == pytest.approx(0.045)
    assert result["multiplier"] == pytest.approx(0.85)
    assert result["adjusted_move"] == pytest.approx(4.5 * 0.85)
    assert result["adjusted_move_percent"] == pytest.approx(0.045 * 0.85)

    boundaries = result["boundaries"]
    assert boundaries["upper_1x"] == pytest.approx(100.0 + 4.5 * 0.85)
    assert boundaries["lower_1x"] == pytest.approx(100.0 - 4.5 * 0.85)
    assert boundaries["upper_2x"] == pytest.approx(100.0 + 2 * 4.5 * 0.85)
    assert boundaries["lower_2x"] == pytest.approx(100.0 - 2 * 4.5 * 0.85)

    assert result["interval"] == "1d"


def _mock_option_chain(monkeypatch: pytest.MonkeyPatch, chain: dict[str, Any]) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    async def fake_call(func: Any, symbol: str, **kwargs: Any) -> dict[str, Any]:
        captured.update(symbol=symbol, **kwargs)
        return chain

    monkeypatch.setattr(volatility, "call", fake_call)
    return captured


@pytest.fixture
def iv_as_of(monkeypatch: pytest.MonkeyPatch) -> datetime.datetime:
    as_of = datetime.datetime(2026, 12, 28, 21, tzinfo=datetime.timezone.utc)
    monkeypatch.setattr(volatility, "_now", lambda: as_of)
    return as_of


def test_expected_move_iv_uses_supplied_percent_and_seven_calendar_days(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext, iv_as_of: datetime.datetime
) -> None:
    captured = _mock_option_chain(monkeypatch, {})
    result = run_tool(volatility.expected_move_iv(dummy_ctx, "SPY", "2027-01-04T16:00:00-05:00", 11.7, 737.48))

    assert not captured
    assert result["method"] == "iv_square_root_of_time"
    assert result["iv_source"] == result["underlying_source"] == "manual_unverified"
    assert result["implied_volatility_pct"] == 11.7
    assert result["as_of"] == iv_as_of.isoformat()
    assert result["expiration_at"] == "2027-01-04T21:00:00+00:00"
    assert result["year_fraction"] == 7 / 365
    assert result["multiplier"] == 1.0
    assert result["expected_move"] == 11.949196
    assert result["expected_move_percent"] == 0.016203
    assert result["boundaries"] == {"lower_1x": 725.530804, "upper_1x": 749.429196}


def test_expected_move_iv_uses_exact_expiry_atm_proxy_and_preserves_straddle(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext, iv_as_of: datetime.datetime
) -> None:
    chain = {
        "underlyingPrice": 737.48,
        "underlying": {"quoteTime": "2026-12-28T20:40:00Z", "delayed": True},
        "volatility": 29.0,
        "callExpDateMap": {
            "2027-01-04:7": {
                "737": [{"symbol": "EXACT-C", "mark": 4.830, "volatility": 11.0, "quoteTime": "2026-12-28T20:40:00Z"}],
                "739": [{"symbol": "FAR-C", "mark": 3.0, "volatility": 25.0}],
            },
            "2027-01-08:11": {"737.5": [{"symbol": "OTHER-C", "mark": 5.0, "volatility": 40.0}]},
        },
        "putExpDateMap": {
            "2027-01-04:7": {
                "737": [{"symbol": "EXACT-P", "mark": 3.710, "volatility": 12.4}],
                "739": [{"symbol": "FAR-P", "mark": 5.0, "volatility": 25.0}],
            },
            "2027-01-08:11": {"737.5": [{"symbol": "OTHER-P", "mark": 5.0, "volatility": 40.0}]},
        },
    }
    captured = _mock_option_chain(monkeypatch, chain)

    # This UTC timestamp falls on January 4 in US Eastern time.
    result = run_tool(volatility.expected_move_iv(dummy_ctx, "SPY", "2027-01-05T01:00:00Z"))

    assert captured["from_date"] == captured["to_date"] == datetime.date(2027, 1, 4)
    assert result["expiration_date"] == "2027-01-04"
    assert result["year_fraction"] == (7 * 24 + 4) / (365 * 24)
    assert result["underlying_source"] == "option_chain"
    assert result["iv_source"] == "atm_option_chain_proxy"
    assert result["strike"] == 737
    assert result["call_iv_pct"] == 11.0
    assert result["put_iv_pct"] == 12.4
    assert result["implied_volatility_pct"] == 11.7
    assert result["call_quote"]["symbol"] == "EXACT-C"
    assert result["call_quote"]["freshness"] == "stale"
    assert result["put_quote"]["symbol"] == "EXACT-P"
    assert result["put_quote"]["freshness"] == "unknown"
    assert result["underlying_quote_age_seconds"] == 1200
    assert any("delayed" in warning for warning in result["warnings"])
    assert any("IV timestamps" in warning for warning in result["warnings"])

    straddle = run_tool(volatility.expected_move(dummy_ctx, "SPY", expiration_date="2027-01-04"))
    assert straddle["method"] == "straddle_heuristic"
    assert straddle["expected_move"] == 8.54
    assert straddle["multiplier"] == 0.85
    assert straddle["adjusted_move"] == 7.259

    override = run_tool(volatility.expected_move_iv(dummy_ctx, "SPY", "2027-01-05T01:00:00Z", underlying_price=739))
    assert override["underlying_source"] == "manual_unverified"
    assert override["strike"] == 739
    assert override["implied_volatility_pct"] == 25


@pytest.mark.parametrize("invalid_iv", [None, 0, -999, float("nan"), float("inf")])
def test_expected_move_iv_rejects_unavailable_contract_iv(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext, iv_as_of: datetime.datetime, invalid_iv: float | None
) -> None:
    chain = {
        "underlyingPrice": 100,
        "volatility": 29,
        "callExpDateMap": {"2027-01-04:7": {"100": [{"mark": 1, "volatility": 11}]}},
        "putExpDateMap": {"2027-01-04:7": {"100": [{"mark": 1, "volatility": invalid_iv}]}},
    }
    _mock_option_chain(monkeypatch, chain)
    with pytest.raises(ValueError, match="Both ATM contracts must have positive, finite IV"):
        run(volatility.expected_move_iv(dummy_ctx, "SPY", "2027-01-04T16:00:00-05:00"))


def test_expected_move_iv_rejects_contracts_for_a_different_expiration(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext, iv_as_of: datetime.datetime
) -> None:
    _mock_option_chain(
        monkeypatch,
        {
            "underlyingPrice": 100,
            "callExpDateMap": {"2027-01-08:11": {"100": [{"mark": 1, "volatility": 12}]}},
            "putExpDateMap": {"2027-01-08:11": {"100": [{"mark": 1, "volatility": 12}]}},
        },
    )

    with pytest.raises(ValueError, match="for expiration 2027-01-04"):
        run(volatility.expected_move_iv(dummy_ctx, "SPY", "2027-01-04T16:00:00-05:00"))


def test_expected_move_iv_accepts_manual_iv_with_chain_price(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext, iv_as_of: datetime.datetime
) -> None:
    _mock_option_chain(monkeypatch, {"underlyingPrice": 100})
    result = run_tool(volatility.expected_move_iv(dummy_ctx, "SPY", "2027-01-04T16:00:00-05:00", 12.5))

    assert result["iv_source"] == "manual_unverified"
    assert result["underlying_source"] == "option_chain"
    assert result["underlying_price"] == 100
    assert result["implied_volatility_pct"] == 12.5
    assert "The underlying quote timestamp is unavailable." in result["warnings"]


@pytest.mark.parametrize(
    "cutoff, price, iv, message",
    [
        ("2027-01-04", 100, 11, "time zone offset"),
        ("2027-01-04T16:00:00", 100, 11, "time zone offset"),
        ("2026-12-28T21:00:00Z", 100, 11, "must be in the future"),
        ("2026-12-28T20:59:00Z", 100, 11, "must be in the future"),
        ("2027-01-04T16:00:00-05:00", 100, 0, "implied_volatility_pct"),
        ("2027-01-04T16:00:00-05:00", 100, float("inf"), "implied_volatility_pct"),
        ("2027-01-04T16:00:00-05:00", float("nan"), 11, "underlying_price"),
        ("2027-01-04T16:00:00-05:00", 1e308, 1e308, "numeric range"),
    ],
)
def test_expected_move_iv_validates_expiry_and_inputs(
    monkeypatch: pytest.MonkeyPatch,
    dummy_ctx: SchwabContext,
    iv_as_of: datetime.datetime,
    cutoff: str,
    price: float,
    iv: float,
    message: str,
) -> None:
    captured = _mock_option_chain(monkeypatch, {})
    with pytest.raises(ValueError, match=message):
        run(volatility.expected_move_iv(dummy_ctx, "SPY", cutoff, iv, price))
    assert not captured


def test_expected_move_targets_exact_expiry_and_reports_quote_basis(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext
) -> None:
    expiry = datetime.date(2035, 1, 19)
    chain = {
        "underlyingPrice": 100,
        "isDelayed": True,
        "callExpDateMap": {
            "2035-01-12:7": {"100.0": [{"mark": 1}]},
            "2035-01-19:14": {"101.0": [{"symbol": "JAN19-C", "mark": 6, "bid": 4, "ask": 8}]},
        },
        "putExpDateMap": {
            "2035-01-12:7": {"100.0": [{"mark": 2}]},
            "2035-01-19:15": {
                "101": [{"symbol": "JAN19-P", "bid": 3.8, "ask": 4.2, "quoteTime": "2024-12-24T18:00:00Z"}]
            },
        },
    }
    kwargs = _mock_option_chain(monkeypatch, chain)

    result = run_tool(volatility.expected_move(dummy_ctx, "HOOD", expiration_date=expiry.isoformat()))

    assert kwargs["from_date"] == kwargs["to_date"] == expiry
    assert result["expiration_date"] == expiry.isoformat()
    assert result["expiration_source"] == "option_chain"
    assert result["days_to_expiration"] == (expiry - datetime.date.fromisoformat(result["as_of_date"])).days
    assert result["underlying_source"] == "option_chain"
    assert result["strike"] == 101
    assert result["premium_basis"] == "option_chain"
    assert result["call_quote"]["symbol"] == "JAN19-C"
    assert result["put_quote"]["symbol"] == "JAN19-P"
    assert result["call_quote"]["source"] == "mark"
    assert result["call_quote"]["freshness"] == "delayed"
    assert any("spread" in warning for warning in result["call_quote"]["warnings"])
    assert result["put_quote"]["source"] == "midpoint"
    assert result["put_quote"]["timestamp"] == "2024-12-24T18:00:00+00:00"
    assert result["put_quote"]["freshness"] == "stale"
    assert result["put_quote"]["age_seconds"] > 900
    assert result["method"] == "straddle_heuristic"
    assert result["expected_move"] == 10
    assert result["expected_move_percent"] == 0.1
    assert result["adjusted_move"] == 8.5
    assert result["boundaries"] == {"upper_1x": 108.5, "lower_1x": 91.5, "upper_2x": 117, "lower_2x": 83}


def test_expected_move_rejects_missing_requested_expiry_without_falling_back(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext
) -> None:
    chain = {
        "callExpDateMap": {"2035-01-12:7": {"100": [{"mark": 1}]}},
        "putExpDateMap": {"2035-01-12:7": {"100": [{"mark": 2}]}},
    }
    _mock_option_chain(monkeypatch, chain)
    # No price-history mock. A missing expiration must fail before trying that endpoint.
    with pytest.raises(ValueError, match="for expiration 2035-01-19"):
        run(volatility.expected_move(dummy_ctx, "HOOD", expiration_date="2035-01-19"))


@pytest.mark.parametrize("expiry", ["2035-1-19", "2035-02-30", "2035-01-19T00:00:00"])
def test_expected_move_validates_iso_expiration_before_fetch(dummy_ctx: SchwabContext, expiry: str) -> None:
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        run(volatility.expected_move(dummy_ctx, "HOOD", expiration_date=expiry))


def test_expected_move_skips_unsuitable_contracts_and_breaks_strike_ties(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext
) -> None:
    valid_call = {"symbol": "C99", "mark": 2, "optionRoot": "HOOD", "multiplier": 100}
    valid_put = {"symbol": "P99", "mark": 3, "optionRoot": "HOOD", "multiplier": 100}
    dates = {
        "2035-01-19:14": {"99": [valid_call]},
        "2035-01-12:7": {
            "101": [{"mark": 4}],
            "100": [{"mark": 1, "bid": 3, "ask": 2}],
            "99": [
                {**valid_call, "symbol": "ADJUSTED", "nonStandard": True},
                {**valid_call, "symbol": "BAD-DELIVERABLE", "optionRoot": "OTHER"},
                {**valid_call, "symbol": "BAD-UNDERLYING", "underlyingSymbol": "OTHER"},
                {**valid_call, "symbol": "BAD-MULTIPLIER", "multiplier": 10},
                {**valid_call, "symbol": "BAD-STRIKE", "strikePrice": 98},
                {**valid_call, "symbol": "BAD-EXPIRY", "expirationDate": "2035-01-19"},
                {**valid_call, "symbol": "BAD-SIDE", "putCall": "PUT"},
                valid_call,
            ],
        },
    }
    kwargs = _mock_option_chain(
        monkeypatch,
        {
            "underlyingPrice": 100,
            "callExpDateMap": dates,
            "putExpDateMap": {
                "2035-01-19:14": {"99": [valid_put]},
                "2035-01-12:7": {"101": [{"mark": 5}], "100": [{"mark": 1}], "99": [valid_put]},
            },
        },
    )

    result = run_tool(volatility.expected_move(dummy_ctx, "HOOD"))

    assert "from_date" not in kwargs
    assert result["expiration_date"] == "2035-01-12"
    assert result["strike"] == 99
    assert result["call_quote"]["symbol"] == "C99"
    assert result["put_quote"]["symbol"] == "P99"
    assert result["call_quote"]["freshness"] == "unknown"


def test_expected_move_labels_mixed_premiums_as_unverified(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext
) -> None:
    _mock_option_chain(
        monkeypatch,
        {
            "underlyingPrice": 100,
            "callExpDateMap": {"2035-01-19:14": {"100": [{"symbol": "CALL"}]}},
            "putExpDateMap": {"2035-01-19:14": {"100": [{"symbol": "PUT", "last": 2}]}},
        },
    )
    result = run_tool(volatility.expected_move(dummy_ctx, "HOOD", call_price=3, expiration_date="2035-01-19"))

    assert result["expected_move"] == 5
    assert result["premium_basis"] == "mixed_unverified"
    assert result["call_quote"] == {"source": "manual", "freshness": "unverified"}
    assert result["put_quote"]["source"] == "last"
    assert result["put_quote"]["symbol"] == "PUT"
    assert result["warnings"]


@pytest.mark.parametrize("bad_quote", [{"mark": "inf"}, {"bid": 3, "ask": 2, "mark": 2.5}, {"mini": True}])
def test_expected_move_rejects_requested_expiry_with_no_usable_pair(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext, bad_quote: dict[str, Any]
) -> None:
    _mock_option_chain(
        monkeypatch,
        {
            "underlyingPrice": 100,
            "callExpDateMap": {"2035-01-19:14": {"100": [bad_quote]}},
            "putExpDateMap": {"2035-01-19:14": {"100": [{"mark": 2}]}},
        },
    )
    with pytest.raises(ValueError, match="usable premiums for expiration 2035-01-19"):
        run(volatility.expected_move(dummy_ctx, "HOOD", expiration_date="2035-01-19"))


@pytest.mark.parametrize("field", ["call_price", "put_price", "underlying_price", "multiplier"])
def test_expected_move_rejects_nonfinite_manual_inputs(dummy_ctx: SchwabContext, field: str) -> None:
    params = {"call_price": 1.0, "put_price": 2.0, "underlying_price": 100.0, "multiplier": 0.85, field: float("inf")}
    with pytest.raises(ValueError, match=rf"{field} must be positive and finite"):
        run(
            volatility.expected_move(
                dummy_ctx,
                "HOOD",
                call_price=params["call_price"],
                put_price=params["put_price"],
                underlying_price=params["underlying_price"],
                multiplier=params["multiplier"],
            )
        )


def test_expected_move_falls_back_to_price_history(monkeypatch, dummy_ctx, price_data):
    frame, metadata = price_data

    chain_payload = {
        "callExpDateMap": {
            "2024-11-22:35": {
                "15.0": [
                    {
                        "bid": 1.0,
                        "ask": 1.2,
                    }
                ]
            }
        },
        "putExpDateMap": {
            "2024-11-22:35": {
                "15.0": [
                    {
                        "last": 1.1,
                    }
                ]
            }
        },
    }

    async def fake_call(func, *args, **kwargs):
        return chain_payload

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    monkeypatch.setattr(volatility, "call", fake_call)
    monkeypatch.setattr(volatility, "fetch_price_frame", fake_fetch)

    result = run_tool(volatility.expected_move(dummy_ctx, "HOOD"))

    assert result["underlying_price"] == pytest.approx(15.0)
    assert result["expected_move"] == pytest.approx(2.2)
    assert result["adjusted_move"] == pytest.approx(2.2 * 0.85)
    assert result["boundaries"]["upper_1x"] == pytest.approx(15.0 + 2.2 * 0.85)
    assert result["interval"] == metadata["interval"]
    assert result["underlying_source"] == "price_history_close"
    assert result["underlying_timestamp"] == "2024-01-06T00:00:00+00:00"


def test_expected_move_validates_prices(dummy_ctx):
    with pytest.raises(ValueError):
        run(
            volatility.expected_move(
                dummy_ctx,
                "HOOD",
                call_price=-1.0,
                put_price=1.0,
            )
        )


def test_expected_move_validates_multiplier(dummy_ctx):
    with pytest.raises(ValueError):
        run(
            volatility.expected_move(
                dummy_ctx,
                "HOOD",
                call_price=1.0,
                put_price=1.0,
                underlying_price=100.0,
                multiplier=0,
            )
        )


def test_expected_move_uses_provided_premiums(monkeypatch, dummy_ctx):
    async def fail_call(*args, **kwargs):  # pragma: no cover - should not run
        raise AssertionError("option chain should not be fetched")

    async def fail_fetch(*args, **kwargs):  # pragma: no cover - should not run
        raise AssertionError("price history should not be fetched")

    monkeypatch.setattr(volatility, "call", fail_call)
    monkeypatch.setattr(volatility, "fetch_price_frame", fail_fetch)

    result = run_tool(
        volatility.expected_move(
            dummy_ctx,
            "HOOD",
            call_price=1.5,
            put_price=1.2,
            underlying_price=100.0,
            expiration_date="2035-01-19",
        )
    )

    assert result["expected_move"] == pytest.approx(2.7)
    assert result["adjusted_move"] == pytest.approx(2.7 * 0.85)
    assert result["expected_move_percent"] == pytest.approx(0.027)
    assert result["adjusted_move_percent"] == pytest.approx(0.027 * 0.85)
    assert result["interval"] == "1d"
    assert result["premium_basis"] == "manual_unverified"
    assert result["expiration_source"] == "manual"
    assert result["expiration_date"] == "2035-01-19"
    assert result["strike"] is None


def test_expected_move_preserves_raw_and_adjusted_units(dummy_ctx: SchwabContext) -> None:
    result = run_tool(volatility.expected_move(dummy_ctx, "HOOD", call_price=5, put_price=5, underlying_price=600))

    assert result["method"] == "straddle_heuristic"
    assert result["multiplier"] == 0.85
    assert result["expected_move"] == 10
    assert result["adjusted_move"] == 8.5
    assert result["expected_move_percent"] == 0.016667
    assert result["adjusted_move_percent"] == 0.014167
    assert result["boundaries"] == {"lower_1x": 591.5, "upper_1x": 608.5, "lower_2x": 583, "upper_2x": 617}


def test_expected_move_exposes_heuristic_and_ratio_descriptions_to_mcp() -> None:
    server = MCPServer(name="expected-move")
    volatility.register(server, allow_write=False)
    tool = next(tool for tool in run(server.list_tools()) if tool.name == "expected_move")

    description = " ".join((tool.description or "").split())
    assert "no calibrated coverage probability" in description
    assert "0.02 means 2%" in description


def test_expected_move_iv_exposes_read_only_tool_and_input_units_to_mcp() -> None:
    server = MCPServer(name="expected-move")
    volatility.register(server, allow_write=True)
    tool = next(tool for tool in run(server.list_tools()) if tool.name == "expected_move_iv")

    assert tool.annotations is not None and tool.annotations.read_only_hint
    assert set(tool.input_schema["required"]) == {"symbol", "expiration_at"}
    properties = tool.input_schema["properties"]
    assert "time zone offset" in properties["expiration_at"]["description"]
    assert "11.7 means 11.7%" in properties["implied_volatility_pct"]["description"]


def test_expected_move_honors_custom_multiplier(monkeypatch, dummy_ctx):
    async def fail_call(*args, **kwargs):  # pragma: no cover - should not run
        raise AssertionError("option chain should not be fetched")

    async def fail_fetch(*args, **kwargs):  # pragma: no cover - should not run
        raise AssertionError("price history should not be fetched")

    monkeypatch.setattr(volatility, "call", fail_call)
    monkeypatch.setattr(volatility, "fetch_price_frame", fail_fetch)

    result = run_tool(
        volatility.expected_move(
            dummy_ctx,
            "HOOD",
            call_price=2.0,
            put_price=2.0,
            underlying_price=100.0,
            multiplier=1.2,
        )
    )

    assert result["adjusted_move"] == pytest.approx(4.0 * 1.2)
    assert result["boundaries"]["upper_1x"] == pytest.approx(100.0 + 4.8)


def test_atr_defaults_to_default_points_not_length(monkeypatch, dummy_ctx, ohlcv_data):
    """Use the default point limit instead of the ATR length."""
    frame, metadata = ohlcv_data
    _patch_atr(monkeypatch, frame, metadata)

    result = run_tool(trend.atr(dummy_ctx, "HOOD", length=5))

    values = result["values"]
    assert len(values) == base.DEFAULT_POINTS
    assert values[-1]["atr_5"] == pytest.approx(1.0 + len(frame) - 1)


def test_vwap_defaults_to_default_points_not_length(monkeypatch, dummy_ctx, ohlcv_data):
    """Use the default point limit instead of the VWAP length."""
    frame, metadata = ohlcv_data
    _patch_price_frame(monkeypatch, overlays, frame, metadata)

    result = run_tool(overlays.vwap(dummy_ctx, "HOOD", length=3))

    values = result["values"]
    assert len(values) == base.DEFAULT_POINTS
    assert result["history"]["requested_points"] == base.DEFAULT_POINTS


def test_pivot_points_defaults_to_default_points_not_lookback(monkeypatch, dummy_ctx, ohlcv_data):
    """Use the default point limit instead of the pivot lookback."""
    frame, metadata = ohlcv_data
    _patch_price_frame(monkeypatch, base, frame, metadata)

    result = run_tool(overlays.pivot_points(dummy_ctx, "HOOD", method="standard", lookback=1))

    values = result["values"]
    assert len(values) == base.DEFAULT_POINTS


# ---------------------------------------------------------------------------
# base.py — normalize_interval
# ---------------------------------------------------------------------------


def test_normalize_interval_rejects_unknown_interval():
    with pytest.raises(ValueError, match="Unsupported interval"):
        base.normalize_interval("2h")


def test_normalize_interval_accepts_valid_intervals():
    for iv in ("1m", "5m", "10m", "15m", "30m", "1d", "1w"):
        assert base.normalize_interval(iv) == iv


# ---------------------------------------------------------------------------
# base.py — series_to_json edge cases
# ---------------------------------------------------------------------------


def test_series_to_json_returns_empty_for_empty_series():
    assert base.series_to_json(pd.Series([], dtype=float)) == []


def test_series_to_json_returns_empty_after_dropna():
    s = pd.Series([float("nan")], index=pd.date_range("2024-01-01", periods=1, tz="UTC"))
    assert base.series_to_json(s) == []


def test_series_to_json_uses_series_name_when_no_value_key():
    index = pd.date_range("2024-01-01", periods=2, tz="UTC")
    s = pd.Series([1.0, 2.0], index=index, name="my_col")
    rows = base.series_to_json(s)
    assert rows[-1]["my_col"] == pytest.approx(2.0)


def test_series_to_json_uses_value_fallback_name_when_no_name():
    index = pd.date_range("2024-01-01", periods=2, tz="UTC")
    s = pd.Series([1.0, 2.0], index=index)  # name=None
    rows = base.series_to_json(s)
    assert "value" in rows[-1]


def test_series_to_json_with_limit_none_returns_all_rows():
    index = pd.date_range("2024-01-01", periods=5, tz="UTC")
    s = pd.Series(range(5, 10), index=index, dtype=float)
    rows = base.series_to_json(s, limit=None, value_key="v")
    assert len(rows) == 5


def test_series_to_json_non_datetime_index_is_normalized():
    # String index → converted via pd.to_datetime path (covers non-DatetimeIndex branch)
    index = pd.Index(["2024-01-01", "2024-01-02"])
    s = pd.Series([10.0, 20.0], index=index)
    rows = base.series_to_json(s, value_key="x")
    assert len(rows) == 2


# ---------------------------------------------------------------------------
# base.py — frame_to_json edge cases
# ---------------------------------------------------------------------------


def test_frame_to_json_returns_empty_for_empty_frame():
    assert base.frame_to_json(pd.DataFrame()) == []


def test_frame_to_json_returns_empty_when_all_non_numeric():
    index = pd.date_range("2024-01-01", periods=2, tz="UTC")
    frame = pd.DataFrame({"col": ["a", "b"]}, index=index)
    assert base.frame_to_json(frame) == []


def test_frame_to_json_with_limit_none_returns_all_rows():
    index = pd.date_range("2024-01-01", periods=4, tz="UTC")
    frame = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]}, index=index)
    rows = base.frame_to_json(frame, limit=None)
    assert len(rows) == 4


# ---------------------------------------------------------------------------
# base.py — compute_series_indicator error branches
# ---------------------------------------------------------------------------


def test_compute_series_indicator_raises_on_empty_frame(monkeypatch, dummy_ctx):
    """Raise when a series indicator receives no price data."""
    _patch_empty_price_frame(
        monkeypatch,
        base,
        end="2024-01-06T00:00:00+00:00",
    )

    with pytest.raises(ValueError, match="No price data"):
        run(
            base.compute_series_indicator(
                dummy_ctx,
                "HOOD",
                indicator_fn=lambda f: None,
                indicator_name="test",
                interval="1d",
                start=None,
                end=None,
                bars=10,
                points=3,
                value_key="v",
                required_columns=(),  # skip column check so empty-frame branch fires
            )
        )


def test_compute_series_indicator_raises_when_fn_returns_none(monkeypatch, dummy_ctx, price_data):
    """Raise when a series indicator returns no values."""
    frame, metadata = price_data
    _patch_price_frame(monkeypatch, base, frame, metadata)

    with pytest.raises(RuntimeError, match="returned no values"):
        run(
            base.compute_series_indicator(
                dummy_ctx,
                "HOOD",
                indicator_fn=lambda f: None,
                indicator_name="bad_ind",
                interval="1d",
                start=None,
                end=None,
                bars=10,
                points=3,
                value_key="v",
            )
        )


def test_compute_series_indicator_raises_when_fn_returns_dataframe(monkeypatch, dummy_ctx, price_data):
    """Raise when a series indicator returns a data frame."""
    frame, metadata = price_data
    _patch_price_frame(monkeypatch, base, frame, metadata)

    with pytest.raises(TypeError, match="got DataFrame"):
        run(
            base.compute_series_indicator(
                dummy_ctx,
                "HOOD",
                indicator_fn=lambda f: pd.DataFrame({"a": f["close"]}),
                indicator_name="bad_ind",
                interval="1d",
                start=None,
                end=None,
                bars=10,
                points=3,
                value_key="v",
            )
        )


def test_compute_series_indicator_raises_when_result_all_nan(monkeypatch, dummy_ctx, price_data):
    """Raise when a series indicator contains no usable values."""
    frame, metadata = price_data
    _patch_price_frame(monkeypatch, base, frame, metadata)

    with pytest.raises(ValueError, match="Not enough price history"):
        run(
            base.compute_series_indicator(
                dummy_ctx,
                "HOOD",
                indicator_fn=lambda f: pd.Series([float("nan")] * len(f), index=f.index),
                indicator_name="all_nan_ind",
                interval="1d",
                start=None,
                end=None,
                bars=10,
                points=3,
                value_key="v",
            )
        )


def test_compute_series_indicator_includes_extra_metadata(monkeypatch, dummy_ctx, price_data):
    """Include extra metadata in a successful series indicator result."""
    frame, metadata = price_data
    _patch_price_frame(monkeypatch, base, frame, metadata)

    result = run(
        base.compute_series_indicator(
            dummy_ctx,
            "HOOD",
            indicator_fn=lambda f: f["close"],
            indicator_name="close",
            interval="1d",
            start=None,
            end=None,
            bars=10,
            points=3,
            value_key="close",
            extra_metadata={"foo": "bar"},
        )
    )
    assert isinstance(result, dict)
    assert result["foo"] == "bar"


# ---------------------------------------------------------------------------
# base.py — compute_frame_indicator error branches
# ---------------------------------------------------------------------------


def test_compute_frame_indicator_raises_on_empty_frame(monkeypatch, dummy_ctx):
    """Raise when a frame indicator receives no price data."""
    _patch_empty_price_frame(
        monkeypatch,
        base,
        end="2024-01-06T00:00:00+00:00",
    )

    with pytest.raises(ValueError, match="No price data"):
        run(
            base.compute_frame_indicator(
                dummy_ctx,
                "HOOD",
                indicator_fn=lambda f: None,
                indicator_name="test",
                interval="1d",
                start=None,
                end=None,
                bars=10,
                points=3,
                required_columns=(),  # skip column check so empty-frame branch fires
            )
        )


def test_compute_frame_indicator_raises_when_fn_returns_none(monkeypatch, dummy_ctx, price_data):
    """Raise when a frame indicator returns no values."""
    frame, metadata = price_data
    _patch_price_frame(monkeypatch, base, frame, metadata)

    with pytest.raises(RuntimeError, match="returned no values"):
        run(
            base.compute_frame_indicator(
                dummy_ctx,
                "HOOD",
                indicator_fn=lambda f: None,
                indicator_name="bad_ind",
                interval="1d",
                start=None,
                end=None,
                bars=10,
                points=3,
            )
        )


def test_compute_frame_indicator_raises_when_fn_returns_series(monkeypatch, dummy_ctx, price_data):
    """Raise when a frame indicator returns a series."""
    frame, metadata = price_data
    _patch_price_frame(monkeypatch, base, frame, metadata)

    with pytest.raises(TypeError, match="got Series"):
        run(
            base.compute_frame_indicator(
                dummy_ctx,
                "HOOD",
                indicator_fn=lambda f: f["close"],
                indicator_name="bad_ind",
                interval="1d",
                start=None,
                end=None,
                bars=10,
                points=3,
            )
        )


def test_compute_frame_indicator_raises_when_result_all_nan(monkeypatch, dummy_ctx, price_data):
    """Raise when a frame indicator contains no usable values."""
    frame, metadata = price_data
    _patch_price_frame(monkeypatch, base, frame, metadata)

    with pytest.raises(ValueError, match="Not enough price history"):
        run(
            base.compute_frame_indicator(
                dummy_ctx,
                "HOOD",
                indicator_fn=lambda f: pd.DataFrame({"a": [float("nan")] * len(f)}, index=f.index),
                indicator_name="all_nan_ind",
                interval="1d",
                start=None,
                end=None,
                bars=10,
                points=3,
            )
        )


def test_compute_frame_indicator_includes_extra_metadata(monkeypatch, dummy_ctx, price_data):
    """Include extra metadata in a successful frame indicator result."""
    frame, metadata = price_data
    _patch_price_frame(monkeypatch, base, frame, metadata)

    result = run(
        base.compute_frame_indicator(
            dummy_ctx,
            "HOOD",
            indicator_fn=lambda f: pd.DataFrame({"a": f["close"]}, index=f.index),
            indicator_name="test",
            interval="1d",
            start=None,
            end=None,
            bars=10,
            points=3,
            extra_metadata={"baz": 42},
        )
    )
    assert isinstance(result, dict)
    assert result["baz"] == 42


# ---------------------------------------------------------------------------
# overlays.py — additional pivot methods
# ---------------------------------------------------------------------------


def test_pivot_points_fibonacci_returns_levels(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    monkeypatch.setattr(base, "fetch_price_frame", fake_fetch)

    result = run_tool(overlays.pivot_points(dummy_ctx, "HOOD", method="fibonacci"))

    values = result["values"]
    assert len(values) > 0
    assert {"PP", "R1", "S1", "R2", "S2", "R3", "S3"}.issubset(values[-1].keys())


def test_pivot_points_camarilla_returns_r4_and_s4(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    monkeypatch.setattr(base, "fetch_price_frame", fake_fetch)

    result = run_tool(overlays.pivot_points(dummy_ctx, "HOOD", method="camarilla"))

    values = result["values"]
    assert len(values) > 0
    assert {"PP", "R1", "S1", "R2", "S2", "R3", "S3", "R4", "S4"}.issubset(values[-1].keys())


def test_pivot_points_woodie_returns_levels(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    monkeypatch.setattr(base, "fetch_price_frame", fake_fetch)

    result = run_tool(overlays.pivot_points(dummy_ctx, "HOOD", method="woodie"))

    values = result["values"]
    assert len(values) > 0
    assert {"PP", "R1", "S1", "R2", "S2"}.issubset(values[-1].keys())


def test_pivot_points_demark_with_open_column(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    monkeypatch.setattr(base, "fetch_price_frame", fake_fetch)

    result = run_tool(overlays.pivot_points(dummy_ctx, "HOOD", method="demark"))

    values = result["values"]
    assert len(values) > 0
    assert {"PP", "R1", "S1"}.issubset(values[-1].keys())


def test_pivot_points_rejects_non_positive_lookback(dummy_ctx):
    with pytest.raises(ValueError, match="lookback must be positive"):
        run(overlays.pivot_points(dummy_ctx, "HOOD", lookback=0))


def test_vwap_rejects_non_positive_length(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    monkeypatch.setattr(overlays, "fetch_price_frame", fake_fetch)

    with pytest.raises(ValueError, match="length must be positive"):
        run(overlays.vwap(dummy_ctx, "HOOD", length=0))


def test_vwap_without_length_on_daily_bars_returns_per_bar_hlc3(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data
    _patch_price_frame(monkeypatch, overlays, frame, metadata)
    result = run_tool(overlays.vwap(dummy_ctx, "HOOD"))
    assert result["mode"] == "bar"
    assert result["values"][-1]["vwap"] == pytest.approx((15 + 13 + 15) / 3)


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"interval": "1d", "upper_multiplier": 2}, "bands require an intraday interval"),
        ({"interval": "5m", "length": 3, "lower_multiplier": 2}, "length omitted"),
        ({"interval": "5m", "upper_multiplier": float("nan")}, "upper_multiplier must be nonnegative and finite"),
        ({"interval": "5m", "lower_multiplier": -2}, "lower_multiplier must be nonnegative and finite"),
        ({"interval": "5m", "lower_multiplier": float("inf")}, "lower_multiplier must be nonnegative and finite"),
    ],
)
def test_vwap_bands_validate_inputs(dummy_ctx: SchwabContext, arguments: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        run(overlays.vwap(dummy_ctx, "SPY", **arguments))


def test_vwap_band_multipliers_are_optional_in_mcp_schema() -> None:
    server = MCPServer(name="vwap-bands-test")
    overlays.register(server, allow_write=True)
    tool = next(tool for tool in run(server.list_tools()) if tool.name == "vwap")

    assert tool.annotations is not None and tool.annotations.read_only_hint
    assert tool.input_schema["required"] == ["symbol"]
    for name in ("upper_multiplier", "lower_multiplier"):
        assert tool.input_schema["properties"][name]["default"] is None


def test_vwap_raises_when_rolling_length_exceeds_history(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data
    _patch_price_frame(monkeypatch, overlays, frame, metadata)
    with pytest.raises(ValueError, match="Not enough price history"):
        run(overlays.vwap(dummy_ctx, "HOOD", length=len(frame) + 1))


def test_bollinger_bands_rejects_length_lte_one(dummy_ctx):
    with pytest.raises(ValueError, match="greater than 1"):
        run(overlays.bollinger_bands(dummy_ctx, "HOOD", length=1))


def test_bollinger_bands_rejects_non_positive_std_dev(dummy_ctx):
    with pytest.raises(ValueError, match="std_dev must be positive"):
        run(overlays.bollinger_bands(dummy_ctx, "HOOD", std_dev=0.0))


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"length": 0}, "length"),
        ({"multiplier": -1}, "multiplier"),
        ({"multiplier": float("nan")}, "multiplier"),
        ({"multiplier": float("inf")}, "multiplier"),
        ({"average_type": "unknown"}, "average_type"),
        ({"true_range_average_type": "unknown"}, "true_range_average_type"),
        ({"price_source": "volume"}, "price_source"),
    ],
)
def test_keltner_channels_validates_inputs(dummy_ctx: SchwabContext, arguments: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        run(overlays.keltner_channels(dummy_ctx, "SPY", **arguments))


def test_keltner_channels_exposes_read_only_schema() -> None:
    server = MCPServer(name="keltner-test")
    overlays.register(server, allow_write=True)
    tool = next(tool for tool in run(server.list_tools()) if tool.name == "keltner_channels")

    assert tool.annotations is not None and tool.annotations.read_only_hint
    props = tool.input_schema["properties"]
    assert props["length"]["default"] == 20
    assert props["multiplier"]["default"] == 2.0
    assert set(props["average_type"]["enum"]) == {"sma", "ema", "wma", "wilders"}
    assert set(props["true_range_average_type"]["enum"]) == set(props["average_type"]["enum"])
    assert "ohlc4" in props["price_source"]["enum"]


# ---------------------------------------------------------------------------
# trend.py — validation errors
# ---------------------------------------------------------------------------


def test_macd_rejects_non_positive_lengths(dummy_ctx):
    with pytest.raises(ValueError, match="must be positive"):
        run(trend.macd(dummy_ctx, "HOOD", fast_length=0, slow_length=26))


def test_macd_rejects_fast_gte_slow(dummy_ctx):
    with pytest.raises(ValueError, match="fast_length must be less"):
        run(trend.macd(dummy_ctx, "HOOD", fast_length=26, slow_length=12))


def test_atr_rejects_non_positive_length(dummy_ctx):
    with pytest.raises(ValueError, match="length must be a positive integer"):
        run(trend.atr(dummy_ctx, "HOOD", length=0))


def test_adx_rejects_non_positive_length(dummy_ctx):
    with pytest.raises(ValueError, match="length must be a positive integer"):
        run(trend.adx(dummy_ctx, "HOOD", length=0))


# ---------------------------------------------------------------------------
# volatility.py — _volatility_regime branches
# ---------------------------------------------------------------------------


def test_volatility_regime_very_low():
    assert volatility._volatility_regime(5.0) == "very_low"


def test_volatility_regime_low():
    assert volatility._volatility_regime(12.0) == "low"


def test_volatility_regime_normal():
    assert volatility._volatility_regime(17.0) == "normal"


def test_volatility_regime_elevated():
    assert volatility._volatility_regime(25.0) == "elevated"


def test_volatility_regime_high():
    assert volatility._volatility_regime(40.0) == "high"


def test_volatility_regime_extreme():
    assert volatility._volatility_regime(60.0) == "extreme"


def test_compute_percentile_returns_50_for_empty_series():
    assert volatility._compute_percentile(pd.Series([], dtype=float), 0.1) == 50.0


# ---------------------------------------------------------------------------
# volatility.py — historical_volatility validation
# ---------------------------------------------------------------------------


def test_historical_volatility_rejects_period_lte_one(dummy_ctx):
    with pytest.raises(ValueError, match="period must be greater than 1"):
        run(volatility.historical_volatility(dummy_ctx, "HOOD", period=1))


def test_historical_volatility_rejects_non_positive_annualize_factor(dummy_ctx):
    with pytest.raises(ValueError, match="annualize_factor must be positive"):
        run(volatility.historical_volatility(dummy_ctx, "HOOD", annualize_factor=0))


def test_historical_volatility_rejects_invalid_method(dummy_ctx):
    with pytest.raises(ValueError, match="Invalid method"):
        run(volatility.historical_volatility(dummy_ctx, "HOOD", method="bogus"))


def test_historical_volatility_raises_on_empty_frame(monkeypatch, dummy_ctx):
    async def fake_fetch(ctx, symbol, **kwargs):
        meta = {
            "symbol": symbol,
            "interval": "1d",
            "start": None,
            "end": "2024-01-01T00:00:00+00:00",
            "bars_requested": None,
            "empty": True,
            "candles_returned": 0,
        }
        return pd.DataFrame(), meta

    monkeypatch.setattr(volatility, "fetch_price_frame", fake_fetch)

    with pytest.raises(ValueError, match="no data"):
        run(volatility.historical_volatility(dummy_ctx, "HOOD", period=5))


def test_historical_volatility_parkinson_raises_on_insufficient_data(monkeypatch, dummy_ctx, ohlcv_data):
    frame, metadata = ohlcv_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame.iloc[:1], metadata

    monkeypatch.setattr(volatility, "fetch_price_frame", fake_fetch)

    with pytest.raises(ValueError, match="Not enough high/low"):
        run(volatility.historical_volatility(dummy_ctx, "HOOD", period=3, method="parkinson"))


def test_historical_volatility_log_returns_method(monkeypatch, dummy_ctx, price_data):
    frame, metadata = price_data

    async def fake_fetch(ctx, symbol, **kwargs):
        return frame, metadata

    monkeypatch.setattr(volatility, "fetch_price_frame", fake_fetch)

    result = run_tool(volatility.historical_volatility(dummy_ctx, "HOOD", period=3, method="log_returns"))

    assert result["method"] == "log_returns"
    assert result["daily_vol"] > 0
    assert result["annualized_vol"] > 0


@pytest.mark.parametrize(
    "method, annualized, bar_vol",
    [("close_to_close", 20.98, 1.321324), ("log_returns", 20.96, 1.320380)],
)
def test_historical_volatility_matches_spy_parity_fixture(
    monkeypatch: pytest.MonkeyPatch, dummy_ctx: SchwabContext, method: str, annualized: float, bar_vol: float
) -> None:
    closes = [
        716.70,
        728.32,
        732.92,
        739.05,
        738.86,
        739.18,
        728.08,
        721.14,
        724.36,
        724.75,
        703.50,
        705.29,
        697.43,
        688.57,
        696.15,
        719.14,
        727.39,
        731.48,
        728.70,
        734.44,
        740.23,
    ]
    index = pd.bdate_range(end="2026-12-24", periods=len(closes), tz="UTC")
    frame = pd.DataFrame({"close": closes}, index=index)
    metadata = {"symbol": "SPY", "interval": "1d", "start": None, "end": None, "candles_returned": len(frame)}
    _patch_price_frame(monkeypatch, volatility, frame, metadata)

    result = run_tool(volatility.historical_volatility(dummy_ctx, "SPY", method=method, percentile_lookback=1))

    assert result["annualized_vol"] == annualized
    assert result["bar_vol"] == bar_vol


def test_historical_volatility_close_to_close_raises_on_insufficient_returns(monkeypatch, dummy_ctx, price_data):
    frame, metadata = price_data

    async def fake_fetch(ctx, symbol, **kwargs):
        # Only 2 rows → 1 return value, not enough for period=3
        return frame.iloc[:2], metadata

    monkeypatch.setattr(volatility, "fetch_price_frame", fake_fetch)

    with pytest.raises(ValueError):
        run(volatility.historical_volatility(dummy_ctx, "HOOD", period=3, method="close_to_close"))


# ---------------------------------------------------------------------------
# volatility.py — expected_move error paths
# ---------------------------------------------------------------------------


def test_expected_move_raises_on_non_positive_put_price(dummy_ctx):
    with pytest.raises(ValueError, match="put_price must be positive"):
        run(
            volatility.expected_move(
                dummy_ctx,
                "HOOD",
                call_price=1.0,
                put_price=-0.5,
                underlying_price=100.0,
            )
        )


def test_expected_move_raises_when_underlying_is_zero(monkeypatch, dummy_ctx):
    async def fake_fetch(ctx, symbol, **kwargs):
        index = pd.date_range("2024-01-01", periods=1, tz="UTC")
        frame = pd.DataFrame({"close": [0.0]}, index=index)
        meta = {
            "symbol": symbol,
            "interval": "1d",
            "start": None,
            "end": "2024-01-01T00:00:00+00:00",
            "bars_requested": None,
            "empty": False,
            "candles_returned": 1,
        }
        return frame, meta

    async def fake_call(func, *args, **kwargs):
        # Return chain with no underlyingPrice so underlying falls back to price history
        return {"callExpDateMap": {}, "putExpDateMap": {}}

    monkeypatch.setattr(volatility, "call", fake_call)
    monkeypatch.setattr(volatility, "fetch_price_frame", fake_fetch)

    with pytest.raises(ValueError, match="underlying_price must be positive"):
        run(volatility.expected_move(dummy_ctx, "HOOD"))


def test_expected_move_raises_when_no_atm_contracts(monkeypatch, dummy_ctx):
    async def fake_call(func, *args, **kwargs):
        return {
            "underlyingPrice": 100.0,
            "callExpDateMap": {},
            "putExpDateMap": {},
        }

    async def fail_fetch(*args, **kwargs):  # pragma: no cover
        raise AssertionError("should not fetch price history")

    monkeypatch.setattr(volatility, "call", fake_call)
    monkeypatch.setattr(volatility, "fetch_price_frame", fail_fetch)

    with pytest.raises(ValueError, match="Unable to locate at-the-money"):
        run(volatility.expected_move(dummy_ctx, "HOOD"))


def test_expected_move_raises_when_chain_response_bad_type(monkeypatch, dummy_ctx):
    async def fake_call(func, *args, **kwargs):
        return "not-a-mapping"

    monkeypatch.setattr(volatility, "call", fake_call)

    with pytest.raises(TypeError, match="Unexpected option chain response"):
        run(volatility.expected_move(dummy_ctx, "HOOD"))


def test_expected_move_selects_closer_strike_when_multiple(monkeypatch, dummy_ctx):
    """The default selection uses the strike nearest the underlying price."""
    chain_payload = {
        "underlyingPrice": 100.0,
        "callExpDateMap": {
            "2024-11-15:28": {
                "99.0": [{"mark": 2.0}],
                "110.0": [{"mark": 0.5}],
            }
        },
        "putExpDateMap": {
            "2024-11-15:28": {
                "99.0": [{"mark": 1.8}],
                "110.0": [{"mark": 0.4}],
            }
        },
    }

    async def fake_call(func, *args, **kwargs):
        return chain_payload

    async def fail_fetch(*args, **kwargs):  # pragma: no cover
        raise AssertionError("should not fetch price history")

    monkeypatch.setattr(volatility, "call", fake_call)
    monkeypatch.setattr(volatility, "fetch_price_frame", fail_fetch)

    result = run_tool(volatility.expected_move(dummy_ctx, "HOOD"))

    # 99 is closer to 100 than 110, so mark=2.0 call and 1.8 put are selected
    assert result["call_price"] == pytest.approx(2.0)
    assert result["put_price"] == pytest.approx(1.8)


def test_option_price_falls_back_to_last_price():
    """_option_price uses last/lastPrice/closePrice when mark/bid+ask absent."""
    contract = {"last": 1.75}
    assert volatility._option_price(contract) == (1.75, "last")


def test_option_price_raises_when_no_price_available():
    with pytest.raises(ValueError, match="missing price information"):
        volatility._option_price({})


def test_positive_number_rejects_bad_values():
    assert volatility._positive_number("not-a-number") is None
    assert volatility._positive_number(None) is None
    assert volatility._positive_number(-1.0) is None


def test_expected_move_raises_when_atm_strike_has_no_matching_put(monkeypatch, dummy_ctx):
    """Calls exist but no matching put for any expiry key → ValueError."""
    chain_payload = {
        "underlyingPrice": 100.0,
        "callExpDateMap": {
            "2024-11-15:28": {
                "100.0": [{"mark": 2.0}],
            }
        },
        "putExpDateMap": {},  # no expiry key at all
    }

    async def fake_call(func, *args, **kwargs):
        return chain_payload

    async def fail_fetch(*args, **kwargs):  # pragma: no cover
        raise AssertionError("should not fetch price history")

    monkeypatch.setattr(volatility, "call", fake_call)
    monkeypatch.setattr(volatility, "fetch_price_frame", fail_fetch)

    with pytest.raises(ValueError, match="Unable to locate at-the-money"):
        run(volatility.expected_move(dummy_ctx, "HOOD"))


def test_register_warns_when_ta_extra_missing(monkeypatch, caplog):
    """A missing ta extra is visible at the default log level, not silent."""
    from schwab_mcp.tools import technical

    monkeypatch.setattr(technical, "_pandas_ta", None)
    server = MCPServer(name="t")

    with caplog.at_level(logging.WARNING, logger=technical.__name__):
        technical.register(server, allow_write=False)

    assert "schwab-mcp-plus[ta]" in caplog.text
