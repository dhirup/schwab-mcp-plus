"""Overlay indicator tools: VWAP, pivot points, Bollinger Bands, Keltner Channels."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Annotated, Any, Literal, cast

import pandas as pd
from mcp.server.mcpserver import MCPServer
from pydantic import Field

from schwab_mcp.context import SchwabContext
from schwab_mcp.tools._registration import register_tool
from schwab_mcp.tools.utils import JSONType

from ._sessions import EASTERN, SessionWindow
from .base import (
    EndTime,
    Interval,
    Points,
    StartTime,
    Symbol,
    compute_frame_indicator,
    compute_window,
    ensure_columns,
    fetch_completed_months,
    fetch_price_frame,
    frame_to_json,
    history_details,
    normalize_interval,
    pandas_ta,
    requested_points,
    series_to_json,
    true_range,
)

__all__ = ["register"]

# pandas_ta_classic (the pinned indicator library, aliased as `pandas_ta` in
# .base) has no `pivot_points` attribute under any version we've run against
# (confirmed empty on 0.3.59 — no top-level function, no submodule), so the
# indicator is computed directly below instead.

_PIVOT_METHODS = ("standard", "fibonacci", "camarilla", "woodie", "demark", "thinkorswim")
_VWAP_COLUMNS = ("high", "low", "close", "volume")
_NOMINAL_SESSION_MINUTES = 390
_KELTNER_AVERAGES = {"sma": "sma", "ema": "ema", "wma": "wma", "wilders": "rma"}
_KELTNER_PRICE_COLUMNS = {
    "close": ("close",),
    "open": ("open",),
    "high": ("high",),
    "low": ("low",),
    "hl2": ("high", "low"),
    "hlc3": ("high", "low", "close"),
    "ohlc4": ("open", "high", "low", "close"),
}
_KeltnerAverage = Literal["sma", "ema", "wma", "wilders"]
_KeltnerPrice = Literal["close", "open", "high", "low", "hl2", "hlc3", "ohlc4"]


def _compute_pivot_points(frame: pd.DataFrame, *, method: str, lookback: int | None) -> pd.DataFrame:
    """Compute floor-trader pivot levels from the prior period's H/L/C."""
    method = method.lower()
    if method not in _PIVOT_METHODS:
        raise ValueError(f"Unsupported pivot method '{method}'. Choose from: {', '.join(_PIVOT_METHODS)}.")

    window = lookback if lookback and lookback > 0 else 1
    high = frame["high"].rolling(window=window).max().shift(1)
    low = frame["low"].rolling(window=window).min().shift(1)
    close = frame["close"].shift(1)
    diff = high - low

    result = pd.DataFrame(index=frame.index)

    if method in ("standard", "thinkorswim"):
        pp = (high + low + close) / 3
        result["PP"] = pp
        result["R1"] = 2 * pp - low
        result["S1"] = 2 * pp - high
        result["R2"] = pp + diff
        result["S2"] = pp - diff
        if method == "thinkorswim":
            result["R3"] = pp + 2 * diff
            result["S3"] = pp - 2 * diff
        else:
            result["R3"] = high + 2 * (pp - low)
            result["S3"] = low - 2 * (high - pp)
    elif method == "fibonacci":
        pp = (high + low + close) / 3
        result["PP"] = pp
        result["R1"] = pp + 0.382 * diff
        result["S1"] = pp - 0.382 * diff
        result["R2"] = pp + 0.618 * diff
        result["S2"] = pp - 0.618 * diff
        result["R3"] = pp + diff
        result["S3"] = pp - diff
    elif method == "camarilla":
        result["PP"] = (high + low + close) / 3
        result["R1"] = close + diff * 1.1 / 12
        result["S1"] = close - diff * 1.1 / 12
        result["R2"] = close + diff * 1.1 / 6
        result["S2"] = close - diff * 1.1 / 6
        result["R3"] = close + diff * 1.1 / 4
        result["S3"] = close - diff * 1.1 / 4
        result["R4"] = close + diff * 1.1 / 2
        result["S4"] = close - diff * 1.1 / 2
    elif method == "woodie":
        pp = (high + low + 2 * close) / 4
        result["PP"] = pp
        result["R1"] = 2 * pp - low
        result["S1"] = 2 * pp - high
        result["R2"] = pp + diff
        result["S2"] = pp - diff
    else:  # demark
        if "open" not in frame.columns:
            raise ValueError("demark pivot method requires an 'open' column in price history.")
        open_ = frame["open"].shift(1)
        x = high + low + 2 * close  # close == open case
        x = x.mask(close < open_, high + 2 * low + close)
        x = x.mask(close > open_, 2 * high + low + close)
        pp = x / 4
        result["PP"] = pp
        result["R1"] = x / 2 - low
        result["S1"] = x / 2 - high

    return result


def _session_vwap_std_dev(typical: pd.Series, volume: pd.Series, session_dates: pd.Series) -> pd.Series:
    """Compute cumulative volume-weighted population deviation using centered online moments."""
    deviations = []
    previous_session = None
    anchor = mean = variance = total_weight = 0.0
    for price, weight, session in zip(typical, volume.fillna(0), session_dates, strict=True):
        if session != previous_session:
            previous_session = session
            anchor = mean = variance = total_weight = 0.0
        if weight > 0:
            if total_weight == 0:
                anchor = price
            new_total = total_weight + weight
            prior_fraction, new_fraction = total_weight / new_total, weight / new_total
            delta = (price - anchor) - mean
            # Merge the running population variance with the one-price distribution of this bar.
            variance = prior_fraction * variance + prior_fraction * new_fraction * delta * delta
            mean += new_fraction * delta
            total_weight = new_total
        deviations.append(math.sqrt(variance) if total_weight > 0 else math.nan)
    return pd.Series(deviations, index=typical.index)


async def vwap(
    ctx: SchwabContext,
    symbol: Symbol,
    length: Annotated[
        int | None, "Rolling window in bars. Omit for session VWAP intraday or per-bar HLC3 otherwise."
    ] = None,
    interval: Interval = "1d",
    start: StartTime = None,
    end: EndTime = None,
    points: Points = None,
    upper_multiplier: Annotated[
        float | None,
        Field(
            ge=0,
            allow_inf_nan=False,
            strict=True,
            description="Upper band deviations for intraday session VWAP. If only the lower multiplier is specified, defaults to 2.",
        ),
    ] = None,
    lower_multiplier: Annotated[
        float | None,
        Field(
            ge=0,
            allow_inf_nan=False,
            strict=True,
            description="Lower band deviations as a nonnegative distance. If only the upper multiplier is specified, defaults to 2.",
        ),
    ] = None,
) -> JSONType:
    """Compute HLC3 volume-weighted prices from Schwab candles.

    Intraday values use the XNYS regular-session calendar, including early closes.
    Rolling windows can cross sessions. Default intraday VWAP resets at the
    session open and reports when the available candles leave it incomplete.
    Supply either multiplier to add volume-weighted standard deviation bands
    to intraday session VWAP. Omit length when requesting bands.
    """
    if length is not None and (type(length) is not int or length <= 0):
        raise ValueError("length must be positive when provided")

    limit = requested_points(points)
    interval_key = normalize_interval(interval)
    bar_minutes = int(interval_key[:-1]) if interval_key.endswith("m") else None
    bands_requested = upper_multiplier is not None or lower_multiplier is not None
    if bands_requested and (length is not None or bar_minutes is None):
        raise ValueError("VWAP bands require an intraday interval with length omitted (session VWAP).")
    for name, multiplier in (("upper_multiplier", upper_multiplier), ("lower_multiplier", lower_multiplier)):
        if multiplier is not None and (isinstance(multiplier, bool) or not math.isfinite(multiplier) or multiplier < 0):
            raise ValueError(f"{name} must be nonnegative and finite")

    if length is not None:
        mode = "rolling"
        bars = length + limit - 1
    elif bar_minutes is not None:
        mode = "session"
        # Budget a full session before the requested points so the first
        # output can usually be calculated from the actual session open.
        bars = _NOMINAL_SESSION_MINUTES // bar_minutes + limit - 1
    else:
        mode = "bar"
        bars = limit

    frame, metadata = await fetch_price_frame(
        ctx,
        symbol,
        interval=interval_key,
        start=start,
        end=end,
        bars=bars,
        extended_hours=False if bar_minutes is not None else None,
        minimum_bars=length or 1,
        preserve_empty_candles=True,
    )

    if frame.empty:
        raise ValueError("No price history is available for the requested VWAP session or interval.")
    if length is not None and len(frame) < length:
        raise ValueError(f"Not enough price history to compute a {length}-bar rolling VWAP.")
    ensure_columns(frame, _VWAP_COLUMNS)

    prices = frame[list(_VWAP_COLUMNS)].replace([float("inf"), float("-inf")], float("nan"))
    high = cast(pd.Series, prices["high"])
    low = cast(pd.Series, prices["low"])
    close = cast(pd.Series, prices["close"])
    volume = cast(pd.Series, prices["volume"])
    valid = prices.notna().all(axis=1) & volume.ge(0) & high.ge(low)
    volume = volume.where(valid)
    if not volume.gt(0).any():
        raise ValueError("Price history includes no positive volume on valid bars, so VWAP cannot be computed.")
    typical = high.add(low).add(close).div(3)
    weighted = typical.mul(volume)

    complete = dispersion = None
    windows: list[SessionWindow] = metadata.get("session_windows", [])
    if length is not None:
        weight_sum = cast(pd.Series, volume.rolling(length, min_periods=length).sum())
        price_sum = cast(pd.Series, weighted.rolling(length, min_periods=length).sum())
    elif bar_minutes is not None:
        if not windows:
            raise ValueError("Cannot determine the regular-session open for VWAP.")
        times = frame.index.to_series()
        session_dates = times.dt.tz_convert(EASTERN).dt.date
        opens = {window.opened.astimezone(EASTERN).date(): window.opened for window in windows}
        open_bar = times.eq(session_dates.map(opens))
        weight_sum = cast(pd.Series, volume.groupby(session_dates).cumsum())
        price_sum = cast(pd.Series, weighted.groupby(session_dates).cumsum())
        adjacent = times.diff().eq(pd.Timedelta(minutes=bar_minutes))
        from_open = adjacent.where(session_dates.duplicated(), open_bar) & valid
        complete = from_open.groupby(session_dates).cummin()
        if bands_requested:
            dispersion = _session_vwap_std_dev(typical, volume, session_dates)
    else:
        weight_sum, price_sum = volume, weighted

    vwap_series = cast(pd.Series, price_sum.div(weight_sum.where(weight_sum.gt(0))))
    vwap_series = vwap_series.replace([float("inf"), float("-inf")], float("nan"))
    values = series_to_json(vwap_series, limit=limit, value_key="vwap")
    if not values:
        raise ValueError("Not enough valid price history to compute VWAP with positive volume in its window.")

    history_metadata = {**metadata, "usable_bars": int(valid.sum())}
    if mode == "session":
        # The automatic fetch budget is not a session warm-up requirement.
        history_metadata["bars_requested"] = None
    history = history_details(history_metadata, points=limit, returned=len(values))
    if complete is not None:
        for row in values:
            row["complete_from_open"] = bool(complete.loc[pd.Timestamp(row["timestamp"])])
        if any(not row["complete_from_open"] for row in values):
            history.setdefault("warnings", []).append(
                "Session VWAP includes partial values due to missing or invalid bars since the regular open."
            )
        latest = windows[-1]
        observed = int(valid.loc[latest.first_bar : latest.last_bar].sum())
        history["latest_session"] = {
            "open": latest.opened.isoformat(),
            "close": latest.closed.isoformat(),
            "expected_bars": latest.expected_bars,
            "usable_bars": observed,
        }
        if observed < latest.expected_bars:
            history.setdefault("warnings", []).append(
                f"Latest regular session has {observed} of {latest.expected_bars} expected candles in the requested window."
            )

    response: dict[str, JSONType] = {
        "symbol": metadata["symbol"],
        "interval": metadata["interval"],
        "length": length,
        "mode": mode,
        "anchor": "session_open" if mode == "session" else None,
        "session": "us_equity_regular" if bar_minutes is not None else "provider_bars",
        "session_timezone": EASTERN.key if bar_minutes is not None else None,
        "price_basis": "hlc3",
        "volume_basis": "bar_volume",
        "start": metadata["start"],
        "end": metadata["end"],
        "values": values,
        "candles": metadata["candles_returned"],
        "history": history,
    }
    if dispersion is not None:
        upper = 2.0 if upper_multiplier is None else upper_multiplier
        lower = 2.0 if lower_multiplier is None else lower_multiplier
        for row in values:
            timestamp = pd.Timestamp(row["timestamp"])
            deviation = float(dispersion.loc[timestamp])
            center = float(vwap_series.loc[timestamp])
            upper_band, lower_band = center + upper * deviation, center - lower * deviation
            if not all(map(math.isfinite, (deviation, upper_band, lower_band))):
                raise ValueError("VWAP bands exceed the supported numeric range.")
            row.update(std_dev=round(deviation, 6), upper_band=round(upper_band, 6), lower_band=round(lower_band, 6))
        response["bands"] = {
            "variance": "volume_weighted_population",
            "upper_multiplier": upper,
            "lower_multiplier": lower,
        }
    return response


async def _monthly_pivot_points(
    ctx: SchwabContext,
    symbol: str,
    *,
    method: str,
    lookback: int | None,
    start: str | None,
    end: str | None,
    points: Points,
    columns: tuple[str, ...],
) -> JSONType:
    limit = requested_points(points)
    window = lookback or 1
    frame, metadata, target = await fetch_completed_months(ctx, symbol, start=start, end=end, months=window + limit - 1)
    if any(column not in frame for column in columns):
        raise ValueError("Monthly pivot points require price history with " + ", ".join(columns))
    valid = frame[list(columns)].notna().all(axis=1) & frame["high"].ge(frame["low"])
    if window >= len(frame) or not valid.iloc[-window - 1 : -1].all():
        raise ValueError(
            f"Monthly pivots for {target} require {window} consecutive completed calendar month(s) through {target - 1}."
        )
    frame = cast(pd.DataFrame, frame.where(valid, axis=0))
    levels = _compute_pivot_points(frame, method=method, lookback=lookback)
    levels = levels.replace([float("inf"), float("-inf")], float("nan")).dropna()
    if target not in levels.index:
        raise ValueError("Monthly pivot levels exceed the supported numeric range.")

    levels.index = pd.DatetimeIndex(pd.PeriodIndex(levels.index).to_timestamp()).tz_localize(EASTERN)
    values = frame_to_json(levels, limit=limit)
    for row in values:
        month = cast(pd.Period, pd.Period(row["timestamp"][:7], freq="M"))
        row.update(pivot_month=str(month), reference_month=str(month - 1), reference_start_month=str(month - window))
    history = history_details(
        {**metadata, "minimum_bars": window, "usable_bars": int(valid.sum())}, points=limit, returned=len(values)
    )
    return {
        "symbol": metadata["symbol"],
        "interval": "1mo",
        "method": method,
        "lookback": lookback,
        "start": metadata["start"],
        "end": metadata["end"],
        "candles": metadata["candles_returned"],
        "values": values,
        "history": history,
    }


async def pivot_points(
    ctx: SchwabContext,
    symbol: Symbol,
    method: Annotated[
        str,
        "Pivot method: standard, fibonacci, camarilla, woodie, demark, or thinkorswim (daily, one prior bar).",
    ] = "standard",
    lookback: Annotated[int | None, "Number of prior periods to consider"] = None,
    interval: Annotated[
        str, Field(description="Pivot interval: 1m, 5m, 10m, 15m, 30m, 1d, 1w, or 1mo for calendar months.")
    ] = "1d",
    start: StartTime = None,
    end: EndTime = None,
    points: Points = None,
) -> JSONType:
    """Compute pivot point support and resistance levels. Use 1mo for completed calendar-month references."""
    if lookback is not None and lookback <= 0:
        raise ValueError("lookback must be positive when provided")
    if method.lower() == "thinkorswim" and (interval.strip().lower() != "1d" or lookback not in (None, 1)):
        raise ValueError("The thinkorswim pivot method requires interval='1d' and a lookback of one prior bar.")

    columns = ("high", "low", "close", "open") if method.lower() == "demark" else ("high", "low", "close")
    if interval.strip().lower() == "1mo":
        if method.lower() not in _PIVOT_METHODS:
            raise ValueError(f"Unsupported pivot method '{method}'. Choose from: {', '.join(_PIVOT_METHODS)}.")
        return await _monthly_pivot_points(
            ctx,
            symbol,
            method=method,
            lookback=lookback,
            start=start,
            end=end,
            points=points,
            columns=columns,
        )

    minimum_bars = (lookback or 1) + 1

    return await compute_frame_indicator(
        ctx,
        symbol,
        indicator_fn=lambda frame: _compute_pivot_points(frame, method=method, lookback=lookback),
        indicator_name="pivot_points",
        interval=interval,
        start=start,
        end=end,
        bars=minimum_bars,
        minimum_bars=minimum_bars,
        points=points,
        required_columns=columns,
        extra_metadata={"method": method, "lookback": lookback},
    )


async def bollinger_bands(
    ctx: SchwabContext,
    symbol: Symbol,
    length: Annotated[int, "Number of periods used to compute the middle band"] = 20,
    std_dev: Annotated[float, "Standard deviation multiplier"] = 2.0,
    ma_mode: Annotated[str, "Moving average mode (e.g. sma, ema)"] = "sma",
    interval: Interval = "1d",
    start: StartTime = None,
    end: EndTime = None,
    points: Points = None,
) -> JSONType:
    """Compute Bollinger Bands for Schwab price history."""
    if length <= 1:
        raise ValueError("length must be greater than 1 for Bollinger Bands")
    if std_dev <= 0:
        raise ValueError("std_dev must be positive")

    return await compute_frame_indicator(
        ctx,
        symbol,
        indicator_fn=lambda frame: pandas_ta.bbands(
            frame["close"],
            length=length,
            std=std_dev,
            mamode=ma_mode,
        ),
        indicator_name="bbands",
        interval=interval,
        start=start,
        end=end,
        bars=compute_window(length, multiplier=3, min_padding=20),
        minimum_bars=length,
        points=points,
        extra_metadata={"length": length, "std_dev": std_dev, "ma_mode": ma_mode},
    )


async def keltner_channels(
    ctx: SchwabContext,
    symbol: Symbol,
    length: Annotated[
        int, Field(gt=0, strict=True, description="Number of bars for both the centerline and true-range averages.")
    ] = 20,
    multiplier: Annotated[
        float, Field(gt=0, strict=True, allow_inf_nan=False, description="Positive ATR multiplier for each band.")
    ] = 2.0,
    price_source: Annotated[_KeltnerPrice, Field(description="Price used for the centerline.")] = "close",
    average_type: Annotated[_KeltnerAverage, Field(description="Centerline moving average.")] = "ema",
    true_range_average_type: Annotated[
        _KeltnerAverage, Field(description="Moving average applied to true range.")
    ] = "wilders",
    interval: Interval = "1d",
    start: StartTime = None,
    end: EndTime = None,
    points: Points = None,
) -> JSONType:
    """Compute a price moving average with upper and lower bands offset by a multiple of averaged true range."""
    if type(length) is not int or length < 1:
        raise ValueError("length must be a positive integer")
    if isinstance(multiplier, bool) or not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("multiplier must be positive and finite")
    if average_type not in _KELTNER_AVERAGES or true_range_average_type not in _KELTNER_AVERAGES:
        raise ValueError("average_type and true_range_average_type must be sma, ema, wma, or wilders")
    if price_source not in _KELTNER_PRICE_COLUMNS:
        raise ValueError("price_source must be close, open, high, low, hl2, hlc3, or ohlc4")

    price_columns = _KELTNER_PRICE_COLUMNS[price_source]
    required_columns = ("high", "low", "close", "open") if "open" in price_columns else ("high", "low", "close")

    def compute_channel(frame: pd.DataFrame) -> pd.DataFrame | None:
        price = frame[price_columns[0]] if len(price_columns) == 1 else frame[list(price_columns)].mean(axis=1)
        middle = pandas_ta.ma(_KELTNER_AVERAGES[average_type], price, length=length)
        average_range = pandas_ta.ma(_KELTNER_AVERAGES[true_range_average_type], true_range(frame), length=length)
        if middle is None or average_range is None:
            return None
        width = average_range * multiplier
        return pd.DataFrame({"middle": middle, "upper": middle + width, "lower": middle - width})

    minimum_bars = length + 1  # True range requires a prior close.
    recursive = {average_type, true_range_average_type} & {"ema", "wilders"}
    bars = compute_window(minimum_bars, multiplier=6) if recursive else minimum_bars
    return await compute_frame_indicator(
        ctx,
        symbol,
        indicator_fn=compute_channel,
        indicator_name="keltner_channels",
        interval=interval,
        start=start,
        end=end,
        bars=bars,
        minimum_bars=minimum_bars,
        points=points,
        required_columns=required_columns,
        extra_metadata={
            "length": length,
            "multiplier": multiplier,
            "price_source": price_source,
            "average_type": average_type,
            "true_range_average_type": true_range_average_type,
        },
    )


def register(
    server: MCPServer,
    *,
    allow_write: bool,
    result_transform: Callable[[Any], Any] | None = None,
) -> None:
    """Register overlay indicator tools with the MCP server."""
    _ = allow_write
    register_tool(server, vwap, result_transform=result_transform)
    register_tool(server, pivot_points, result_transform=result_transform)
    register_tool(server, bollinger_bands, result_transform=result_transform)
    register_tool(server, keltner_channels, result_transform=result_transform)
