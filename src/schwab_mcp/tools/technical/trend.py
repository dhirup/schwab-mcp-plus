"""Trend indicator tools: MACD, ATR, ADX."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any, cast

import pandas as pd
from mcp.server.mcpserver import MCPServer

from schwab_mcp.context import SchwabContext
from schwab_mcp.tools._registration import register_tool
from schwab_mcp.tools.utils import JSONType

from .base import (
    EndTime,
    Interval,
    Points,
    StartTime,
    Symbol,
    compute_frame_indicator,
    compute_series_indicator,
    compute_window,
    pandas_ta,
)

__all__ = ["register"]


def _simple_adx(frame: pd.DataFrame, length: int) -> pd.DataFrame:
    """Use simple averages for true range, directional movement, and DX."""
    high, low = frame["high"], frame["low"]
    previous_close = frame["close"].shift(1)
    ranges = pd.concat([high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1)
    true_range = cast(pd.Series, ranges.max(axis=1, skipna=False))
    up = high.diff()
    down = -low.diff()
    plus_movement = up.where((up > down) & (up > 0), 0.0)
    minus_movement = down.where((down > up) & (down > 0), 0.0)

    movements = pd.DataFrame({"range": true_range, "plus": plus_movement, "minus": minus_movement})
    averages = cast(pd.DataFrame, movements.rolling(length).mean())
    average_range = averages["range"]
    # Zero range implies zero directional movement. Keep warm-up NaNs.
    range_divisor = average_range.mask(average_range == 0, 1.0)
    plus_di = averages["plus"].mul(100).div(range_divisor)
    minus_di = averages["minus"].mul(100).div(range_divisor)
    di_sum = plus_di.add(minus_di)
    dx = plus_di.sub(minus_di).abs().mul(100).div(di_sum.mask(di_sum == 0, 1.0))

    return pd.DataFrame(
        {f"ADX_{length}": dx.rolling(length).mean(), f"DMP_{length}": plus_di, f"DMN_{length}": minus_di}
    )


async def macd(
    ctx: SchwabContext,
    symbol: Symbol,
    fast_length: Annotated[int, "Number of fast EMA periods"] = 12,
    slow_length: Annotated[int, "Number of slow EMA periods"] = 26,
    signal_length: Annotated[int, "Signal line EMA periods"] = 9,
    interval: Interval = "1d",
    start: StartTime = None,
    end: EndTime = None,
    points: Points = None,
) -> JSONType:
    """Compute the Moving Average Convergence Divergence (MACD) indicator."""
    if fast_length <= 0 or slow_length <= 0 or signal_length <= 0:
        raise ValueError("MACD lengths must be positive integers")
    if fast_length >= slow_length:
        raise ValueError("fast_length must be less than slow_length")

    return await compute_frame_indicator(
        ctx,
        symbol,
        indicator_fn=lambda frame: pandas_ta.macd(
            frame["close"],
            fast=fast_length,
            slow=slow_length,
            signal=signal_length,
        ),
        indicator_name="macd",
        interval=interval,
        start=start,
        end=end,
        bars=compute_window(slow_length + signal_length - 1, multiplier=5, min_padding=20),
        minimum_bars=slow_length + signal_length - 1,
        points=points,
        extra_metadata={
            "fast_length": fast_length,
            "slow_length": slow_length,
            "signal_length": signal_length,
        },
    )


async def atr(
    ctx: SchwabContext,
    symbol: Symbol,
    length: Annotated[int, "Number of periods used to compute ATR"] = 14,
    interval: Interval = "1d",
    start: StartTime = None,
    end: EndTime = None,
    points: Points = None,
) -> JSONType:
    """Compute the Average True Range (ATR) for Schwab price history."""
    if length <= 0:
        raise ValueError("length must be a positive integer")

    return await compute_series_indicator(
        ctx,
        symbol,
        indicator_fn=lambda frame: pandas_ta.atr(
            high=frame["high"],
            low=frame["low"],
            close=frame["close"],
            length=length,
        ),
        indicator_name="atr",
        interval=interval,
        start=start,
        end=end,
        bars=compute_window(length + 1, multiplier=6, min_padding=20),
        minimum_bars=length + 1,
        points=points,
        value_key=f"atr_{length}",
        required_columns=("high", "low", "close"),
        extra_metadata={"length": length},
    )


async def adx(
    ctx: SchwabContext,
    symbol: Symbol,
    length: Annotated[int, "Number of periods used to compute ADX"] = 14,
    interval: Interval = "1d",
    start: StartTime = None,
    end: EndTime = None,
    points: Points = None,
    average_type: Annotated[
        str, "Smoothing for true range, directional movement and DX: wilders (default) or simple."
    ] = "wilders",
) -> JSONType:
    """Compute the Average Directional Index (ADX) for Schwab price history."""
    if length <= 0:
        raise ValueError("length must be a positive integer")
    average_key = average_type.strip().lower()
    if average_key not in ("wilders", "simple"):
        raise ValueError("average_type must be 'wilders' or 'simple'")

    def compute_adx(frame: pd.DataFrame) -> pd.DataFrame | None:
        if average_key == "simple":
            return _simple_adx(frame, length)
        return pandas_ta.adx(high=frame["high"], low=frame["low"], close=frame["close"], length=length)

    return await compute_frame_indicator(
        ctx,
        symbol,
        indicator_fn=compute_adx,
        indicator_name="adx",
        interval=interval,
        start=start,
        end=end,
        bars=2 * length if average_key == "simple" else compute_window(length, multiplier=8, min_padding=20),
        minimum_bars=2 * length,
        points=points,
        required_columns=("high", "low", "close"),
        extra_metadata={"length": length, "average_type": average_key},
    )


def register(
    server: MCPServer,
    *,
    allow_write: bool,
    result_transform: Callable[[Any], Any] | None = None,
) -> None:
    """Register trend indicator tools with the MCP server."""
    _ = allow_write
    register_tool(server, macd, result_transform=result_transform)
    register_tool(server, atr, result_transform=result_transform)
    register_tool(server, adx, result_transform=result_transform)
