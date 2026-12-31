"""Two-anchor Fibonacci retracements and extensions."""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal, cast

import pandas as pd
from mcp.server.mcpserver import MCPServer
from pydantic import Field

from schwab_mcp.context import SchwabContext
from schwab_mcp.tools._registration import register_tool
from schwab_mcp.tools.utils import JSONType

from . import base
from ._sessions import EASTERN

_Direction = Literal["up", "down"]
_SwingKind = Literal["high", "low"]
_Price = Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)]
_Bars = Annotated[int, Field(gt=0, strict=True)]
_ExtensionRatio = Annotated[float, Field(gt=1, strict=True, allow_inf_nan=False)]
_RETRACEMENTS = (0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0)
_EXTENSIONS = (1.272, 1.618, 2.0, 2.618)
_PRICE_COLUMNS = ("high", "low")


@dataclass(frozen=True)
class _Anchor:
    kind: _SwingKind
    price: float
    timestamp: dt.datetime | None
    confirmed_at: dt.datetime | None = None

    def as_json(self) -> dict[str, JSONType]:
        return {
            "price": self.price,
            "timestamp": self.timestamp.isoformat() if self.timestamp is not None else None,
            "confirmed_at": self.confirmed_at.isoformat() if self.confirmed_at is not None else None,
        }


def _timestamp(value: str, argument: str) -> dt.datetime:
    try:
        raw = value[:-1] + "+00:00" if value.endswith("Z") else value
        parsed = dt.datetime.fromisoformat(raw)
        return parsed.replace(tzinfo=dt.timezone.utc) if parsed.tzinfo is None else parsed.astimezone(dt.timezone.utc)
    except (ValueError, OverflowError):
        raise ValueError(f"{argument} must be an ISO 8601 date or timestamp") from None


def _bar_completion(timestamp: dt.datetime, interval: str) -> dt.datetime:
    if interval.endswith("m"):
        return timestamp + dt.timedelta(minutes=int(interval[:-1]))
    date = timestamp.date()
    if interval == "1w":
        date += dt.timedelta(days=4 - date.weekday())
    return dt.datetime.combine(date, dt.time(20), EASTERN).astimezone(dt.timezone.utc)


def _latest_swing(
    frame: pd.DataFrame, depth: int, direction: _Direction | None, interval: str, as_of: dt.datetime
) -> tuple[_Anchor, _Anchor]:
    high, low = frame["high"], frame["low"]
    # A candidate is usable only after both neighboring windows have completed.
    high_is_pivot = high.gt(high.shift(1).rolling(depth).max()) & high.gt(high.shift(-depth).rolling(depth).max())
    low_is_pivot = low.lt(low.shift(1).rolling(depth).min()) & low.lt(low.shift(-depth).rolling(depth).min())
    timestamps = frame.index
    previous = current = None
    selected = None
    for position in range(depth, len(frame) - depth):
        is_high, is_low = bool(high_is_pivot.iloc[position]), bool(low_is_pivot.iloc[position])
        if is_high == is_low:  # An outside bar has no known intrabar swing order.
            continue
        confirmed_at = _bar_completion(cast(dt.datetime, timestamps[position + depth]), interval)
        if confirmed_at > as_of:
            break
        candidate = _Anchor(
            "high" if is_high else "low",
            float(high.iloc[position] if is_high else low.iloc[position]),
            cast(dt.datetime, timestamps[position]),
            confirmed_at,
        )
        if current is not None:
            current_is_less = current.price < candidate.price if is_high else current.price > candidate.price
            if current.kind == candidate.kind:
                if not current_is_less:
                    continue
            elif current_is_less:
                previous = current
            else:
                continue
        current = candidate
        if previous is not None and (direction is None or direction == ("up" if is_high else "down")):
            selected = previous, current
    if selected is None:
        raise ValueError(
            "No confirmed swing with the requested direction in the lookback. Try more bars or less confirmation."
        )
    return selected


async def fibonacci_levels(
    ctx: SchwabContext,
    symbol: base.Symbol,
    swing_high: Annotated[_Price | None, Field(description="Manual high price. Supply swing_low as well.")] = None,
    swing_low: Annotated[_Price | None, Field(description="Manual low price. Supply swing_high as well.")] = None,
    swing_high_at: Annotated[
        str | None, Field(description="Optional manual high anchor date or ISO 8601 timestamp.")
    ] = None,
    swing_low_at: Annotated[
        str | None, Field(description="Optional manual low anchor date or ISO 8601 timestamp.")
    ] = None,
    direction: Annotated[
        _Direction | None,
        Field(
            description="Up is low to high; down is high to low. Omit to infer from timestamps or find the latest automatic swing."
        ),
    ] = None,
    lookback: Annotated[
        _Bars | None, Field(description="Number of completed bars to scan. Required in automatic mode.")
    ] = None,
    confirmation_bars: Annotated[
        _Bars | None, Field(description="Number of bars on each side of a pivot in automatic mode. Defaults to 2.")
    ] = None,
    extension_ratios: Annotated[
        list[_ExtensionRatio] | None,
        Field(
            description="Ratios greater than 1 measured from the swing start. Omit for 1.272, 1.618, 2, and 2.618; use an empty list to omit extensions."
        ),
    ] = None,
    interval: base.Interval = "1d",
    end: base.EndTime = None,
) -> JSONType:
    """Calculate Fibonacci retracements and two-anchor extensions from manual prices or a confirmed swing."""
    if direction not in (None, "up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    ratios = list(_EXTENSIONS) if extension_ratios is None else extension_ratios
    if any(isinstance(ratio, bool) or not math.isfinite(ratio) or ratio <= 1 for ratio in ratios):
        raise ValueError("extension_ratios must be finite numbers greater than 1")
    result: dict[str, JSONType] = {"symbol": symbol.upper()}

    if swing_high is not None or swing_low is not None:
        if swing_high is None or swing_low is None:
            raise ValueError("Manual anchors require both swing_high and swing_low")
        if any(isinstance(price, bool) or not math.isfinite(price) for price in (swing_high, swing_low)) or not (
            swing_high > swing_low > 0
        ):
            raise ValueError("Manual prices must be finite and satisfy swing_high > swing_low > 0")
        if lookback is not None or confirmation_bars is not None or end is not None:
            raise ValueError("lookback, confirmation_bars, and end apply only to automatic anchors")
        high_at = _timestamp(swing_high_at, "swing_high_at") if swing_high_at is not None else None
        low_at = _timestamp(swing_low_at, "swing_low_at") if swing_low_at is not None else None
        if high_at is not None and low_at is not None:
            if high_at == low_at:
                raise ValueError("Manual anchor timestamps must be distinct")
            inferred = "up" if low_at < high_at else "down"
            if direction is not None and direction != inferred:
                raise ValueError("direction conflicts with manual anchor timestamps")
            direction = inferred
        direction = direction or "up"
        high = _Anchor("high", float(swing_high), high_at)
        low = _Anchor("low", float(swing_low), low_at)
        result["selection"] = {"method": "manual", "reason": "Both anchor prices were supplied by the caller."}
    else:
        if swing_high_at is not None or swing_low_at is not None:
            raise ValueError("Manual timestamps require both manual anchor prices")
        depth = 2 if confirmation_bars is None else confirmation_bars
        if type(depth) is not int or depth < 1:
            raise ValueError("confirmation_bars must be a positive integer")
        minimum = 2 * depth + 2
        if type(lookback) is not int or lookback < minimum:
            raise ValueError(
                f"Automatic anchors require lookback of at least {minimum} bars for this confirmation depth"
            )
        interval = base.normalize_interval(interval)
        now = base._now()
        as_of = min(now, _timestamp(end, "end")) if end is not None else now
        frame, metadata = await base.fetch_price_frame(
            ctx,
            symbol,
            interval=interval,
            end=as_of.isoformat(),
            bars=lookback,
            minimum_bars=minimum,
            required_columns=_PRICE_COLUMNS,
            extended_hours=False if interval.endswith("m") else None,
            preserve_empty_candles=True,
        )
        sample = frame.tail(lookback)
        valid = sample["low"].gt(0) & sample["high"].ge(sample["low"])
        prices = cast(pd.DataFrame, sample[list(_PRICE_COLUMNS)].where(valid, axis=0))
        first, last = _latest_swing(prices, depth, direction, interval, as_of)
        high, low = (last, first) if last.kind == "high" else (first, last)
        direction = "up" if last.kind == "high" else "down"
        result.update(
            interval=interval,
            as_of=as_of.isoformat(),
            available_at=last.confirmed_at.isoformat() if last.confirmed_at else None,
            selection={
                "method": "latest_confirmed_swing",
                "reason": "Latest confirmed alternating swing in the requested direction, if supplied.",
                "lookback": lookback,
                "confirmation_bars": depth,
                "first_bar": cast(dt.datetime, sample.index[0]).isoformat(),
                "last_bar": cast(dt.datetime, sample.index[-1]).isoformat(),
            },
            history=base.history_details({**metadata, "usable_bars": int(valid.sum())}),
        )

    first, last = (low, high) if direction == "up" else (high, low)
    move = last.price - first.price
    extensions = [{"ratio": ratio, "price": first.price + ratio * move} for ratio in sorted(set(ratios))]
    if any(not math.isfinite(level["price"]) for level in extensions):
        raise ValueError("Fibonacci extension exceeds the supported numeric range")
    result.update(
        direction=direction,
        anchors={"high": high.as_json(), "low": low.as_json()},
        retracements=[
            {"ratio": ratio, "price": round((1 - ratio) * last.price + ratio * first.price, 6)}
            for ratio in _RETRACEMENTS
        ],
        extensions=[{**level, "price": round(level["price"], 6)} for level in extensions],
    )
    return result


def register(server: MCPServer, *, allow_write: bool, result_transform: Callable[[Any], Any] | None = None) -> None:
    """Register the read-only Fibonacci levels tool."""
    _ = allow_write
    register_tool(server, fibonacci_levels, result_transform=result_transform)
