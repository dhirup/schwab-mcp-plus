"""Volatility indicator tools: expected move, historical volatility."""

from __future__ import annotations

import datetime as _dt
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, cast
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from mcp.server.mcpserver import MCPServer

from schwab_mcp.context import SchwabContext
from schwab_mcp.tools._dates import parse_date
from schwab_mcp.tools._registration import register_tool
from schwab_mcp.tools.utils import JSONType, call

from .base import (
    EndTime,
    Interval,
    StartTime,
    Symbol,
    ensure_columns,
    fetch_price_frame,
    history_details,
    normalize_interval,
    usable_price_rows,
)

__all__ = ["register"]

_WEEK_DAYS = 5
_MONTH_DAYS = 21
_YEAR_DAYS = 252
_YEAR_WEEKS = 52
_INTRADAY_REFERENCE_SESSIONS = 5
_REGULAR_OPEN = 9 * 60 + 30
_REGULAR_CLOSE = 16 * 60
_QUOTE_AGE_LIMIT_SECONDS = 15 * 60
_WIDE_SPREAD_RATIO = 0.25


def _volatility_regime(annualized_pct: float) -> str:
    if annualized_pct < 10:
        return "very_low"
    if annualized_pct < 15:
        return "low"
    if annualized_pct < 20:
        return "normal"
    if annualized_pct < 30:
        return "elevated"
    if annualized_pct < 50:
        return "high"
    return "extreme"


def _compute_percentile(vol_series: pd.Series, latest: float) -> float:
    if vol_series.empty:
        return 50.0
    below = (vol_series < latest).sum()
    return float(below / len(vol_series) * 100.0)


def _round(value: float, digits: int = 2) -> float:
    return float(round(value, digits))


def _regular_session_index(index: pd.Index, bar_minutes: int) -> pd.DatetimeIndex:
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or index.hasnans or not index.is_unique:
        raise ValueError("Intraday volatility requires unique, timezone-aware candle timestamps.")

    eastern = index.tz_convert("America/New_York").to_series().dt
    minutes = eastern.hour * 60 + eastern.minute
    if ((eastern.dayofweek >= 5) | (minutes < _REGULAR_OPEN) | (minutes + bar_minutes > _REGULAR_CLOSE)).any():
        raise ValueError("Intraday volatility requires US equity regular-session candles (09:30–16:00 Eastern).")

    return index


def _validate_prices(prices: pd.Series | pd.DataFrame) -> None:
    values = prices.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Historical volatility requires positive, finite prices.")


async def historical_volatility(
    ctx: SchwabContext,
    symbol: Symbol,
    period: Annotated[int, "Rolling window size in bar observations"] = 20,
    interval: Interval = "1d",
    start: StartTime = None,
    end: EndTime = None,
    bars: Annotated[
        int | None,
        "Optional automatic candle target. A smaller target can leave the percentile reference incomplete.",
    ] = None,
    annualize_factor: Annotated[
        int | None,
        "Optional observations per year for annualized outputs. Defaults to 252 for daily bars, "
        "52 for weekly bars, or 252 full US equity regular sessions for intraday bars.",
    ] = None,
    method: Annotated[
        str,
        "Volatility method: close_to_close (default), log_returns, or parkinson.",
    ] = "close_to_close",
    percentile_lookback: Annotated[
        int | None,
        "Recent realized-volatility observations used for rank and historical min/max/mean, including the latest. "
        "Defaults to 252 daily observations, 52 weekly observations, or five nominal regular sessions of intraday bars.",
    ] = None,
) -> JSONType:
    """Estimate historical volatility by bar interval using square-root-of-time scaling.

    Values are percentage points. Intraday estimates use regular-session bars
    and exclude returns across gaps. The horizons are historical approximations.
    The percentile is the share of the reference sample strictly below the
    latest realized volatility. The reference includes the latest observation.
    """
    if period <= 1:
        raise ValueError("period must be greater than 1")
    if bars is not None and (type(bars) is not int or bars <= 0):
        raise ValueError("bars must be a positive integer")
    if percentile_lookback is not None and (type(percentile_lookback) is not int or percentile_lookback <= 0):
        raise ValueError("percentile_lookback must be a positive integer")
    if annualize_factor is not None and (type(annualize_factor) is not int or annualize_factor <= 0):
        raise ValueError("annualize_factor must be positive and an integer")

    method_key = method.strip().lower()
    valid_methods = {"close_to_close", "log_returns", "parkinson"}
    if method_key not in valid_methods:
        raise ValueError("Invalid method. Choose from close_to_close, log_returns, or parkinson.")

    interval_key = normalize_interval(interval)
    bar_minutes = int(interval_key[:-1]) if interval_key.endswith("m") else None
    if bar_minutes is not None:
        bars_per_day = (_REGULAR_CLOSE - _REGULAR_OPEN) / bar_minutes
        default_annualize_factor = int(_YEAR_DAYS * bars_per_day)
        default_lookback = _INTRADAY_REFERENCE_SESSIONS * int(bars_per_day)
        session_basis = "US equity regular session, 390 minutes per full day, 252 sessions per year"
    elif interval_key == "1w":
        bars_per_day = 1 / _WEEK_DAYS
        default_annualize_factor = _YEAR_WEEKS
        default_lookback = _YEAR_WEEKS
        session_basis = "52 weekly bars per year, 5 trading days per week"
    else:
        bars_per_day = 1.0
        default_annualize_factor = _YEAR_DAYS
        default_lookback = _YEAR_DAYS
        session_basis = "252 daily bars per year"
    effective_factor = annualize_factor if annualize_factor is not None else default_annualize_factor
    lookback = percentile_lookback if percentile_lookback is not None else default_lookback

    required_points = period + 1 if method_key != "parkinson" else period
    if bars is not None:
        window = max(bars, required_points)
    else:
        window = required_points + lookback - 1
        if bar_minutes is not None and method_key != "parkinson":
            # Consecutive returns within each full session use one extra candle.
            returns_needed = window - 1
            returns_per_session = int(bars_per_day) - 1
            window += (returns_needed - 1) // returns_per_session

    frame, metadata = await fetch_price_frame(
        ctx,
        symbol,
        interval=interval_key,
        start=start,
        end=end,
        bars=window,
        extended_hours=False if bar_minutes is not None else None,
        minimum_bars=required_points,
        required_columns=("high", "low") if method_key == "parkinson" else ("close",),
    )

    if frame.empty:
        raise ValueError("Price history request returned no data.")

    intraday_index = _regular_session_index(frame.index, bar_minutes) if bar_minutes is not None else None

    if method_key == "parkinson":
        ensure_columns(frame, ("high", "low"))
        working = frame[["high", "low"]]
        _validate_prices(working)
        if (working["high"] < working["low"]).any():
            raise ValueError("Parkinson volatility requires high prices at or above low prices.")
        if len(working) < required_points:
            raise ValueError("Not enough high/low data to compute Parkinson volatility for the requested period.")

        hl_ratio = np.log(working["high"] / working["low"])
        hl_ratio_sq = hl_ratio.pow(2)
        rolling_sum = hl_ratio_sq.rolling(window=period, min_periods=period).sum()
        vol_series = (rolling_sum / (period * 4.0 * math.log(2.0))).pow(0.5)
        vol_series = cast(pd.Series, vol_series)
    else:
        ensure_columns(frame, ("close",))
        closes = frame["close"]
        _validate_prices(closes)
        if len(closes) < required_points:
            raise ValueError("Not enough closing prices to compute historical volatility for the requested period.")

        returns = np.log(closes / closes.shift(1)) if method_key == "log_returns" else closes.pct_change()

        if intraday_index is not None and bar_minutes is not None:
            consecutive = intraday_index.to_series().diff().eq(pd.Timedelta(minutes=bar_minutes))
            returns = returns.loc[consecutive]
        returns = returns.dropna()
        if not np.isfinite(returns.to_numpy()).all():
            raise ValueError("Historical volatility requires finite returns.")
        if len(returns) < period:
            raise ValueError("Not enough return values to compute historical volatility for the requested period.")

        vol_series = returns.rolling(window=period, min_periods=period).std()
        vol_series = cast(pd.Series, vol_series)

    vol_series = vol_series.dropna()
    if vol_series.empty:
        raise ValueError("Unable to compute historical volatility with the provided inputs.")

    bar_vol = float(vol_series.iloc[-1])
    bar_vol_pct = bar_vol * 100.0
    annualized_vol_pct = bar_vol * math.sqrt(effective_factor) * 100.0
    reference = vol_series.tail(lookback)
    scaled = reference * math.sqrt(effective_factor) * 100.0

    # Scaling every observation by the same positive factor preserves its rank.
    percentile_rank = _compute_percentile(reference, bar_vol)
    observed = len(reference)
    reference_start, reference_end = reference.index[0], reference.index[-1]
    reference_details = {
        "kind": "realized_volatility",
        "lookback": lookback,
        "observations": observed,
        "start": reference_start.isoformat() if isinstance(reference_start, _dt.datetime) else None,
        "end": reference_end.isoformat() if isinstance(reference_end, _dt.datetime) else None,
    }
    if observed < lookback:
        reference_details["warning"] = f"Percentile reference is incomplete: {observed} of {lookback} observations."

    return {
        "symbol": metadata["symbol"],
        "interval": metadata["interval"],
        "start": metadata["start"],
        "end": metadata["end"],
        "candles": metadata["candles_returned"],
        "period": period,
        "annualize_factor": effective_factor,
        "annualize_factor_overridden": annualize_factor is not None,
        "session_basis": session_basis,
        "method": method_key,
        "bar_vol": _round(bar_vol_pct, 6),
        "daily_vol": _round(bar_vol_pct * math.sqrt(bars_per_day)),
        "weekly_vol": _round(bar_vol_pct * math.sqrt(_WEEK_DAYS * bars_per_day)),
        "monthly_vol": _round(bar_vol_pct * math.sqrt(_MONTH_DAYS * bars_per_day)),
        "annualized_vol": _round(annualized_vol_pct),
        "percentile_rank": _round(percentile_rank, 1),
        "percentile_reference": reference_details,
        "regime": _volatility_regime(annualized_vol_pct),
        "min_vol": _round(float(scaled.min())),
        "max_vol": _round(float(scaled.max())),
        "mean_vol": _round(float(scaled.mean())),
        "history": history_details(metadata),
    }


async def expected_move(
    ctx: SchwabContext,
    symbol: Symbol,
    call_price: Annotated[float | None, "At-the-money call option premium"] = None,
    put_price: Annotated[float | None, "At-the-money put option premium"] = None,
    interval: Interval = "1d",
    underlying_price: Annotated[
        float | None, "Optional reference price. Defaults to the chain's underlying price or the most recent close."
    ] = None,
    multiplier: Annotated[
        float,
        "Heuristic adjustment multiplier for the straddle premium (default 0.85).",
    ] = 0.85,
    expiration_date: Annotated[
        str | None, "Exact option expiration (YYYY-MM-DD). If omitted, select the closest strike across expirations."
    ] = None,
) -> JSONType:
    """Estimate a move using an at-the-money straddle premium for one expiration.

    The raw move is call premium plus put premium. The adjusted move multiplies
    that sum by multiplier. The 1x and 2x boundaries add and subtract multiples
    of the adjusted move from the underlying price. These ranges have no
    calibrated coverage probability.

    The *_percent result fields are ratios (0.02 means 2%).
    Interval controls only the fallback price-history request.
    """
    expiry = _requested_expiration(expiration_date)
    metadata: dict[str, Any] | None = None
    for label, value in (
        ("call_price", call_price),
        ("put_price", put_price),
        ("underlying_price", underlying_price),
        ("multiplier", multiplier),
    ):
        if value is not None and _positive_number(value) is None:
            raise ValueError(f"{label} must be positive and finite")

    chain: Mapping[str, Any] = {}
    candidates = []
    underlying = underlying_price
    underlying_source = "manual"
    underlying_timestamp = None

    if call_price is None or put_price is None:
        chain = await _fetch_option_chain(ctx, symbol, expiry)
        chain_underlying = chain.get("underlyingPrice")
        if underlying is None and chain_underlying is not None:
            underlying = _positive_number(chain_underlying)
            if underlying is None:
                raise ValueError("underlying_price must be positive and finite")
            underlying_source = "option_chain"
            underlying_quote = chain.get("underlying")
            if isinstance(underlying_quote, Mapping):
                underlying_timestamp = _market_timestamp(underlying_quote, ("quoteTimeInLong", "quoteTime"))
        # Validate an explicit expiration before attempting a fallback price lookup.
        if expiry is not None:
            candidates = _paired_contracts(chain, symbol, expiry, call_price, put_price)

    if underlying is None:
        frame, metadata = await fetch_price_frame(
            ctx,
            symbol,
            interval=interval,
            bars=1,
            minimum_bars=1,
            required_columns=("close",),
        )

        if frame.empty or "close" not in frame.columns:
            raise ValueError("Unable to determine the underlying price from price history.")

        closes = usable_price_rows(frame, ("close",))["close"]
        if closes.empty or (underlying := _positive_number(closes.iloc[-1])) is None:
            raise ValueError("underlying_price must be positive and finite")
        underlying_source = "price_history_close"
        timestamp = closes.index[-1]
        if isinstance(timestamp, _dt.datetime):
            underlying_timestamp = timestamp

    strike = None
    if call_price is not None and put_price is not None:
        call_leg = _OptionLeg(call_price, "manual", {})
        put_leg = _OptionLeg(put_price, "manual", {})
        premium_basis = "manual_unverified"
        expiration_source = "manual" if expiry is not None else None
    else:
        if not candidates:
            candidates = _paired_contracts(chain, symbol, expiry, call_price, put_price)
        expiry, strike, call_leg, put_leg = min(
            candidates,
            key=lambda pair: (abs(pair[1] - underlying), pair[0], pair[1], pair[2].sort_key(), pair[3].sort_key()),
        )
        premium_basis = "option_chain" if call_price is None and put_price is None else "mixed_unverified"
        expiration_source = "option_chain"

    straddle_price = call_leg.price + put_leg.price
    move_percent = straddle_price / underlying
    adjusted_move = straddle_price * multiplier
    adjusted_move_percent = adjusted_move / underlying

    boundaries = {
        "upper_1x": underlying + adjusted_move,
        "lower_1x": underlying - adjusted_move,
        "upper_2x": underlying + adjusted_move * 2.0,
        "lower_2x": underlying - adjusted_move * 2.0,
    }
    if not all(map(math.isfinite, (move_percent, adjusted_move_percent, *boundaries.values()))):
        raise ValueError("Expected move exceeds the supported numeric range.")

    as_of = _dt.datetime.now(tz=_dt.timezone.utc)
    as_of_date = as_of.astimezone(ZoneInfo("America/New_York")).date()
    delayed = chain.get("isDelayed") is True or chain.get("delayed") is True
    dte = (expiry - as_of_date).days if expiry is not None else None

    response: dict[str, JSONType] = {
        "symbol": symbol.upper(),
        "method": "straddle_heuristic",
        "expiration_date": expiry.isoformat() if expiry is not None else None,
        "expiration_source": expiration_source,
        "days_to_expiration": dte,
        "as_of_date": as_of_date.isoformat(),
        "as_of": as_of.isoformat(),
        "strike": strike,
        "premium_basis": premium_basis,
        "call_quote": _quote_details(call_leg, as_of, delayed=delayed),
        "put_quote": _quote_details(put_leg, as_of, delayed=delayed),
        "call_price": _round(call_leg.price, 6),
        "put_price": _round(put_leg.price, 6),
        "underlying_price": _round(underlying, 6),
        "underlying_source": underlying_source,
        "underlying_timestamp": underlying_timestamp.isoformat() if underlying_timestamp is not None else None,
        "expected_move": _round(straddle_price, 6),
        "expected_move_percent": _round(move_percent, 6),
        "multiplier": float(multiplier),
        "adjusted_move": _round(adjusted_move, 6),
        "adjusted_move_percent": _round(adjusted_move_percent, 6),
        "boundaries": {key: _round(value, 6) for key, value in boundaries.items()},
    }

    warnings = []
    if premium_basis == "mixed_unverified":
        warnings.append("The manual premium's contract identity and expiration could not be verified.")
    if dte is not None and dte < 0:
        warnings.append("The expiration predates the calculation date.")
    if warnings:
        response["warnings"] = warnings

    if metadata is not None:
        response.update(
            {
                "interval": metadata["interval"],
                "start": metadata["start"],
                "end": metadata["end"],
                "candles": metadata["candles_returned"],
                "history": history_details(metadata),
            }
        )
    else:
        response["interval"] = interval

    return response


def register(
    server: MCPServer,
    *,
    allow_write: bool,
    result_transform: Callable[[Any], Any] | None = None,
) -> None:
    """Register volatility indicator tools with the MCP server."""
    _ = allow_write
    register_tool(server, expected_move, result_transform=result_transform)
    register_tool(server, historical_volatility, result_transform=result_transform)


async def _fetch_option_chain(ctx: SchwabContext, symbol: str, expiry: _dt.date | None) -> Mapping[str, Any]:
    date_kwargs: dict[str, Any] = {} if expiry is None else {"from_date": expiry, "to_date": expiry}
    response = await call(
        ctx.options.get_option_chain,
        symbol,
        contract_type=None,
        strike_count=10,
        include_underlying_quote=True,
        **date_kwargs,
    )

    if not isinstance(response, Mapping):
        raise TypeError("Unexpected option chain response type")

    return cast(Mapping[str, Any], response)


@dataclass(frozen=True)
class _OptionLeg:
    price: float
    source: str
    contract: Mapping[str, Any]

    def timestamp(self) -> _dt.datetime | None:
        if self.source == "last":
            return _market_timestamp(self.contract, ("tradeTimeInLong", "tradeTime"))
        if self.source in ("mark", "midpoint"):
            return _market_timestamp(self.contract, ("quoteTimeInLong", "quoteTime"))
        return None

    def sort_key(self) -> tuple[str, float, str, float]:
        timestamp = self.timestamp()
        return (
            str(self.contract.get("symbol") or ""),
            -timestamp.timestamp() if timestamp is not None else math.inf,
            self.source,
            self.price,
        )


def _requested_expiration(value: str | None) -> _dt.date | None:
    try:
        expiry = parse_date(value)
    except ValueError:
        raise ValueError("expiration_date must be a valid YYYY-MM-DD date") from None
    if expiry is not None and expiry.isoformat() != value:
        raise ValueError("expiration_date must be a valid YYYY-MM-DD date")
    return expiry


def _standard_contract(contract: Mapping[str, Any], *, symbol: str, side: str, expiry: _dt.date, strike: float) -> bool:
    if any(contract.get(flag) for flag in ("nonStandard", "isNonStandard", "mini", "isMini")):
        return False
    deliverables = contract.get("optionDeliverablesList")
    if isinstance(deliverables, list) and len(deliverables) > 1:
        return False
    if contract.get("multiplier") is not None and _positive_number(contract["multiplier"]) != 100:
        return False
    if contract.get("putCall") is not None and str(contract["putCall"]).upper() != side:
        return False
    if contract.get("underlyingSymbol") is not None and (
        str(contract["underlyingSymbol"]).upper().lstrip("$") != symbol.upper().lstrip("$")
    ):
        return False
    quoted_strike = contract.get("strikePrice", contract.get("strike"))
    if quoted_strike is not None and _positive_number(quoted_strike) != strike:
        return False
    quoted_expiry = contract.get("expirationDate")
    if quoted_expiry is not None:
        if isinstance(quoted_expiry, str) and quoted_expiry[:10] == expiry.isoformat():
            return True
        timestamp = _market_timestamp(contract, ("expirationDate",))
        return timestamp is not None and timestamp.date() == expiry
    return True


def _compatible_contracts(call_contract: Mapping[str, Any], put_contract: Mapping[str, Any]) -> bool:
    if call_contract.get("symbol") and call_contract["symbol"] == put_contract.get("symbol"):
        return False
    for field in ("optionRoot", "settlementType", "exerciseType", "optionDeliverablesList", "deliverableNote"):
        call_value, put_value = call_contract.get(field), put_contract.get(field)
        if call_value and put_value and call_value != put_value:
            return False
    return True


def _chain_legs(
    expiration_map: Mapping[str, Any], symbol: str, side: str, expiry: _dt.date | None, manual_price: float | None
) -> dict[tuple[_dt.date, float], list[_OptionLeg]]:
    legs: dict[tuple[_dt.date, float], list[_OptionLeg]] = {}
    for expiration_key, strikes in expiration_map.items():
        try:
            exp_date = _dt.date.fromisoformat(expiration_key.split(":", 1)[0])
        except ValueError:
            continue
        if expiry is not None and exp_date != expiry:
            continue
        for strike_key, contracts in strikes.items():
            strike = _positive_number(strike_key)
            if strike is None:
                continue
            for contract in contracts or []:
                if not _standard_contract(contract, symbol=symbol, side=side, expiry=exp_date, strike=strike):
                    continue
                if manual_price is None:
                    try:
                        price, source = _option_price(contract)
                    except ValueError:
                        continue
                else:
                    price, source = manual_price, "manual"
                legs.setdefault((exp_date, strike), []).append(_OptionLeg(price, source, contract))
    return legs


def _paired_contracts(
    chain: Mapping[str, Any], symbol: str, expiry: _dt.date | None, call_price: float | None, put_price: float | None
) -> list[tuple[_dt.date, float, _OptionLeg, _OptionLeg]]:
    calls = _chain_legs(chain.get("callExpDateMap") or {}, symbol, "CALL", expiry, call_price)
    puts = _chain_legs(chain.get("putExpDateMap") or {}, symbol, "PUT", expiry, put_price)
    pairs = [
        (exp_date, strike, call_leg, put_leg)
        for (exp_date, strike), call_legs in calls.items()
        for call_leg in call_legs
        for put_leg in puts.get((exp_date, strike), ())
        if _compatible_contracts(call_leg.contract, put_leg.contract)
    ]
    if not pairs:
        suffix = f" for expiration {expiry.isoformat()}" if expiry is not None else ""
        raise ValueError(f"Unable to locate at-the-money call and put contracts with usable premiums{suffix}.")
    return pairs


def _option_price(contract: Mapping[str, Any]) -> tuple[float, str]:
    bid, ask = _positive_number(contract.get("bid")), _positive_number(contract.get("ask"))
    if bid is not None and ask is not None and bid > ask:
        raise ValueError("Option contract has a crossed bid and ask")

    for key in ("mark", "markPrice", "mark_price"):
        if (price := _positive_number(contract.get(key))) is not None:
            return price, "mark"
    if bid is not None and ask is not None:
        return bid + (ask - bid) / 2.0, "midpoint"
    for key, source in (("last", "last"), ("lastPrice", "last"), ("closePrice", "close")):
        if (price := _positive_number(contract.get(key))) is not None:
            return price, source

    raise ValueError("Option contract missing price information")


def _positive_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _market_timestamp(contract: Mapping[str, Any], keys: tuple[str, ...]) -> _dt.datetime | None:
    for key in keys:
        raw = contract.get(key)
        try:
            if (epoch := _positive_number(raw)) is not None:
                return _dt.datetime.fromtimestamp(epoch / 1000 if epoch >= 10**11 else epoch, tz=_dt.timezone.utc)
            if isinstance(raw, str):
                timestamp = _dt.datetime.fromisoformat(raw.removesuffix("Z") + "+00:00" if raw.endswith("Z") else raw)
                if timestamp.tzinfo is not None:
                    return timestamp.astimezone(_dt.timezone.utc)
        except (ValueError, OverflowError, OSError):
            continue
    return None


def _quote_details(leg: _OptionLeg, as_of: _dt.datetime, *, delayed: bool) -> dict[str, JSONType]:
    if leg.source == "manual":
        return {"source": "manual", "freshness": "unverified"}

    contract = leg.contract
    timestamp = leg.timestamp()
    age = (as_of - timestamp).total_seconds() if timestamp is not None else None
    freshness = "unknown"
    warnings = []
    if age is not None:
        if age < 0:
            warnings.append("The provider timestamp is after the calculation time.")
        elif age > _QUOTE_AGE_LIMIT_SECONDS:
            freshness = "stale"
            warnings.append("The provider timestamp is more than 15 minutes old.")
        else:
            freshness = "recent_timestamp"
    if delayed or contract.get("isDelayed") is True or contract.get("delayed") is True:
        if freshness != "stale":
            freshness = "delayed"
        warnings.append("Schwab flagged the data as delayed.")
    if leg.source in ("close", "last"):
        warnings.append("Premium uses a fallback trade or close price.")

    bid, ask = _positive_number(contract.get("bid")), _positive_number(contract.get("ask"))
    if bid is not None and ask is not None:
        midpoint = bid + (ask - bid) / 2.0
        if (ask - bid) / midpoint > _WIDE_SPREAD_RATIO:
            warnings.append("Bid-ask spread exceeds 25% of the midpoint.")
        if leg.source == "mark" and not bid <= leg.price <= ask:
            warnings.append("Mark is outside the bid-ask spread.")
    elif bid is None and ask is not None:
        warnings.append("No positive bid is available.")

    return {
        "symbol": contract.get("symbol"),
        "source": leg.source,
        "timestamp": timestamp.isoformat() if timestamp is not None else None,
        "age_seconds": _round(age, 1) if age is not None else None,
        "freshness": freshness,
        "warnings": warnings,
    }
