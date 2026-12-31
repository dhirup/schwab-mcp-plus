# src/schwab_mcp/tools/technical/

## Responsibility

Optional technical-analysis MCP tools. They fetch Schwab price history, convert
candles into pandas frames, compute indicators, and return compact JSON rows for
recent values. Available indicators include moving averages, RSI/stochastic,
MACD/ATR/ADX, VWAP, Bollinger Bands, Keltner Channels, pivot points, Fibonacci
levels, historical volatility, and expected move helpers.

## Design

- `__init__.py` is an optional-dependency gate. It imports
  `pandas_ta_classic` once, exposes it as `pandas_ta`, and skips all technical
  registration when the package is missing. If present, it lazily imports and
  registers the indicator modules.
- Each indicator module has a `register()` function and uses the parent
  `_registration.register_tool()` path, so MCP context conversion, annotations,
  and result transforms behave the same as non-technical tools. All tools are
  read-only; `allow_write` is ignored.
- `base.py` provides the shared indicator pipeline: interval normalization,
  Schwab price-history fetches, candle-to-DataFrame conversion, required-column
  validation, warm-up window sizing, and JSON serialization.
  It also provides the true-range calculation shared by Simple ADX and Keltner Channels.
- `pivot_points(interval="1mo")` uses Schwab’s native monthly history via
  `fetch_completed_months()`. It preserves gaps and synthesizes only the
  target month’s label, so the existing pivot formulas see completed reference
  months without using prices from the target month.
- `_sessions.py` uses a cached XNYS schedule for regular-session intraday
  candles. It resolves exchange-local dates, filters start-stamped bars to
  completed exchange windows, and provides expected counts for VWAP coverage.
- A private indicator pipeline shared by the typed
  `compute_series_indicator()` and `compute_frame_indicator()` wrappers reduces
  repeated logic for pandas-ta indicators, enforcing Series/DataFrame
  expectations, dropping warm-up nulls, limiting output rows via `points`, and
  returning common metadata (`symbol`, `interval`, `start`, `end`, `candles`,
  parameters).
- Not every calculation is delegated to pandas-ta: pivot points are implemented
  directly because the pinned `pandas_ta_classic` versions do not expose a
  compatible pivot-point function. The optional `thinkorswim` daily pivot method
  applies the full prior-range extension to the third levels. Volatility tools
  use pandas/numpy math for domain-specific statistics and compact summaries.
- `adx()` uses the indicator library for Wilder's smoothing. Its `simple`
  mode uses rolling simple averages for true range, directional movement, and
  DX. The shared history pipeline budgets only the finite window for this mode.
- `vwap()` uses HLC3 and bar volume directly. `length` selects rolling VWAP
  over supplied bars, including zero-volume positions. Default intraday VWAP
  uses Eastern regular sessions and reports whether each value includes a
  complete sequence from the open. The shared fetcher can retain empty candle
  positions for rolling windows. Optional session bands use cumulative
  volume-weighted population deviation of the same HLC3 prices and reset at
  the same session boundary.
- `keltner_channels()` uses an independently configured price average and
  true-range average. It applies the shared history pipeline and budgets
  extra warm-up for recursive smoothing.
- `fibonacci.py` computes two-anchor retracements and extensions from manual
  anchors or the latest compatible confirmed swing. Automatic selection uses
  bounded completed-candle history and reports the confirmation time of each
  anchor separately from its candle timestamp.
- `historical_volatility()` estimates variation per bar and scales it by interval.
  Its intraday fetch opts out of extended hours through `fetch_price_frame()`;
  return-based methods use only consecutive regular-session bars. The response
  includes the per-bar estimate, session convention, and effective annualization.
  A separate lookback budgets history for the realized-volatility percentile,
  range rank, and annualized summary statistics. It reports the actual reference
  sample and flags shortfalls and undefined range ranks.
- `expected_move()` filters the option chain to an exact expiration when one is
  requested, selects a compatible same-strike pair with usable premiums, and
  discloses the selected contracts, premium sources, and available quote times.
  It estimates a heuristic straddle-based range and labels manual premiums as
  unverified.
- `expected_move_iv()` uses an explicitly supplied expiration cutoff and
  elapsed time on an ACT/365 basis. It takes a supplied annualized IV or
  averages the contract IVs from the same exact-expiration ATM pair selection
  used by the straddle tool. It reports the IV source and quote timestamps
  separately and can calculate entirely from supplied inputs.

## Flow

1. Parent `tools.register_tools(..., enable_technical=True)` calls
   `technical.register()`.
2. `technical.register()` logs a warning (install `schwab-mcp-plus[ta]`) and returns
   if `pandas_ta_classic` is not installed; otherwise it imports `moving_average`, `momentum`, `trend`,
   `overlays`, `fibonacci`, and `volatility`, then calls each module's `register()`.
3. An indicator invocation validates local parameters and sets a minimum bar
   count and warm-up target. Tools that return a series add the requested
   output rows to the target, counting the first row in the warm-up budget.
4. `fetch_price_frame()` maps intervals (`1m`, `5m`, `10m`, `15m`, `30m`, `1d`,
   `1w`) to the matching `ctx.price_history` convenience method, calls it through
   `call()`, converts the returned `candles` list into a time-indexed OHLCV
   DataFrame, and counts usable indicator inputs. Automatic ranges widen within
   per-interval caps and discard forming candles. Explicit ranges are fetched
   once and bounded to the caller's dates. Regular-session minute requests use
   the SDK's date-bounded endpoint without a period. The fetcher filters using
   `_sessions.py` before counting usable bars and can narrow a rejected
   automatic range or retain the best sample it already received.
5. The indicator function computes one or more pandas Series, incomplete rows
   are dropped, and `series_to_json()`/`frame_to_json()` returns only recent rows
   (default up to three, controlled by `points`) with ISO UTC timestamps and
   rounded numeric values. `history` reports the bar and output counts and
   warns when the available sample falls short of the target.

## Integration

- Registered only through `src/schwab_mcp/tools/__init__.py`; disabling technical
  tools or omitting `pandas_ta_classic` leaves the rest of the Schwab tools
  unaffected.
- Uses `SchwabContext.price_history`, whose client surface is described by the
  Protocol facades in `tools/_protocols.py`, and uses the shared `call()` helper
  for consistent Schwab error handling and JSON extraction.
- Shares FastMCP registration behavior with the parent tool package, including
  context wrapping and optional result transformation.
- Produces compact, model-friendly responses instead of raw candles or pandas
  objects: metadata plus recent computed values. Callers that need more output
  increase `points`; callers that need more calculation history pass explicit
  `start`/`end` or volatility `bars` where supported.
