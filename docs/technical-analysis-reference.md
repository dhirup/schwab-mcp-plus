# Technical analysis reference

For copy-ready examples and tool arguments, see the [technical analysis prompt guide](technical-analysis-prompts.md).

## Technical Indicator History

The upstream indicators fetched candles in a single request. Schwab MCP Plus
adds adaptive fetching when the tool chooses the start date, counts usable
candles, and reports the actual history and any shortfall in the response.

When `start` is omitted, technical indicators size the lookback for both
warm-up and `points`. The server counts usable candles and widens the range if
needed, keeping `end` fixed. Automatic lookbacks make up to four requests,
stop when a wider request adds no usable bars, and cap the range at 30 days
for 1-minute candles, 180 days for other intraday candles, and 3,650 days for
daily or weekly candles.

Automatic lookbacks exclude forming intraday candles by bar duration. For
daily and weekly bars, they use a conservative US equity cutoff of 8 p.m.
Eastern on the session date or Friday, respectively. Explicit `start` and
`end` ranges use the provider's candles within those bounds and can include a
forming bar. The response identifies which candle policy was applied.

Regular-session intraday VWAP and historical volatility use the bundled XNYS
calendar as the US equity session policy. The calendar supplies Eastern session
times, early closes, and holidays, without a market-hours request for each bar.
If the calendar is unavailable or cannot cover the requested dates, these tools
return an error. The calendar models exchange-wide sessions and cannot identify
symbol-specific trading halts or unscheduled changes absent from its data.

Schwab timestamps identify the bar open. For these regular-session tools, an
explicit range includes start and end bar labels, and a bar must have completed
by the current time and fit inside the session. A bar opening at the exchange
close is excluded. Automatic requests also require completion by their as-of
time. Date-bounded minute requests omit Schwab's `period` field. If Schwab
rejects an automatic range, the fetcher tries a shorter range when needed or
keeps the best eligible sample it already received, within the same four-request
limit. An explicitly rejected range produces an actionable error.

`history` reports minimum, target, and usable candles, fetch attempts, and
requested and returned points where applicable. If the calculation is still
possible but falls short of the warm-up or output target, it returns a warning.
A sample below the indicator's minimum produces an error. Recursive indicators
budget extra observations to reduce sensitivity to their starting values. The
targets use six periods for EMA, five times the combined slow and signal lookback for
MACD, and longer budgets for Wilder-smoothed RSI, ATR, and ADX. These are
warm-up heuristics and retain the indicator library's seed conventions.
For comparisons of recursive indicators such as ATR, pass an earlier `start`
and the same `end` to allow more warm-up candles before the comparison date.
Use the same interval and completed candles in both tools.

For example, SPY daily ATR(14) for December 24, 2026 was `11.878145` with the
90-candle automatic lookback and `11.880470` with 502 candles. The longer
window used `start="2024-12-24T00:00:00-05:00"`,
`end="2026-12-24T23:59:59-05:00"`, and `points=1`. It matched the
Thinkorswim reading of `11.8805` to the displayed precision.

## Average Directional Index (ADX)

`adx` defaults to Wilder's smoothing. Pass `average_type="simple"` for the
simple moving average convention used by Thinkorswim's Simple setting. It
averages true range and positive and negative directional movement over
`length` bars to calculate `DMP` and `DMN`, then averages the directional index
(DX) over `length` bars to calculate ADX. If both directional indicators are
zero, DX is zero. A complete Simple ADX value requires at least `2 × length`
candles. The response reports the selected `average_type`.

## Pivot Points

### Calendar-month pivots

Use `interval="1mo"` for native Schwab monthly candles. The row for a month
uses the prior completed calendar month’s prices and can appear on the first
day of the new month, including a weekend or holiday. The result labels each
row with `pivot_month` and the most recent `reference_month`. Its timestamp
is the start of the pivot month in US Eastern time, expressed in UTC.

`end` selects the target month in US Eastern time and defaults to now. An
optional `start` selects the first reference month. Date-only inputs are
interpreted as Eastern dates. An automatic lookback fetches up to 120 months.
Missing reference months produce an error for the target month. With
`lookback` greater than one, the high and low span consecutive completed
months. The close, and the open used by DeMark, come from the last month in
that window.

`1m` still means one minute. Monthly pivots use calendar-month boundaries.
Thinkorswim’s built-in PivotPoints study describes a rolling monthly period.
[Thinkorswim PivotPoints study](https://toslc.thinkorswim.com/center/reference/Tech-Indicators/studies-library/O-Q/PivotPoints)

### Thinkorswim daily pivot convention

Use `pivot_points` with `method="thinkorswim"` and `interval="1d"` to use
Thinkorswim's daily third-level formulas. `R3` and `S3` extend `R2` and `S2`
by one more full prior-session range. The pivot and the first two levels
use the standard formulas. Leave `lookback` unset or pass `1` to use one
prior session.

Each row uses the previous candle's high, low, and close. For a comparison
during today's session, use an explicit range that covers both today's
candle and the prior session. Today's candle labels the output row, and its
prices do not enter today's pivot calculation.

## Volume-Weighted Average Price (VWAP)

Schwab MCP Plus extends the inherited `vwap` tool with exchange-aware
regular-session VWAP, a fixed-length rolling calculation, and session
coverage reporting. For session VWAP, the exchange calendar determines when
the calculation resets and how many candles to expect on a shortened day.

VWAP weights each candle's typical price, `(high + low + close) / 3`, by its
reported volume. Supplying `length=N` computes a rolling VWAP over the last N
supplied bars and can cross session boundaries. Zero-volume bars occupy their
place in the window with zero weight. A rolling window produces no value if it
is incomplete, contains an invalid bar, or has zero total volume.

Intraday calls use XNYS regular hours and request candles without extended
hours. Omitting `length` on an intraday call
resets VWAP at each regular session open. The server budgets full-session
history for automatic lookbacks. Each session result has `complete_from_open`
to flag whether all expected bars from the open through that result were
available and valid. Partial results use available bars and carry a warning.
`history.latest_session` compares the usable count to the actual expected bar
count in the requested window of the latest scheduled session. A complete early
close needs only that shortened session's bars.
On daily and weekly intervals without `length`, each candle's HLC3 is returned
as a per-bar value. Intraday timestamps remain in UTC, and the response
identifies the calculation mode, anchor, session, and price and volume basis.

### Session standard deviation bands

Pass `upper_multiplier` or `lower_multiplier` on an intraday VWAP request
with `length` omitted. Both multipliers are nonnegative distances. Supplying
one enables both bands and uses `2` for the omitted side. For ±2 bands,
pass `upper_multiplier=2` and `lower_multiplier=2`. Setting either side to
`0` places that band at VWAP. Omitting both returns the existing VWAP fields.

For each bar, let `p` be `(high + low + close) / 3` and `w` be its volume.
The bands use the cumulative volume-weighted population variance
`Σ(w × (p − VWAP)²) / Σ(w)` over the same valid bars as session VWAP. Each
result contains `std_dev` as the square root of that variance, `upper_band`
as VWAP plus `upper_multiplier × std_dev`, and `lower_band` as VWAP minus
`lower_multiplier × std_dev`. The response reports the multipliers and
variance convention under `bands`.

The calculation resets at the XNYS regular-session open. A zero-volume bar
contributes no weight and can retain complete coverage. A missing or invalid
bar makes subsequent results partial. The existing `complete_from_open` flag
and `history` warnings cover the bands as well as VWAP. A single positive-volume
bar has zero dispersion. There is no result until the available bars have
positive volume.

For a Thinkorswim comparison, use the same symbol, candle interval, session
dates, regular-hours setting, and completed OHLCV bars. Compare values where
`complete_from_open` is true. The bands here use the typical price of each
Schwab bar. Thinkorswim’s input price data may differ.
[Thinkorswim VWAP study](https://toslc.thinkorswim.com/center/reference/Tech-Indicators/studies-library/V-Z/VWAP)

## Keltner Channels

`keltner_channels` returns the timestamp and `middle`, `upper`, and `lower`
prices for each row. The middle is a moving average of `price_source`. The
upper and lower bands add and subtract `multiplier` times the smoothed true
range from the middle. Both averages use `length` bars. True range is the
greatest of high minus low, the absolute distance from high to previous close,
and the absolute distance from low to previous close.

| Setting | Default | Choices |
|---|---|---|
| `length` | `20` | Positive whole number of bars |
| `multiplier` | `2.0` | Positive finite number, such as `1.5` |
| `price_source` | `close` | `open`, `high`, `low`, `close`, `hl2` (average of high and low), `hlc3` (average of high, low and close), or `ohlc4` (average of open, high, low and close) |
| `average_type` | `ema` | `sma`, `ema`, `wma`, or `wilders` |
| `true_range_average_type` | `wilders` | `sma`, `ema`, `wma`, or `wilders` |

The first complete channel requires at least `length + 1` bars because true
range needs the previous close. EMA and Wilder’s averages use a simple-average
seed and benefit from extra warm-up history. The response reports the selected
settings and the actual history used.

For a Thinkorswim comparison, set displacement to zero and match the length,
factor, price source, both average types, interval, session settings, and final
completed candle. The supported average types are Simple, Exponential,
Weighted, and Wilder’s. [Thinkorswim Keltner Channels study](https://toslc.thinkorswim.com/center/reference/Tech-Indicators/studies-library/G-L/KeltnerChannels.html)

## Fibonacci levels

`fibonacci_levels` uses the price difference between two swing anchors. For
an up swing, the low is the start and the high is the end. For a down swing,
the order reverses. Fibonacci pivot points are available through `pivot_points`.

| Output | Formula | Ratios |
|---|---|---|
| Retracements | `end_price − ratio × (end_price − start_price)` | `0`, `0.236`, `0.382`, `0.5`, `0.618`, `0.786`, `1` |
| Two-anchor extensions | `start_price + ratio × (end_price − start_price)` | Defaults to `1.272`, `1.618`, `2`, and `2.618`. Pass `extension_ratios` to customize or an empty list to omit. |

The two-anchor extension measures from the swing start. Thinkorswim also
offers a drawing with a separate projection anchor. Match the anchor prices,
direction, and ratio convention when comparing with a chart.
[Thinkorswim Fibonacci extensions drawing](https://toslc.thinkorswim.com/center/reference/Drawings/Fibonacci/Fibonacci-Extensions)

### Manual anchors

Provide positive `swing_high` and `swing_low` prices with the high above the
low. Optional `swing_high_at` and `swing_low_at` accept ISO 8601 dates or
timestamps. Dates and timestamps without offsets are interpreted in UTC.
When both are supplied, their order sets `direction`. An explicit `up` or
`down` must agree. If one or both timestamps are omitted and no direction is
given, the tool assumes `up`. The tool uses supplied anchors directly.

### Automatic anchors

Omit the manual anchors and supply `lookback` in completed bars. The default
`interval` is `1d`. Intraday requests use the regular US equity session.
`confirmation_bars` defaults to `2`, and `lookback` must be at least
`2 × confirmation_bars + 2`. To evaluate a past cutoff, pass `end` with its
timezone. The detector scans the latest eligible bars up to that cutoff.

1. A high must be strictly higher than the highs of the specified number of
   bars on both sides. A low must be strictly lower than the corresponding
   lows. Comparisons use the returned candle sequence and require valid bars
   within the window. Equal extrema and candles that qualify as both a high
   and a low are skipped.
2. The detector processes confirmed pivots in order. For consecutive pivots
   of the same kind, it keeps the more extreme price and retains the earlier
   anchor if prices tie.
3. The result uses the latest confirmed opposite-anchor pair in the requested
   direction, or in either direction if omitted. A shorter or longer window
   can select a different swing.

An automatic anchor’s `timestamp` identifies its candle. `confirmed_at`
reports when the last required candle on its right is complete. For daily
and weekly data, completion uses the technical history cutoff of 8 p.m.
Eastern on the daily date or Friday, respectively. `available_at` records
when both anchors were confirmed. The levels are available from that time
onward. `selection` reports the scanned range and confirmation settings.

## Historical Volatility

`historical_volatility` uses simple returns by default (`method="close_to_close"`).
For log returns, pass `method="log_returns"`. Both methods use the sample
standard deviation of `period` returns, which requires at least `period + 1`
closing prices. `method="parkinson"` uses each bar's high and low. The tool
uses square-root-of-time scaling for the reported horizons. Volatility values,
including `bar_vol` and the annualized min, max, and mean, are in percentage points.

Daily bars use 5 sessions per week, 21 per month, and 252 per year. Weekly bars
use 52 bars per year and 5 trading days per bar for the daily and monthly
conversions. Intraday bars use a nominal 390-minute US equity regular session
and 252 sessions per year. The intraday fetch excludes extended hours, and the
return-based methods skip returns across overnight or missing-bar gaps. The
intraday estimates represent regular-session variation scaled using a full
session. Shortened sessions and gaps can reduce the available sample.

An explicit `annualize_factor` overrides the number of observations per year
for annualized fields and the regime. Daily, weekly, and monthly conversions
still use the interval's session convention. These horizons are approximations
based on historical data.

`percentile_lookback` sets a separate reference window for the realized
volatility percentile, range rank, and annualized min, max, and mean. It counts valid
rolling volatility estimates, including the latest one. The default is 252
estimates for daily bars, 52 for weekly bars, and five nominal regular sessions
of bars for intraday data (390 estimates for 5-minute bars). Those are observation
counts, so gaps can make the reference span more calendar time.

- `hv_percentile` is the percentage of reference values strictly below the
  latest estimate. Ties count only in the sample size. `percentile_rank` is
  the original field for this same value.
- `hv_rank` is the latest estimate's position between the reference minimum
  and maximum, scaled from 0 to 100. Both measures use unrounded values.
  A flat reference, including a one-observation sample, leaves `hv_rank`
  undefined. MCP output omits the field and reports the reason in
  `percentile_reference.hv_rank_unavailable_reason`.

The server budgets additional history for the reference when fetching an
automatic range. An explicit `start` keeps the requested range fixed, and an
explicit `bars` sets the automatic candle target. `percentile_reference`
reports the requested and actual observation counts, the timestamps of the
first and last estimates used, the two formulas, and a warning if the sample
is short. Both metrics describe historical price variation.

## Options Expected Move

### Enhanced straddle estimator (`expected_move`)

The inherited tool already calculated the raw and adjusted at-the-money
straddle moves for a same-strike, same-expiration pair. Schwab MCP Plus adds
exact-expiration selection, compatibility checks for contract details, and
quote sources, timestamps, and freshness warnings.

Pass `expiration_date` as `YYYY-MM-DD` to `expected_move` to request an
exact expiry. If Schwab returns no eligible call and put for that expiry,
the tool returns an error. Without a date, it chooses the eligible pair
closest to the underlying across returned expirations, breaking strike
distance ties by earlier expiration and then lower strike. The call and put
share a strike and expiry. The tool skips flagged nonstandard contracts,
conflicting contract details, crossed quotes, and unavailable premiums.
`interval` controls only the fallback underlying price-history request.

The response includes the selected expiry, strike, and contract symbols when
available. `days_to_expiration` is the calendar-day difference from `as_of_date`
in US Eastern time. Each premium reports its source. The tool prefers the
mark, then the bid-ask midpoint, then a last trade or previous close. It
reports provider timestamps when available and flags delayed quotes, timestamps
older than 15 minutes, and spreads wider than 25% of the midpoint. A recent
timestamp is only an indication of quote age. With both premiums and the
underlying supplied, the calculation uses those values directly. Manual prices
and any associated expiry are identified as unverified. When only one premium
is manual, the chain identifies the fetched leg while the manual leg remains
unverified.

`expected_move` is the raw call-plus-put premium. `adjusted_move` multiplies
it by `multiplier` (default `0.85`). The 1x and 2x boundaries are multiples of
that adjusted amount around the underlying price. They are heuristic ranges
with no calibrated probability of coverage. Despite their names, the existing
`expected_move_percent` and `adjusted_move_percent` fields are ratios, so
`0.02` means 2%.

For an underlying price of 600 and call and put premiums of 5 each, the raw
move is 10 (about 1.67%) and the adjusted move is 8.5 (about 1.42%) at the
default multiplier. The 1x range is 591.5–608.5 and the 2x range is 583–617.

### New IV-based estimator (`expected_move_iv`)

Schwab MCP Plus adds `expected_move_iv` as a separate estimate based on
implied volatility.
Pass `expiration_at` as an ISO 8601 timestamp with an offset and the actual
cutoff for the option series. The tool selects the exact expiration date in
US Eastern time and calculates `underlying_price × (implied_volatility_pct / 100)
× sqrt(year_fraction)`. The year fraction uses elapsed seconds from the
calculation time to the cutoff divided by 365 days. The estimate applies a
unit multiplier and returns symmetric 1x price levels. `expected_move_percent`
is a ratio.

- Pass `implied_volatility_pct` explicitly to use your own annualized IV.
  For example, `11.7` means 11.7%. Pass `underlying_price` as well to
  calculate entirely from supplied inputs. The response identifies supplied
  prices and IV as unverified.
- With IV omitted, the tool averages the Schwab contract IVs for the closest
  eligible call and put at the same strike and exact expiration. Both legs
  need usable premiums and positive, finite IV. The response labels this
  value as an ATM proxy and reports each IV and the available quote ages.
  Quote timestamps describe the quotes, since the chain has no separate IV
  timestamps for those values.
- With price omitted, the tool uses the option chain's underlying price and
  reports the available underlying quote timestamp and freshness warnings.
  An unavailable input produces an error with the corresponding manual override.

Thinkorswim displays series volatility for the entire expiration. This tool
uses either the supplied IV or the specified two-contract proxy and applies
the formula above. For the report's sample inputs of 737.48, 11.7% annualized
IV, and exactly seven days, the estimate is about 11.95. The Thinkorswim
series display in that sample was 9.656.
Refresh your MCP connector's tool list if `expected_move_iv` is unavailable
after deploying the updated image.
