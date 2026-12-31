# Technical analysis prompts for ChatGPT and Claude

Use these prompts with the Schwab MCP Plus connector and technical tools
enabled. Copy a prompt into your chat and substitute your symbol, timeframe,
or expiration. Naming the tool makes it easier for the assistant to select
the calculation you want. Refresh the connector’s tool list after an upgrade
if a tool is missing.

## Shared chart arguments

All tools in this guide require a `symbol`, such as `SPY` or `AAPL`. The chart
indicators and historical volatility also accept the following arguments.

| Argument | Default | How to request it |
|---|---|---|
| `interval` | `1d` | Use `1m`, `5m`, `10m`, `15m`, `30m`, `1d`, or `1w`. For example, say “use 15-minute candles.” |
| `start` | Automatic lookback | For a specific history window, give an ISO 8601 timestamp with the timezone, such as `2024-12-24T00:00:00-05:00`. |
| `end` | Current time | For a historical comparison, give the cutoff with its timezone. The December 24, 2026 daily close example uses `2026-12-24T23:59:59-05:00`. |
| `points` | Up to 3 recent rows | Say “show the latest value” for `1` or “show the last 10 values” for `10`. Applies to the ten chart indicators below. |

Period lengths count candles. On a 5-minute chart, `length=20` means 20
5-minute candles. An automatic lookback budgets history for both warm-up and
the requested output count. For chart comparisons, use the same interval,
calculation settings, and completed candles. An explicit range can include
a forming candle for some indicators. Ask the assistant to show timestamps
and any `history` warnings when a result looks different from your chart.
[Technical indicator history](technical-analysis-reference.md#technical-indicator-history)

## Trend and momentum

### Moving averages (`moving_average`)

> Use `moving_average` to show the 50-period SMA and EMA for SPY on daily candles. Return the five latest rows with their timestamps.

`length` defaults to `20` and applies to both averages. The tool uses closing
prices and returns both series. Request two tool calls to compare different
lengths, such as a 50-day SMA and a 200-day EMA.

### RSI (`rsi`)

> Use `rsi` to show the latest 14-period RSI for SPY on 15-minute candles. Report its timestamp and any history warnings.

`length` defaults to `14`. The calculation uses closing prices and Wilder’s
smoothing. Use a longer history window when comparing exact values with a
chart that has more warm-up data.

### Stochastic oscillator (`stoch`)

> Use `stoch` to show the last five daily %K and %D values for SPY. Use a 14-bar %K lookback, 3-bar %K smoothing, and a 3-bar %D average.

`k_length=14` controls the high-low lookback, `smooth_k=3` smooths %K, and
`d_length=3` sets the %D averaging window.

### MACD (`macd`)

> Use `macd` to show SPY’s latest five daily MACD values with 12 fast periods, 26 slow periods, and 9 signal periods. Include the MACD line, signal, and histogram.

The defaults are `fast_length=12`, `slow_length=26`, and `signal_length=9`.
The fast length must be shorter than the slow length.

### Average True Range (`atr`)

> Use `atr` to calculate SPY’s 14-period daily ATR for December 24, 2026. Use history from `2024-12-24T00:00:00-05:00` through `2026-12-24T23:59:59-05:00` and return one value.

`length` defaults to `14`. ATR uses Wilder’s smoothing and is reported in
price units. For the latest ATR, omit the dates. To improve precision for a
historical chart comparison, move `start` earlier while keeping `end` fixed.

### Average Directional Index (`adx`)

> Use `adx` to compare Wilder’s and Simple 14-period ADX for SPY on the same daily candles. Return the latest timestamp, ADX, +DI, and −DI for each setting.

`length` defaults to `14` and `average_type` defaults to `wilders`. Pass
`average_type="simple"` to use simple averages for true range, directional
movement, and the directional index. The response fields `DMP` and `DMN`
represent +DI and −DI, with the length appended to their names.

## Price overlays

### VWAP (`vwap`)

> Use `vwap` to show SPY’s latest five 5-minute regular-session VWAP values. Tell me whether the last value includes every expected bar from the session open.

> Use `vwap` to show SPY’s latest five 5-minute regular-session VWAP values and bands at two standard deviations above and below VWAP. Include `complete_from_open` and any history warnings.

> Use `vwap` to show the latest 20-bar rolling VWAP for SPY on 5-minute candles.

`length` defaults to unset. With an intraday interval and no `length`, VWAP
resets at the regular-session open and `complete_from_open` describes coverage.
Set `length` for a rolling window, which can cross sessions. With a daily or
weekly interval and no `length`, the tool returns each bar’s typical price
`(high + low + close) / 3`. Intraday requests use regular-session candles.
For session bands, set `upper_multiplier` and `lower_multiplier` to
nonnegative distances from VWAP. For ±2 bands, pass `2` for both sides.
If you supply only one multiplier, the other defaults to `2`. Leave both
unset for VWAP alone.
[VWAP calculation and coverage](technical-analysis-reference.md#volume-weighted-average-price-vwap)

### Pivot points (`pivot_points`)

> Use `pivot_points` to show SPY’s latest completed daily pivot row with the standard method. Include the pivot, support levels, resistance levels, and row date.

> Use `pivot_points` to show SPY’s daily Thinkorswim-style pivot levels for December 28, 2026. Set `method="thinkorswim"`, use one prior bar, and retrieve daily candles from `2026-12-24T00:00:00-05:00` through `2026-12-28T23:59:59-05:00`. Return the December 28 row.

> Use `pivot_points` to show INTU’s Fibonacci monthly pivots for December 2026. Set the interval to `1mo`, set the end date to `2026-12-15`, and return one row. Show the reference month and all support and resistance levels.

`method` defaults to `standard`. The other choices are `fibonacci`,
`camarilla`, `woodie`, `demark`, and `thinkorswim`. `lookback` defaults to
one prior bar when omitted. The `thinkorswim` method requires daily candles
and one prior bar. To get today’s pivot row during the session, include both
the prior session and today in an explicit range with an `end` that includes
today’s candle. The row is labeled with today’s candle and uses prior-session
prices for the calculation.

Use `1mo` for month-based pivots. Each row uses the previous completed
calendar month. Use `1m` for one-minute candles.
[Monthly pivot details](technical-analysis-reference.md#calendar-month-pivots)

### Bollinger Bands (`bollinger_bands`)

> Use `bollinger_bands` to show SPY’s last five daily upper, middle, and lower bands with a 20-period SMA and a two-standard-deviation multiplier.

The defaults are `length=20`, `std_dev=2.0`, and `ma_mode="sma"`. Use
`ma_mode="ema"` for an exponential middle band. The bands are calculated
from closing prices.

### Keltner Channels (`keltner_channels`)

> Use `keltner_channels` on SPY’s 15-minute candles. Set the length to 20 and the multiplier to 1.5. Use an EMA of close for the middle line and Wilder’s average of true range for the bands. Show the last five values and their timestamps.

The defaults are `length=20`, `multiplier=2.0`, `price_source="close"`,
`average_type="ema"`, and `true_range_average_type="wilders"`. Each average
accepts `sma`, `ema`, `wma`, or `wilders`. The price source can be `close`,
`open`, `high`, `low`, `hl2`, `hlc3`, or `ohlc4`.
[Calculation and chart comparison](technical-analysis-reference.md#keltner-channels)

### Fibonacci levels (`fibonacci_levels`)

> Use `fibonacci_levels` for INTU with a manual swing high of 483.16 and a swing low of 252.84. Use the downward direction. Show the retracements and the 1.272 and 1.618 extensions.

> Use `fibonacci_levels` to find the latest confirmed up swing in the last 100 completed daily SPY candles. Require three bars on each side of each pivot. Show both anchor prices, their candle dates, and when each was confirmed.

Supply `swing_high` and `swing_low` for manual mode. You can add
`swing_high_at` and `swing_low_at` to infer `direction` from their order.
Manual mode otherwise defaults to `up`. For automatic mode, omit the anchor
prices and supply `lookback`. `confirmation_bars` defaults to `2`, and
`direction` can be `up`, `down`, or omitted for either. Use `end` for a
historical cutoff. This tool returns levels for one swing.

`extension_ratios` defaults to `[1.272, 1.618, 2.0, 2.618]`. To omit the
extensions, use an empty list. [Ratios and anchor selection](technical-analysis-reference.md#fibonacci-levels)

## Volatility and options

### Historical volatility (`historical_volatility`)

> Use `historical_volatility` to calculate SPY’s daily 20-period historical volatility with log returns and a 252-observation reference. Show annualized volatility, HV percentile, HV range rank, and the number of reference observations used.

| Argument | Default | What it controls |
|---|---|---|
| `period` | `20` | Number of returns for the return-based methods or candles for Parkinson. |
| `method` | `close_to_close` | Simple close-to-close returns, `log_returns`, or the high-low `parkinson` method. |
| `percentile_lookback` | Daily `252`, weekly `52`, or five nominal regular sessions of intraday bars | Number of valid volatility estimates in the comparison sample, including the latest. |
| `annualize_factor` | Daily `252`, weekly `52`, or 252 nominal 390-minute sessions for intraday | Observations per year for annualized outputs. |
| `bars` | Automatic | Candle target for automatic history. An explicit `start` fixes the request window. |

The tool returns a summary. Volatility values are in percentage points, so
`20.96` means 20.96%. `hv_percentile` counts the share of reference estimates
strictly below the current value. `hv_rank` measures its position between the
sample low and high. `percentile_rank` is the legacy name for `hv_percentile`.
The rank is undefined when the sample is flat. Check `percentile_reference`
for the dates, sample size, and any shortfall. Intraday calculations use
regular-session candles and skip returns across gaps.

### Straddle expected move (`expected_move`)

> Use `expected_move` for SPY options expiring on [YYYY-MM-DD]. Show the selected strike and expiration, quote sources and ages, the raw straddle move, the adjusted move, and the 1x and 2x boundaries.

> Use `expected_move` with a call premium of 5, a put premium of 5, and an underlying price of 600. Keep the default multiplier and show the raw and adjusted moves.

| Argument | Default | What it controls |
|---|---|---|
| `expiration_date` | Automatic | Give `YYYY-MM-DD` for an exact expiration. When omitted, the tool selects the closest eligible strike across returned expirations. |
| `call_price`, `put_price` | From the option chain | Override either premium. Provide both along with `underlying_price` to calculate entirely from supplied inputs. |
| `underlying_price` | Option-chain price or recent close | Reference price for selecting the strike and calculating the bounds. |
| `multiplier` | `0.85` | Scales the adjusted move and its boundaries. Use `1.0` for full-straddle boundaries. |
| `interval` | `1d` | Candle interval for the fallback price-history lookup only. |

`expected_move` is the sum of the premiums. The tool reports manual prices
as unverified. Its `*_percent` outputs are ratios, so `0.02` means 2%.

### IV-based expected move (`expected_move_iv`)

> Use `expected_move_iv` for SPY up to [expiration date and exact cutoff time with timezone]. Show the price, IV, IV source, quote ages, dollar move, and lower and upper price levels.

> Use `expected_move_iv` for SPY up to [expiration date and exact cutoff time with timezone]. Use 11.7% annualized IV and an underlying price of 737.48. Show the time remaining, dollar move, and both price levels.

| Argument | Default | What it controls |
|---|---|---|
| `expiration_at` | Required | A future cutoff with a timezone offset, such as `2027-01-04T16:00:00-05:00`. Use the cutoff for your option series. |
| `implied_volatility_pct` | Average of the at-the-money call and put IVs | Use percentage points, such as `11.7` for 11.7% annualized IV. The automatic value is labeled as a contract-level proxy. |
| `underlying_price` | Exact-expiration option-chain price | Supply your own price and IV to calculate entirely from your inputs. |

This estimate uses annualized IV and elapsed time on an ACT/365 basis. The
tool reports symmetric price levels, and `expected_move_percent` is a ratio.
The Thinkorswim expiration header uses a series-level measure. For a fair
comparison, record the method, IV source, underlying price, and cutoff used.
[Options expected-move calculations](technical-analysis-reference.md#options-expected-move)
