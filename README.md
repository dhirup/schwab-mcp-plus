# Schwab MCP Plus

> Beyond the Schwab API — a powerful, easy-to-deploy financial analytics and brokerage MCP server for AI applications like Claude, ChatGPT, etc

**Schwab MCP Plus** is an easy-to-use Schwab MCP server for portfolio and market analytics, with optional approval-gated trading. It builds on [jkoelker/schwab-mcp](https://github.com/jkoelker/schwab-mcp) as a fork with advanced technical analysis, options analytics, browser-based management, simplified Docker deployment, and secure LLM integration.

## Features

- **Market and portfolio analytics** cover real-time quotes, price history, market movers, account balances, positions, and transactions.
- **Advanced technical analysis and options analytics** include indicators such as SMA and RSI, plus standard and advanced option chains.
- **Browser-based management** lets you handle Schwab sign-in, manage the MCP server, and view logs from the control panel.
- **Simplified Docker deployment** uses Docker Compose to run the server and control panel.
- **Secure LLM integration** supports optional remote connections through OpenAI Secure MCP Tunnel for ChatGPT and HTTPS via ngrok for Claude.
- **Approval-gated trading** supports equity and options orders, including OCO and bracket strategies, with Discord or Signal approvals.

## Quick Start

### Prerequisites

*   Python 3.10 or higher
*   [uv](https://github.com/astral-sh/uv) (recommended) or `pip`
*   A Schwab Developer App Key and Secret (from the [Schwab Developer Portal](https://developer.schwab.com/))

### Installation

For most users, installing via `uv tool` or `pip` is easiest:

```bash
# Using uv (recommended for isolation)
uv tool install 'schwab-mcp-plus[ta] @ git+https://github.com/dhirup/schwab-mcp-plus.git'

# Using pip
pip install 'schwab-mcp-plus[ta] @ git+https://github.com/dhirup/schwab-mcp-plus.git'
```

The `ta` extra installs pandas, pandas-ta-classic, and exchange-calendars for
the technical-analysis tools (SMA, RSI, ...). Without it those tools are skipped at startup with a
warning; pass `--no-technical-tools` to run without them deliberately. Add the
`signal` extra (`schwab-mcp-plus[ta,signal]`) for Signal approvals.

Pass secrets through environment variables (or `schwab-mcp-plus save-credentials`)
rather than command-line flags, which are visible to other local users in
`ps` and end up in shell history:

```bash
export SCHWAB_CLIENT_ID=YOUR_KEY
export SCHWAB_CLIENT_SECRET=YOUR_SECRET
export SCHWAB_MCP_DISCORD_TOKEN=BOT_TOKEN   # only for Discord approvals
```

### Authentication

Before running the server, you must authenticate with Schwab to generate a token file.

```bash
# If installed via uv tool or pip (with SCHWAB_CLIENT_ID / SCHWAB_CLIENT_SECRET exported)
schwab-mcp-plus auth --callback-url https://127.0.0.1:8182

# If running from source
uv run schwab-mcp-plus auth --callback-url https://127.0.0.1:8182
```

This opens a browser for Schwab sign-in and saves the token in the platform’s user-data directory under `schwab-mcp-plus`. On Linux the default is `~/.local/share/schwab-mcp-plus/token.yaml`. On macOS it is `~/Library/Application Support/schwab-mcp-plus/token.yaml`.

When upgrading a native install, stop the old server and move its `schwab-mcp` user-data directory to `schwab-mcp-plus` if the new directory does not exist. This preserves tokens and credentials.

### Running the Server

Start the MCP server to expose the tools to your MCP client.

```bash
# Credentials come from SCHWAB_CLIENT_ID / SCHWAB_CLIENT_SECRET (see above).

# Basic Read-Only Mode (Safest)
schwab-mcp-plus server

# Streamable HTTP (for reverse proxies / remote MCP connectors)
schwab-mcp-plus server --http --host 127.0.0.1 --port 8000

# With Trading Enabled (Requires Discord Approval; token from SCHWAB_MCP_DISCORD_TOKEN)
schwab-mcp-plus server \
  --discord-channel-id CHANNEL_ID \
  --discord-approver YOUR_USER_ID

# Or approve over Signal instead (requires a local bbernhard/signal-cli-rest-api
# daemon running in MODE=json-rpc or json-rpc-native; other modes cannot
# stream replies and silently consume them)
schwab-mcp-plus server \
  --signal-account +15555550100 \
  --signal-approver +15555550199
```

Default transport is **stdio** (Claude Desktop and most local MCP clients).
Use `--http` for FastMCP streamable-http when fronting the server with a
gateway or remote connector (MCP endpoint is `/mcp` on the bound host:port).

> **Note**: For trading capabilities, you must set up an approval backend: either a Discord bot (see [Discord Setup Guide](docs/discord-setup.md)) or Signal via a local [signal-cli REST daemon](https://github.com/bbernhard/signal-cli-rest-api) running in `MODE=json-rpc` (or `json-rpc-native`). Configure either backend, not both. (The `signal` extra declares the websockets dependency explicitly; a default install already includes it transitively.)

## Container Control Panel

The fork's browser-based container control panel has separate documentation:
[Container Control Panel](docs/control-panel.md). End users who only need the
Docker Compose files should use the
[End-User Docker Compose Guide](docs/end-user-compose.md).

## Configuration

You can configure the server using CLI flags or Environment Variables.

| Flag | Env Variable | Description |
|------|--------------|-------------|
| `--client-id` | `SCHWAB_CLIENT_ID` | **Required**. Schwab App Key. |
| `--client-secret` | `SCHWAB_CLIENT_SECRET` | **Required**. Schwab App Secret. |
| `--callback-url` | `SCHWAB_CALLBACK_URL` | Redirect URL (default: `https://127.0.0.1:8182`). |
| `--token-path` | N/A | Path to save/load token (default: `~/.local/share/...`). |
| `--http` | N/A | Use streamable-http transport instead of stdio. |
| `--host` | `MCP_HOST` | Bind address when using `--http` (default: `127.0.0.1`). |
| `--port` | `MCP_PORT` | Bind port when using `--http` (default: `8000`). |
| `--jesus-take-the-wheel`| N/A | **DANGER**. Bypasses Discord approval for trades. |
| `--no-technical-tools` | N/A | Disables technical analysis tools (SMA, RSI, etc.). |
| `--json` | N/A | Returns JSON instead of formatted text (useful for some agents). Null/empty fields are stripped to reduce token usage. |

### Container Usage

A Docker/Podman image is available at `ghcr.io/dhirup/schwab-mcp-plus`.
For this fork's startup page, OAuth callback listener, and managed MCP process,
see the [Container Control Panel guide](docs/control-panel.md).

For direct server usage:

```bash
podman run --rm -it \
  --env SCHWAB_CLIENT_ID=... \
  --env SCHWAB_CLIENT_SECRET=... \
  -v ~/.local/share/schwab-mcp-plus:/schwab-mcp-plus \
  ghcr.io/dhirup/schwab-mcp-plus:latest server --token-path /schwab-mcp-plus/token.yaml
```

## Available Tools

The server provides a rich set of tools for LLMs.

### 📊 Market Data
| Tool | Description |
|------|-------------|
| `get_quotes` | Real-time quotes for symbols. |
| `get_market_hours` | Market open/close times. |
| `get_movers` | Top gainers/losers for an index. |
| `get_option_chain` | Standard option chain data. |
| `get_price_history_*` | Historical candles (minute, day, week). |

### 💼 Account Info
| Tool | Description |
|------|-------------|
| `get_accounts` | List linked accounts (pass `include_positions=True` for holdings). |
| `get_account` | Balances for one account by hash (pass `include_positions=True` for holdings). |
| `get_transactions` | History of trades and transfers. |
| `get_orders` | Status of open and filled orders. |

### 💸 Trading (Requires Approval)
Placing an order is two steps: preview it, then place it by ID. Every
`preview_*` tool builds the order and calls Schwab's preview API to return
the projected order details plus a `preview_id`; `place_previewed_order`
then submits that exact previewed order — no re-derivation from parameters,
so the LLM can't hallucinate a different order than what was reviewed.
Replacing an order uses the same safe flow: preview a complete single-leg
equity, option, or equity trailing-stop description with
`preview_replacement_order`, then call `replace_previewed_order` for the
bound target order.

| Tool | Description |
|------|-------------|
| `preview_equity_order` | Preview a stock/ETF buy or sell. |
| `preview_option_order` | Preview an option contract buy or sell. |
| `preview_bracket_order` | Preview an entry + take-profit + stop-loss order. Stop-loss exit type defaults to `STOP`; pass `loss_type` (`STOP`, `STOP_LIMIT`, or `LIMIT`) for a different exit, plus `loss_limit_price` when `loss_type` is `STOP_LIMIT`; the response's `resolved_leg_types` shows what was actually built. |
| `preview_replacement_order` | Preview a complete single-leg replacement for an existing order. |
| `place_previewed_order` | Place the exact order returned by a `preview_*` call, by `preview_id`. Requires approval. |
| `replace_previewed_order` | Replace the exact order bound to a replacement preview. Requires approval. |
| `cancel_order` | Cancel an open order. |

*(See full tool list in `src/schwab_mcp/tools/`)*

[Technical analysis prompt guide](docs/technical-analysis-prompts.md) for ChatGPT and Claude, with examples, arguments, and defaults for each tool.

### Technical Indicator History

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

### Average Directional Index (ADX)

`adx` defaults to Wilder's smoothing. Pass `average_type="simple"` for the
simple moving average convention used by Thinkorswim's Simple setting. It
averages true range and positive and negative directional movement over
`length` bars to calculate `DMP` and `DMN`, then averages the directional index
(DX) over `length` bars to calculate ADX. If both directional indicators are
zero, DX is zero. A complete Simple ADX value requires at least `2 × length`
candles. The response reports the selected `average_type`.

### Pivot Points

Use `pivot_points` with `method="thinkorswim"` and `interval="1d"` to use
Thinkorswim's daily third-level formulas. `R3` and `S3` extend `R2` and `S2`
by one more full prior-session range. The pivot and the first two levels
use the standard formulas. Leave `lookback` unset or pass `1` to use one
prior session.

Each row uses the previous candle's high, low, and close. For a comparison
during today's session, use an explicit range that covers both today's
candle and the prior session. Today's candle labels the output row, and its
prices do not enter today's pivot calculation.

### Volume-Weighted Average Price (VWAP)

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

For a Thinkorswim comparison, use the same symbol, candle interval, session
dates, regular-hours setting, and completed OHLCV bars. Compare session VWAP
only where `complete_from_open` is true. Numerical parity with Thinkorswim
has not been verified.

### Historical Volatility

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

### Options Expected Move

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

Use `expected_move_iv` for a separate estimate based on implied volatility.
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

For an underlying price of 600 and call and put premiums of 5 each, the raw
move is 10 (about 1.67%) and the adjusted move is 8.5 (about 1.42%) at the
default multiplier. The 1x range is 591.5–608.5 and the 2x range is 583–617.

## Development

To contribute to this project:

```bash
# Clone and install dependencies
git clone https://github.com/dhirup/schwab-mcp-plus.git
cd schwab-mcp-plus
uv sync

# Run tests
uv run pytest

# Format and Lint
uv run ruff format . && uv run ruff check .
```

### Mutation testing

Run a local mutation campaign with `make mutation` (two workers). The weekly
GitHub Actions workflow runs Sundays at 07:29 UTC and also supports manual
runs. CI limits the mutation step to 20 minutes and saves reports for 14 days;
surviving mutants are informational and do not fail the build by score.

## License

MIT License.
