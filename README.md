# Schwab MCP Plus

> Beyond the Schwab API — a powerful, easy-to-deploy financial analytics and brokerage MCP server for AI applications like Claude, ChatGPT, etc

Schwab MCP Plus is an easy-to-use Schwab MCP server for portfolio and market
analytics. It’s a fork of [jkoelker/schwab-mcp](https://github.com/jkoelker/schwab-mcp)
that adds browser-based management, Docker Compose deployments for ChatGPT
and Claude, and expanded technical and options analytics.

## Browser control panel

Start or stop the MCP server, view logs, and configure scheduling from your
browser. Run continuously or set a daily start and stop time with optional
weekend scheduling. Settings persist across container restarts.
[Control panel guide](docs/control-panel.md)

## ChatGPT and Claude with Docker Compose

Choose the profile for your assistant after configuring its tunnel credentials.

| Profile | Start command | Connection |
|---|---|---|
| `chatgpt` | `docker compose --profile chatgpt up -d` | OpenAI Secure MCP Tunnel |
| `claude` | `docker compose --profile claude up -d` | HTTPS via ngrok with bearer authentication |

Both profiles reach the MCP server over the private Compose network.
[Set up ChatGPT](docs/end-user-compose.md#optional-connect-chatgpt-with-openai-secure-mcp-tunnel) ·
[Set up Claude](docs/end-user-compose.md#optional-connect-claude-desktop-and-iphone-through-ngrok)

## Schwab sign-in and token renewal

Use **Authenticate with Schwab** in the control panel for initial sign-in
or when Schwab requires reauthorization. After you complete the browser
flow, the control panel saves the renewed token in the persistent data
directory and starts the MCP server automatically.
[Sign-in workflow](docs/control-panel.md#startup-page-workflow)

## Technical analysis and options

The 14 technical tools cover trend, momentum, price overlays, historical
volatility, and options expected move. Use the
[ChatGPT and Claude prompt guide](docs/technical-analysis-prompts.md) for
copy-ready examples, arguments, and defaults.

Keltner Channels support separate moving averages for the centerline and
true range. [Keltner Channels settings](docs/technical-analysis-reference.md#keltner-channels)

Fibonacci retracements and extensions use manual prices or automatically
confirmed swing anchors. [Fibonacci levels](docs/technical-analysis-reference.md#fibonacci-levels)

### Technical Indicator History

Schwab MCP Plus improves how the existing indicators fetch price history.
Automatic lookbacks widen when more usable candles are needed and report
shortfalls. This project also adds Thinkorswim-style daily pivots, Simple ADX,
and distinct volatility rank and percentile fields.
[History and warm-up details](docs/technical-analysis-reference.md#technical-indicator-history)

### Volume-Weighted Average Price (VWAP)

This project enhances the existing `vwap` tool with exchange-aware session
resets, a fixed-length rolling window, and a flag that shows whether session
data is complete from the open. Sessions account for holidays and early closes.
Session VWAP also supports optional volume-weighted standard deviation bands.
[VWAP calculation and coverage](docs/technical-analysis-reference.md#volume-weighted-average-price-vwap)

### Options Expected Move

This project enhances the existing straddle tool, `expected_move`, with
exact-expiration selection and quote source and freshness details. It adds
`expected_move_iv` for a separate estimate based on implied volatility.
[Expected-move calculations](docs/technical-analysis-reference.md#options-expected-move)

## Quick start

1. Install Docker with Compose. Create a Schwab developer app in the
   [Schwab Developer Portal](https://developer.schwab.com/) and register
   `https://127.0.0.1:8443/callback` as its callback URL.
2. Place [compose.yaml](compose.yaml) and [.env.example](.env.example) in the
   same folder. Copy `.env.example` to `.env` and enter your Schwab client ID
   and secret. For the Claude profile, also download [ngrok-policy.yml](ngrok-policy.yml).
3. Run `docker compose pull` and `docker compose up -d`.
4. Open [the control panel](http://localhost:8888) and authenticate with Schwab.
   Follow the instructions for your preferred assistant to connect it.

[Full Docker Compose setup and troubleshooting](docs/end-user-compose.md)

## License

[MIT License](LICENSE)
