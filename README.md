# Stock game copilot

In a student trading competition, the goal is to finish first among about 1,100 players in a few weeks, not to earn a good average return. This tool estimates the probability of finishing first for candidate portfolios, from a model of the other players calibrated on the leaderboard, and recommends the orders to place by hand.

> **Screenshot:** _to be added_ (the Streamlit dashboard needs live market data).

Built for the Crédit Agricole Nord de France student stock game (autumn 2026). It never connects to the game platform and never places an order: the player copies the leaderboard in and places orders manually.

## Approach

```mermaid
flowchart LR
    LB[Leaderboard pasted<br/>by the player] --> Fit[Fit a model of<br/>the other players]
    MD[Prices: Boursorama live,<br/>Yahoo history] --> Vol[Volatility forecast,<br/>earnings jumps, correlation]
    Fit --> MC[Monte Carlo<br/>20,000 draws]
    Vol --> MC
    MC --> Search[Search portfolios<br/>of 25 % lines]
    Search --> Rec[Recommended orders,<br/>sells first]
    Rec --> UI[Streamlit dashboard]
    Rec --> Agent[Background agent:<br/>Windows / phone notification]
```

**The field.** Each player's past return over $T_p$ sessions is modelled as $r_i = m + s_i\sqrt{T_p}\,z_i$ with $\log s_i \sim \mathcal N(\mu, \delta^2)$. The parameters $(m, \mu, \delta)$ are fitted so that simulated order statistics match the points read from the leaderboard. Future volatility is drawn conditionally on rank, since leaders are on average the players who took the most risk, with scenarios for leaders who lock in gains and chasers who go all in on leverage.

**My portfolio.** $x_u = \sigma_u\sqrt{\tau/252}\,(\rho_u M + \sqrt{1-\rho_u^2}\,\varepsilon_u)$ minus fees and leveraged-ETF decay, with Student-t(5) shocks. $P(\text{1st}) = P\big(W_u(1+x_u) > \max_i W_i(1+x_i)\big)$ is estimated on 20,000 draws and interpolated on a grid of (volatility, correlation to the field, cost).

**Volatility forecast.** $\sigma = 0.5\,\sigma_{EWMA(0.94)} + 0.3\,\sigma_{60d} + 0.2\,\sigma_{250d}$, scaled by 0.88 for stocks after calibration, plus earnings jumps from a catalyst calendar.

## Why variance and not expected return

With an expected return close to zero and a threshold $g > 0$ to beat, $P(\sigma Z > g) = \Phi(-g/\sigma)$ grows with $\sigma$. So the useful levers are to raise variance, to stay uncorrelated with the other players, and to cut risk once ahead. Before relying on that, I checked whether any directional signal was worth using. Walk-forward backtests, 2022-10 to 2026-09, one decision every 5 sessions, 10-session horizon:

| Test | Result |
|---|---|
| 7 simple signals (momentum 5 to 120 days, 60-day volatility, distance to 52-week high, volume ratio), rank IC | 0 of 7 significant (largest \|t\| = 1.52) |
| LightGBM, retrained every 60 days, 10-session purge, 7 features | out-of-sample IC −0.006 (t = −0.29); top-4 excess return −2.52 % per 10 sessions |
| Basket of the 4 most volatile Paris stocks, chosen ex ante | σ = 9.8 % per 10 sessions, the widest spread of all options tested; P(R ≥ +12 %) = 11 % vs 0 % for the equal-weight universe |
| Volatility model calibration | σ(realized / predicted) = 0.84 overall, RMS 0.93 over the last 12 months |

No directional signal survived, so LightGBM is not used to rank portfolios. Volatility is predictable, but the forecast overshot by about 20 %, which is where the 0.88 factor comes from. Full tables: [`backtest_results.md`](backtest_results.md).

## Stack

Python 3.12, NumPy, SciPy, pandas, LightGBM, yfinance, Streamlit, Plotly.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt     # source .venv/bin/activate on macOS/Linux
.venv\Scripts\streamlit run app.py               # http://localhost:8501
.venv\Scripts\python backtest.py                 # regenerates backtest_results.md (about 30 s)
```

`agent.py` runs the same analysis every 2 minutes during market hours and sends a notification with the exact order when the recommendation changes (Windows toast, plus [ntfy.sh](https://ntfy.sh) if a topic is set in the dashboard).

Tests: `python tests/test_ranking.py` (leaderboard parsing), `python tests/smoke_engine.py` (field fit), `python tests/ui_smoke.py` (Streamlit app test).

## Project layout

| File | Role |
|---|---|
| `universe.py` | Candidate universe: SBF 120, large European stocks, US stocks, leveraged ETFs |
| `data.py` | Yahoo history (6 h cache) and Boursorama live quotes (1-minute bars) |
| `ranking.py` | Parses the leaderboard pasted from the game site |
| `tournament.py` | Fits the field to the leaderboard, Monte Carlo of the final ranking |
| `advisor.py` | Volatility forecast, earnings jumps, correlation to the field, portfolio search |
| `engine.py`, `risk.py` | Decision rules, position limits, sector clusters |
| `backtest.py` | Walk-forward backtests (variance thesis, signals, LightGBM) |
| `agent.py`, `alerts.py` | Background agent and notifications |
| `app.py` | Streamlit dashboard |

## Known limits

- The field is fitted on a handful of leaderboard points. Its size, correlation and behaviour are assumptions exposed as sliders, so $P(\text{1st})$ is an order of magnitude (±50 % relative).
- Survivorship bias in the backtests: the universe uses today's SBF 120 members.
- The list of instruments available on the platform had to be entered by hand (`platform_map.csv`).
- The Boursorama endpoint is undocumented and can change; the code falls back to Yahoo.
- UI and comments are in French.

## License

[MIT](LICENSE)
