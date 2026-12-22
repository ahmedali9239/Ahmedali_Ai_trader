"""Ahmed AI Trader V3 — forex signal research and paper trading only.
This application does not place real trades and does not guarantee signal outcomes.
"""
from __future__ import annotations

import sqlite3
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Ahmed AI Trader",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

TZ = "Asia/Karachi"
DB = "paper.db"
ONE_MIN = pd.Timedelta(minutes=1)
PAIRS = (
    "AUD/CAD AUD/JPY AUD/USD CAD/JPY CHF/JPY EUR/AUD EUR/CAD EUR/CHF EUR/GBP EUR/JPY EUR/USD "
    "GBP/AUD GBP/CAD GBP/CHF GBP/JPY GBP/USD NZD/JPY NZD/USD USD/CAD USD/CHF USD/JPY"
).split()
STRATEGIES = [
    "Combined", "EMA trend", "RSI reversion", "Bollinger reversal",
    "MACD momentum", "ADX trend", "Breakout", "Multi-timeframe",
    "Combined +filters", "EMA trend +filters", "RSI reversion +filters",
    "Bollinger reversal +filters", "MACD momentum +filters", "ADX trend +filters",
    "Breakout +filters", "Multi-timeframe +filters",
]
BASE_STRATEGIES = STRATEGIES[:8]

# --------- Visual design ---------
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1500px;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(148,163,184,.18);}
    [data-testid="stSidebar"] .block-container {padding-top: 1.5rem;}
    .brand-kicker {font-size: .76rem; letter-spacing: .22em; color:#9ca3af; font-weight:700;}
    .brand-title {font-size:2rem; line-height:1.1; font-weight:850; letter-spacing:.02em; margin:.2rem 0 .35rem 0;}
    .subtle {color:#9ca3af; font-size:.9rem;}
    .hero {border:1px solid rgba(148,163,184,.23); border-radius:22px; padding:26px 28px;
           background:linear-gradient(135deg, rgba(30,41,59,.85), rgba(15,23,42,.72)); margin:.6rem 0 1rem 0;}
    .hero-label {font-size:.78rem; letter-spacing:.16em; color:#aab4c5; font-weight:700; text-transform:uppercase;}
    .hero-signal {font-size:3.6rem; font-weight:900; line-height:1.08; margin:.35rem 0;}
    .hero-note {font-size:.96rem; color:#cbd5e1;}
    .pill {display:inline-block; border:1px solid rgba(148,163,184,.28); border-radius:99px;
           padding:5px 11px; font-size:.78rem; color:#cbd5e1; margin:2px 5px 2px 0;}
    div[data-testid="stMetric"] {background:rgba(30,41,59,.42); border:1px solid rgba(148,163,184,.16);
          border-radius:15px; padding:12px 14px;}
    div.stButton > button {border-radius:11px; font-weight:700;}
    h2, h3 {letter-spacing:-.02em;}
    </style>
    """,
    unsafe_allow_html=True,
)

cfg = st.session_state.setdefault(
    "cfg",
    {
        "payout": 80.0,
        "spread": 0.5,
        "delay": 1,
        "min_n": 60,
        "stake": 1.0,
        "day_loss": 3.0,
        "streak": 3,
        "log_all": True,
    },
)

# --------- Data handling ---------
def normalize_ohlc(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance ne empty dataset diya.")
    d = raw.copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d.columns = [str(c).strip().title() for c in d.columns]
    needed = ["Open", "High", "Low", "Close"]
    missing = [c for c in needed if c not in d.columns]
    if missing:
        raise ValueError(f"OHLC columns missing: {', '.join(missing)}")
    idx = pd.DatetimeIndex(d.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    d.index = idx
    d = d[needed].apply(pd.to_numeric, errors="coerce").dropna()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    if d.empty:
        raise ValueError("OHLC data clean karne ke baad empty hai.")
    return d


@st.cache_data(ttl=15, show_spinner=False, max_entries=40)
def fetch_minutes(pair: str) -> pd.DataFrame:
    ticker = pair.replace("/", "") + "=X"
    raw = yf.Ticker(ticker).history(
        period="5d", interval="1m", auto_adjust=False, prepost=False, actions=False
    )
    return normalize_ohlc(raw)


def closed_minutes(d: pd.DataFrame) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC")
    # Yahoo 1-minute bars are timestamped at the start of the minute.
    return d[d.index + ONE_MIN <= now]


def make_candles(d: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if d.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    rule = f"{minutes}min"
    grouped = d.resample(rule, label="left", closed="left", origin="start_day")
    c = grouped.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    counts = grouped["Close"].count()
    # Keep only complete bars. This deliberately avoids signals from partially formed candles.
    c = c[counts == minutes].dropna()
    return c


# --------- Indicators and signals ---------
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def wilder(series: pd.Series, period: int = 14) -> pd.Series:
    return series.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def direction(up: pd.Series | np.ndarray, down: pd.Series | np.ndarray, index: pd.Index) -> pd.Series:
    up_arr = np.asarray(up, dtype=bool)
    down_arr = np.asarray(down, dtype=bool)
    return pd.Series(np.where(up_arr, 1, np.where(down_arr, -1, 0)), index=index, dtype="int64")


def build_signals(d: pd.DataFrame, minutes: int) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    c = make_candles(d, minutes)
    if len(c) < 80:
        raise ValueError(
            f"Sirf {len(c)} complete {minutes}-minute candles mili hain. Kam az kam 80 chahiye."
        )

    close = c["Close"]
    idx = c.index
    delta = close.diff()
    avg_gain = wilder(delta.clip(lower=0))
    avg_loss = wilder((-delta).clip(lower=0))
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)

    prev_close = close.shift(1)
    true_range = pd.concat(
        [c["High"] - c["Low"], (c["High"] - prev_close).abs(), (c["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = wilder(true_range)
    plus_move = c["High"].diff()
    minus_move = -c["Low"].diff()
    plus_dm = plus_move.where((plus_move > minus_move) & (plus_move > 0), 0.0)
    minus_dm = minus_move.where((minus_move > plus_move) & (minus_move > 0), 0.0)
    plus_di = 100 * wilder(plus_dm) / atr.replace(0, np.nan)
    minus_di = 100 * wilder(minus_dm) / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = wilder(dx)

    fast, slow = ema(close, 9), ema(close, 21)
    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_sd = close.rolling(20, min_periods=20).std()
    bb_hi, bb_lo = bb_mid + 2 * bb_sd, bb_mid - 2 * bb_sd
    macd_line = ema(close, 12) - ema(close, 26)
    macd_signal = ema(macd_line, 9)
    macd_hist = macd_line - macd_signal

    # Higher-timeframe bias: the 15m bar is shifted to its close time before alignment.
    htf_candles = make_candles(d, 15)
    if len(htf_candles) >= 25:
        htf_bias = np.sign(ema(htf_candles["Close"], 9) - ema(htf_candles["Close"], 21))
        htf_bias.index = htf_bias.index + pd.Timedelta(minutes=15)
        aligned = htf_bias.reindex(idx + pd.Timedelta(minutes=minutes), method="ffill")
        htf = pd.Series(aligned.to_numpy(), index=idx).fillna(0).astype(int)
    else:
        htf = pd.Series(0, index=idx, dtype="int64")

    # Raw direction states are used for confluence; individual strategies emit only a
    # fresh event/crossing so the app does not repeat the same setup on every candle.
    ema_state = direction((close > fast) & (fast > slow), (close < fast) & (fast < slow), idx)
    macd_state = direction(macd_hist > 0, macd_hist < 0, idx)
    adx_state = direction((adx >= 20) & (plus_di > minus_di), (adx >= 20) & (minus_di > plus_di), idx)
    ema_prev = ema_state.shift(1).fillna(0)
    sig: dict[str, pd.Series] = {}
    sig["EMA trend"] = direction((ema_state == 1) & (ema_prev != 1), (ema_state == -1) & (ema_prev != -1), idx)
    sig["RSI reversion"] = direction(
        (rsi < 30) & (rsi.shift(1) >= 30),
        (rsi > 70) & (rsi.shift(1) <= 70),
        idx,
    )
    sig["Bollinger reversal"] = direction(
        (close.shift(1) < bb_lo.shift(1)) & (close > bb_lo),
        (close.shift(1) > bb_hi.shift(1)) & (close < bb_hi),
        idx,
    )
    sig["MACD momentum"] = direction(
        (macd_hist > 0) & (macd_hist.shift(1) <= 0),
        (macd_hist < 0) & (macd_hist.shift(1) >= 0),
        idx,
    )
    adx_prev = adx_state.shift(1).fillna(0)
    sig["ADX trend"] = direction(
        (adx_state == 1) & (adx_prev != 1),
        (adx_state == -1) & (adx_prev != -1),
        idx,
    )
    prior_high = c["High"].rolling(20, min_periods=20).max().shift(1)
    prior_low = c["Low"].rolling(20, min_periods=20).min().shift(1)
    sig["Breakout"] = direction(
        (close > prior_high) & (close.shift(1) <= prior_high.shift(1)),
        (close < prior_low) & (close.shift(1) >= prior_low.shift(1)),
        idx,
    )
    sig["Multi-timeframe"] = sig["EMA trend"].where((sig["EMA trend"] == htf) & (htf != 0), 0)

    regime = pd.Series(
        np.where(adx >= 22, "Trending", np.where(adx <= 18, "Ranging", "Mixed")), index=idx
    )
    trend_score = ema_state + macd_state + adx_state + htf
    range_score = direction(rsi < 32, rsi > 68, idx) + sig["Bollinger reversal"]
    trend_bias = direction(trend_score >= 3, trend_score <= -3, idx)
    trend_prev = trend_bias.shift(1).fillna(0)
    trend_event = direction(
        (trend_bias == 1) & (trend_prev != 1),
        (trend_bias == -1) & (trend_prev != -1),
        idx,
    )
    range_event = direction(
        (range_score >= 1) & (range_score.shift(1) < 1),
        (range_score <= -1) & (range_score.shift(1) > -1),
        idx,
    )
    combined = pd.Series(0, index=idx, dtype="int64")
    combined.loc[regime == "Trending"] = trend_event.loc[regime == "Trending"]
    combined.loc[regime == "Ranging"] = range_event.loc[regime == "Ranging"]
    sig["Combined"] = combined

    # Light-touch filters: filter low-volatility bars and (for trend setups) opposing HTF bias.
    vol_floor = atr.rolling(100, min_periods=40).quantile(0.10)
    vol_ok = atr.notna() & (atr >= vol_floor)
    for name in BASE_STRATEGIES:
        raw_sig = sig[name]
        is_mean_reversion = name in ("RSI reversion", "Bollinger reversal")
        if is_mean_reversion:
            filter_ok = vol_ok & (regime != "Trending")
        else:
            filter_ok = vol_ok & ((htf * raw_sig >= 0) | (raw_sig == 0))
        if name == "Combined":
            filter_ok = vol_ok & (regime != "Mixed")
        sig[name + " +filters"] = raw_sig.where(filter_ok, 0)

    signal_frame = pd.DataFrame(sig, index=idx).replace([np.inf, -np.inf], 0).fillna(0).astype(int)
    diagnostics = pd.DataFrame(
        {"RSI": rsi, "ADX": adx, "ATR": atr, "HTF": htf, "EMA fast": fast, "EMA slow": slow}, index=idx
    )
    return signal_frame, regime, diagnostics


# --------- Backtest and statistics ---------
def make_trades(
    d: pd.DataFrame, signal: pd.Series, minutes: int, pair: str,
) -> pd.DataFrame:
    active = signal[signal != 0]
    if active.empty:
        return pd.DataFrame(columns=["time", "direction", "move", "pnl"])
    entry_times = active.index + pd.Timedelta(minutes=minutes + int(cfg["delay"]))
    exit_times = entry_times + pd.Timedelta(minutes=minutes - 1)
    entries = d["Open"].reindex(entry_times).to_numpy(dtype=float)
    exits = d["Close"].reindex(exit_times).to_numpy(dtype=float)
    move = (exits - entries) * active.to_numpy(dtype=float)
    spread = float(cfg["spread"]) * (0.01 if "JPY" in pair else 0.0001)
    valid = np.isfinite(move) & np.isfinite(entries) & np.isfinite(exits)
    move = move[valid]
    pnl = np.where(move > spread, float(cfg["payout"]) / 100, np.where(np.abs(move) <= 1e-12, 0.0, -1.0))
    return pd.DataFrame(
        {
            "time": entry_times[valid],
            "direction": active.to_numpy(dtype=int)[valid],
            "entry": entries[valid],
            "exit": exits[valid],
            "move": move,
            "pnl": pnl,
        }
    )


def statistics(t: pd.DataFrame) -> dict[str, Any]:
    if t.empty:
        return {
            "Trades": 0, "Wins": 0, "Losses": 0, "Draws": 0, "Win rate %": 0.0,
            "95% CI low": 0.0, "95% CI high": 0.0, "EV / trade": 0.0,
            "Profit factor": 0.0, "Max drawdown": 0.0, "Longest losing streak": 0,
        }
    wins = int((t.pnl > 0).sum())
    losses = int((t.pnl < 0).sum())
    draws = int((t.pnl == 0).sum())
    n = wins + losses
    p = wins / n if n else 0.0
    # 95% Wilson score interval for a binomial win rate.
    z = 1.959963984540054
    if n:
        den = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / den
        half = z * np.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n))) / den
        ci_low, ci_high = 100 * (centre - half), 100 * (centre + half)
    else:
        ci_low = ci_high = 0.0
    equity = t.pnl.cumsum()
    drawdown = equity.cummax().clip(lower=0) - equity
    loss_run = longest = 0
    for value in t.pnl:
        if value < 0:
            loss_run += 1
            longest = max(longest, loss_run)
        elif value > 0:
            loss_run = 0
    gross_profit = float(t.loc[t.pnl > 0, "pnl"].sum())
    gross_loss = float(-t.loc[t.pnl < 0, "pnl"].sum())
    return {
        "Trades": len(t), "Wins": wins, "Losses": losses, "Draws": draws,
        "Win rate %": round(100 * p, 2), "95% CI low": round(ci_low, 2),
        "95% CI high": round(ci_high, 2), "EV / trade": round(float(t.pnl.mean()), 4),
        "Profit factor": round(gross_profit / gross_loss, 3) if gross_loss else 0.0,
        "Max drawdown": round(float(drawdown.max()), 3), "Longest losing streak": longest,
    }


def break_even_rate() -> float:
    payout = float(cfg["payout"]) / 100
    return 100 / (1 + payout)


def research_all(d: pd.DataFrame, minutes: int, pair: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    signals, _, _ = build_signals(d, minutes)
    first = d.index[0]
    cut1 = d.index[int(len(d) * 0.50)]
    cut2 = d.index[int(len(d) * 0.70)]
    end = d.index[-1] + pd.Timedelta(hours=1)
    result_rows = []
    trade_sets: dict[str, pd.DataFrame] = {}
    for name in STRATEGIES:
        trades = make_trades(d, signals[name], minutes, pair)
        trade_sets[name] = trades
        train = trades[(trades.time >= first) & (trades.time < cut1)]
        valid = trades[(trades.time >= cut1) & (trades.time < cut2)]
        test = trades[(trades.time >= cut2) & (trades.time < end)]
        result_rows.append(
            {
                "Strategy": name,
                "Train": statistics(train)["Trades"],
                "Train EV": statistics(train)["EV / trade"],
                "Validation": statistics(valid)["Trades"],
                "Validation EV": statistics(valid)["EV / trade"],
                **{f"Test {k}": v for k, v in statistics(test).items()},
            }
        )
    return pd.DataFrame(result_rows), trade_sets


def evaluate_strategy(d: pd.DataFrame, minutes: int, pair: str, name: str) -> dict[str, Any]:
    table, sets = research_all(d, minutes, pair)
    trades = sets[name]
    cut1 = d.index[int(len(d) * 0.50)]
    cut2 = d.index[int(len(d) * 0.70)]
    train = trades[trades.time < cut1]
    valid = trades[(trades.time >= cut1) & (trades.time < cut2)]
    test = trades[trades.time >= cut2]
    test_stats = statistics(test)
    eligible = (
        len(train) >= 20 and len(valid) >= 15
        and statistics(train)["EV / trade"] > 0
        and statistics(valid)["EV / trade"] > 0
    )
    approved = bool(
        eligible and test_stats["Trades"] >= int(cfg["min_n"])
        and test_stats["EV / trade"] > 0
        and test_stats["95% CI low"] > break_even_rate()
    )
    return {"approved": approved, "train": statistics(train), "validation": statistics(valid),
            "test": test_stats, "trades": test, "table": table}


# --------- Paper-trading database ---------
def db(query: str, args: tuple = ()) -> pd.DataFrame:
    con = sqlite3.connect(DB, timeout=10)
    try:
        with con:
            con.execute(
                """CREATE TABLE IF NOT EXISTS trades (
                    pair TEXT, expiry INTEGER, strategy TEXT, direction INTEGER,
                    entry_time TEXT, approved INTEGER, spread REAL, payout REAL,
                    stake REAL, result TEXT DEFAULT 'pending', entry REAL, exit REAL,
                    pnl REAL, UNIQUE(pair, expiry, entry_time)
                )"""
            )
            cur = con.execute(query, args)
            if cur.description:
                return pd.DataFrame(cur.fetchall(), columns=[col[0] for col in cur.description])
            return pd.DataFrame()
    finally:
        con.close()


def loss_lock() -> str:
    t = db("SELECT * FROM trades ORDER BY entry_time")
    if t.empty:
        return ""
    today = pd.Timestamp.now(tz=TZ).date()
    today_rows = t[[pd.Timestamp(v).tz_convert(TZ).date() == today for v in t.entry_time]]
    settled = today_rows[today_rows.result.isin(["win", "loss", "draw"])]
    if len(settled) and -float(settled.pnl.sum()) >= float(cfg["day_loss"]):
        return "Aaj ki paper loss limit reach ho gayi."
    outcomes = [v for v in settled.result.tolist() if v in ("win", "loss")]
    streak = int(cfg["streak"])
    if len(outcomes) >= streak and all(v == "loss" for v in outcomes[-streak:]):
        return f"{streak} consecutive paper losses: pause enabled."
    return ""


def settle_paper(pair: str, d: pd.DataFrame) -> None:
    pending = db("SELECT rowid AS id, * FROM trades WHERE pair=? AND result='pending'", (pair,))
    for row in pending.itertuples(index=False):
        start = pd.Timestamp(row.entry_time)
        last = start + pd.Timedelta(minutes=int(row.expiry) - 1)
        if start in d.index and last in d.index:
            entry = float(d.at[start, "Open"])
            exit_price = float(d.at[last, "Close"])
            move = (exit_price - entry) * int(row.direction)
            result = "win" if move > float(row.spread) else "draw" if abs(move) <= 1e-12 else "loss"
            pnl = float(row.stake) * (float(row.payout) if result == "win" else 0.0 if result == "draw" else -1.0)
            db("UPDATE trades SET result=?, entry=?, exit=?, pnl=? WHERE rowid=?",
               (result, entry, exit_price, pnl, int(row.id)))
        elif len(d) and d.index[-1] > last + 5 * ONE_MIN:
            db("UPDATE trades SET result='void', pnl=0 WHERE rowid=?", (int(row.id),))


def log_paper_trade(pair: str, minutes: int, strategy: str, signal: int,
                    entry_time: pd.Timestamp, approved: bool) -> None:
    pip = 0.01 if "JPY" in pair else 0.0001
    db(
        "INSERT OR IGNORE INTO trades(pair,expiry,strategy,direction,entry_time,approved,spread,payout,stake) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (pair, minutes, strategy, int(signal), entry_time.isoformat(), int(approved),
         float(cfg["spread"]) * pip, float(cfg["payout"]) / 100, float(cfg["stake"])),
    )


# --------- Signal screen ---------
def render_signal(pair: str, minutes: int, strategy: str, require_verified: bool,
                  auto_log: bool, chart_on: bool) -> None:
    now = pd.Timestamp.now(tz="UTC")
    try:
        raw = fetch_minutes(pair)
        d = closed_minutes(raw)
    except Exception as exc:
        st.error(f"Market data load nahi hua: {exc}")
        st.info("Yahoo Finance 1-minute forex data kabhi unavailable ya delayed ho sakta hai. Pair badal kar ya Refresh Data dabakar dobara check karein.")
        return

    if len(d) < 100:
        st.warning(f"Abhi sirf {len(d)} closed 1-minute candles mili hain. Data source se zyada history aane ka intezar karein.")
        return
    age = (now - d.index[-1] - ONE_MIN).total_seconds()
    if age > 180:
        st.warning(f"Feed stale hai: aakhri closed candle takriban {int(age / 60)} minute purani hai. Is waqt naya signal actionable nahi.")
        st.caption(f"Last candle: {d.index[-1].tz_convert(TZ):%d %b %Y, %H:%M:%S} PKT")
        return

    try:
        signals, regimes, diagnostics = build_signals(d, minutes)
    except Exception as exc:
        st.error(f"Signal calculation error: {exc}")
        return
    if signals.empty:
        st.warning("Abhi complete candles se signal calculate nahi hua.")
        return

    raw_signal = int(signals[strategy].iloc[-1])
    word = {1: "UP", -1: "DOWN", 0: "WAIT"}[raw_signal]
    latest_candle = signals.index[-1]
    candle_close = latest_candle + pd.Timedelta(minutes=minutes)
    entry_time = candle_close + pd.Timedelta(minutes=int(cfg["delay"]))
    active = now <= entry_time + pd.Timedelta(seconds=10)

    research_result = None
    if require_verified:
        try:
            with st.spinner("Historical edge verify ho raha hai..."):
                research_result = evaluate_strategy(d, minutes, pair, strategy)
        except Exception as exc:
            st.warning(f"Historical verification available nahi: {exc}")

    approved = bool(research_result and research_result["approved"])
    lock_message = loss_lock()
    allowed = not require_verified or approved
    can_log = bool(raw_signal and active and allowed and not lock_message)
    if auto_log and can_log:
        log_paper_trade(pair, minutes, strategy, raw_signal, entry_time, approved)

    if not active and raw_signal:
        headline = "EXPIRED"
        explanation = "Signal ki entry window guzar chuki hai. Agle complete candle ka wait karein."
        display_color = "#f59e0b"
    elif raw_signal == 0:
        headline = "WAIT"
        explanation = "Selected strategy ko latest closed candle par valid setup nahi mila."
        display_color = "#f5c451"
    elif require_verified and not approved:
        headline = f"{word} · UNVERIFIED"
        explanation = "Setup mila hai, lekin historical test edge approval pass nahi kar saka. Paper observation only."
        display_color = "#f59e0b"
    else:
        headline = f"{word} · CANDIDATE"
        explanation = "Latest closed candle par setup mila. Yeh guaranteed win ya financial advice nahi hai."
        display_color = "#22c55e" if raw_signal == 1 else "#fb7185"

    st.markdown(
        f"""<div class="hero">
        <div class="hero-label">Live market setup · {pair} · {minutes}-minute expiry</div>
        <div class="hero-signal" style="color:{display_color}">{headline}</div>
        <div class="hero-note">{explanation}</div>
        <div style="margin-top:14px">
          <span class="pill">Strategy: {strategy}</span>
          <span class="pill">Regime: {regimes.iloc[-1]}</span>
          <span class="pill">Entry target: {entry_time.tz_convert(TZ):%H:%M:%S} PKT</span>
        </div></div>""",
        unsafe_allow_html=True,
    )

    last_price = float(d.Close.iloc[-1])
    rsi_now = diagnostics.RSI.iloc[-1]
    adx_now = diagnostics.ADX.iloc[-1]
    htf_now = int(diagnostics.HTF.iloc[-1])
    htf_label = {1: "UP", -1: "DOWN", 0: "NEUTRAL"}.get(htf_now, "NEUTRAL")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last price", f"{last_price:.5f}")
    c2.metric("RSI", "—" if pd.isna(rsi_now) else f"{rsi_now:.1f}")
    c3.metric("ADX", "—" if pd.isna(adx_now) else f"{adx_now:.1f}")
    c4.metric("15m bias", htf_label)
    st.caption(
        f"Data: Yahoo Finance · last closed minute {d.index[-1].tz_convert(TZ):%H:%M:%S} PKT · "
        f"feed age approx. {max(0, int(age))} sec · complete candles: {len(make_candles(d, minutes))}"
    )

    if lock_message:
        st.warning(lock_message)
    if require_verified:
        if research_result:
            r = research_result["test"]
            if approved:
                st.success(
                    f"Historical test approved: {r['Win rate %']}% win rate, {r['Trades']} trades, "
                    f"95% CI lower bound {r['95% CI low']}%."
                )
            else:
                st.warning(
                    f"Historical test not approved: {r['Win rate %']}% win rate from {r['Trades']} test trades. "
                    f"Approval is separate from the raw market setup."
                )
        else:
            st.info("Verification calculate nahi ho saki; candidate ko verified na samjhein.")
    else:
        st.info("Historical approval filter OFF hai: raw candidate dikhaya ja raha hai. Isay pehle paper-trade par validate karein.")

    with st.expander("Latest strategy signals", expanded=False):
        rows = []
        for name in STRATEGIES:
            value = int(signals[name].iloc[-1])
            rows.append({"Strategy": name, "Latest setup": {1: "UP", -1: "DOWN", 0: "WAIT"}[value]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    if chart_on:
        chart_candles = make_candles(d, minutes).tail(100)
        if not chart_candles.empty:
            fig = go.Figure(
                go.Candlestick(
                    x=chart_candles.index.tz_convert(TZ),
                    open=chart_candles.Open, high=chart_candles.High,
                    low=chart_candles.Low, close=chart_candles.Close,
                    name="Price",
                )
            )
            fig.update_layout(
                template="plotly_dark", height=420, margin=dict(l=10, r=10, t=20, b=10),
                xaxis_rangeslider_visible=False, showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)


# --------- App navigation and layout ---------
with st.sidebar:
    st.markdown('<div class="brand-kicker">FOREX RESEARCH TERMINAL</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-title">AHMED <span style="color:#e8c466">AI</span> TRADER</div>', unsafe_allow_html=True)
    st.caption("Signal research · paper trading only")
    page = st.radio("WORKSPACE", ["Signal", "Research", "Best Pairs", "Paper Trades", "Settings"], index=0)
    st.divider()
    pair = st.selectbox("Currency pair", PAIRS, index=PAIRS.index("EUR/USD"))
    expiry = st.selectbox("Expiry", [1, 2, 3, 5], index=3, format_func=lambda x: f"{x} minute" if x == 1 else f"{x} minutes")
    strategy = st.selectbox("Signal strategy", STRATEGIES, index=0)
    if st.button("↻ Refresh market data", use_container_width=True):
        fetch_minutes.clear()
        st.rerun()
    st.divider()
    st.markdown("**Risk & execution settings**")
    require_verified = st.toggle("Require historical approval", value=False,
                                 help="OFF: raw candidates are displayed. ON: candidates are not approved unless past tests pass.")
    auto_log = st.toggle("Paper-log active candidates", value=True)
    chart_on = st.toggle("Show candlestick chart", value=True)

st.markdown('<div class="brand-kicker">MARKET INTELLIGENCE</div>', unsafe_allow_html=True)
st.markdown('<div class="brand-title">AHMED AI TRADER <span style="color:#e8c466">V3</span></div>', unsafe_allow_html=True)
st.markdown('<div class="subtle">Closed-candle signals · transparent filters · realistic paper-trade tracking</div>', unsafe_allow_html=True)
st.divider()

if page == "Signal":
    left, right = st.columns([3, 1])
    with left:
        st.subheader("Live signal monitor")
        st.caption("Signals are calculated from fully closed candles. Historical performance does not guarantee future results.")
    with right:
        auto_refresh = st.toggle("Auto refresh · 5 sec", value=True)
    live_fn = lambda: render_signal(pair, expiry, strategy, require_verified, auto_log, chart_on)
    if auto_refresh:
        st.fragment(run_every=5)(live_fn)()
    else:
        live_fn()
        if st.button("Check signal now", type="primary"):
            fetch_minutes.clear()
            st.rerun()

elif page == "Research":
    st.subheader("Strategy backtest")
    st.caption("Chronological 50% / 20% / 30% split. The test period is unseen during strategy selection; do not select a strategy solely from the test column.")
    uploaded = st.file_uploader("Optional 1-minute OHLC CSV", type=["csv"],
                                help="Required columns: time, open, high, low, close. Times without timezone are treated as UTC.")
    if st.button("Run backtest", type="primary"):
        try:
            if uploaded is not None:
                raw = pd.read_csv(uploaded)
                raw.columns = [str(c).strip().title() for c in raw.columns]
                if "Time" not in raw.columns:
                    raise ValueError("CSV mein 'time' column lazmi hai.")
                raw.index = pd.to_datetime(raw.pop("Time"), utc=True, errors="raise")
                d = normalize_ohlc(raw)
                if d.index.to_series().diff().dropna().median() != ONE_MIN:
                    raise ValueError("CSV 1-minute OHLC data honi chahiye.")
            else:
                d = closed_minutes(fetch_minutes(pair))
            if len(d) < 1500:
                raise ValueError(f"Backtest ke liye data kam hai: {len(d)} one-minute bars. CSV upload karein ya baad mein try karein.")
            with st.spinner("Strategies test ho rahi hain..."):
                table, trade_sets = research_all(d, expiry, pair)
            st.success(f"{len(d):,} one-minute candles tested · {d.index[0].tz_convert(TZ):%d %b %Y} to {d.index[-1].tz_convert(TZ):%d %b %Y} PKT")
            st.metric("Payout break-even win rate", f"{break_even_rate():.2f}%")
            table = table.sort_values(["Test EV / trade", "Test Win rate %"], ascending=False)
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.download_button("Download strategy report CSV", table.to_csv(index=False), "strategy_report.csv", "text/csv")
            selected = trade_sets[strategy]
            if not selected.empty:
                st.markdown(f"#### Selected strategy: {strategy}")
                st.dataframe(pd.DataFrame([statistics(selected)]), hide_index=True, use_container_width=True)
                fig = go.Figure(go.Scatter(x=selected.time, y=selected.pnl.cumsum(), mode="lines", name="Cumulative net units"))
                fig.update_layout(template="plotly_dark", height=330, title="Backtest cumulative net units", margin=dict(l=10, r=10, t=45, b=10))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Selected strategy ne is period mein koi trades generate nahi kiye.")
        except Exception as exc:
            st.error(f"Backtest run nahi ho saka: {exc}")

elif page == "Best Pairs":
    st.subheader("Pair scanner")
    st.caption("Scanner latest closed-candle setup aur history availability dikhata hai. Isay profitability ranking na samjhein.")
    if st.button("Scan all pairs", type="primary"):
        rows = []
        progress = st.progress(0.0)
        for idx, symbol in enumerate(PAIRS):
            try:
                data = closed_minutes(fetch_minutes(symbol))
                sigs, regimes, _ = build_signals(data, expiry)
                value = int(sigs[strategy].iloc[-1])
                rows.append({
                    "Pair": symbol,
                    "Signal": {1: "UP", -1: "DOWN", 0: "WAIT"}[value],
                    "Regime": regimes.iloc[-1],
                    "Last price": round(float(data.Close.iloc[-1]), 5),
                    "1m bars": len(data),
                    "Data time (PKT)": data.index[-1].tz_convert(TZ).strftime("%H:%M:%S"),
                })
            except Exception as exc:
                rows.append({"Pair": symbol, "Signal": "NO DATA", "Regime": str(exc)[:70], "Last price": np.nan, "1m bars": 0, "Data time (PKT)": "—"})
            progress.progress((idx + 1) / len(PAIRS))
        result = pd.DataFrame(rows)
        st.dataframe(result, hide_index=True, use_container_width=True)
        st.download_button("Download pair scan CSV", result.to_csv(index=False), "pair_scan.csv", "text/csv")

elif page == "Paper Trades":
    st.subheader("Paper-trading ledger")
    if st.button("Update pending results"):
        try:
            pending_pairs = db("SELECT DISTINCT pair FROM trades WHERE result='pending'")
            for symbol in pending_pairs.pair.tolist():
                settle_paper(symbol, closed_minutes(fetch_minutes(symbol)))
            st.success("Pending paper results updated.")
        except Exception as exc:
            st.error(f"Pending results update nahi huay: {exc}")
    ledger = db("SELECT * FROM trades ORDER BY entry_time DESC")
    if ledger.empty:
        st.info("Abhi paper trades save nahi huay. Signal page par paper logging ON rakhein.")
    else:
        settled = ledger[ledger.result.isin(["win", "loss", "draw"])].copy()
        wins = int((settled.result == "win").sum())
        losses = int((settled.result == "loss").sum())
        decided = wins + losses
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Settled trades", len(settled))
        m2.metric("Wins", wins)
        m3.metric("Losses", losses)
        m4.metric("Win rate", f"{100*wins/decided:.1f}%" if decided else "—")
        if not settled.empty:
            equity = 100 + settled.sort_values("entry_time").pnl.cumsum()
            fig = go.Figure(go.Scatter(y=equity, mode="lines", name="Paper equity"))
            fig.update_layout(template="plotly_dark", height=320, title="Paper equity (starting index 100)", margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(ledger, hide_index=True, use_container_width=True)
        st.download_button("Export paper ledger CSV", ledger.to_csv(index=False), "paper_trades.csv", "text/csv")

else:
    st.subheader("Settings")
    c1, c2 = st.columns(2)
    with c1:
        cfg["payout"] = st.number_input("Payout (%)", min_value=50.0, max_value=95.0, value=float(cfg["payout"]), step=1.0)
        cfg["spread"] = st.number_input("Spread assumption (pips)", min_value=0.0, max_value=5.0, value=float(cfg["spread"]), step=0.1)
        cfg["delay"] = st.number_input("Entry delay (minutes)", min_value=1, max_value=3, value=max(1, int(cfg["delay"])), step=1)
        cfg["min_n"] = st.number_input("Minimum out-of-sample trades for approval", min_value=20, max_value=1000, value=int(cfg["min_n"]), step=10)
    with c2:
        cfg["stake"] = st.number_input("Paper stake (% starting balance)", min_value=0.1, max_value=2.0, value=float(cfg["stake"]), step=0.1)
        cfg["day_loss"] = st.number_input("Daily paper loss limit (%)", min_value=1.0, max_value=10.0, value=float(cfg["day_loss"]), step=0.5)
        cfg["streak"] = st.number_input("Pause after consecutive losses", min_value=2, max_value=6, value=int(cfg["streak"]), step=1)
    st.caption(f"Current payout break-even: {break_even_rate():.2f}% win rate. This is a mathematical threshold before any additional execution costs.")
    st.warning("Yahoo Finance 1-minute forex history may be delayed, incomplete, or unavailable. For serious validation, use broker-exported data and compare fills against the broker feed.")

st.divider()
st.caption("Educational research and paper trading only · No real orders are placed · Past performance does not predict future results.")
