"""Ahmed AI Trader V7 — market-analysis and research dashboard.

No broker login, no order execution, and no guaranteed-return claims.
Yahoo data is spot-FX reference data and is NOT Quotex/OTC pricing.
For Quotex-specific testing, import a 1-minute candle CSV exported from the
actual price source you use, then compare it with the broker chart.
"""
from __future__ import annotations

import math
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:  # graceful fallback if the optional refresh package is unavailable
    st_autorefresh = None

# ---------------------------- Page and styling ----------------------------
st.set_page_config(page_title="Ahmed AI Trader V10", page_icon="📈", layout="wide")
TZ = "Asia/Karachi"
PAIRS = "AUD/CAD AUD/JPY AUD/USD CAD/JPY CHF/JPY EUR/AUD EUR/CAD EUR/CHF EUR/GBP EUR/JPY EUR/USD GBP/AUD GBP/CAD GBP/CHF GBP/JPY GBP/USD NZD/JPY NZD/USD USD/CAD USD/CHF USD/JPY".split()
EXPIRIES = [1, 2, 3, 5]
STRATEGIES = ["Smart", "Trend", "Momentum", "Breakout", "Reversal"]

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: radial-gradient(circle at 50% -15%, #243449 0, #101925 42%, #080e16 100%); color: #edf2f8; }
.block-container { max-width: 1120px; padding-top: 1.1rem; padding-bottom: 2rem; }
.brand { text-align:center; color:#f6d77f; letter-spacing:4px; font-weight:900; font-size:clamp(23px,5vw,36px); margin-top:4px; }
.subbrand { text-align:center; color:#9aabc0; letter-spacing:2px; font-size:11px; margin:2px 0 18px; }
.section-label { color:#aebbd0; font-size:12px; letter-spacing:2px; font-weight:800; margin:14px 0 7px; }
.panel { background:rgba(23,33,47,.92); border:1px solid #344358; border-radius:19px; padding:16px; }
.hero { background:linear-gradient(145deg,#202d3e,#111a27); border:1px solid #596779; border-radius:24px; padding:20px; text-align:center; margin:8px 0 13px; }
.hero-word { font-size:clamp(38px,8vw,66px); font-weight:900; line-height:1.12; margin:8px 0; }
.muted { color:#aab8ca; font-size:13px; }
.stButton button { border-radius:12px; min-height:42px; font-weight:700; border:1px solid #35465b; background:#182332; color:#eaf0f8; }
.stButton button[kind="primary"] { background:linear-gradient(110deg,#f7df8b,#e9b94e); color:#111827; border-color:#f1ce70; }
.stProgress > div > div > div > div { background:#e9c466; }
[data-testid="stMetric"] { background:#141e2b; border:1px solid #334257; border-radius:15px; padding:11px; }
[data-testid="stDataFrame"] { border:1px solid #334257; border-radius:12px; }
@media(max-width:650px) { .block-container{padding-left:.65rem;padding-right:.65rem}.panel,.hero{padding:12px}.subbrand{font-size:10px} }
</style>
<div class="brand">AHMED AI TRADER</div>
<div class="subbrand">SMART MARKET ANALYSIS · STRATEGY TESTING · V10</div>
""", unsafe_allow_html=True)

# ------------------------------- UI helpers -------------------------------
def button_picker(key: str, options, default, columns: int):
    if key not in st.session_state or st.session_state[key] not in options:
        st.session_state[key] = default
    selected = st.session_state[key]
    cols = st.columns(columns)
    for idx, option in enumerate(options):
        with cols[idx % columns]:
            if st.button(
                str(option), key=f"pick_{key}_{str(option).replace('/', '_').replace(' ', '_')}",
                type="primary" if selected == option else "secondary",
                use_container_width=True,
            ):
                st.session_state[key] = option
                st.rerun()
    return st.session_state[key]


def section(label: str):
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)


def to_utc_index(index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(index))
    if idx.tz is None:
        return idx.tz_localize("UTC")
    return idx.tz_convert("UTC")


def clean_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        raise ValueError("Price feed returned no candles.")
    data = frame.copy()
    # Flatten yfinance MultiIndex columns if a provider version returns them.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [c[0] if isinstance(c, tuple) else c for c in data.columns]
    data.columns = [str(c).strip().title() for c in data.columns]
    required = ["Open", "High", "Low", "Close"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError("Missing OHLC columns: " + ", ".join(missing))
    data = data[required].apply(pd.to_numeric, errors="coerce").dropna()
    data.index = to_utc_index(data.index)
    data = data[~data.index.duplicated(keep="last")].sort_index()
    # Keep minute-aligned rows only; do not fabricate missing candles.
    data = data[data.index == data.index.floor("min")]
    if data.empty:
        raise ValueError("No valid minute-aligned OHLC candles were found.")
    return data


@st.cache_data(ttl=25, show_spinner=False, max_entries=50)
def fetch_spot(pair: str) -> pd.DataFrame:
    """Yahoo 1-minute spot FX reference feed; it is not Quotex or OTC data."""
    ticker = pair.replace("/", "") + "=X"
    raw = yf.Ticker(ticker).history(
        period="7d", interval="1m", auto_adjust=False, actions=False,
        prepost=False, timeout=20,
    )
    return clean_ohlc(raw)


# -------------------------- Quotex OTCFeed source -------------------------
OTC_BASE = "https://otcfeed.com"
OTC_PREVIEW = ["EURUSD_otc", "GBPUSD_otc", "USDJPY_otc"]


def read_otc_api_key() -> str:
    """Read the key from Streamlit Cloud Secrets or the server environment."""
    key = os.getenv("OTCFEED_API_KEY", "").strip()
    try:
        key = (st.secrets.get("OTCFEED_API_KEY", "") or key).strip()
        otc_section = st.secrets.get("otcfeed", {})
        if isinstance(otc_section, dict):
            key = (otc_section.get("api_key", "") or key).strip()
    except Exception:
        pass
    return key


@st.cache_data(ttl=21600, show_spinner=False, max_entries=2)
def fetch_otc_symbols(api_key: str = ""):
    """Fetch available symbol metadata; cached for six hours to conserve quota."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    response = requests.get(f"{OTC_BASE}/v1/symbols", headers=headers, timeout=18)
    if response.status_code == 429:
        raise RuntimeError("OTCFeed request limit reached while loading its symbol list. Try later.")
    response.raise_for_status()
    payload = response.json()
    symbols = payload.get("symbols", [])
    rows = []
    for item in symbols:
        symbol = str(item.get("symbol", ""))
        broker = str(item.get("broker", "quotex")).lower()
        if symbol.endswith("_otc") and broker == "quotex":
            rows.append({
                "symbol": symbol,
                "name": str(item.get("name") or symbol.replace("_otc", " (OTC)")),
                "status": str(item.get("status") or "UNKNOWN"),
                "live": bool(item.get("live", False)),
                "payout": (item.get("payout") or {}).get("value"),
            })
    return sorted(rows, key=lambda row: row["name"])


@st.cache_data(ttl=12, show_spinner=False, max_entries=12)
def fetch_otc_candles(symbol: str, timeframe: str, limit: int, api_key: str):
    """Fetch one page of Quotex-specific candles from OTCFeed."""
    if not api_key:
        raise RuntimeError(
            "OTCFeed API key missing. Create a free key at otcfeed.com, then add "
            "OTCFEED_API_KEY in Streamlit Cloud → App settings → Secrets."
        )
    response = requests.get(
        f"{OTC_BASE}/v1/candles",
        params={"symbol": symbol, "tf": timeframe, "limit": limit},
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=22,
    )
    if response.status_code == 401:
        raise RuntimeError("OTCFeed rejected the API key. Check your Streamlit secret.")
    if response.status_code == 403:
        raise RuntimeError(
            "OTCFeed locked this symbol or timeframe for your plan. The free plan opens "
            "up to five symbols per day; check your OTCFeed account limits."
        )
    if response.status_code == 429:
        raise RuntimeError(
            "OTCFeed daily or per-minute quota reached. Wait for the quota reset or check your plan."
        )
    response.raise_for_status()
    payload = response.json()
    if payload.get("ok") is False:
        raise RuntimeError(str(payload.get("error") or payload.get("message") or "OTCFeed returned an error."))
    return payload


def otc_payload_to_frame(payload: dict) -> pd.DataFrame:
    """Convert only complete OTCFeed candles to a UTC OHLC frame."""
    rows = payload.get("candles", [])
    rows = [row for row in rows if row.get("complete", True)]
    if not rows:
        raise ValueError("OTCFeed returned no completed candles for this pair/timeframe.")
    index = pd.to_datetime([int(row["time"]) for row in rows], unit="s", utc=True)
    frame = pd.DataFrame(
        {key.title(): [row[key.lower()] for row in rows] for key in ("Open", "High", "Low", "Close")},
        index=index,
    )
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame


def aggregate_otc_5s_to_1m(seconds: pd.DataFrame) -> pd.DataFrame:
    """Build a minute only when all twelve 5-second candles are present."""
    grouped = seconds.resample("1min", origin="epoch", label="left", closed="left")
    bars = grouped.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    count = grouped["Close"].count()
    return bars[count == 12].dropna()


def closed_minutes(data: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    now = now or pd.Timestamp.now(tz="UTC")
    return data[data.index + pd.Timedelta(minutes=1) <= now]


def make_bars(data: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Aggregate only complete groups containing exactly `minutes` 1m bars."""
    rule = f"{minutes}min"
    grouped = data.resample(rule, origin="epoch", label="left", closed="left")
    bars = grouped.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    count = grouped["Close"].count()
    bars = bars[count == minutes].dropna()
    return bars


# ------------------------------ Indicators --------------------------------
def ema(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(series: pd.Series, n: int = 14) -> pd.Series:
    return series.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def indicator_frame(candles: pd.DataFrame, minutes: int) -> pd.DataFrame:
    x, h, lo, op = candles.Close, candles.High, candles.Low, candles.Open
    e9, e21, e50 = ema(x, 9), ema(x, 21), ema(x, 50)

    delta = x.diff()
    gain = wilder(delta.clip(lower=0), 14)
    loss = wilder((-delta).clip(lower=0), 14)
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((loss == 0) & (gain == 0), 50)

    prev_close = x.shift(1)
    tr = pd.concat([(h - lo), (h - prev_close).abs(), (lo - prev_close).abs()], axis=1).max(axis=1)
    atr = wilder(tr, 14)
    atr_pct = atr / x.abs().replace(0, np.nan)
    vol_floor = atr_pct.rolling(200, min_periods=80).quantile(0.15)
    vol_ceiling = atr_pct.rolling(200, min_periods=80).quantile(0.90)
    vol_ok = (atr_pct >= vol_floor) & (atr_pct <= vol_ceiling)
    up_move = h.diff()
    down_move = -lo.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_di = 100 * wilder(plus_dm, 14) / atr.replace(0, np.nan)
    minus_di = 100 * wilder(minus_dm, 14) / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = wilder(dx, 14)

    macd_line = ema(x, 12) - ema(x, 26)
    macd_hist = macd_line - ema(macd_line, 9)
    bb_mid = x.rolling(20, min_periods=20).mean()
    bb_std = x.rolling(20, min_periods=20).std(ddof=0)
    bb_hi, bb_lo = bb_mid + 2 * bb_std, bb_mid - 2 * bb_std
    range_hi = h.rolling(20, min_periods=20).max().shift(1)
    range_lo = lo.rolling(20, min_periods=20).min().shift(1)

    # A higher timeframe is 5x the selected expiry. Only closed higher-TF bars count.
    higher_minutes = minutes * 5
    higher_group = candles.resample(
        f"{higher_minutes}min", origin="epoch", label="left", closed="left"
    )
    higher = higher_group.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    higher_count = higher_group["Close"].count()
    higher = higher[higher_count == 5].dropna()
    htf_bias = pd.Series(dtype=float)
    if len(higher) >= 22:
        htf_ema_fast, htf_ema_slow = ema(higher.Close, 9), ema(higher.Close, 21)
        htf_close_times = higher.index + pd.Timedelta(minutes=higher_minutes)
        htf_raw = pd.Series(np.sign(htf_ema_fast - htf_ema_slow).values, index=htf_close_times)
        candle_close_times = candles.index + pd.Timedelta(minutes=minutes)
        htf_bias = htf_raw.reindex(candle_close_times, method="ffill")
        htf_bias.index = candles.index
    else:
        htf_bias = pd.Series(0.0, index=candles.index)
    htf_bias = htf_bias.reindex(candles.index).fillna(0)

    # Weighted directional scores are indicator agreement, never win probabilities.
    up = (
        (e9 > e21).astype(int) * 18
        + (e21 > e50).astype(int) * 12
        + (x > e9).astype(int) * 8
        + (macd_hist > 0).astype(int) * 10
        + ((rsi >= 50) & (rsi < 69)).astype(int) * 8
        + (adx >= 18).astype(int) * 8
        + (htf_bias > 0).astype(int) * 16
        + (x > range_hi).astype(int) * 15
    )
    down = (
        (e9 < e21).astype(int) * 18
        + (e21 < e50).astype(int) * 12
        + (x < e9).astype(int) * 8
        + (macd_hist < 0).astype(int) * 10
        + ((rsi <= 50) & (rsi > 31)).astype(int) * 8
        + (adx >= 18).astype(int) * 8
        + (htf_bias < 0).astype(int) * 16
        + (x < range_lo).astype(int) * 15
    )

    reversal_up = ((rsi < 34) & (x < bb_lo) & (x > op)) | ((x.shift(1) < bb_lo.shift(1)) & (x > bb_lo) & (x > op))
    reversal_down = ((rsi > 66) & (x > bb_hi) & (x < op)) | ((x.shift(1) > bb_hi.shift(1)) & (x < bb_hi) & (x < op))
    up = (up + reversal_up.astype(int) * 16).clip(upper=100)
    down = (down + reversal_down.astype(int) * 16).clip(upper=100)

    result = pd.DataFrame({
        "ema9": e9, "ema21": e21, "ema50": e50, "rsi": rsi,
        "atr": atr, "atr_pct": atr_pct, "vol_ok": vol_ok, "adx": adx, "macd_hist": macd_hist,
        "bb_high": bb_hi, "bb_low": bb_lo, "range_high": range_hi,
        "range_low": range_lo, "htf_bias": htf_bias,
        "up_score": up, "down_score": down,
    }, index=candles.index)
    return result


def build_signals(candles: pd.DataFrame, minutes: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    f = indicator_frame(candles, minutes)
    x = candles.Close
    op, high, low = candles.Open, candles.High, candles.Low

    # Event-based rules: a trend state alone is not an entry. Require a pullback
    # reclaim, a fresh breakout, a momentum cross, or a confirmed band rejection.
    htf_up = f.htf_bias > 0
    htf_down = f.htf_bias < 0

    trend_up = (
        (f.ema9 > f.ema21) & (f.ema21 > f.ema50) & htf_up
        & (f.adx >= 18) & f.vol_ok & (low <= f.ema9) & (x > f.ema9)
        & (f.macd_hist > 0) & f.rsi.between(48, 69)
    )
    trend_down = (
        (f.ema9 < f.ema21) & (f.ema21 < f.ema50) & htf_down
        & (f.adx >= 18) & f.vol_ok & (high >= f.ema9) & (x < f.ema9)
        & (f.macd_hist < 0) & f.rsi.between(31, 52)
    )

    breakout_up = (
        (x > f.range_high) & (x.shift(1) <= f.range_high.shift(1))
        & (f.adx >= 18) & f.vol_ok & (f.macd_hist > 0) & (f.htf_bias >= 0)
    )
    breakout_down = (
        (x < f.range_low) & (x.shift(1) >= f.range_low.shift(1))
        & (f.adx >= 18) & f.vol_ok & (f.macd_hist < 0) & (f.htf_bias <= 0)
    )

    momentum_up = (
        (f.macd_hist > 0) & (f.macd_hist.shift(1) <= 0)
        & (f.ema9 > f.ema21) & (f.htf_bias >= 0) & (f.adx >= 16) & f.vol_ok
    )
    momentum_down = (
        (f.macd_hist < 0) & (f.macd_hist.shift(1) >= 0)
        & (f.ema9 < f.ema21) & (f.htf_bias <= 0) & (f.adx >= 16) & f.vol_ok
    )

    reversal_up = (
        (x.shift(1) < f.bb_low.shift(1)) & (x > f.bb_low)
        & (x > op) & (f.rsi < 45) & (f.adx < 23) & f.vol_ok
    )
    reversal_down = (
        (x.shift(1) > f.bb_high.shift(1)) & (x < f.bb_high)
        & (x < op) & (f.rsi > 55) & (f.adx < 23) & f.vol_ok
    )

    # Smart mode favours trend continuation in trends and reversion in ranges.
    # It does not fire on every candle merely because EMAs remain aligned.
    smart_up = trend_up | breakout_up | (momentum_up & (f.up_score >= 58)) | (reversal_up & (f.adx < 18))
    smart_down = trend_down | breakout_down | (momentum_down & (f.down_score >= 58)) | (reversal_down & (f.adx < 18))

    out = pd.DataFrame({
        "Smart": np.where(smart_up & ~smart_down, 1, np.where(smart_down & ~smart_up, -1, 0)),
        "Trend": np.where(trend_up, 1, np.where(trend_down, -1, 0)),
        "Momentum": np.where(momentum_up, 1, np.where(momentum_down, -1, 0)),
        "Breakout": np.where(breakout_up, 1, np.where(breakout_down, -1, 0)),
        "Reversal": np.where(reversal_up, 1, np.where(reversal_down, -1, 0)),
    }, index=candles.index).astype(int)
    return out, f


def market_bias(features: pd.DataFrame) -> Tuple[str, int, int]:
    row = features.iloc[-1]
    diff = float(row.up_score - row.down_score)
    if diff >= 8:
        direction = "UP"
    elif diff <= -8:
        direction = "DOWN"
    else:
        direction = "MIXED"
    strength = int(min(100, round(abs(diff))))
    return direction, strength, int(round(float(row.up_score if diff >= 0 else row.down_score)))


# Forecast the next FULL bar after the currently forming bar, using only closed bars.
# A score difference is a heuristic, not a calibrated probability.
def next_forecast(candles: pd.DataFrame, features: pd.DataFrame, minutes: int):
    step = pd.Timedelta(minutes=minutes)
    score = features.up_score - features.down_score
    direction = pd.Series(np.sign(score).fillna(0).astype(int), index=candles.index)
    # Forecast made from bar i; target is bar i+2 (i+1 is already forming).
    target_open = candles.Open.shift(-2)
    target_close = candles.Close.shift(-2)
    times = pd.Series(candles.index, index=candles.index)
    contiguous = (times.shift(-1) == times + step) & (times.shift(-2) == times + 2 * step)
    move = target_close - target_open
    eligible = contiguous & direction.ne(0) & move.notna()
    # Final 20% only; fixed rule, no parameter selection on test data.
    split = int(len(candles) * 0.8)
    test = eligible & (np.arange(len(candles)) >= split)
    signed = move[test] * direction[test]
    wins = int((signed > 0).sum())
    losses = int((signed < 0).sum())
    draws = int((signed == 0).sum())
    return direction, wins, losses, draws


# ------------------------------ Backtesting -------------------------------
def simulate(candles: pd.DataFrame, signal_series: pd.Series, minutes: int, payout: float) -> pd.DataFrame:
    """Signal at candle close; enter next candle open; expire at that candle close."""
    next_start = pd.Series(candles.index, index=candles.index).shift(-1)
    contiguous = next_start == (pd.Series(candles.index, index=candles.index) + pd.Timedelta(minutes=minutes))
    entry = candles.Open.shift(-1)
    exit_price = candles.Close.shift(-1)
    direction = signal_series.astype(float)
    move = (exit_price - entry) * direction
    valid = (direction != 0) & contiguous & entry.notna() & exit_price.notna() & move.notna()
    rows = pd.DataFrame(index=candles.index[valid])
    rows["direction"] = direction[valid].astype(int)
    rows["entry_time"] = rows.index + pd.Timedelta(minutes=minutes)
    rows["entry"] = entry[valid]
    rows["exit"] = exit_price[valid]
    rows["move"] = move[valid]
    rows["result"] = np.where(rows.move > 0, "win", np.where(rows.move < 0, "loss", "draw"))
    payout_ratio = payout / 100.0
    rows["pnl"] = np.where(rows.move > 0, payout_ratio, np.where(rows.move < 0, -1.0, 0.0))
    return rows.reset_index(names="signal_time")


def wilson_interval(wins: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = wins / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * math.sqrt((p * (1 - p) / total) + (z * z / (4 * total * total))) / den
    return max(0.0, center - half) * 100, min(1.0, center + half) * 100


def trade_stats(trades: pd.DataFrame, payout: float = 80.0) -> Dict[str, object]:
    if trades.empty:
        return {"Trades": 0, "Wins": 0, "Losses": 0, "Draws": 0, "Win %": None,
                "95% CI": "—", "EV/trade": None, "Net units": 0.0, "Profit factor": None,
                "Max DD": 0.0, "Break-even %": None}
    wins = int((trades.result == "win").sum())
    losses = int((trades.result == "loss").sum())
    draws = int((trades.result == "draw").sum())
    decided = wins + losses
    low, high = wilson_interval(wins, decided)
    pnl = trades.pnl.astype(float)
    equity = pnl.cumsum()
    dd = equity.cummax().clip(lower=0) - equity
    gross_win = float(pnl[pnl > 0].sum())
    gross_loss = abs(float(pnl[pnl < 0].sum()))
    return {
        "Trades": int(len(trades)), "Wins": wins, "Losses": losses, "Draws": draws,
        "Win %": round(100 * wins / decided, 1) if decided else None,
        "95% CI": f"{low:.1f}–{high:.1f}%" if decided else "—",
        "EV/trade": round(float(pnl.mean()), 3), "Net units": round(float(pnl.sum()), 2),
        "Profit factor": round(gross_win / gross_loss, 2) if gross_loss else ("∞" if gross_win else None),
        "Max DD": round(float(dd.max()), 2),
        "Break-even %": round(100 / (1 + payout / 100.0), 2),
    }


def split_backtest(candles: pd.DataFrame, strategy: str, minutes: int, payout: float):
    sigs, _ = build_signals(candles, minutes)
    trades = simulate(candles, sigs[strategy], minutes, payout)
    n = len(candles)
    train_end = candles.index[min(int(n * 0.60), n - 1)]
    valid_end = candles.index[min(int(n * 0.80), n - 1)]
    train = trades[trades.signal_time < train_end]
    valid = trades[(trades.signal_time >= train_end) & (trades.signal_time < valid_end)]
    test = trades[trades.signal_time >= valid_end]
    return train, valid, test


# ------------------------------ Data loaders ------------------------------
def parse_csv(upload, naive_timezone: str) -> pd.DataFrame:
    raw = pd.read_csv(upload)
    lookup = {str(c).strip().lower(): c for c in raw.columns}
    time_col = next((lookup[k] for k in ("time", "timestamp", "datetime", "date") if k in lookup), None)
    if time_col is None:
        raise ValueError("CSV needs a time/timestamp/datetime column.")
    needed = {k: lookup.get(k) for k in ("open", "high", "low", "close")}
    if any(v is None for v in needed.values()):
        raise ValueError("CSV needs open, high, low and close columns.")
    times = pd.to_datetime(raw[time_col], errors="coerce")
    if times.isna().any():
        raise ValueError("Some CSV timestamps could not be parsed.")
    if times.dt.tz is None:
        times = times.dt.tz_localize(naive_timezone, ambiguous="NaT", nonexistent="shift_forward")
    else:
        times = times.dt.tz_convert("UTC")
    frame = pd.DataFrame({k.title(): raw[v].to_numpy() for k, v in needed.items()}, index=pd.DatetimeIndex(times.dt.tz_convert("UTC")))
    return clean_ohlc(frame)


def show_chart(candles: pd.DataFrame, features: pd.DataFrame):
    view = candles.tail(90)
    f = features.reindex(view.index)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=view.index.tz_convert(TZ), open=view.Open, high=view.High, low=view.Low, close=view.Close,
        name="Price",
    ))
    fig.add_trace(go.Scatter(x=view.index.tz_convert(TZ), y=f.ema9, name="EMA 9", line=dict(width=1.2)))
    fig.add_trace(go.Scatter(x=view.index.tz_convert(TZ), y=f.ema21, name="EMA 21", line=dict(width=1.2)))
    fig.update_layout(
        template="plotly_dark", height=350, margin=dict(l=8, r=8, t=16, b=8),
        xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.08),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)


# -------------------------------- Dashboard -------------------------------
page = button_picker("page", ["Signal", "Backtest", "Best Pairs", "Forex Live"], "Signal", 3)
section("SELECT FOREX PAIR")
pair = button_picker("pair", PAIRS, "EUR/USD", 3)

# Separate optional selector: the existing forex button grid remains unchanged.
section("QUOTEX OTC PAIR · OPTIONAL")
otc_api_key = read_otc_api_key()
try:
    otc_symbol_rows = fetch_otc_symbols(otc_api_key)
    otc_symbols_error = ""
except Exception as symbol_error:
    otc_symbol_rows = [{"symbol": s, "name": s.replace("_otc", " (OTC)"), "status": "PREVIEW", "live": False, "payout": None} for s in OTC_PREVIEW]
    otc_symbols_error = str(symbol_error)
otc_symbol_map = {row["symbol"]: row for row in otc_symbol_rows}
OTC_NONE = "— Use the Forex pair buttons above —"
otc_choice = st.selectbox(
    "Choose a separate Quotex OTC pair",
    [OTC_NONE] + [row["symbol"] for row in otc_symbol_rows],
    index=0,
    format_func=lambda value: OTC_NONE if value == OTC_NONE else (
        f"{otc_symbol_map[value]['name']} · {otc_symbol_map[value]['status']}"
    ),
    key="quotex_otc_pair_dropdown",
)
otc_symbol = None if otc_choice == OTC_NONE else otc_choice
active_pair = otc_symbol or pair
if otc_symbols_error:
    st.caption("OTC symbol list fallback is shown; live symbol discovery did not complete: " + otc_symbols_error[:160])
if otc_symbol and not otc_api_key:
    st.warning("OTC pair selected, but its candle feed needs an OTCFeed API key. Add it in Streamlit Cloud Secrets; do not paste the key into chat.")

section("EXPIRY · MINUTES")
minutes = button_picker("expiry", EXPIRIES, 1, 4)
section("STRATEGY")
strategy = button_picker("strategy", STRATEGIES, "Smart", 3)

with st.sidebar:
    st.markdown("### Settings")
    payout = st.slider("Quotex payout assumption (%)", 50, 95, 80, 1)
    auto_update = st.toggle("Auto refresh", value=True)
    refresh_seconds = st.select_slider("Refresh interval", options=[10, 15, 20, 30, 60], value=15)
    st.divider()
    st.caption("Yahoo is a spot-FX reference feed, not Quotex's official quote stream. OTC prices are not covered by Yahoo.")
    st.caption("No trades are placed. Directional score is not a probability of winning.")

if auto_update and st_autorefresh is not None and page == "Signal" and not otc_symbol:
    st_autorefresh(interval=refresh_seconds * 1000, key="signal_auto_refresh")
elif auto_update and st_autorefresh is None and page == "Signal" and not otc_symbol:
    st.sidebar.info("Install streamlit-autorefresh to enable automatic refresh. Manual refresh remains available.")
elif page == "Signal" and otc_symbol:
    st.sidebar.info("OTCFeed mode uses manual refresh to protect API quota. The free API key has daily request and pair limits.")


def get_live_data(selected_pair: str, selected_minutes: int, selected_otc: str | None = None):
    now = pd.Timestamp.now(tz="UTC")
    if selected_otc:
        payload = fetch_otc_candles(selected_otc, "5s", 5000, otc_api_key)
        five_second_data = otc_payload_to_frame(payload)
        minute_data = aggregate_otc_5s_to_1m(five_second_data)
        closed = closed_minutes(minute_data, now)
        if closed.empty:
            raise ValueError("OTCFeed has not supplied a complete closed minute yet. Check pair status and refresh.")
        candles = make_bars(closed, selected_minutes)
        source_age = max(0.0, (now - (closed.index[-1] + pd.Timedelta(minutes=1))).total_seconds())
        if len(candles) < 60:
            raise ValueError(f"Only {len(candles)} complete {selected_minutes}-minute candles could be built from OTCFeed 5-second data; at least 60 are needed.")
        meta = {
            "source": "OTCFeed · Quotex OTC · 5-second candles",
            "five_second_bars": len(five_second_data),
            "last_5s": five_second_data.index[-1],
            "payout": (payload.get("payout") or {}).get("value"),
            "status": otc_symbol_map.get(selected_otc, {}).get("status", "UNKNOWN"),
        }
        return five_second_data, closed, candles, source_age, meta

    raw = fetch_spot(selected_pair)
    closed = closed_minutes(raw, now)
    if closed.empty:
        raise ValueError("No fully closed candles in the feed yet.")
    candles = make_bars(closed, selected_minutes)
    if len(candles) < 60:
        raise ValueError(f"Only {len(candles)} complete {selected_minutes}-minute candles. At least 60 are needed for stable indicators.")
    age_seconds = max(0.0, (now - (closed.index[-1] + pd.Timedelta(minutes=1))).total_seconds())
    return raw, closed, candles, age_seconds, None


if page == "Signal":
    a, b = st.columns([1, 3])
    with a:
        if st.button("↻ Refresh now", type="primary", use_container_width=True):
            fetch_spot.clear()
            fetch_otc_candles.clear()
            st.rerun()
    with b:
        st.markdown('<div class="muted">Latest closed-candle reading · no prediction guarantee</div>', unsafe_allow_html=True)

    try:
        raw, minute_data, c, age, feed_meta = get_live_data(pair, minutes, otc_symbol)
        signal_table, features = build_signals(c, minutes)
        direction, wins, losses, draws = next_forecast(c, features, minutes)
        step = pd.Timedelta(minutes=minutes)
        target = c.index[-1] + 2 * step
        now = pd.Timestamp.now(tz="UTC")
        stale = age > 90 or not (target - step <= now < target)
        d = int(direction.iloc[-1])
        word = {1: "UP", -1: "DOWN", 0: "NO EDGE"}[d] if not stale else "STALE"
        color = {"UP": "#35dfaa", "DOWN": "#ff667e"}.get(word, "#f5d078")
        st.markdown(
            f'<div class="hero"><div class="muted">{active_pair} · NEXT FULL {minutes} MIN CANDLE</div>'
            f'<div class="hero-word" style="color:{color}">{word}</div>'
            f'<div class="muted">Forecast only · not a guaranteed trade</div>'
            f'<div>Starts {target.tz_convert(TZ):%H:%M:%S} PKT</div>'
            f'<div>Ends {(target + step).tz_convert(TZ):%H:%M:%S} PKT</div></div>',
            unsafe_allow_html=True)
        st.caption("Forecast: target candle close vs its own open. The currently forming candle is skipped. A new forecast may change until the target starts.")
        if stale:
            st.warning("Feed is stale or target timing is unavailable. Do not use this forecast.")
        st.markdown("### Historical next-candle check")
        n = wins + losses
        lo, hi = wilson_interval(wins, n)
        a1, a2, a3 = st.columns(3)
        a1.metric("Test accuracy", f"{100*wins/n:.1f}%" if n else "—")
        a2.metric("Decided samples", n)
        a3.metric("Draws", draws)
        st.caption(f"Final 20% of available candles; {wins} wins, {losses} losses. "
                   f"95% Wilson interval: {lo:.1f}–{hi:.1f}% (approximate; serial dependence not accounted for).")
        if n < 100:
            st.warning("Small test sample. Accuracy is not reliable.")
        if feed_meta:
            payout_text = f" · current payout {feed_meta['payout']}%" if feed_meta.get("payout") is not None else ""
            st.caption(
                f"Source: {feed_meta['source']} · {feed_meta['five_second_bars']:,} completed 5-second candles "
                f"· last 5s candle {feed_meta['last_5s'].tz_convert(TZ):%H:%M:%S} PKT · provider status {feed_meta['status']}" + payout_text
            )
        st.caption("Fixed indicator-score rule, not a trained probability. No spread, payout, latency or broker quote differences included. "
                   "Yahoo spot data is not Quotex data, especially OTC. This is not proof of a profitable edge.")
        st.markdown("### Latest closed-candle indicators")
        m1, m2, m3 = st.columns(3)
        m1.metric("Last close", f"{minute_data.Close.iloc[-1]:.5f}")
        m2.metric("RSI 14", f"{features.rsi.iloc[-1]:.1f}")
        m3.metric("Feed age (s)", f"{age:.0f}")
        show_chart(c, features)
        if feed_meta:
            st.caption("OTCFeed is an independent Quotex OTC data service, not Quotex itself. Compare the selected pair/time candle with your Quotex chart; any difference invalidates the test.")
        else:
            st.caption("Data source: Yahoo Finance spot FX. This is not Quotex's own quote feed and does not support OTC pairs. Check the broker chart before considering any decision.")
    except Exception as exc:
        st.error(f"Feed or calculation issue: {exc}")
        st.info("Try Refresh now, or use the Backtest page with a 1-minute CSV from the exact market data you want to evaluate.")

elif page == "Backtest":
    st.markdown("### Test the strategy on historical candles")
    st.caption("The app enters at the next candle open and checks that candle's close. Test segment is chronological and is not used to tune the strategy.")
    source = st.radio(
        "Historical data source",
        ["Yahoo spot FX (last 7 days)", "OTCFeed Quotex OTC (1-minute historical candles)", "Upload 1-minute CSV from your data source"],
        horizontal=False,
    )
    uploaded = None
    if source.startswith("Upload"):
        naive_tz = st.selectbox("Timezone for CSV timestamps without timezone", ["Asia/Karachi", "UTC", "America/New_York", "Europe/London"], index=0)
        uploaded = st.file_uploader("Upload CSV with time, open, high, low, close", type=["csv"])
    else:
        naive_tz = "UTC"
    if st.button("Run out-of-sample backtest", type="primary", use_container_width=True):
        try:
            if source.startswith("Upload"):
                if uploaded is None:
                    raise ValueError("Choose a CSV file first.")
                base = parse_csv(uploaded, naive_tz)
                source_name = "Uploaded CSV"
            elif source.startswith("OTCFeed"):
                if not otc_symbol:
                    raise ValueError("Select a Quotex OTC pair in the separate dropdown above first.")
                otc_history = fetch_otc_candles(otc_symbol, "1m", 5000, otc_api_key)
                base = otc_payload_to_frame(otc_history)
                base = closed_minutes(base)
                source_name = f"OTCFeed Quotex OTC 1m history ({otc_symbol})"
            else:
                base = closed_minutes(fetch_spot(pair))
                source_name = "Yahoo spot FX (not Quotex quotes)"
            candles = make_bars(base, minutes)
            if len(candles) < 240:
                raise ValueError(f"Only {len(candles)} complete candles. At least 240 are recommended; free OTCFeed history is limited to the last three days.")
            _, _, test_start = int(len(candles) * .60), int(len(candles) * .80), int(len(candles) * .80)
            st.success(f"Loaded {len(base):,} one-minute candles; {len(candles):,} complete {minutes}-minute candles. Source: {source_name}.")
            st.caption(f"Chronological split: first 60% training · next 20% validation · final 20% unseen test. Test starts {candles.index[test_start].tz_convert(TZ):%d %b %Y %H:%M} PKT.")
            rows = []
            selected_test = pd.DataFrame()
            for name in STRATEGIES:
                train, valid, test_trades = split_backtest(candles, name, minutes, payout)
                stt, stv, sto = trade_stats(train, payout), trade_stats(valid, payout), trade_stats(test_trades, payout)
                rows.append({
                    "Strategy": name,
                    "Train trades": stt["Trades"], "Train EV": stt["EV/trade"],
                    "Validation trades": stv["Trades"], "Validation EV": stv["EV/trade"],
                    "Test trades": sto["Trades"], "Test wins": sto["Wins"], "Test losses": sto["Losses"],
                    "Test win %": sto["Win %"], "95% CI": sto["95% CI"],
                    "Test EV": sto["EV/trade"], "Net units": sto["Net units"],
                    "Profit factor": sto["Profit factor"], "Max DD": sto["Max DD"],
                })
                if name == strategy:
                    selected_test = test_trades
                    selected_test_name = name
            table = pd.DataFrame(rows)
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.download_button("Download results CSV", table.to_csv(index=False), file_name="ahmed_trader_backtest.csv", mime="text/csv")
            st.markdown("### Selected strategy · unseen test segment")
            selected_stats = trade_stats(selected_test, payout)
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Test win rate", f"{selected_stats['Win %']}%" if selected_stats["Win %"] is not None else "—")
            q2.metric("Test trades", selected_stats["Trades"])
            q3.metric("Expected value / trade", str(selected_stats["EV/trade"]))
            q4.metric("Net units", selected_stats["Net units"])
            if selected_stats["Trades"] < 30:
                st.warning("Fewer than 30 test trades: the result is too small to judge reliably. Do not increase risk based on this sample.")
            elif selected_stats["Win %"] is not None:
                breakeven = 100 / (1 + payout / 100)
                st.caption(f"95% win-rate confidence interval: {selected_stats['95% CI']} · Break-even at {payout}% payout: {breakeven:.2f}% (draws excluded).")
                if selected_stats["Win %"] <= breakeven:
                    st.warning("This test segment did not beat the payout break-even rate. No positive edge is demonstrated.")
                else:
                    st.info("The point estimate is above break-even, but check the confidence interval and repeat on a longer, separate dataset before drawing conclusions.")
            if not selected_test.empty:
                curve = selected_test.sort_values("entry_time").set_index("entry_time").pnl.cumsum()
                st.line_chart(curve, height=230)
            st.warning("This is a historical simulation, not live results. It does not include broker execution differences, price feed mismatch, latency, or payout changes. A Yahoo backtest cannot validate Quotex/OTC performance.")
        except Exception as exc:
            st.error(f"Backtest could not run: {exc}")

elif page == "Forex Live":
    st.markdown("### Forex Live · SMC / Price Action")
    st.caption("Spot Forex only · Yahoo reference feed, not Quotex or OTC. Direction is a heuristic, not a guaranteed prediction.")
    if auto_update and st_autorefresh is not None:
        st_autorefresh(interval=refresh_seconds * 1000, key="forex_live_refresh")
    if st.button("Refresh Forex now", key="forex_live_refresh_button"):
        fetch_spot.clear()
        st.rerun()
    try:
        raw = fetch_spot(pair)
        now = pd.Timestamp.now(tz="UTC")
        closed = closed_minutes(raw, now)
        if len(closed) < 60:
            raise ValueError("At least 60 closed one-minute candles are required.")
        last_end = closed.index[-1] + pd.Timedelta(minutes=1)
        age = (now - last_end).total_seconds()
        target = now.floor("min") + pd.Timedelta(minutes=1)
        fresh = last_end == now.floor("min") and 0 <= age < 60
        f = indicator_frame(closed, 1)
        last = f.iloc[-1]
        x = closed.Close
        # Confirm swing points with two completed candles on each side.
        h, l = closed.High, closed.Low
        swing_hi = (h == h.rolling(5, center=True).max()).fillna(False)
        swing_lo = (l == l.rolling(5, center=True).min()).fillna(False)
        highs = closed.loc[swing_hi, "High"].tail(3)
        lows = closed.loc[swing_lo, "Low"].tail(3)
        price = float(x.iloc[-1])
        atr = float(last.atr)
        votes = []
        def vote(name, value, weight=1):
            votes.append((name, int(np.sign(value)) if np.isfinite(value) else 0, weight))
        vote("EMA 9 / 21", last.ema9 - last.ema21, 2)
        vote("EMA 21 / 50", last.ema21 - last.ema50, 1)
        vote("3-candle momentum", price - float(x.iloc[-4]), 2)
        vote("MACD histogram", last.macd_hist, 1)
        vote("Last candle body", price - float(closed.Open.iloc[-1]), 1)
        structure = 0
        if len(highs) >= 2 and len(lows) >= 2:
            if highs.iloc[-1] > highs.iloc[-2] and lows.iloc[-1] > lows.iloc[-2]:
                structure = 1
            elif highs.iloc[-1] < highs.iloc[-2] and lows.iloc[-1] < lows.iloc[-2]:
                structure = -1
        vote("Swing structure (HH/HL or LH/LL)", structure, 3)
        # Order block proxy: last opposite candle before a close beyond the
        # previous 20-bar range. This is an explicit heuristic, not institutional flow.
        blocks = []
        for i in range(max(21, len(closed)-80), len(closed)):
            prev = closed.iloc[i-20:i]
            row = closed.iloc[i]
            side = 1 if row.Close > prev.High.max() else -1 if row.Close < prev.Low.min() else 0
            if side:
                opposite = prev[prev.Close < prev.Open] if side == 1 else prev[prev.Close > prev.Open]
                if not opposite.empty:
                    ob = opposite.iloc[-1]
                    blocks.append((side, float(ob.Low), float(ob.High), closed.index[i]))
        block = blocks[-1] if blocks else None
        ob_vote = 0
        if block:
            side, bottom, top, stamp = block
            # Only use a zone if it has not been invalidated by a subsequent close.
            after = closed.loc[closed.index > stamp, "Close"]
            valid = not ((after < bottom).any() if side == 1 else (after > top).any())
            if valid and bottom <= price <= top:
                ob_vote = side
        vote("Order-block retest (heuristic)", ob_vote, 2)
        score = sum(v*w for _, v, w in votes)
        direction = "UP" if score > 0 else "DOWN" if score < 0 else "BALANCED"
        if not fresh:
            direction = "STALE · NO SIGNAL"
        strength = "Stronger agreement" if abs(score) >= 7 else "Weak / mixed agreement"
        color = "#35dfaa" if direction == "UP" else "#ff667e" if direction == "DOWN" else "#f5d078"
        st.markdown(
            f'<div class="hero"><div class="muted">{pair} · NEXT FULL 1M CANDLE · ESTIMATE</div>'
            f'<div class="hero-word" style="color:{color}">{direction}</div>'
            f'<div>{strength} · score {score:+d} (not win probability)</div>'
            f'<div>Starts {target.tz_convert(TZ):%H:%M:%S} PKT</div>'
            f'<div>Ends {(target + pd.Timedelta(minutes=1)).tz_convert(TZ):%H:%M:%S} PKT</div></div>',
            unsafe_allow_html=True)
        if not fresh:
            st.warning("Latest expected minute candle is missing. No usable signal; the market may be closed or feed delayed.")
        st.caption("Forecast compares the next full candle's close to its own open. The current forming candle is excluded. Even strong agreement can be wrong.")
        a, b, c1 = st.columns(3)
        a.metric("Last closed price", f"{price:.5f}")
        b.metric("3-candle move", f"{price-float(x.iloc[-4]):+.5f}")
        c1.metric("Feed age (s)", f"{age:.0f}")
        st.caption(f"Last candle closed {last_end.tz_convert(TZ):%H:%M:%S} PKT · Yahoo spot FX reference")
        st.markdown("### SMC & price action breakdown")
        st.dataframe(pd.DataFrame([{"Check": name, "Reading": "Bullish" if v > 0 else "Bearish" if v < 0 else "Neutral", "Weight": w} for name,v,w in votes]), hide_index=True, use_container_width=True)
        if not highs.empty and not lows.empty:
            st.write(f"Last confirmed swing high: {highs.iloc[-1]:.5f} · swing low: {lows.iloc[-1]:.5f}")
        if block:
            side, bottom, top, stamp = block
            st.write(f"Last {'bullish' if side == 1 else 'bearish'} order-block candidate: {bottom:.5f} – {top:.5f} · {'valid' if valid else 'invalidated'} · {'in zone' if ob_vote else 'not a valid retest'}")
        else:
            st.write("No order-block candidate found in the recent window.")
        show_chart(closed, f)
        st.warning("SMC zones are algorithmic approximations. Feed may lag or differ from your broker. Demo-test first; no orders are placed.")
    except Exception as exc:
        st.error(f"Forex data unavailable: {exc}")
        st.info("No forecast can be calculated without price data. Refresh later.")

else:  # Best Pairs scanner
    st.markdown("### Live directional scanner")
    st.caption("Ranks pair readings by indicator agreement, not by expected profit. It never labels a pair as guaranteed or proven best.")
    if st.button("Scan all 21 pairs", type="primary", use_container_width=True):
        rows = []
        progress = st.progress(0.0)
        for i, scan_pair in enumerate(PAIRS):
            try:
                raw = fetch_spot(scan_pair)
                closed = closed_minutes(raw)
                candles = make_bars(closed, minutes)
                if len(candles) < 60:
                    raise ValueError("insufficient complete candles")
                sigs, feats = build_signals(candles, minutes)
                bias, strength, dominant = market_bias(feats)
                setup = int(sigs[strategy].iloc[-1])
                age = (pd.Timestamp.now(tz="UTC") - (closed.index[-1] + pd.Timedelta(minutes=1))).total_seconds()
                if age > 180:
                    bias, setup = "STALE", 0
                rows.append({
                    "Pair": scan_pair, "Bias": bias,
                    "Setup": {1: "UP", -1: "DOWN", 0: "NONE"}[setup],
                    "Agreement": strength, "Up score": int(feats.up_score.iloc[-1]),
                    "Down score": int(feats.down_score.iloc[-1]), "RSI": round(float(feats.rsi.iloc[-1]), 1),
                    "Feed age (s)": int(age),
                })
            except Exception as exc:
                rows.append({"Pair": scan_pair, "Bias": "NO DATA", "Setup": "—", "Error": str(exc)[:90]})
            progress.progress((i + 1) / len(PAIRS))
        result = pd.DataFrame(rows)
        if "Agreement" in result.columns:
            result = result.sort_values("Agreement", ascending=False, na_position="last")
        st.dataframe(result, hide_index=True, use_container_width=True)
        st.download_button("Download scanner CSV", result.to_csv(index=False), file_name="ahmed_trader_pair_scan.csv", mime="text/csv")

st.divider()
st.caption("No broker orders are placed. Indicator agreement is not a probability of winning. Yahoo Finance is only spot-FX reference data; the separate OTC dropdown uses OTCFeed's independent Quotex-specific quote archive and must be compared with the broker chart.")
