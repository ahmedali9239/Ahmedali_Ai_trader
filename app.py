"""Ahmed AI Trader V11 — Crypto + Forex scalping analysis dashboard.

- Crypto candles: public Binance market-data endpoints (no API key needed).
- Forex candles: Yahoo Finance 1-minute reference data; optional Twelve Data API key.
- Signals use completed candles only; no broker execution and no guaranteed outcomes.
- SMC concepts (BOS, liquidity sweep, order-block/FVG candidates) are mechanical
  chart heuristics, not access to institutional order flow.
"""
from __future__ import annotations

import os
import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

# ---------------------------- App configuration ----------------------------
st.set_page_config(page_title="Ahmed AI Trader V11 · Scalping", page_icon="📈", layout="wide")
TZ = "Asia/Karachi"
TIMEFRAMES = {"1 minute": 1, "3 minutes": 3, "5 minutes": 5, "15 minutes": 15, "30 minutes": 30, "1 hour": 60}
FOREX_PAIRS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "AUD/USD", "USD/CAD", "NZD/USD",
    "EUR/JPY", "GBP/JPY", "EUR/GBP", "EUR/CHF", "EUR/AUD", "EUR/CAD", "AUD/JPY",
    "CAD/JPY", "CHF/JPY", "GBP/CHF", "GBP/CAD", "GBP/AUD", "NZD/JPY", "AUD/CAD",
]
CRYPTO_PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "AVAXUSDT"]
BINANCE_INTERVALS = {1: "1m", 3: "3m", 5: "5m", 15: "15m", 30: "30m", 60: "1h"}

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: radial-gradient(circle at 50% -15%, #243449 0, #101925 42%, #080e16 100%); color: #edf2f8; }
.block-container { max-width: 1180px; padding-top: 1rem; padding-bottom: 2.2rem; }
.brand { text-align:center; color:#f6d77f; letter-spacing:4px; font-weight:900; font-size:clamp(23px,5vw,36px); margin-top:4px; }
.subbrand { text-align:center; color:#9aabc0; letter-spacing:2px; font-size:11px; margin:2px 0 18px; }
.section-label { color:#aebbd0; font-size:12px; letter-spacing:2px; font-weight:800; margin:14px 0 7px; }
.panel { background:rgba(23,33,47,.92); border:1px solid #344358; border-radius:19px; padding:16px; }
.hero { background:linear-gradient(145deg,#202d3e,#111a27); border:1px solid #596779; border-radius:24px; padding:20px; text-align:center; margin:8px 0 13px; }
.hero-word { font-size:clamp(38px,8vw,66px); font-weight:900; line-height:1.12; margin:8px 0; }
.muted { color:#aab8ca; font-size:13px; }
.stButton button { border-radius:12px; min-height:42px; font-weight:700; border:1px solid #35465b; background:#182332; color:#eaf0f8; }
.stButton button[kind="primary"] { background:linear-gradient(110deg,#f7df8b,#e9b94e); color:#111827; border-color:#f1ce70; }
[data-testid="stMetric"] { background:#141e2b; border:1px solid #334257; border-radius:15px; padding:11px; }
@media(max-width:650px) { .block-container{padding-left:.65rem;padding-right:.65rem}.panel,.hero{padding:12px}.subbrand{font-size:10px} }
</style>
<div class="brand">AHMED AI TRADER</div>
<div class="subbrand">CRYPTO + FOREX · MULTI-TIMEFRAME SCALPING · V11</div>
""", unsafe_allow_html=True)

# --------------------------------- Helpers ---------------------------------
def section(label: str) -> None:
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)


def to_utc_index(index: Any) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(index))
    if idx.tz is None:
        return idx.tz_localize("UTC")
    return idx.tz_convert("UTC")


def clean_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        raise ValueError("Price provider returned no candles.")
    x = frame.copy()
    if isinstance(x.columns, pd.MultiIndex):
        x.columns = [c[0] if isinstance(c, tuple) else c for c in x.columns]
    x.columns = [str(c).strip().title() for c in x.columns]
    for col in ("Open", "High", "Low", "Close"):
        if col not in x.columns:
            raise ValueError(f"Price feed is missing {col} candles.")
    cols = ["Open", "High", "Low", "Close"] + (["Volume"] if "Volume" in x.columns else [])
    x = x[cols].apply(pd.to_numeric, errors="coerce").dropna(subset=["Open", "High", "Low", "Close"])
    x.index = to_utc_index(x.index)
    x = x[~x.index.duplicated(keep="last")].sort_index()
    return x


def closed_bars(data: pd.DataFrame, minutes: int, now: pd.Timestamp | None = None) -> pd.DataFrame:
    now = now or pd.Timestamp.now(tz="UTC")
    return data[data.index + pd.Timedelta(minutes=minutes) <= now]


def aggregate_complete(data: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if minutes == 1:
        return data.copy()
    rule = f"{minutes}min"
    grp = data.resample(rule, origin="epoch", label="left", closed="left")
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in data.columns:
        agg["Volume"] = "sum"
    out = grp.agg(agg)
    count = grp["Close"].count()
    return out[count == minutes].dropna(subset=["Open", "High", "Low", "Close"])


def get_twelvedata_key() -> str:
    key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    try:
        key = (st.secrets.get("TWELVEDATA_API_KEY", "") or key).strip()
        section_data = st.secrets.get("twelvedata", {})
        if isinstance(section_data, dict):
            key = (section_data.get("api_key", "") or key).strip()
    except Exception:
        pass
    return key


# ------------------------------- Market feeds ------------------------------
@st.cache_data(ttl=12, show_spinner=False, max_entries=80)
def fetch_binance_klines(symbol: str, interval: str, market_mode: str = "Spot") -> pd.DataFrame:
    """Fetch public Binance candles; no account key or order permissions are used."""
    if market_mode == "USDT-M Perpetual":
        urls = ["https://fapi.binance.com/fapi/v1/klines"]
    else:
        urls = [
            "https://data-api.binance.vision/api/v3/klines",
            "https://api.binance.com/api/v3/klines",
        ]
    last_error = None
    for url in urls:
        try:
            response = requests.get(url, params={"symbol": symbol, "interval": interval, "limit": 700}, timeout=15)
            if response.status_code == 429:
                raise RuntimeError("Binance rate limit reached. Wait before refreshing again.")
            response.raise_for_status()
            rows = response.json()
            if not isinstance(rows, list) or not rows:
                raise ValueError("Binance returned no kline rows for this symbol.")
            frame = pd.DataFrame(rows, columns=[
                "OpenTime", "Open", "High", "Low", "Close", "Volume", "CloseTime",
                "QuoteVolume", "Trades", "TakerBuyBase", "TakerBuyQuote", "Ignore",
            ])
            frame.index = pd.to_datetime(frame["OpenTime"].astype("int64"), unit="ms", utc=True)
            frame = frame[["Open", "High", "Low", "Close", "Volume"]]
            return clean_ohlc(frame)
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Binance market data unavailable: {last_error}")


@st.cache_data(ttl=35, show_spinner=False, max_entries=60)
def fetch_yahoo_forex(pair: str) -> pd.DataFrame:
    """Yahoo 1m spot-FX reference candles; availability/delay can vary."""
    ticker = pair.replace("/", "") + "=X"
    raw = yf.Ticker(ticker).history(period="7d", interval="1m", auto_adjust=False, actions=False, prepost=False, timeout=20)
    return clean_ohlc(raw)


@st.cache_data(ttl=45, show_spinner=False, max_entries=60)
def fetch_twelvedata_forex(pair: str, api_key: str) -> pd.DataFrame:
    """Twelve Data one-minute candles. Basic/free usage is quota-limited."""
    response = requests.get(
        "https://api.twelvedata.com/time_series",
        params={"symbol": pair, "interval": "1min", "outputsize": 500, "timezone": "UTC", "apikey": api_key},
        timeout=20,
    )
    if response.status_code == 429:
        raise RuntimeError("Twelve Data rate limit reached. Check API usage or wait for quota reset.")
    response.raise_for_status()
    payload = response.json()
    if "values" not in payload:
        raise RuntimeError(str(payload.get("message") or payload.get("code") or "Twelve Data returned no candle values."))
    vals = payload["values"]
    frame = pd.DataFrame(vals)
    frame.index = pd.to_datetime(frame.pop("datetime"), utc=True, errors="coerce")
    frame = frame.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    return clean_ohlc(frame)


def load_market(asset_class: str, symbol: str, timeframe: int, crypto_mode: str, forex_source: str):
    now = pd.Timestamp.now(tz="UTC")
    if asset_class == "Crypto":
        raw = fetch_binance_klines(symbol, BINANCE_INTERVALS[timeframe], crypto_mode)
        data = closed_bars(raw, timeframe, now)
        source = f"Binance {crypto_mode} public market data"
        age_limit = max(90, timeframe * 120)
    else:
        key = get_twelvedata_key()
        if forex_source == "Twelve Data" and key:
            raw = fetch_twelvedata_forex(symbol, key)
            source = "Twelve Data · Forex API"
        elif forex_source == "Twelve Data" and not key:
            raise RuntimeError("Twelve Data selected but API key is missing. Add TWELVEDATA_API_KEY in Streamlit Cloud → Settings → Secrets, or select Yahoo fallback.")
        else:
            raw = fetch_yahoo_forex(symbol)
            source = "Yahoo Finance · spot-FX reference (may be delayed)"
        one_min = closed_bars(raw, 1, now)
        data = aggregate_complete(one_min, timeframe)
        age_limit = max(150, timeframe * 120)
    if len(data) < 120:
        raise ValueError(f"Only {len(data)} completed {timeframe}-minute candles are available; at least 120 are required.")
    last_close_time = data.index[-1] + pd.Timedelta(minutes=timeframe)
    age = max(0.0, (now - last_close_time).total_seconds())
    stale = age > age_limit
    return data, source, age, stale, last_close_time


# ------------------------------- Indicators --------------------------------
def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def wilder(series: pd.Series, length: int = 14) -> pd.Series:
    return series.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()


def indicator_frame(c: pd.DataFrame) -> pd.DataFrame:
    close, high, low = c.Close, c.High, c.Low
    e9, e20, e50 = ema(close, 9), ema(close, 20), ema(close, 50)
    delta = close.diff()
    gain, loss = wilder(delta.clip(lower=0)), wilder((-delta).clip(lower=0))
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.mask((loss == 0) & (gain > 0), 100).mask((loss == 0) & (gain == 0), 50)
    prev = close.shift(1)
    tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    atr = wilder(tr)
    up_move, down_move = high.diff(), -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_di, minus_di = 100*wilder(plus_dm)/atr.replace(0, np.nan), 100*wilder(minus_dm)/atr.replace(0, np.nan)
    dx = 100*(plus_di-minus_di).abs()/(plus_di+minus_di).replace(0, np.nan)
    adx = wilder(dx)
    macd = ema(close, 12) - ema(close, 26)
    macd_hist = macd - ema(macd, 9)
    out = pd.DataFrame({"ema9":e9,"ema20":e20,"ema50":e50,"rsi":rsi,"atr":atr,"adx":adx,"macd_hist":macd_hist}, index=c.index)
    if "Volume" in c.columns and c.Volume.fillna(0).sum() > 0:
        typical = (high + low + close) / 3
        vol = c.Volume.fillna(0)
        # Rolling VWAP avoids carrying an old session's volume indefinitely.
        vwap = (typical * vol).rolling(30, min_periods=10).sum() / vol.rolling(30, min_periods=10).sum().replace(0, np.nan)
        out["vwap"] = vwap
        out["volume_ratio"] = vol / vol.rolling(20, min_periods=10).mean().replace(0, np.nan)
    else:
        out["vwap"] = np.nan
        out["volume_ratio"] = np.nan
    return out


def timeframe_bias(c: pd.DataFrame) -> int:
    if len(c) < 30:
        return 0
    f = indicator_frame(c)
    r = f.iloc[-1]
    price = float(c.Close.iloc[-1])
    if pd.isna(r.ema9) or pd.isna(r.ema20):
        return 0
    if r.ema9 > r.ema20 and price > r.ema20:
        return 1
    if r.ema9 < r.ema20 and price < r.ema20:
        return -1
    return 0


def resample_tf(c: pd.DataFrame, multiple: int, base_minutes: int) -> pd.DataFrame:
    """Aggregate `multiple` completed base candles into each context candle."""
    if multiple <= 1:
        return c.copy()
    rule = f"{multiple * base_minutes}min"
    grp = c.resample(rule, origin="epoch", label="left", closed="left")
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in c.columns:
        agg["Volume"] = "sum"
    bars = grp.agg(agg)
    count = grp["Close"].count()
    return bars[count == multiple].dropna(subset=["Open", "High", "Low", "Close"])


def detect_structure(c: pd.DataFrame) -> dict[str, Any]:
    h, l, close = c.High, c.Low, c.Close
    # A pivot is only available after two candles on its right have closed.
    raw_ph = (h == h.rolling(5, center=True).max()).fillna(False).astype(bool)
    raw_pl = (l == l.rolling(5, center=True).min()).fillna(False).astype(bool)
    ph = h.shift(2).where(raw_ph.shift(2).fillna(False).astype(bool))
    pl = l.shift(2).where(raw_pl.shift(2).fillna(False).astype(bool))
    ph_values, pl_values = ph.dropna(), pl.dropna()
    last_sh = float(ph_values.iloc[-1]) if len(ph_values) else np.nan
    last_sl = float(pl_values.iloc[-1]) if len(pl_values) else np.nan
    prev_sh = float(ph_values.iloc[-2]) if len(ph_values) >= 2 else np.nan
    prev_sl = float(pl_values.iloc[-2]) if len(pl_values) >= 2 else np.nan
    bos_up = bool(np.isfinite(last_sh) and close.iloc[-1] > last_sh and close.iloc[-2] <= last_sh)
    bos_down = bool(np.isfinite(last_sl) and close.iloc[-1] < last_sl and close.iloc[-2] >= last_sl)
    hh_hl = bool(np.isfinite(prev_sh) and np.isfinite(prev_sl) and len(ph_values)>=2 and len(pl_values)>=2 and last_sh>prev_sh and pl_values.iloc[-1]>pl_values.iloc[-2])
    lh_ll = bool(np.isfinite(prev_sh) and np.isfinite(prev_sl) and len(ph_values)>=2 and len(pl_values)>=2 and last_sh<prev_sh and pl_values.iloc[-1]<pl_values.iloc[-2])
    prior_hi = float(h.rolling(20).max().shift(1).iloc[-1])
    prior_lo = float(l.rolling(20).min().shift(1).iloc[-1])
    sweep_bull = bool(l.iloc[-1] < prior_lo and close.iloc[-1] > prior_lo)
    sweep_bear = bool(h.iloc[-1] > prior_hi and close.iloc[-1] < prior_hi)
    return {"swing_high":last_sh,"swing_low":last_sl,"bos_up":bos_up,"bos_down":bos_down,
            "hh_hl":hh_hl,"lh_ll":lh_ll,"sweep_bull":sweep_bull,"sweep_bear":sweep_bear}


def detect_order_block(c: pd.DataFrame, lookback: int = 80) -> dict[str, Any] | None:
    """Recent opposite candle preceding a range break; heuristic OB candidate."""
    start = max(20, len(c)-lookback)
    candidate = None
    for i in range(start, len(c)):
        prev = c.iloc[max(0, i-20):i]
        if len(prev) < 10:
            continue
        row = c.iloc[i]
        side = 1 if row.Close > prev.High.max() else -1 if row.Close < prev.Low.min() else 0
        if not side:
            continue
        opp = prev[prev.Close < prev.Open] if side == 1 else prev[prev.Close > prev.Open]
        if opp.empty:
            continue
        ob = opp.iloc[-1]
        candidate = {"side":side,"low":float(ob.Low),"high":float(ob.High),"formed":c.index[i]}
    if candidate is None:
        return None
    later = c.loc[c.index > candidate["formed"], "Close"]
    invalid = bool((later < candidate["low"]).any()) if candidate["side"] == 1 else bool((later > candidate["high"]).any())
    if invalid:
        candidate["valid"] = False
        candidate["retest"] = False
        return candidate
    last = c.iloc[-1]
    overlap = last.Low <= candidate["high"] and last.High >= candidate["low"]
    if candidate["side"] == 1:
        retest = overlap and last.Close >= candidate["low"] and last.Close > last.Open
    else:
        retest = overlap and last.Close <= candidate["high"] and last.Close < last.Open
    candidate["valid"] = True
    candidate["retest"] = bool(retest)
    return candidate


def detect_fvg(c: pd.DataFrame, window: int = 50) -> dict[str, Any] | None:
    start = max(2, len(c)-window)
    found = None
    # Exclude the latest candle from FVG creation: it can only retest a gap that
    # existed before it opened/closed, not qualify as its own retest.
    for i in range(start, max(start, len(c)-1)):
        # Three-candle imbalance: current candle does not overlap candle two bars back.
        if c.Low.iloc[i] > c.High.iloc[i-2]:
            found = {"side":1,"low":float(c.High.iloc[i-2]),"high":float(c.Low.iloc[i]),"formed":c.index[i]}
        elif c.High.iloc[i] < c.Low.iloc[i-2]:
            found = {"side":-1,"low":float(c.High.iloc[i]),"high":float(c.Low.iloc[i-2]),"formed":c.index[i]}
    if found is None:
        return None
    later = c.loc[c.index > found["formed"]]
    filled = bool((later.Low <= found["low"]).any()) if found["side"] == 1 else bool((later.High >= found["high"]).any())
    found["valid"] = not filled
    last = c.iloc[-1]
    overlap = last.Low <= found["high"] and last.High >= found["low"]
    found["retest"] = bool(found["valid"] and overlap)
    return found


def analyze_scalp(c: pd.DataFrame, timeframe: int) -> dict[str, Any]:
    f = indicator_frame(c)
    if f.iloc[-1][["ema9","ema20","ema50","rsi","atr","adx","macd_hist"]].isna().any():
        raise ValueError("Not enough valid indicator history. Choose a lower timeframe or refresh later.")
    # For selected TF, build 5x and 15x context from completed selected-timeframe bars.
    htf5 = resample_tf(c, 5, timeframe)
    htf15 = resample_tf(c, 15, timeframe)
    b5, b15 = timeframe_bias(htf5), timeframe_bias(htf15)
    structure = detect_structure(c)
    ob = detect_order_block(c)
    fvg = detect_fvg(c)
    r, last, prev = f.iloc[-1], c.iloc[-1], c.iloc[-2]
    price = float(last.Close)
    body = abs(float(last.Close-last.Open))
    lower_wick = float(min(last.Open,last.Close)-last.Low)
    upper_wick = float(last.High-max(last.Open,last.Close))
    bull_engulf = bool(last.Close>last.Open and prev.Close<prev.Open and last.Close>=prev.Open and last.Open<=prev.Close)
    bear_engulf = bool(last.Close<last.Open and prev.Close>prev.Open and last.Close<=prev.Open and last.Open>=prev.Close)
    bull_reject = bool(last.Close>last.Open and lower_wick>max(body*1.5, float(r.atr)*0.18))
    bear_reject = bool(last.Close<last.Open and upper_wick>max(body*1.5, float(r.atr)*0.18))
    pullback_bull = bool(last.Low <= r.ema9 and price > r.ema9 and last.Close > last.Open)
    pullback_bear = bool(last.High >= r.ema9 and price < r.ema9 and last.Close < last.Open)
    bull, bear = 0, 0
    reasons: list[tuple[str,str,int]] = []
    def add(label: str, side: int, weight: int):
        nonlocal bull, bear
        if side > 0:
            bull += weight; reasons.append((label,"Bullish",weight))
        elif side < 0:
            bear += weight; reasons.append((label,"Bearish",weight))
        else:
            reasons.append((label,"Neutral",0))
    add("5x timeframe trend", b5, 2)
    add("15x timeframe trend", b15, 2)
    ema_side = 1 if r.ema9>r.ema20>r.ema50 else -1 if r.ema9<r.ema20<r.ema50 else 0
    add("EMA 9 / 20 / 50 alignment", ema_side, 2)
    add("Price vs EMA 20", 1 if price>r.ema20 else -1 if price<r.ema20 else 0, 1)
    add("RSI momentum", 1 if 52<=r.rsi<=69 else -1 if 31<=r.rsi<=48 else 0, 1)
    add("MACD momentum", 1 if r.macd_hist>0 else -1 if r.macd_hist<0 else 0, 1)
    add("ADX trend strength", (1 if ema_side==1 else -1 if ema_side==-1 else 0) if r.adx>=18 else 0, 1)
    if np.isfinite(r.vwap):
        add("Rolling VWAP", 1 if price>r.vwap else -1 if price<r.vwap else 0, 1)
    if np.isfinite(r.volume_ratio) and r.volume_ratio >= 1.2:
        add("Relative volume expansion", 1 if last.Close>last.Open else -1 if last.Close<last.Open else 0, 1)
    add("Break of structure", 1 if structure["bos_up"] else -1 if structure["bos_down"] else 0, 2)
    add("Liquidity sweep", 1 if structure["sweep_bull"] else -1 if structure["sweep_bear"] else 0, 2)
    add("Order-block retest", ob["side"] if ob and ob.get("valid") and ob.get("retest") else 0, 2)
    add("Fair-value-gap retest", fvg["side"] if fvg and fvg.get("retest") else 0, 1)
    add("Candle confirmation", 1 if bull_engulf or bull_reject else -1 if bear_engulf or bear_reject else 0, 1)
    add("EMA pullback reclaim", 1 if pullback_bull else -1 if pullback_bear else 0, 1)

    bias = "UP" if bull >= bear+2 else "DOWN" if bear >= bull+2 else "SIDEWAYS"
    strongest = max(bull, bear)
    # A trigger is mandatory: alignment alone is not an entry.
    bull_trigger = any([structure["bos_up"], structure["sweep_bull"], pullback_bull, bull_engulf, bull_reject,
                        bool(ob and ob.get("side")==1 and ob.get("valid") and ob.get("retest")),
                        bool(fvg and fvg.get("side")==1 and fvg.get("retest"))])
    bear_trigger = any([structure["bos_down"], structure["sweep_bear"], pullback_bear, bear_engulf, bear_reject,
                        bool(ob and ob.get("side")==-1 and ob.get("valid") and ob.get("retest")),
                        bool(fvg and fvg.get("side")==-1 and fvg.get("retest"))])
    # Require higher-timeframe agreement and adequate strength; this deliberately filters marginal setups.
    confirmed_up = bull >= 9 and bull > bear+3 and b5 == 1 and b15 >= 0 and bull_trigger and r.adx >= 14
    confirmed_down = bear >= 9 and bear > bull+3 and b5 == -1 and b15 <= 0 and bear_trigger and r.adx >= 14
    signal = 1 if confirmed_up else -1 if confirmed_down else 0
    score = int(min(100, round(100 * strongest / 20)))
    atr = float(r.atr)
    entry = price
    risk = atr * 1.25
    stop = entry-risk if signal==1 else entry+risk if signal==-1 else np.nan
    tp1 = entry+risk if signal==1 else entry-risk if signal==-1 else np.nan
    tp2 = entry+risk*1.7 if signal==1 else entry-risk*1.7 if signal==-1 else np.nan
    market_condition = "TRENDING" if r.adx >= 20 else "RANGING / WEAK TREND"
    if bias == "SIDEWAYS": status = "WAIT · MIXED DIRECTION"
    elif signal == 0: status = f"{bias} BIAS · WAIT FOR CONFIRMATION"
    else: status = "CONFIRMED SETUP"
    return {
        "features":f,"htf5":b5,"htf15":b15,"structure":structure,"ob":ob,"fvg":fvg,
        "bias":bias,"signal":signal,"status":status,"score":score,"bull_score":bull,"bear_score":bear,
        "reasons":reasons,"price":price,"atr":atr,"rsi":float(r.rsi),"adx":float(r.adx),
        "entry":entry,"stop":stop,"tp1":tp1,"tp2":tp2,"market_condition":market_condition,
        "bull_trigger":bull_trigger,"bear_trigger":bear_trigger,
    }


# --------------------------------- Chart ------------------------------------
def show_chart(c: pd.DataFrame, result: dict[str, Any]) -> None:
    view = c.tail(130)
    f = result["features"].reindex(view.index)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=view.index.tz_convert(TZ), open=view.Open, high=view.High, low=view.Low, close=view.Close, name="Price"))
    for col, name in (("ema9","EMA 9"),("ema20","EMA 20"),("ema50","EMA 50")):
        fig.add_trace(go.Scatter(x=view.index.tz_convert(TZ), y=f[col], mode="lines", name=name, line=dict(width=1.15)))
    if "vwap" in f and f.vwap.notna().any():
        fig.add_trace(go.Scatter(x=view.index.tz_convert(TZ), y=f.vwap, mode="lines", name="Rolling VWAP", line=dict(width=1,dash="dot")))
    ob = result.get("ob")
    if ob and ob.get("valid"):
        fig.add_hrect(y0=ob["low"], y1=ob["high"], line_width=0, fillcolor="rgba(230,190,95,0.16)", annotation_text="OB candidate", annotation_position="top left")
    fig.update_layout(template="plotly_dark", height=430, margin=dict(l=8,r=8,t=18,b=8),
                      xaxis_rangeslider_visible=False, legend=dict(orientation="h",y=1.08),
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)


# -------------------------------- Dashboard ---------------------------------
section("CHOOSE MARKET")
market_col, asset_col, tf_col = st.columns([1.15, 1.45, 1.1])
with market_col:
    asset_class = st.selectbox("Market", ["Crypto", "Forex"], index=0)
with asset_col:
    if asset_class == "Crypto":
        symbol = st.selectbox("Crypto pair", CRYPTO_PAIRS, index=0, format_func=lambda s: s.replace("USDT", "/USDT"))
    else:
        symbol = st.selectbox("Forex pair", FOREX_PAIRS, index=FOREX_PAIRS.index("EUR/USD"))
with tf_col:
    tf_label = st.selectbox("Scalping timeframe", list(TIMEFRAMES.keys()), index=0)
timeframe = TIMEFRAMES[tf_label]

if asset_class == "Crypto":
    crypto_mode = st.radio("Crypto feed", ["Spot", "USDT-M Perpetual"], horizontal=True, help="Choose the Binance reference market closest to the exchange/instrument you actually trade.")
    forex_source = "Yahoo Finance"
else:
    crypto_mode = "Spot"
    key_ready = bool(get_twelvedata_key())
    source_options = ["Yahoo Finance", "Twelve Data"]
    default_source = 1 if key_ready else 0
    forex_source = st.radio("Forex data source", source_options, index=default_source, horizontal=True)

with st.sidebar:
    st.markdown("### Scalping settings")
    auto_refresh = st.toggle("Auto refresh", value=True)
    default_refresh = 15 if asset_class == "Crypto" else 60
    refresh_seconds = st.select_slider("Refresh interval", options=[10,15,30,45,60,90], value=default_refresh)
    st.divider()
    st.caption("Signals are calculated from completed candles only. The current live candle is not used to create a setup.")
    st.caption("No automatic trades are placed. Always compare this feed with your broker/exchange chart, spread and fees.")
    if asset_class == "Forex" and forex_source == "Twelve Data":
        st.caption("Twelve Data Basic/free quota: 800 API requests/day and 8 credits/minute. The dashboard cache reduces repeated polling, but the free plan is not an unlimited streaming feed.")

if auto_refresh and st_autorefresh is not None:
    st_autorefresh(interval=int(refresh_seconds*1000), key=f"v11_refresh_{asset_class}_{symbol}_{timeframe}")
elif auto_refresh and st_autorefresh is None:
    st.sidebar.info("For auto-refresh install streamlit-autorefresh. Manual refresh is available meanwhile.")

left, right = st.columns([1,3])
with left:
    if st.button("↻ Refresh market", type="primary", use_container_width=True):
        fetch_binance_klines.clear(); fetch_yahoo_forex.clear(); fetch_twelvedata_forex.clear()
        st.rerun()
with right:
    st.markdown('<div class="muted">Multi-timeframe trend + market structure + price action + momentum · no guaranteed predictions</div>', unsafe_allow_html=True)

try:
    with st.spinner("Loading completed market candles and checking the setup…"):
        candles, source_name, feed_age, stale, last_close_time = load_market(asset_class, symbol, timeframe, crypto_mode, forex_source)
        result = analyze_scalp(candles, timeframe)
    dir_color = "#35dfaa" if result["bias"]=="UP" else "#ff667e" if result["bias"]=="DOWN" else "#f5d078"
    signal_word = {1:"UP · CALL / LONG",-1:"DOWN · PUT / SHORT",0:"WAIT · NO ENTRY"}[result["signal"]]
    hero_color = "#35dfaa" if result["signal"]==1 else "#ff667e" if result["signal"]==-1 else "#f5d078"
    if stale:
        signal_word = "STALE FEED · WAIT"
        hero_color = "#f5d078"
    end_time = last_close_time + pd.Timedelta(minutes=timeframe)
    st.markdown(
        f'<div class="hero"><div class="muted">{symbol} · {asset_class.upper()} · {tf_label.upper()} SETUP</div>'
        f'<div class="hero-word" style="color:{hero_color}">{signal_word}</div>'
        f'<div>Market bias: <b style="color:{dir_color}">{result["bias"]}</b> · Setup quality score: {result["score"]}/100</div>'
        f'<div>{result["status"]} · {result["market_condition"]}</div>'
        f'<div>Last completed candle: {last_close_time.tz_convert(TZ):%d %b %Y · %H:%M:%S} PKT</div></div>',
        unsafe_allow_html=True)
    if stale:
        st.error(f"Feed looks stale ({feed_age:.0f}s old). Signal is disabled until fresh candles arrive.")
    elif result["signal"] == 0:
        st.warning("Bias is shown, but the entry filters are not fully aligned. Do not force a trade just to get a signal.")
    else:
        st.success("A rule-based setup passed the current filters. This is still a technical estimate, not a guaranteed win.")

    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Last close", f"{result['price']:.6g}")
    m2.metric("Confluence score", f"{result['score']}/100")
    m3.metric("RSI 14", f"{result['rsi']:.1f}")
    m4.metric("ADX 14", f"{result['adx']:.1f}")
    st.caption(f"Feed: {source_name} · candle age: {feed_age:.0f}s · timeframe: {tf_label} · Karachi time (PKT)")

    st.markdown("### Multi-timeframe direction")
    h1,h2,h3 = st.columns(3)
    h1.metric(f"Entry TF · {tf_label}", result["bias"])
    h2.metric(f"Confirmation · {timeframe*5}m", {1:"BULLISH",-1:"BEARISH",0:"NEUTRAL"}[result["htf5"]])
    h3.metric(f"Trend filter · {timeframe*15}m", {1:"BULLISH",-1:"BEARISH",0:"NEUTRAL"}[result["htf15"]])

    st.markdown("### Trade plan reference")
    if result["signal"] != 0 and not stale:
        p1,p2,p3,p4 = st.columns(4)
        p1.metric("Reference entry", f"{result['entry']:.6g}")
        p2.metric("Stop-loss (1.25 ATR)", f"{result['stop']:.6g}")
        p3.metric("Target 1 (1R)", f"{result['tp1']:.6g}")
        p4.metric("Target 2 (1.7R)", f"{result['tp2']:.6g}")
        st.caption("Reference levels use ATR from completed candles. They do not include spread, commission, slippage, funding or broker execution. Position size is not calculated.")
    else:
        st.write("No entry, stop-loss or targets are issued until the setup confirms. The directional bias is informational only.")

    st.markdown("### SMC + price-action checklist")
    reason_rows = [{"Check":name,"Reading":reading,"Score weight":weight} for name,reading,weight in result["reasons"]]
    st.dataframe(pd.DataFrame(reason_rows), hide_index=True, use_container_width=True)
    s = result["structure"]
    st.markdown("### Market structure")
    s1,s2,s3,s4 = st.columns(4)
    s1.metric("Break of structure", "Bullish" if s["bos_up"] else "Bearish" if s["bos_down"] else "None")
    s2.metric("Liquidity sweep", "Sell-side swept" if s["sweep_bull"] else "Buy-side swept" if s["sweep_bear"] else "None")
    s3.metric("Swing pattern", "HH + HL" if s["hh_hl"] else "LH + LL" if s["lh_ll"] else "Mixed")
    s4.metric("Order block", "Retest" if result["ob"] and result["ob"].get("retest") else "Candidate" if result["ob"] and result["ob"].get("valid") else "None")
    if result["ob"]:
        ob = result["ob"]
        st.write(f"Order-block candidate: {'Bullish' if ob['side']==1 else 'Bearish'} · {ob['low']:.6g} – {ob['high']:.6g} · {'valid' if ob.get('valid') else 'invalidated'} · {'retest detected' if ob.get('retest') else 'no retest'}")
    else:
        st.write("No recent order-block candidate detected.")
    if result["fvg"]:
        fg = result["fvg"]
        st.write(f"Most recent FVG candidate: {'Bullish' if fg['side']==1 else 'Bearish'} · {fg['low']:.6g} – {fg['high']:.6g} · {'active' if fg.get('valid') else 'filled'} · {'price overlap' if fg.get('retest') else 'no retest'}")
    else:
        st.write("No recent three-candle FVG candidate detected.")

    st.markdown("### Live price chart")
    show_chart(candles, result)
    st.caption("SMC definitions are approximations derived from OHLC candles; the bot cannot see hidden limit orders, dealer inventory, or institutional order flow.")
except Exception as exc:
    st.error(f"Market data or analysis error: {exc}")
    st.info("Try another symbol/timeframe or refresh. If Forex is selected, compare Yahoo/Twelve Data timestamps with your broker. A missing or delayed feed should mean no trade.")

st.divider()
st.caption("Risk note: this is a research dashboard, not financial advice. Scalping is high risk; a 1-minute signal can fail quickly. Demo-test and independently verify every price before risking money.")
