import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Ahmed AI Trader", page_icon="📈", layout="centered")
TZ = "Asia/Karachi"
NAMES = ("AUD/CAD AUD/JPY AUD/USD CAD/JPY CHF/JPY EUR/AUD EUR/CAD EUR/CHF EUR/GBP EUR/JPY EUR/USD "
         "GBP/AUD GBP/CAD GBP/CHF GBP/JPY GBP/USD NZD/JPY NZD/USD USD/CAD USD/CHF USD/JPY").split()
COLORS = {"UP": "#2ee59d", "DOWN": "#ff5c72", "WAIT": "#e8c466"}
HISTORY = "history.json"
STRATS = ["Reversal", "Breakout", "Trend"]

st.markdown("""<style>
.block-container{padding-top:3.5rem}
h1.title{text-align:center;letter-spacing:5px;color:#fbeec1;font-size:25px;margin:0}
div[role=radiogroup]{gap:8px}
div[role=radiogroup] label{border:1px solid #2a3142;border-radius:14px;padding:9px 14px;margin:0;background:#151a26}
div[role=radiogroup] label:has(input:checked){background:#e8c466}
div[role=radiogroup] label:has(input:checked) p{color:#111;font-weight:700}
.card{border:1px solid #3a3f4f;border-radius:24px;background:#171b27;padding:18px;text-align:center;margin:10px 0}
.big{font-size:52px;font-weight:800}
</style>""", unsafe_allow_html=True)

cfg = st.session_state.setdefault("cfg", dict(fast=9, slow=21, rsi=14, mf=12, ms=26, need=3, lead=35, payout=80))
locks = st.session_state.setdefault("locks", {})

def card(html):
    st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)

@st.cache_data(ttl=5, show_spinner=False)
def fetch(pair):
    d = yf.Ticker(pair.replace("/", "") + "=X").history(period="5d", interval="1m")
    if d.empty:
        raise ValueError("empty")
    d.index = d.index.tz_convert("UTC")
    return d[["Open", "High", "Low", "Close"]].dropna()

def load(pair):
    try:
        return fetch(pair)
    except Exception:
        return None

def candles(d, m):
    return d.resample(f"{m}min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()

def votes(c):
    x = c.Close
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    d = x.diff()
    up = d.clip(lower=0).ewm(alpha=1 / cfg["rsi"], adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / cfg["rsi"], adjust=False).mean()
    macd = ema(x, cfg["mf"]) - ema(x, cfg["ms"])
    v = pd.DataFrame({"EMA": ema(x, cfg["fast"]) - ema(x, cfg["slow"]),
                      "RSI": 100 - 100 / (1 + up / dn) - 50,
                      "MACD": macd - ema(macd, 9), "Candle": x - c.Open})
    return (v > 0).astype(int) - (v < 0).astype(int)

def signals(c, name=None):
    name = name or st.session_state.get("strat", "Reversal")
    x = c.Close
    out = pd.Series("WAIT", index=c.index)
    if name == "Reversal":
        mid, sd = x.rolling(20).mean(), x.rolling(20).std()
        d = x.diff()
        up = d.clip(lower=0).ewm(alpha=1 / 7, adjust=False).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1 / 7, adjust=False).mean()
        rsi = 100 - 100 / (1 + up / dn)
        out[(x < mid - 2 * sd) & (rsi < 30)] = "UP"
        out[(x > mid + 2 * sd) & (rsi > 70)] = "DOWN"
    elif name == "Breakout":
        out[x > c.High.rolling(20).max().shift(1)] = "UP"
        out[x < c.Low.rolling(20).min().shift(1)] = "DOWN"
    else:
        score = votes(c).sum(axis=1)
        out[score >= cfg["need"]] = "UP"
        out[score <= -cfg["need"]] = "DOWN"
    return out

def backtest(c, m, name=None):
    prev = signals(c, name).shift(1)
    move = c.Close - c.Open
    ok = prev.isin(["UP", "DOWN"]) & c.index.to_series().diff().eq(pd.Timedelta(minutes=m))
    ok.iloc[-1] = False
    wins = ((prev == "UP") & (move > 0)) | ((prev == "DOWN") & (move < 0))
    n = int(ok.sum())
    return (100 * (wins & ok).sum() / n if n else 0.0), n

def trend(c):
    x = c.Close
    gap = x.ewm(span=cfg["fast"]).mean().iloc[-1] - x.ewm(span=cfg["slow"]).mean().iloc[-1]
    if abs(gap) < (c.High - c.Low).tail(20).mean() * 0.3:
        return "SIDEWAYS"
    return "UP" if gap > 0 else "DOWN"

def read_history():
    try:
        with open(HISTORY) as f:
            return json.load(f)
    except Exception:
        return []

def save_history(rows):
    try:
        with open(HISTORY, "w") as f:
            json.dump(rows[-200:], f)
    except OSError:
        pass

def settle(pair, d):
    rows, changed = read_history(), False
    for r in rows:
        if r["pair"] != pair or r["result"] != "pending":
            continue
        start = pd.Timestamp(r["start"])
        end = start + pd.Timedelta(minutes=r["mins"])
        part = d[(d.index >= start) & (d.index < end)]
        if len(part) and d.index[-1] >= end:
            move = part.Close.iloc[-1] - part.Open.iloc[0]
            r["result"] = "draw" if move == 0 else "win" if (move > 0) == (r["signal"] == "UP") else "loss"
            changed = True
    if changed:
        save_history(rows)

def live(pair, m):
    d = load(pair)
    if d is None or len(d) < 300:
        card("Data abhi nahi mila. Dobara koshish ho rahi hai.")
        return
    settle(pair, d)
    now = pd.Timestamp.now(tz="UTC")
    if now - d.index[-1] > pd.Timedelta("3min"):
        card("Data purana hai (market band ya feed late). Signal band hai.")
        return
    c = candles(d, m)
    nxt = now.floor(f"{m}min") + pd.Timedelta(minutes=m)
    left = int((nxt - now).total_seconds())
    strat = st.session_state.get("strat", "Reversal")
    key = (pair, m, strat, nxt)
    if left <= cfg["lead"] and key not in locks:
        locks[key] = signals(c).iloc[-1]
        if locks[key] != "WAIT":
            save_history(read_history() + [dict(pair=pair, strat=strat, mins=m, start=nxt.isoformat(), signal=locks[key], result="pending")])
    cur = (pair, m, strat, now.floor(f"{m}min"))
    if key in locks:
        sig, note = locks[key], f"Entry {nxt.tz_convert(TZ):%H:%M:%S} par, {left} sec baqi"
    else:
        sig, note = locks.get(cur, "WAIT"), f"Agla signal {left - cfg['lead']} sec mein"
    t, slow = trend(c), trend(candles(d, 5 if m < 5 else 15))
    card(f"<b style='color:{COLORS.get(t, '#e8c466')}'>Trend: {t}</b> | Bara timeframe: {slow}<br>"
         f"<span style='font-size:26px'>{d.Close.iloc[-1]:.5f}</span><br>{now.tz_convert(TZ):%H:%M:%S} PKT")
    card(f"<b>{pair} | {m} min</b><div class='big' style='color:{COLORS[sig]}'>{sig}</div>{note}")
    if "SIDEWAYS" not in (t, slow) and t != slow:
        card("⚠️ Market shift ho sakti hai: dono trend alag hain.")
    need = 10000 / (100 + cfg["payout"])
    lines = []
    for name in STRATS:
        rate, n = backtest(c.iloc[:-1], m, name)
        color = COLORS["UP" if rate > need else "DOWN"]
        lines.append(f"{name}: <span style='color:{color}'>{rate:.1f}%</span> ({n} signals)")
    card("<b>Past test</b><br>" + "<br>".join(lines) + f"<br>Zaroorat: {need:.1f}%")
    v = votes(c).iloc[-1]
    st.caption("Abhi (final nahi): " + ", ".join(f"{k} {'up' if x > 0 else 'down' if x < 0 else 'flat'}" for k, x in v.items()))
    if st.session_state.get("chart"):
        w = c.tail(50)
        fig = go.Figure(go.Candlestick(x=w.index.tz_convert(TZ), open=w.Open, high=w.High, low=w.Low, close=w.Close))
        fig.update_layout(template="plotly_dark", height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_rangeslider_visible=False)
        st.plotly_chart(fig)

def pick(label, options, key, default):
    st.session_state.setdefault(key, default)
    choice = st.radio(label, options, index=options.index(st.session_state[key]), horizontal=True)
    if choice != st.session_state[key]:
        st.session_state[key] = choice
        st.rerun()
    return choice

st.markdown('<h1 class="title">AHMED AI TRADER</h1>', unsafe_allow_html=True)
page = pick("Menu", ["Trade", "Best Pairs", "History", "Settings"], "page", "Trade")

if page == "Trade":
    pair = pick("Pair", NAMES, "pair", "EUR/USD")
    mins = pick("Trade time (min)", [1, 2, 3, 5], "mins", 5)
    pick("Strategy", STRATS, "strat", "Reversal")
    auto = st.toggle("Har 5 sec auto update", value=True)
    st.toggle("Chart dikhao", key="chart")
    if st.button("Get signal", type="primary"):
        fetch.clear()
    st.fragment(run_every=5 if auto else None)(live)(pair, mins)
elif page == "Best Pairs":
    mins = st.session_state.get("mins", 5)
    st.caption(f"{mins} min ka past test. Purana natija aage ki guarantee nahi.")
    if st.button("Sab pairs check karo", type="primary"):
        rows = []
        with st.spinner("Check ho raha hai..."):
            for p in NAMES:
                d = load(p)
                if d is not None and len(d) >= 300:
                    rate, n = backtest(candles(d, mins).iloc[:-1], mins)
                    rows.append({"Pair": p, "Jeet %": round(float(rate), 1), "Signals": n})
        if rows:
            st.dataframe(sorted(rows, key=lambda r: -r["Jeet %"]), hide_index=True)
        else:
            card("Data nahi mila. Thori dair baad try karein.")
elif page == "History":
    if st.button("Pending results update karo"):
        for p in {r["pair"] for r in read_history() if r["result"] == "pending"}:
            d = load(p)
            if d is not None:
                settle(p, d)
    rows = read_history()
    w = sum(r["result"] == "win" for r in rows)
    l = sum(r["result"] == "loss" for r in rows)
    a, b, c3 = st.columns(3)
    a.metric("Wins", w)
    b.metric("Losses", l)
    c3.metric("Win rate", f"{100 * w / (w + l):.0f}%" if w + l else "-")
    if rows:
        st.dataframe([{"Time": f"{pd.Timestamp(r['start']).tz_convert(TZ):%d-%m %H:%M}", "Pair": r["pair"],
                       "Min": r["mins"], "Strategy": r.get("strat", "Trend"), "Signal": r["signal"], "Result": r["result"]} for r in rows[::-1]], hide_index=True)
    else:
        card("Abhi koi signal save nahi hua.")
else:
    for key, label, lo, hi in [("fast", "EMA fast", 3, 30), ("slow", "EMA slow", 10, 100), ("rsi", "RSI period", 5, 30),
                               ("mf", "MACD fast", 5, 20), ("ms", "MACD slow", 21, 50), ("need", "Kitne indicator agree hon", 2, 4),
                               ("lead", "Signal kitne sec pehle", 30, 50), ("payout", "Payout %", 50, 95)]:
        cfg[key] = st.number_input(label, lo, hi, cfg[key])
st.caption("Sirf seekhne ke liye. Signal jeet ki guarantee nahi.")
