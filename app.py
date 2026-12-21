import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Signal Desk", page_icon="📈", layout="centered")

PAIRS = {"EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "USDJPY=X",
         "AUD/USD": "AUDUSD=X", "USD/CAD": "USDCAD=X", "USD/CHF": "USDCHF=X",
         "EUR/JPY": "EURJPY=X", "GBP/JPY": "GBPJPY=X"}
TZ = "Asia/Karachi"

st.markdown("""<style>
.card{border-radius:18px;padding:22px;text-align:center;color:#fff;margin:8px 0}
.card h1{font-size:54px;margin:0;color:#fff;padding:0}
.up{background:#0b7a4b}.down{background:#b3263a}.wait{background:#374151}
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Settings")
    fast = st.number_input("Fast EMA", 3, 30, 9)
    slow = st.number_input("Slow EMA", 10, 100, 21)
    rsi_n = st.number_input("RSI period", 5, 30, 14)
    need = st.slider("Signal ke liye kitne indicator agree hon", 2, 4, 3)
    lead = st.slider("Signal kitne second pehle", 30, 50, 35, 5)
    payout = st.slider("Payout %", 50, 95, 80)


@st.cache_data(ttl=5, show_spinner=False)
def load(ticker):
    d = yf.Ticker(ticker).history(period="5d", interval="1m")
    if d.empty:
        return d
    d.index = d.index.tz_convert("UTC")
    return d[["Open", "High", "Low", "Close"]].dropna()


def candles(d, m):
    return d.resample(f"{m}min").agg({"Open": "first", "High": "max",
                                   "Low": "min", "Close": "last"}).dropna()


def score(c):
    close = c["Close"]
    ef = close.ewm(span=fast, adjust=False).mean()
    es = close.ewm(span=slow, adjust=False).mean()
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / rsi_n, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / rsi_n, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    votes = [ef - es, rsi - 50, hist, close - c["Open"]]
    s = sum((v > 0).astype(int) - (v < 0).astype(int) for v in votes)
    sig = pd.Series("WAIT", index=c.index)
    sig[s >= need] = "UP"
    sig[s <= -need] = "DOWN"
    return sig, s


def trend(c):
    close = c["Close"]
    gap = close.ewm(span=fast).mean().iloc[-1] - close.ewm(span=slow).mean().iloc[-1]
    noise = (c["High"] - c["Low"]).tail(20).mean()
    if abs(gap) < noise * 0.3:
        return "Sideways"
    return "Uptrend" if gap > 0 else "Downtrend"


def card(sig, title, note):
    css = {"UP": "up", "DOWN": "down"}.get(sig, "wait")
    word = {"UP": "⬆ UP", "DOWN": "⬇ DOWN"}.get(sig, "⏸ WAIT")
    st.markdown(f'<div class="card {css}"><div>{title}</div><h1>{word}</h1>'
                f'<div>{note}</div></div>', unsafe_allow_html=True)


st.title("📈 Signal Desk")
st.session_state.setdefault("pair", "EUR/USD")
st.session_state.setdefault("log", {})
cols = st.columns(4)
for i, name in enumerate(PAIRS):
    if cols[i % 4].button(name, use_container_width=True,
                          type="primary" if name == st.session_state.pair else "secondary"):
        st.session_state.pair = name
        st.rerun()


st.session_state.setdefault("mins", 5)
st.write("Trade ka time")
tcols = st.columns(4)
for i, m in enumerate([1, 2, 3, 5]):
    if tcols[i].button(f"{m} min", use_container_width=True,
                       type="primary" if m == st.session_state.mins else "secondary"):
        st.session_state.mins = m
        st.rerun()


@st.fragment(run_every="5s")
def live():
    pair = st.session_state.pair
    mins = st.session_state.mins
    step = pd.Timedelta(minutes=mins)
    try:
        d = load(PAIRS[pair])
    except Exception:
        d = pd.DataFrame()
    if len(d) < 300:
        st.warning("Data nahi mila. Thori dair mein khud dobara try hoga.")
        return

    now = pd.Timestamp.now(tz="UTC")
    if now - d.index[-1] > pd.Timedelta("3min"):
        st.error("Data purana hai (market band ya feed late). Signal band hai.")
        return

    c = candles(d, mins)
    sig, s = score(c)
    slot = now.floor(f"{mins}min")
    nxt = slot + step
    left = int((nxt - now).total_seconds())
    log = st.session_state.log

    if left <= lead:
        log.setdefault((pair, mins, nxt), sig.iloc[-1])
        card(log[(pair, mins, nxt)], f"{pair}: agla trade {nxt.tz_convert(TZ):%H:%M} par",
             f"{left} sec baqi, expiry {mins} min")
    else:
        card(log.get((pair, mins, slot), "WAIT"), f"{pair}: chalu candle ka signal",
             f"Agla signal {left - lead} sec mein")

    t5, t1 = trend(candles(d, 5)), trend(d)
    a, b, e = st.columns(3)
    a.metric("Price", f"{d['Close'].iloc[-1]:.5f}",
             f"{d['Close'].iloc[-1] - d['Close'].iloc[-2]:+.5f}")
    b.metric("Trend 5m", t5)
    e.metric("Trend 1m", t1)
    if "Sideways" not in (t5, t1) and t5 != t1:
        st.warning("⚠️ Market shift ho sakti hai: 1m trend 5m ke khilaf hai.")
    st.caption(f"Abhi ka rujhan (final nahi): {sig.iloc[-1]}, score {s.iloc[-1]:+d}/4")

    view = c.tail(50)
    x = view.index.tz_convert(TZ)
    fig = go.Figure(go.Candlestick(x=x, open=view.Open, high=view.High,
                                   low=view.Low, close=view.Close))
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    # Purane data par imandar test: signal ke baad wali candle
    done = c[c.index < slot]
    past = sig.reindex(done.index).shift(1)
    move = done.Close - done.Open
    traded = past.isin(["UP", "DOWN"]) & done.index.to_series().diff().eq(step)
    wins = ((past == "UP") & (move > 0)) | ((past == "DOWN") & (move < 0))
    n = int(traded.sum())
    if n:
        rate = 100 * (wins & traded).sum() / n
        need_rate = 10000 / (100 + payout)
        msg = f"Past test: {rate:.1f}% jeet ({n} trades). Barabar rehne ke liye {need_rate:.1f}% chahiye."
        (st.success if rate > need_rate else st.error)(msg)

    rows = []
    for (p, m_, t), v in log.items():
        if p == pair and m_ == mins and v != "WAIT" and t in done.index:
            m = done.Close[t] - done.Open[t]
            ok = (m > 0 and v == "UP") or (m < 0 and v == "DOWN")
            rows.append({"Time": f"{t.tz_convert(TZ):%H:%M}", "Signal": v,
                         "Result": "✅ Win" if ok else "❌ Loss"})
    if rows:
        st.dataframe(rows[::-1][:10], use_container_width=True, hide_index=True)


live()
