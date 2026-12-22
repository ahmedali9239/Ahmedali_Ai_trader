"""Forex signal research and PAPER trading. It never places real trades."""
import sqlite3
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Ahmed AI Trader", page_icon="📈", layout="centered")
TZ, DB, ONE = "Asia/Karachi", "paper.db", pd.Timedelta("1min")
PAIRS = ("AUD/CAD AUD/JPY AUD/USD CAD/JPY CHF/JPY EUR/AUD EUR/CAD EUR/CHF EUR/GBP EUR/JPY EUR/USD "
         "GBP/AUD GBP/CAD GBP/CHF GBP/JPY GBP/USD NZD/JPY NZD/USD USD/CAD USD/CHF USD/JPY").split()
BASE = ["EMA trend", "RSI reversion", "Bollinger reversal", "MACD momentum", "ADX trend", "Breakout", "Multi-timeframe", "Combined"]
STRATS = BASE + [s + " +filters" for s in BASE]

st.markdown("""<style>.block-container{padding-top:3.5rem}
div[role=radiogroup]{gap:8px}div[role=radiogroup] label{border:1px solid #2a3142;border-radius:14px;padding:8px 12px;margin:0}
div[role=radiogroup] label:has(input:checked){background:#e8c466}div[role=radiogroup] label:has(input:checked) p{color:#111;font-weight:700}
.card{border:1px solid #3a3f4f;border-radius:20px;padding:16px;text-align:center;margin:8px 0}</style>""", unsafe_allow_html=True)

cfg = st.session_state.setdefault("cfg", dict(payout=80, spread=0.5, delay=1, min_n=100, stake=1.0, day_loss=3.0, streak=3, log_all=False))

def card(html):
    st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)

def clean(d):
    d = d[["Open", "High", "Low", "Close"]].apply(pd.to_numeric, errors="coerce").dropna()
    return d[~d.index.duplicated()].sort_index()

@st.cache_data(ttl=5, show_spinner=False)
def recent(pair):
    d = yf.Ticker(pair.replace("/", "") + "=X").history(period="5d", interval="1m")
    if d.empty:
        raise ValueError("no data")
    d.index = d.index.tz_convert("UTC")
    return clean(d)

@st.cache_data(ttl=900, show_spinner=False)
def history(pair):
    end, parts = pd.Timestamp.now(tz="UTC"), []
    for i in range(4):  # Yahoo: 1m data in ~7 day requests, about 30 days back
        hi = end - pd.Timedelta(days=7 * i)
        d = yf.Ticker(pair.replace("/", "") + "=X").history(start=hi - pd.Timedelta(days=7), end=hi, interval="1m")
        if not d.empty:
            d.index = d.index.tz_convert("UTC")
            parts.append(d)
    if not parts:
        raise ValueError("no data")
    return clean(pd.concat(parts))

def safe(fn, pair):
    try:
        d = fn(pair)
        return d[d.index + ONE <= pd.Timestamp.now(tz="UTC")]  # closed minutes only
    except Exception:
        return None

def candles(d, m):
    r = d.resample(f"{m}min")
    c = r.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    return c[r["Close"].count() == m]  # incomplete candles are dropped

def ema(x, n):
    return x.ewm(span=n, adjust=False, min_periods=n).mean()

def wilder(x, n=14):
    return x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()

def side(up, down, index):
    return pd.Series(np.where(up, 1, np.where(down, -1, 0)), index=index)

def all_signals(d, m):
    c = candles(d, m)
    x, i = c.Close, c.index
    diff = x.diff()
    rsi = 100 - 100 / (1 + wilder(diff.clip(lower=0)) / wilder((-diff).clip(lower=0)))
    tr = pd.concat([c.High - c.Low, (c.High - x.shift()).abs(), (c.Low - x.shift()).abs()], axis=1).max(axis=1)
    atr = wilder(tr)
    up, dn = c.High.diff(), -c.Low.diff()
    pdi = 100 * wilder(up.where((up > dn) & (up > 0), 0)) / atr
    mdi = 100 * wilder(dn.where((dn > up) & (dn > 0), 0)) / atr
    adx = wilder(100 * (pdi - mdi).abs() / (pdi + mdi))
    fast, slow = ema(x, 9), ema(x, 21)
    mid, sd = x.rolling(20).mean(), x.rolling(20).std()
    hi, lo = mid + 2 * sd, mid - 2 * sd
    hist = ema(x, 12) - ema(x, 26)
    hist = hist - ema(hist, 9)
    # higher timeframe: a 15m candle is usable only AFTER it has closed
    h = candles(d, 15).Close
    bias = np.sign(ema(h, 9) - ema(h, 21))
    bias.index = bias.index + pd.Timedelta("15min")
    htf = pd.Series(bias.reindex(i + pd.Timedelta(minutes=m), method="ffill").values, index=i).fillna(0)
    s = {"EMA trend": side((x > fast) & (fast > slow), (x < fast) & (fast < slow), i),
         "RSI reversion": side(rsi < 30, rsi > 70, i),
         "Bollinger reversal": side((x.shift() < lo.shift()) & (x > lo), (x.shift() > hi.shift()) & (x < hi), i),
         "MACD momentum": side((hist > 0) & (hist.shift() <= 0), (hist < 0) & (hist.shift() >= 0), i),
         "ADX trend": side((adx > 25) & (pdi > mdi), (adx > 25) & (mdi > pdi), i),
         "Breakout": side(x > c.High.rolling(20).max().shift(), x < c.Low.rolling(20).min().shift(), i)}
    s["Multi-timeframe"] = s["EMA trend"].where(s["EMA trend"] == htf, 0)
    regime = pd.Series(np.where(adx >= 25, "Trending", np.where(adx < 20, "Ranging", "Mixed")), index=i)
    trend_score = s["EMA trend"] + s["Breakout"] + s["ADX trend"] + htf
    range_score = s["RSI reversion"] + s["Bollinger reversal"]
    score = trend_score.where(regime == "Trending", range_score.where(regime == "Ranging", 0))
    s["Combined"] = side(score >= np.where(regime == "Trending", 3, 1), score <= np.where(regime == "Trending", -3, -1), i)
    vol_ok = (atr >= atr.rolling(200).quantile(0.2)) & (atr <= atr.rolling(200).quantile(0.9))
    for name in BASE:
        with_trend = name not in ("RSI reversion", "Bollinger reversal", "Combined")
        ok = vol_ok & ((htf * s[name] >= 0) & (regime != "Ranging") if with_trend else regime != "Trending")
        if name == "Combined":
            ok = vol_ok & (regime != "Mixed")
        s[name + " +filters"] = s[name].where(ok, 0)
    return pd.DataFrame(s), regime

def trades(d, sig, m, pair):
    """Signal at candle close; entry = open after the delay; expiry m minutes later."""
    sig = sig[sig != 0]
    entry_t = sig.index + pd.Timedelta(minutes=m + cfg["delay"])
    entry = d.Open.reindex(entry_t).values
    exit_ = d.Close.reindex(entry_t + pd.Timedelta(minutes=m - 1)).values
    move = (exit_ - entry) * sig.values
    spread = cfg["spread"] * (0.01 if "JPY" in pair else 0.0001)
    pnl = np.where(move > spread, cfg["payout"] / 100, np.where(np.abs(move) < 1e-9, 0.0, -1.0))
    t = pd.DataFrame({"time": entry_t, "pnl": pnl})
    return t[~np.isnan(move)]

def stats(t):
    w, l = int((t.pnl > 0).sum()), int((t.pnl < 0).sum())
    n, p = w + l, w / (w + l) if w + l else 0
    z = 2.58  # 99% Wilson interval, strict because many setups are tried
    if n:
        mid = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    else:
        mid = half = 0
    eq = t.pnl.cumsum()
    run = longest = 0
    for v in t.pnl:
        run = run + 1 if v < 0 else 0 if v > 0 else run
        longest = max(longest, run)
    return {"Signals": len(t), "Wins": w, "Losses": l, "Draws": len(t) - n, "Win %": round(100 * p, 1),
            "CI low": round(100 * (mid - half), 1), "CI high": round(100 * (mid + half), 1),
            "EV": round(float(t.pnl.mean()), 3) if len(t) else 0.0,
            "Profit factor": round(float(t.pnl[t.pnl > 0].sum() / l), 2) if l else 0.0,
            "Max DD": round(float((eq.cummax().clip(lower=0) - eq).max()), 1) if len(t) else 0.0,
            "Max losses": longest}

def breakeven():
    return 100 / (1 + cfg["payout"] / 100)

@st.cache_data(ttl=900, show_spinner=False, max_entries=60)
def research(d, m, pair, settings):
    sig, _ = all_signals(d, m)
    tr = {s: trades(d, sig[s], m, pair) for s in STRATS}
    a, b = d.index[int(len(d) * 0.5)], d.index[int(len(d) * 0.7)]
    cut = lambda t, lo, hi: t[(t.time >= lo) & (t.time < hi - pd.Timedelta(minutes=m + cfg["delay"]))]
    start, end = d.index[0], d.index[-1] + pd.Timedelta("1h")
    rows, eligible = [], {}
    for s, t in tr.items():
        x, v, o = stats(cut(t, start, a)), stats(cut(t, a, b)), stats(cut(t, b, end))
        rows.append({"Strategy": s, "Train EV": x["EV"], "Valid EV": v["EV"], **{f"Test {k}": o[k] for k in o}})
        if x["EV"] > 0 and v["EV"] > 0 and x["Signals"] >= 50 and v["Signals"] >= 30:
            eligible[s] = v["EV"]
    best = max(eligible, key=eligible.get) if eligible else None  # test data is NOT used to choose
    edges = [d.index[int((len(d) - 1) * k / 6)] for k in range(7)]
    wf = []
    for k in range(2, 6):
        past = {s: cut(t, start, edges[k]) for s, t in tr.items()}
        ok = {s: t.pnl.mean() for s, t in past.items() if len(t) >= 50 and t.pnl.mean() > 0}
        if ok:
            wf.append(cut(tr[max(ok, key=ok.get)], edges[k], edges[k + 1]))
    wf = pd.concat(wf) if wf else pd.DataFrame({"time": [], "pnl": []})
    test = cut(tr[best], b, end) if best else wf.iloc[0:0]
    o, w = stats(test), stats(wf)
    approved = bool(best and o["Signals"] >= cfg["min_n"] and o["CI low"] > breakeven() and w["EV"] > 0)
    return dict(table=rows, best=best, test=test, o=o, w=w, approved=approved)

def settings_key():
    return tuple(cfg[k] for k in ("payout", "spread", "delay", "min_n"))

def db(sql, args=()):
    con = sqlite3.connect(DB, timeout=10)
    try:
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS t(pair TEXT, mins INT, strategy TEXT, direction INT, entry_time TEXT, "
                        "approved INT, spread REAL, payout REAL, stake REAL, result TEXT DEFAULT 'pending', entry REAL, exit REAL, "
                        "pnl REAL, UNIQUE(pair, mins, entry_time))")
            cur = con.execute(sql, args)
            return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description]) if cur.description else None
    finally:
        con.close()

def settle(pair, d):
    for r in db("SELECT rowid AS id, * FROM t WHERE pair=? AND result='pending'", (pair,)).itertuples():
        start = pd.Timestamp(r.entry_time)
        last = start + pd.Timedelta(minutes=r.mins - 1)
        if start in d.index and last in d.index:
            a, z = float(d.Open[start]), float(d.Close[last])
            move = (z - a) * r.direction
            res = "win" if move > r.spread else "draw" if abs(move) < 1e-9 else "loss"
            pnl = r.stake * (r.payout if res == "win" else 0 if res == "draw" else -1)
            db("UPDATE t SET result=?, entry=?, exit=?, pnl=? WHERE rowid=?", (res, a, z, float(pnl), r.id))
        elif len(d) and d.index[-1] > last + 5 * ONE:
            db("UPDATE t SET result='void', pnl=0 WHERE rowid=?", (r.id,))

def blocked():
    t = db("SELECT * FROM t ORDER BY entry_time")
    today = pd.Timestamp.now(tz=TZ).date()
    t = t[[pd.Timestamp(x).tz_convert(TZ).date() == today for x in t.entry_time]] if len(t) else t
    if len(t) and -t.pnl.sum() >= cfg["day_loss"]:
        return "Daily loss limit reached"
    last = [x for x in t.result if x in ("win", "loss")][-cfg["streak"]:]
    return "Consecutive loss limit reached" if len(last) == cfg["streak"] and set(last) == {"loss"} else ""

def live(pair, m):
    d = safe(recent, pair)
    now = pd.Timestamp.now(tz="UTC")
    if d is None or len(d) < 1500:
        return card("WAIT: not enough data. Retrying.")
    settle(pair, d)
    if now - d.index[-1] > pd.Timedelta("3min"):
        return card("WAIT: data is stale (market closed or feed delayed).")
    full = safe(history, pair)
    if full is None:
        return card("WAIT: history unavailable.")
    res = research(full, m, pair, settings_key())
    sig, regime = all_signals(d, m)
    close_t = sig.index[-1] + pd.Timedelta(minutes=m)
    entry_t = close_t + pd.Timedelta(minutes=cfg["delay"])
    name = res["best"] or "Combined +filters"
    way = int(sig[name].iloc[-1])
    word = {1: "UP", -1: "DOWN", 0: "WAIT"}[way]
    fresh = now.floor("1min") <= entry_t and now <= entry_t + pd.Timedelta("5s")
    stop = blocked()
    ok = res["approved"] and way and fresh and not stop
    why = stop or ("" if ok else "No proven edge for this pair and expiry" if not res["approved"]
                   else "No setup" if not way else "Too late to enter")
    if way and fresh and not stop and (ok or cfg["log_all"]):
        db("INSERT OR IGNORE INTO t(pair,mins,strategy,direction,entry_time,approved,spread,payout,stake) VALUES(?,?,?,?,?,?,?,?,?)",
           (pair, m, name, way, entry_t.isoformat(), int(ok), cfg["spread"] * (0.01 if "JPY" in pair else 0.0001),
            cfg["payout"] / 100, cfg["stake"]))
    color = {"UP": "#2ee59d", "DOWN": "#ff5c72"}.get(word if ok else "", "#e8c466")
    card(f"<b>{pair} | {m} min | {regime.iloc[-1]}</b><h1 style='color:{color}'>{word if ok else 'WAIT'}</h1>"
         f"{why}<br>Strategy: {name}<br>Candle closed {close_t.tz_convert(TZ):%H:%M}, entry {entry_t.tz_convert(TZ):%H:%M:%S} PKT")
    agree = int((sig[BASE].iloc[-1] == way).sum()) if way else 0
    st.caption(f"Raw setup: {word}. Agreement {agree}/8 (not a probability). Last price {d.Close.iloc[-1]:.5f}")
    if res["approved"]:
        o = res["o"]
        st.success(f"Out-of-sample: {o['Win %']}% (99% CI {o['CI low']}-{o['CI high']}%), {o['Signals']} signals")

def pick(label, options, key, default):
    st.session_state.setdefault(key, default)
    v = st.radio(label, options, index=options.index(st.session_state[key]), horizontal=True)
    if v != st.session_state[key]:
        st.session_state[key] = v
        st.rerun()
    return v

def csv_button(df, name):
    st.download_button("Export CSV", df.to_csv(index=False), name, "text/csv")

st.title("AHMED AI TRADER")
st.caption("Paper trading only. No signal is guaranteed.")
page = pick("Menu", ["Signal", "Research", "Best Pairs", "Paper", "Settings"], "page", "Signal")
if page in ("Signal", "Research"):
    pair = pick("Pair", PAIRS, "pair", "EUR/USD")
if page in ("Signal", "Research", "Best Pairs"):
    mins = pick("Expiry (minutes)", [1, 2, 3, 5], "mins", 5)

if page == "Signal":
    st.fragment(run_every=5)(live)(pair, mins)
elif page == "Research":
    up = st.file_uploader("Optional 1-minute CSV: time,open,high,low,close (UTC if no timezone)", type="csv")
    if st.button("Run backtest", type="primary"):
        try:
            if up:
                raw = pd.read_csv(up)
                raw.columns = [c.strip().title() for c in raw.columns]
                raw.index = pd.to_datetime(raw.pop("Time"), utc=True)
                d = clean(raw)
                if d.index.to_series().diff().median() != ONE:
                    raise ValueError("CSV must be 1-minute data")
            else:
                d = safe(history, pair)
            if d is None or len(d) < 3000:
                raise ValueError("Need at least 3000 one-minute candles")
            with st.spinner("Testing..."):
                res = research(d, mins, pair, settings_key())
            st.caption(f"{len(d):,} minutes, {d.index[0]:%d %b %Y} to {d.index[-1]:%d %b %Y}. Break-even {breakeven():.2f}%")
            (st.success if res["approved"] else st.warning)(
                f"Selected on train+validation: {res['best'] or 'none'}. {'APPROVED' if res['approved'] else 'REJECTED: no proven edge'}")
            st.subheader("Selected strategy, unseen test")
            st.dataframe([res["o"]], hide_index=True)
            st.subheader("Walk-forward")
            st.dataframe([res["w"]], hide_index=True)
            table = pd.DataFrame(res["table"]).sort_values(["Test CI low", "Test EV"], ascending=False)
            st.subheader("All strategies (comparison only, do not pick from test)")
            st.dataframe(table, hide_index=True)
            csv_button(table, "strategies.csv")
            t = res["test"]
            if len(t):
                st.line_chart(t.set_index("time").pnl.cumsum())
                h = t.time.dt.hour
                t = t.assign(session=np.select([h < 7, h < 12, h < 16, h < 21], ["Asia", "London", "Overlap", "New York"], "Late"))
                st.dataframe([{"Session": k, **stats(g)} for k, g in t.groupby("session")], hide_index=True)
        except Exception as e:
            st.error(f"Backtest could not run: {e}")
elif page == "Best Pairs":
    if st.button("Scan all pairs", type="primary"):
        rows, bar = [], st.progress(0.0)
        for k, p in enumerate(PAIRS):
            d = safe(history, p)
            if d is not None and len(d) >= 3000:
                r = research(d, mins, p, settings_key())
                rows.append({"Pair": p, "Approved": r["approved"], "Strategy": r["best"] or "none", **r["o"]})
            bar.progress((k + 1) / len(PAIRS))
        if rows:
            table = pd.DataFrame(rows).sort_values(["Approved", "CI low", "EV", "Max DD"], ascending=[False, False, False, True])
            st.dataframe(table, hide_index=True)
            csv_button(table, "pairs.csv")
        else:
            st.warning("No data from Yahoo. Try later.")
elif page == "Paper":
    if st.button("Update pending results"):
        for p in db("SELECT DISTINCT pair FROM t WHERE result='pending'").pair:
            d = safe(recent, p)
            if d is not None:
                settle(p, d)
    t = db("SELECT * FROM t ORDER BY entry_time")
    if t.empty:
        card("No paper trades yet.")
    else:
        done = t[t.result.isin(["win", "loss", "draw"])].copy()
        if len(done):
            done["group"] = np.where(done.approved == 1, "Approved", "Unapproved")
            st.dataframe([{"Group": k, **stats(g.assign(pnl=g.pnl / g.stake))} for k, g in done.groupby("group")], hide_index=True)
            fig = go.Figure(go.Scatter(y=(100 + done.pnl.cumsum()), mode="lines"))
            fig.update_layout(title="Equity (start 100)", height=280, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig)
            st.dataframe([{"Pair": k, **stats(g.assign(pnl=g.pnl / g.stake))} for k, g in done.groupby("pair")], hide_index=True)
        st.dataframe(t.iloc[::-1], hide_index=True)
        csv_button(t, "paper_trades.csv")
else:
    for key, label, lo, hi in [("payout", "Payout %", 50, 95), ("spread", "Spread / price difference (pips)", 0.0, 5.0),
                               ("delay", "Entry delay (minutes)", 1, 3), ("min_n", "Minimum test signals", 100, 1000),
                               ("stake", "Fixed stake (% of start balance)", 0.1, 2.0),
                               ("day_loss", "Daily loss limit (%)", 1.0, 10.0), ("streak", "Stop after losses in a row", 2, 6)]:
        cfg[key] = st.number_input(label, lo, hi, cfg[key])
    cfg["log_all"] = st.toggle("Also paper-log unapproved setups (for validation)", value=cfg["log_all"])
