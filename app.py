"""Single-file FX signal research dashboard. No broker orders."""
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title='Ahmed AI Trader', page_icon='📈', layout='wide')
TZ='Asia/Karachi'
PAIRS='AUD/CAD AUD/JPY AUD/USD CAD/JPY CHF/JPY EUR/AUD EUR/CAD EUR/CHF EUR/GBP EUR/JPY EUR/USD GBP/AUD GBP/CAD GBP/CHF GBP/JPY GBP/USD NZD/JPY NZD/USD USD/CAD USD/CHF USD/JPY'.split()
st.markdown('''<style>
.stApp {background:linear-gradient(155deg,#111e2b,#090f18 60%);color:#e8edf4}
.block-container {max-width:1050px;padding-top:2rem;padding-bottom:2rem}
.brand {text-align:center;color:#f4d27a;letter-spacing:4px;font-weight:800;font-size:clamp(22px,5vw,36px)}
.sub {text-align:center;color:#a9b6c8;font-size:12px;letter-spacing:2px;margin-bottom:20px}
.panel {background:#151e2b;border:1px solid #344052;border-radius:20px;padding:20px;margin:12px 0}
.hero {text-align:center;background:linear-gradient(145deg,#202b39,#111a25);border:1px solid #596071;border-radius:24px;padding:22px;margin:12px 0}
.signal {font-size:clamp(38px,9vw,72px);font-weight:850;line-height:1.3}
.muted {color:#aab7c8;font-size:13px} .gold {color:#f4d27a}
.stButton button {border-radius:12px;min-height:42px;font-weight:650;border-color:#354459}
.stButton button[kind="primary"] {background:#f4d27a;color:#111827;border-color:#f4d27a}
@media(max-width:600px){.block-container{padding-left:.8rem;padding-right:.8rem}.panel,.hero{padding:13px}}
</style>''',unsafe_allow_html=True)

def choose(key, options, default, n):
    if key not in st.session_state: st.session_state[key]=default
    cols=st.columns(n)
    for j,opt in enumerate(options):
        with cols[j%n]:
            if st.button(str(opt),key=f'{key}_btn_{opt}',type='primary' if st.session_state[key]==opt else 'secondary',use_container_width=True):
                st.session_state[key]=opt
                st.rerun()
    return st.session_state[key]

@st.cache_data(ttl=20,show_spinner=False,max_entries=30)
def fetch(pair):
    d=yf.Ticker(pair.replace('/','')+'=X').history(period='5d',interval='1m',auto_adjust=False,actions=False,timeout=15)
    if d is None or d.empty: raise ValueError('Yahoo returned no data; market closed or feed unavailable.')
    d=d[['Open','High','Low','Close']].apply(pd.to_numeric,errors='coerce').dropna()
    d.index=pd.to_datetime(d.index,utc=True)
    return d[~d.index.duplicated(keep='last')].sort_index()

def closed(d):
    return d[d.index+pd.Timedelta(minutes=1)<=pd.Timestamp.now(tz='UTC')]

def bars(d,m):
    g=d.resample(f'{m}min',origin='start_day')
    c=g.agg({'Open':'first','High':'max','Low':'min','Close':'last'})
    return c[g.Close.count()==m].dropna()

def indicators(c):
    x=c.Close
    fast=x.ewm(span=9,adjust=False,min_periods=9).mean()
    slow=x.ewm(span=21,adjust=False,min_periods=21).mean()
    delta=x.diff(); gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    rsi=(100-100/(1+gain/loss)).mask((loss==0)&(gain>0),100).mask((loss==0)&(gain==0),50)
    macd=x.ewm(span=12,adjust=False,min_periods=12).mean()-x.ewm(span=26,adjust=False,min_periods=26).mean()
    hist=macd-macd.ewm(span=9,adjust=False,min_periods=9).mean()
    return pd.DataFrame({'ema':np.sign(fast-slow),'rsi':rsi,'macd':np.sign(hist),'fast':fast,'slow':slow},index=c.index)

def signals(c,mode):
    i=indicators(c); x=c.Close
    trend=np.where((i.ema>0)&(i.macd>0)&(x>i.fast),1,np.where((i.ema<0)&(i.macd<0)&(x<i.fast),-1,0))
    if mode=='Trend': return pd.Series(trend,index=c.index),i
    if mode=='Reversal':
        mid=x.rolling(20).mean(); sd=x.rolling(20).std()
        s=np.where((i.rsi<30)&(x<mid-2*sd),1,np.where((i.rsi>70)&(x>mid+2*sd),-1,0))
    else:
        s=np.where(x>c.High.rolling(20).max().shift(1),1,np.where(x<c.Low.rolling(20).min().shift(1),-1,0))
    return pd.Series(s,index=c.index),i

def test(c,s,m,payout):
    # Next full candle open to close; skip gaps. No execution costs or broker quotes.
    nxt=c.shift(-1); valid=(s!=0)&(c.index.to_series().shift(-1)-c.index.to_series()==pd.Timedelta(minutes=m))
    move=(nxt.Close-nxt.Open)*s
    move=move[valid & move.notna()]
    w=int((move>0).sum()); l=int((move<0).sum()); draws=int((move==0).sum())
    pnl=pd.Series(np.where(move>0,payout/100,np.where(move<0,-1.,0.)),index=move.index)
    n=w+l
    return w,l,draws,pnl,(100*w/n if n else None)

def direction(c):
    """Closed-candle directional bias, not a probability or an order."""
    i=indicators(c); x=c.Close
    r=i.rsi.iloc[-1]; f=i.fast.iloc[-1]; slow=i.slow.iloc[-1]
    h=i.macd.iloc[-1]; last=x.iloc[-1]
    if not np.isfinite([r,f,slow,h,last]).all(): return 0,0,[]
    votes=[int(np.sign(f-slow)),int(np.sign(last-f)),int(np.sign(h)),int(np.sign(r-50))]
    score=sum(votes)
    return int(np.sign(score)), abs(score)*25, votes

st.markdown('<div class="brand">AHMED AI TRADER</div><div class="sub">FOREX SIGNAL TERMINAL · RESEARCH</div>',unsafe_allow_html=True)
page=choose('page',['Signal','Backtest','Scanner'], 'Signal',3)
st.markdown('**PAIR**')
pair=choose('pair',PAIRS,'EUR/USD',3)
st.markdown('**EXPIRY · MINUTES**')
m=choose('expiry',[1,2,3,5],1,4)
st.markdown('**STRATEGY**')
mode=choose('mode',['Trend','Reversal','Breakout'],'Trend',3)
payout=st.sidebar.number_input('Assumed payout (%)',min_value=50,max_value=95,value=80)
st.sidebar.caption('Break-even (excluding draws): %.2f%%'%(10000/(100+payout)))
st.sidebar.warning('No broker connection. Yahoo quotes may be delayed. No guaranteed profits.')

def display_signal():
    try:
        raw=fetch(pair); d=closed(raw); now=pd.Timestamp.now(tz='UTC')
        if d.empty: raise ValueError('No closed candles')
        age=(now-d.index[-1]-pd.Timedelta(minutes=1)).total_seconds()
        c=bars(d,m)
        if len(c)<40: raise ValueError(f'Only {len(c)} complete candles; need 40.')
        s,i=signals(c,mode); last=c.index[-1]+pd.Timedelta(minutes=m)
        stale=age>180 or (now-last).total_seconds()>m*60+180
        way=int(s.iloc[-1]); bias,strength,votes=direction(c)
        label={1:'UP',-1:'DOWN',0:'NEUTRAL'}[bias] if not stale else 'WAIT'
        setup={1:'UP',-1:'DOWN',0:'NONE'}[way]
        color={'UP':'#32dfab','DOWN':'#ff647c','WAIT':'#f4d27a','NEUTRAL':'#f4d27a'}[label]
        reason='Feed stale — no usable signal' if stale else ('Strategy setup present' if way else 'Directional bias only; no matching strategy setup')
        st.markdown(f'<div class="hero"><div class="muted">{pair} · {m} MIN · {mode}</div><div class="signal" style="color:{color}">{label}</div><div>{reason}</div><div class="muted">Closed candle {last.tz_convert(TZ):%H:%M:%S} PKT</div></div>',unsafe_allow_html=True)
        if not stale:
            st.progress(strength/100, text=f'Directional agreement: {strength}/100 (not win probability)')
            st.caption(f'Selected strategy setup: {setup}. Direction is not an entry instruction.')
        a,b,c3=st.columns(3); a.metric('Last closed 1m',f'{d.Close.iloc[-1]:.5f}'); b.metric('RSI',f'{i.rsi.iloc[-1]:.1f}'); c3.metric('Feed age',f'{age:.0f}s')
        if stale: st.warning('Price feed is stale. Market may be closed or Yahoo delayed.')
        else: st.caption('Yahoo spot data, not Quotex quotes. OTC prices are not supported. No broker execution.')
        view=c.tail(60)
        fig=go.Figure(go.Candlestick(x=view.index.tz_convert(TZ),open=view.Open,high=view.High,low=view.Low,close=view.Close))
        fig.update_layout(template='plotly_dark',height=300,margin=dict(l=0,r=0,t=10,b=0),xaxis_rangeslider_visible=False)
        st.plotly_chart(fig,use_container_width=True)
    except Exception as e: st.error(f'Data / signal error: {e}')

if page=='Signal':
    auto=st.toggle('Auto update every 20 seconds',value=True)
    if st.button('Refresh data',type='primary'): fetch.clear()
    st.fragment(run_every=20 if auto else None)(display_signal)()
elif page=='Backtest':
    st.caption('Next complete candle open → close, same expiry. Idealized prices; no spread, slippage or broker fills. In-sample descriptive results only.')
    if st.button('Run backtest',type='primary'):
        try:
            c=bars(closed(fetch(pair)),m)
            if len(c)<40: raise ValueError('Insufficient candles')
            s,_=signals(c,mode); w,l,d,p,rate=test(c,s,m,payout)
            a,b,k=st.columns(3); a.metric('Win rate',f'{rate:.1f}%' if rate is not None else '—'); b.metric('Decided',w+l); k.metric('Net units',f'{p.sum():.2f}')
            st.write(f'Wins: {w} · Losses: {l} · Draws: {d}')
            if len(p): st.line_chart(p.cumsum())
            st.warning('Short Yahoo history is not evidence of a durable edge. Validate on unseen broker data.')
        except Exception as e: st.error(str(e))
else:
    st.caption('Latest closed-candle setups only. Scan can take several minutes; quotes may be delayed.')
    if st.button('Scan pairs',type='primary'):
        rows=[]; progress=st.progress(0.)
        for j,pair2 in enumerate(PAIRS):
            try:
                d=closed(fetch(pair2)); c=bars(d,m)
                if len(c)<40: raise ValueError('Not enough candles')
                age=(pd.Timestamp.now(tz='UTC')-d.index[-1]-pd.Timedelta(minutes=1)).total_seconds()
                s,_=signals(c,mode); bias,strength,_=direction(c)
                rows.append({'Pair':pair2,'Direction':{1:'UP',-1:'DOWN',0:'NEUTRAL'}[bias] if age<=180 else 'STALE','Setup':{1:'UP',-1:'DOWN',0:'NONE'}[int(s.iloc[-1])] if age<=180 else 'STALE','Agreement':strength,'Price':float(d.Close.iloc[-1])})
            except Exception as e: rows.append({'Pair':pair2,'Setup':'NO DATA','Error':str(e)[:100]})
            progress.progress((j+1)/len(PAIRS))
        st.dataframe(pd.DataFrame(rows).sort_values('Agreement',ascending=False,na_position='last') if any('Agreement' in r for r in rows) else pd.DataFrame(rows),hide_index=True,use_container_width=True)
st.caption('No orders placed · Spot FX only · Directional agreement is not a win rate · Past results do not predict future returns.')
