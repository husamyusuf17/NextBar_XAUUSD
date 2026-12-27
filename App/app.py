"""NextBar web app: the trained GRU's call on live gold (XAUUSD) 4-hour candles.
Run locally:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import nextbar_core as core

st.set_page_config(page_title="NextBar | XAUUSD", page_icon="📈", layout="wide")
GREEN, RED, GOLD, BLUE, GRAY = "#16A34A", "#DC2626", "#F59E0B", "#3B82F6", "#94A3B8"
H, N = core.HORIZON, core.SHAPE_LENGTH

st.markdown("""<style>
.block-container {padding-top:1.6rem; max-width:1250px;}
.card {background:#FFF; border:1px solid #E5E7EB; border-radius:14px; padding:14px 18px; margin-bottom:10px;}
.card h4 {margin:0; color:#64748B; font-size:12px; text-transform:uppercase; letter-spacing:1px;}
.card .big {font-size:26px; font-weight:700; color:#0F172A;}
.card .small {font-size:13px; color:#64748B;}
.signal {border-radius:18px; padding:24px 26px; border:1px solid #CBD5E1; background:#F8FAFC;}
.signal .word {font-size:68px; font-weight:900; line-height:1.1; color:#475569;}
.signal.buy {background:#F0FDF4; border-color:#86EFAC;} .signal.buy .word {color:#16A34A;}
.signal.sell {background:#FEF2F2; border-color:#FCA5A5;} .signal.sell .word {color:#DC2626;}
</style>""", unsafe_allow_html=True)


def card(title, big, small=""):
    return st.markdown(f"<div class='card'><h4>{title}</h4><div class='big'>{big}</div>"
                       f"<div class='small'>{small}</div></div>", unsafe_allow_html=True)


def pct(x):
    return "—" if x is None or pd.isna(x) else f"{x:.1%}"


def rec_text(r):
    return f"{pct(r['win_rate'])} of {int(r['trades'])} (random {pct(r['random'])})" if r else "—"


def style(fig, height, title):
    fig.update_layout(template="plotly_white", height=height, title=title, margin=dict(l=10, r=10, t=50, b=30),
                      legend=dict(orientation="h", y=-0.1))
    return fig


@st.cache_resource          # load the trained GRU once
def get_gru():
    return core.load_gru()


@st.cache_data(ttl=55)      # new Yahoo data at most once a minute
def get_candles():
    return core.get_candles()


st.markdown("## Next<span style='color:#D97706'>Bar</span> · gold (XAUUSD)", unsafe_allow_html=True)
st.caption(f"A GRU reads the shape of the last {N} four-hour candles and says BUY, SELL or WAIT for the next {H} candles "
           "(20 hours). Live data: Yahoo Finance.")


@st.fragment(run_every=60)  # the dashboard redraws itself every minute
def dashboard():
    try:
        bars = get_candles()
        prob, calls = core.gru_calls(bars, get_gru())
    except Exception as error:
        st.error(f"Could not read the candles: {error}")
        return
    trades = core.past_trades(bars, calls)
    signal, p, last = calls.iloc[-1], prob.iloc[-1], bars.iloc[-1]
    test25, fwd26 = core.record("GRU", "2025"), core.record("GRU", "2026")
    bar = core.GRU_LEVEL

    # ---- the signal and the market
    left, right = st.columns([1.6, 1])
    with left:
        if signal == "WAIT":
            why = f"Probability of BUY <b>{pct(p)}</b> is between {pct(0.5 - bar)} and {pct(0.5 + bar)}: not confident, so wait."
        else:
            why = (f"Probability of BUY <b>{pct(p)}</b> is beyond the bar ({pct(0.5 - bar)} / {pct(0.5 + bar)}), "
                   f"so <b>{signal}</b>. In the 2025 test the GRU's confident calls won <b>{rec_text(test25)}</b>.")
        st.markdown(f"<div class='signal {signal.lower()}'><b style='color:#64748B'>GRU SIGNAL · NEXT {H} CANDLES</b>"
                    f"<div class='word'>{signal}</div><div>{why}</div>"
                    f"<div class='small' style='margin-top:10px;color:#64748B'>Based on the candle of "
                    f"{bars.index[-1]:%d %b %H:%M} (UTC-5) · entry {last['close']:.2f}</div></div>", unsafe_allow_html=True)
        st.caption(f"The bar ({bar * 100:.1f} points from 50%) is where the GRU's most confident 20% of 2024 calls began.")
    with right:
        day = bars.tail(6)                                      # 6 four-hour candles = 24 hours
        change = last["close"] - bars["close"].iloc[-7]
        a, b = st.columns(2)
        with a:
            card("Last price", f"{last['close']:.2f}")
            card("24h range", f"{(day['high'].max() - day['low'].min()) / core.PIP:.0f} pips")
        with b:
            card("24h change", f"{change / core.PIP:+.0f} pips", f"{change / bars['close'].iloc[-7]:+.2%}")
            fam = core.family_of(bars)
            card("Shape family", "—" if fam is None else f"#{fam}", "K-Means (see The shape)")

    chart, shape, rec, how = st.tabs(["📊 Live chart", "🕯️ The shape", "🏆 Track record", "🧠 How it works"])

    # ---- live chart with the GRU's past trades
    with chart:
        view = bars.tail(120)
        x = view.index.strftime("%b %d %H:%M")
        fig = go.Figure(go.Candlestick(x=x, open=view["open"], high=view["high"], low=view["low"], close=view["close"],
                                       name="XAUUSD", increasing_line_color=GREEN, decreasing_line_color=RED))
        shown = trades[trades["time"].isin(view.index)]
        for side, symbol, price in (("BUY", "triangle-up", "low"), ("SELL", "triangle-down", "high")):
            t = shown[shown["side"] == side]
            fig.add_trace(go.Scatter(x=t["time"].dt.strftime("%b %d %H:%M"), y=view.loc[t["time"], price], mode="markers",
                                     name=side, marker=dict(symbol=symbol, size=12, line=dict(width=1, color="#0F172A"),
                                                            color=t["result"].map({"WIN": GREEN, "LOSS": RED, "OPEN": GOLD}).tolist())))
        fig.update_xaxes(type="category", nticks=10, rangeslider_visible=False)
        st.plotly_chart(style(fig, 480, "Last 120 candles · GRU trades (green = win, red = loss, gold = open)"), width="stretch")

        done = trades[trades["result"] != "OPEN"]
        st.markdown(f"#### GRU trades, last {core.SIGNAL_DAYS} days")
        c = st.columns(4)
        with c[0]:
            card("Trades", len(trades), f"BUY {(trades['side'] == 'BUY').sum()} · SELL {(trades['side'] == 'SELL').sum()}")
        for col, side in zip(c[1:3], ("BUY", "SELL")):
            wins = done.loc[done["side"] == side, "result"].eq("WIN")
            with col:
                card(f"{side} win rate", pct(wins.mean()) if len(wins) else "—", f"{wins.sum()} wins / {len(wins)} closed")
        with c[3]:
            card("Pips", f"{done['pips'].sum():+.0f}", "before spread and fees")
        st.dataframe(trades.iloc[::-1].round({"entry": 2, "pips": 0}), hide_index=True, width="stretch")
        st.caption(f"One trade at a time: a call opens a trade for {H} candles; calls while it is open are skipped.")

    # ---- the current shape and its K-Means family
    with shape:
        def candles(seq, title):
            seq = np.asarray(seq).reshape(N, 4)
            f = go.Figure(go.Candlestick(x=[f"Candle {k + 1}" for k in range(N)], open=seq[:, 0], high=seq[:, 1],
                                         low=seq[:, 2], close=seq[:, 3], increasing_line_color=GREEN,
                                         decreasing_line_color=RED, showlegend=False))
            f.update_xaxes(rangeslider_visible=False)
            return style(f, 320, title)

        now = core.shape_of(bars[["open", "high", "low", "close"]].values[-N:])
        a, b = st.columns(2)
        if now is not None:
            a.plotly_chart(candles(now, f"Now: the last {N} candles"), width="stretch")
        if fam is not None:
            b.plotly_chart(candles(core.KMEANS.cluster_centers_[fam], f"Its K-Means family #{fam} (average shape)"),
                           width="stretch")
        st.caption("Each shape starts at 0 and is measured in average candle sizes. K-Means sorts shapes into "
                   f"{core.KMEANS.n_clusters} families of look-alikes; it does not make the call.")

    # ---- track record of CNN, LSTM and GRU
    with rec:
        R = core.RECORD
        fig = go.Figure()
        for period, color in (("2024", "#CBD5E1"), ("2025", BLUE), ("2026", GOLD)):
            d = R[R["period"] == period]
            edge = (d["win_rate"] - d["random"]) * 100
            fig.add_trace(go.Bar(x=d["model"], y=edge, name=period, marker_color=color,
                                 text=[f"{e:+.1f}" for e in edge], textposition="outside"))
        fig.update_yaxes(title="win rate minus random (points)", zeroline=True, zerolinecolor=GRAY)
        st.plotly_chart(style(fig, 420, "Edge over a random trade (2024 sets the bar · 2025 test · 2026 forward)"),
                        width="stretch")
        table = R[["model", "period", "trades", "buy calls", "sell calls", "win_rate", "random"]].copy()
        table["beats random"] = np.where(table["win_rate"] > table["random"], "✅", "❌")
        st.dataframe(table.round(3), hide_index=True, width="stretch")
        st.caption("Random = how often a random trade on the same side won in that period. Above 0 = beats random.")

    # ---- how it works
    with how:
        st.markdown(f"""
1. **Data:** 17 years of gold 1-minute prices (2009–2025) turned into 4-hour candles.
2. **Shape:** every {N}-candle window starts at 0 and is measured in average candle sizes.
3. **K-Means:** sorts the 2009–2023 shapes into {core.KMEANS.n_clusters} families of look-alikes.
4. **Prediction:** CNN, LSTM and GRU learn from 2009–2023 whether gold is higher {H} candles later.
5. **Confidence bar:** each model only calls in its most confident 20% (set on 2024); otherwise WAIT.
6. **App:** the GRU, best of the three on 2025, gives its call on live candles.

**Honest limits:** GRU 2025 test {rec_text(test25)}; 2026 forward test {rec_text(fwd26)}.
Gold rose strongly in 2025, so a random BUY was already a high bar, and the models call almost only BUY.
Results ignore spread, fees and stop-losses. Not financial advice.""")


dashboard()
