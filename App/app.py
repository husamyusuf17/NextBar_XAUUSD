"""
NextBar web app: gold (XAUUSD), BUY, SELL or WAIT. The candle size comes from the trained models.
Run locally:   streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import nextbar_core as core

st.set_page_config(page_title="NextBar | XAUUSD", page_icon="📈", layout="wide")

GREEN, RED, GOLD, GRAY, BLUE = "#16A34A", "#DC2626", "#F59E0B", "#94A3B8", "#3B82F6"

# ---------------------------------------------------------------- style
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
[data-testid="stHeader"] {background: transparent;}
.nb-logo {font-size:30px; font-weight:800; letter-spacing:-0.5px; color:#0F172A;}
.nb-logo span {color:#D97706;}
.nb-sub {color:#64748B; font-size:14px; margin-top:-4px;}
.pill {display:inline-block; padding:4px 12px; border-radius:999px; font-size:12px; font-weight:600;
       background:#F1F5F9; color:#334155; border:1px solid #E2E8F0; margin-left:6px;}
.pill.live {color:#15803D; border-color:#BBF7D0; background:#F0FDF4;}
.card {background:#FFFFFF; border:1px solid #E5E7EB; border-radius:16px; padding:18px 20px; height:100%;
       box-shadow:0 1px 2px rgba(15,23,42,.04), 0 4px 14px rgba(15,23,42,.05);}
.card h4 {margin:0 0 4px 0; color:#64748B; font-size:12px; font-weight:600; letter-spacing:1px; text-transform:uppercase;}
.card .big {font-size:28px; font-weight:700; color:#0F172A; line-height:1.2;}
.card .small {font-size:13px; color:#64748B; margin-top:4px;}
.up {color:#16A34A !important;} .down {color:#DC2626 !important;}
.signal {border-radius:20px; padding:26px 28px; border:1px solid; box-shadow:0 6px 24px rgba(15,23,42,.07);}
.signal.buy {background:linear-gradient(135deg,#ECFDF5 0%,#FFFFFF 65%); border-color:#86EFAC;}
.signal.sell {background:linear-gradient(135deg,#FEF2F2 0%,#FFFFFF 65%); border-color:#FCA5A5;}
.signal.sell .word {color:#DC2626;}
.signal.wait {background:linear-gradient(135deg,#F1F5F9 0%,#FFFFFF 65%); border-color:#CBD5E1;}
.signal .label {font-size:13px; letter-spacing:2px; color:#64748B; font-weight:700;}
.signal .word {font-size:72px; font-weight:900; line-height:1; margin:6px 0 10px 0;}
.signal.buy .word {color:#16A34A;}
.signal.wait .word {color:#475569;}
.signal .why {color:#1E293B; font-size:15px; max-width:560px;}
.grid3 {display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-top:18px;}
.mini {background:#FFFFFF; border:1px solid #E5E7EB; border-radius:12px; padding:10px 12px;}
.mini b {display:block; color:#0F172A; font-size:16px;} .mini span {color:#64748B; font-size:12px;}
.step {background:#FFFFFF; border:1px solid #E5E7EB; border-radius:14px; padding:16px; height:100%;
       box-shadow:0 1px 2px rgba(15,23,42,.04);}
.step .n {width:30px; height:30px; border-radius:50%; background:#F59E0B; color:#FFFFFF; font-weight:800;
          display:flex; align-items:center; justify-content:center; margin-bottom:8px;}
.step b {color:#0F172A;} .step p {color:#64748B; font-size:14px; margin:4px 0 0 0;}
.badge {padding:2px 10px; border-radius:999px; font-size:12px; font-weight:700;}
.badge.WIN {background:#DCFCE7; color:#15803D;} .badge.LOSS {background:#FEE2E2; color:#B91C1C;}
.badge.BUY {background:#DCFCE7; color:#15803D;} .badge.SELL {background:#FEE2E2; color:#B91C1C;}
.badge.OPEN {background:#FEF3C7; color:#B45309;}
table.sig {width:100%; border-collapse:collapse; font-size:14px; background:#FFFFFF; border-radius:12px; overflow:hidden;}
table.sig th {color:#64748B; font-weight:600; text-align:left; padding:10px; background:#F8FAFC; border-bottom:1px solid #E5E7EB;}
table.sig td {color:#0F172A; padding:10px; border-bottom:1px solid #F1F5F9;}
.foot {color:#94A3B8; font-size:12px; text-align:center; margin-top:28px;}
div[data-baseweb="tab-list"] {gap:6px;}
button[data-baseweb="tab"] {background:#FFFFFF; border:1px solid #E5E7EB; border-bottom:none; border-radius:10px 10px 0 0; padding:8px 16px;}
</style>
""", unsafe_allow_html=True)


def card(title, big, small="", cls=""):
    return f"<div class='card'><h4>{title}</h4><div class='big {cls}'>{big}</div><div class='small'>{small}</div></div>"


def dark(fig, height=420, title=None):
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=50 if title else 10, b=40),
                      title=title, font=dict(color="#334155"),
                      legend=dict(orientation="h", yanchor="top", y=-0.08, x=0))
    fig.update_xaxes(gridcolor="#EEF2F7")
    fig.update_yaxes(gridcolor="#EEF2F7")
    return fig


@st.cache_data(ttl=55)                       # new Yahoo data at most once a minute
def get_yahoo():
    return core.candles_from_yahoo()


@st.cache_resource                           # load the trained models once and keep them in memory
def get_models():
    return core.load_models()                # joblib.load("kmeans_model.pkl"), load_model("gru_model.keras")


# ---------------------------------------------------------------- header
left, right = st.columns([3, 1])
with left:
    st.markdown("<div class='nb-logo'>Next<span>Bar</span></div>"
                f"<div class='nb-sub'>GRU on 6-candle shapes · XAUUSD (gold) · {core.tf_label()} candles · "
                f"BUY, SELL or WAIT for the next {core.HORIZON} candles</div>", unsafe_allow_html=True)
with right:
    st.markdown("<div style='text-align:right; margin-top:10px'><span class='pill live'>● LIVE · Yahoo Finance</span>"
                f"<span class='pill'>XAUUSD · {core.TIMEFRAME}</span></div>", unsafe_allow_html=True)
    if st.button("↻ Refresh data", width="stretch"):
        get_yahoo.clear()

H = core.HORIZON
LENGTH = core.duration(H)                    # e.g. 20h on 4-hour candles, 25 min on 5-minute candles


def pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"


def rec_text(r):
    """'63.2% of 239 (random 59.2%)' for one model record."""
    if not r or not r.get("trades"):
        return "—"
    return f"{pct(r['win_rate'])} of {int(r['trades'])} (random {pct(r.get('random'))})"


@st.fragment(run_every=60)                     # the dashboard redraws itself every minute
def dashboard():
    st.markdown(f"<div style='text-align:right; color:#64748B; font-size:12px'>Auto-refresh every minute · "
                f"updated {pd.Timestamp.now():%H:%M:%S}</div>", unsafe_allow_html=True)
    try:
        with st.spinner("Reading the latest gold candles..."):
            kmeans, gru = get_models()
            result = core.predict(get_yahoo(), kmeans, gru)
    except Exception as error:
        st.error(f"Could not read the candles: {error}")
        return

    bars = result["bars"]
    hist = result["history"]
    last = bars.iloc[-1]
    signal = result["signal"]
    conf = result["confidence"]
    bar_pts = core.GRU_LEVEL * 100
    test25 = core.model_record("GRU", "2025")
    fwd26 = core.model_record("GRU", "2026")

    # ---------------------------------------------------------------- hero: signal + market
    st.write("")
    hero, market = st.columns([1.6, 1])
    with hero:
        closes_at = core.next_candle_close(result["last_candle"])
        p_buy = pct(conf["prob_buy"]) if conf else "—"
        if conf is None:
            why = "Not enough clean candles to read a shape. Wait."
        elif signal == "WAIT":
            why = (f"The GRU reads the last {core.SHAPE_LENGTH} candles: probability of BUY <b>{p_buy}</b>. "
                   f"That is inside its WAIT zone (50% ± {bar_pts:.1f} points), so it is not confident. Wait.")
        else:
            why = (f"The GRU reads the last {core.SHAPE_LENGTH} candles: probability of BUY <b>{p_buy}</b>, "
                   f"beyond its confidence bar (50% ± {bar_pts:.1f} points), so <b>{signal}</b>. "
                   f"In the 2025 test its confident calls won <b>{rec_text(test25)}</b>.")
        entry = f"{last['close']:.2f}" if signal != "WAIT" else "—"
        conf_html = ""
        if conf is not None:
            conf_html = f"""
          <div class='grid3'>
            <div class='mini'><span>GRU: probability of BUY</span><b>{p_buy}</b></div>
            <div class='mini'><span>Distance from 50%</span><b>{conf['distance'] * 100:.1f} pts (bar {bar_pts:.1f})</b></div>
            <div class='mini'><span>2025 test, confident calls</span><b>{pct(test25['win_rate']) if test25 else '—'}</b></div>
            <div class='mini'><span>2026 so far</span><b>{pct(fwd26['win_rate']) if fwd26 else '—'}</b></div>
          </div>"""
        st.markdown(f"""
        <div class='signal {signal.lower()}'>
          <div class='label'>GRU SIGNAL FOR THE NEXT {H} CANDLES</div>
          <div class='word'>{signal}</div>
          <div class='why'>{why}</div>
          <div class='grid3'>
            <div class='mini'><span>Based on candle</span><b>{result['last_candle']:%d %b %H:%M}</b></div>
            <div class='mini'><span>Entry price</span><b>{entry}</b></div>
            <div class='mini'><span>Trade length</span><b>{H} candles ({LENGTH})</b></div>
            <div class='mini'><span>Next candle closes</span><b>{closes_at:%H:%M}</b></div>
          </div>{conf_html}
        </div>""", unsafe_allow_html=True)
        st.caption(f"The GRU only calls BUY or SELL when its probability is at least {bar_pts:.1f} points away from 50%: "
                   "the bar where its most confident 20% of 2024 calls began. Everything closer to 50% is WAIT.")

    with market:
        day = core.CANDLES_PER_DAY
        prev = bars["close"].iloc[-(day + 1)] if len(bars) > day else bars["close"].iloc[0]
        change = last["close"] - prev
        day_hi, day_lo = bars["high"].tail(day).max(), bars["low"].tail(day).min()
        m1, m2 = st.columns(2)
        m1.markdown(card("Last price", f"{last['close']:.2f}", f"candle of {result['last_candle']:%H:%M}"), unsafe_allow_html=True)
        m2.markdown(card("24h change", f"{change / core.PIP:+.0f} pips", f"{change / prev:+.2%}",
                         "up" if change >= 0 else "down"), unsafe_allow_html=True)
        st.write("")
        m3, m4 = st.columns(2)
        m3.markdown(card("24h range", f"{(day_hi - day_lo) / core.PIP:.0f} pips", f"{day_lo:.2f} – {day_hi:.2f}"),
                    unsafe_allow_html=True)
        fam = result["family"]
        m4.markdown(card("Shape family", "—" if fam is None or pd.isna(fam) else f"#{int(fam)}",
                         f"K-Means sorts the last {core.SHAPE_LENGTH} candles (the shape tab)"), unsafe_allow_html=True)

    # ---------------------------------------------------------------- tabs
    st.write("")
    tab_chart, tab_shape, tab_record, tab_how = st.tabs(
        ["📊  Live chart", "🕯️  The shape", "🏆  Track record", "🧠  How it works"])

    # ----- live chart
    with tab_chart:
        view = bars.tail(120)
        labels = view.index.strftime("%b %d %H:%M")
        fig = go.Figure(go.Candlestick(x=labels, open=view["open"], high=view["high"], low=view["low"], close=view["close"],
                                       name="XAUUSD", increasing=dict(line=dict(color=GREEN), fillcolor=GREEN),
                                       decreasing=dict(line=dict(color=RED), fillcolor=RED)))
        ema = bars["close"].ewm(span=20).mean().loc[view.index]
        fig.add_trace(go.Scatter(x=labels, y=ema, line=dict(color=GOLD, width=1.5), name="EMA 20"))
        gap_size = float((view["high"] - view["low"]).mean()) * 0.4     # marker distance from the candle
        hits = hist[hist["time"].isin(view.index)]
        result_color = {"WIN": GREEN, "LOSS": RED, "OPEN": GOLD}
        for side, symbol, place, gap in (("BUY", "triangle-up", "low", -gap_size), ("SELL", "triangle-down", "high", gap_size)):
            for res, color in result_color.items():
                h = hits[(hits["side"] == side) & (hits["result"] == res)]
                if len(h):
                    fig.add_trace(go.Scatter(x=h["time"].dt.strftime("%b %d %H:%M"), y=view.loc[h["time"], place] + gap,
                                             mode="markers", marker=dict(symbol=symbol, size=12, color=color,
                                                                         line=dict(width=1, color="#0F172A")),
                                             name=f"{side} ({res.lower()})"))
        fig.add_vrect(x0=labels[-core.SHAPE_LENGTH], x1=labels[-1], fillcolor=BLUE, opacity=0.12, line_width=0,
                      annotation_text=f"last {core.SHAPE_LENGTH} candles", annotation_position="top left")
        fig.add_hline(y=last["close"], line=dict(color=GRAY, dash="dot", width=1))
        fig.update_xaxes(type="category", nticks=10, rangeslider_visible=False)
        st.plotly_chart(dark(fig, 520, f"XAUUSD · last 120 {core.tf_label()} candles (▲ GRU BUY, ▼ GRU SELL)"), width="stretch")

        st.markdown(f"#### Recent GRU signals (last {core.SIGNAL_DAYS_SHOWN} days)")
        done = hist[hist["result"] != "OPEN"]
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(card("Trades", f"{len(hist)}", f"BUY {int((hist['side'] == 'BUY').sum())} · SELL {int((hist['side'] == 'SELL').sum())}"),
                    unsafe_allow_html=True)
        for col, side in ((c2, "BUY"), (c3, "SELL")):
            d = done[done["side"] == side]
            col.markdown(card(f"{side} win rate", f"{d['result'].eq('WIN').mean():.0%}" if len(d) else "—",
                              f"{d['result'].eq('WIN').sum()} wins / {len(d)} closed"), unsafe_allow_html=True)
        c4.markdown(card("Recent pips", f"{done['pips'].sum():+.0f}" if len(done) else "—", "every trade, before spread and fees",
                         "up" if len(done) and done["pips"].sum() >= 0 else "down"), unsafe_allow_html=True)
        st.write("")
        if len(hist):
            show = hist.iloc[::-1].head(40)
            rows = "".join(
                f"<tr><td>{r.time:%a %d %b %H:%M}</td><td><span class='badge {r.side}'>{r.side}</span></td><td>{r.entry:.2f}</td>"
                f"<td><span class='badge {r.result}'>{r.result}</span></td>"
                f"<td class='{'up' if (r.pips or 0) >= 0 else 'down'}'>{'' if np.isnan(r.pips) else f'{r.pips:+.0f}'}</td></tr>"
                for r in show.itertuples())
            st.markdown(f"<table class='sig'><tr><th>Candle</th><th>Signal</th><th>Entry</th><th>Result</th>"
                        f"<th>Pips</th></tr>{rows}</table>", unsafe_allow_html=True)
            if len(hist) > len(show):
                st.caption(f"Showing the newest {len(show)} of {len(hist)} trades; the cards above count all of them.")
        else:
            st.info(f"The GRU made no confident call in the last {core.SIGNAL_DAYS_SHOWN} days.")
        st.caption(f"One trade at a time: a confident call opens a trade for {H} candles ({LENGTH}); calls while it is open are the same "
                   "move and are skipped. Pips are measured in the trade's direction (a SELL gains when the price falls). "
                   "The Track record tab counts every confident call, as in the notebook's test.")

    # ----- the shape (K-Means is the sorting tool)
    with tab_shape:
        def shape_fig(values, title, color_up=GREEN, color_down=RED):
            seq = np.asarray(values).reshape(core.SHAPE_LENGTH, 4)
            x = [f"Candle {k + 1}" for k in range(core.SHAPE_LENGTH)]
            f = go.Figure(go.Candlestick(x=x, open=seq[:, 0], high=seq[:, 1], low=seq[:, 2], close=seq[:, 3],
                                         increasing=dict(line=dict(color=color_up), fillcolor=color_up),
                                         decreasing=dict(line=dict(color=color_down), fillcolor=color_down), showlegend=False))
            f.update_xaxes(rangeslider_visible=False)
            f.update_yaxes(title="size in average candles")
            return dark(f, 330, title)

        now_shape = core.shape_of(bars[["open", "high", "low", "close"]].values[-core.SHAPE_LENGTH:])
        fam = result["family"]
        cols = st.columns(2)
        if now_shape is not None:
            cols[0].plotly_chart(shape_fig(now_shape, f"Now: the last {core.SHAPE_LENGTH} candles", BLUE, GRAY), width="stretch")
        if fam is not None and not pd.isna(fam):
            cols[1].plotly_chart(shape_fig(kmeans.cluster_centers_[int(fam)], f"Its K-Means family #{int(fam)} (the average shape)"),
                                 width="stretch")
        st.markdown(f"""<div class='card'><h4>What the GRU reads</h4>
            <div class='small' style='font-size:14px; color:#1E293B; line-height:1.6'>The last {core.SHAPE_LENGTH} candles are turned into a
            shape: they start at 0 and are measured in average candle sizes, so calm and wild markets look alike. The GRU reads this
            shape and gives the probability of BUY. K-Means is the sorting tool: it puts the shape in the nearest of its
            {kmeans.n_clusters} families of look-alike shapes, so you can see which kind of shape it is. It does not make the call.</div></div>""",
            unsafe_allow_html=True)

    # ----- track record: CNN, LSTM and GRU only
    with tab_record:
        R = core.MODELS_RECORD.copy()
        R["period"] = R["period"].astype(str)
        R = R.assign(_m=R["model"].map({m: k for k, m in enumerate(core.MODEL_NAMES)})).sort_values(["_m", "period"]).drop(columns="_m")
        g25, g26 = test25 or {}, fwd26 or {}
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(card("GRU · 2025 test", pct(g25.get("win_rate")), f"{int(g25.get('trades', 0))} confident calls, never used to learn"),
                    unsafe_allow_html=True)
        edge = (g25["win_rate"] - g25["random"]) * 100 if g25.get("random") is not None and not pd.isna(g25.get("random")) else np.nan
        k2.markdown(card("GRU edge vs random", "—" if np.isnan(edge) else f"{edge:+.1f} pts", f"random {pct(g25.get('random'))}",
                         "up" if not np.isnan(edge) and edge >= 0 else "down"), unsafe_allow_html=True)
        k3.markdown(card("GRU · 2026 forward", pct(g26.get("win_rate")),
                         f"{int(g26.get('trades', 0))} calls · random {pct(g26.get('random'))}" if g26 else "run the notebook's step 11"),
                    unsafe_allow_html=True)
        r25 = R[R["period"] == "2025"]
        beat = int((r25["win_rate"] > r25["random"]).sum()) if "random" in r25 else 0
        k4.markdown(card("Models above random, 2025", f"{beat} / {len(r25)}", "CNN, LSTM, GRU"), unsafe_allow_html=True)

        st.write("")
        periods = [p for p in ["2024", "2025", "2026"] if (R["period"] == p).any()]
        names = {"2024": "2024 (sets the bar)", "2025": "2025 test", "2026": "2026 forward"}
        colors = {"2024": "#CBD5E1", "2025": BLUE, "2026": GOLD}
        fig = go.Figure()
        for p in periods:
            d = R[R["period"] == p].set_index("model").reindex(core.MODEL_NAMES)
            fig.add_trace(go.Bar(x=core.MODEL_NAMES, y=d["win_rate"] * 100, name=names[p], marker_color=colors[p],
                                 text=[pct(v) for v in d["win_rate"]], textposition="outside"))
            if "random" in d:
                fig.add_trace(go.Scatter(x=core.MODEL_NAMES, y=d["random"] * 100, mode="markers", name=f"random · {p}",
                                         marker=dict(symbol="line-ew-open", size=26, color=colors[p] if p != "2024" else GRAY,
                                                     line=dict(width=3))))
        fig.add_hline(y=52, line=dict(color=GOLD, dash="dash"), annotation_text="52%")
        fig.update_layout(barmode="group")
        fig.update_yaxes(range=[30, 80], title="win rate % of confident calls")
        st.plotly_chart(dark(fig, 420, "CNN, LSTM and GRU: confident calls vs a random trade"), width="stretch")

        table = pd.DataFrame({
            "Model": R["model"], "Period": R["period"].map(names).fillna(R["period"]),
            "Confident calls": R["trades"].astype(int),
            "BUY / SELL calls": [f"{int(b)} / {int(s)}" if "buy calls" in R else "—"
                                 for b, s in zip(R.get("buy calls", R["trades"]), R.get("sell calls", R["trades"] * 0))],
            "Win rate": [pct(v) for v in R["win_rate"]],
            "Random": [pct(v) for v in R["random"]] if "random" in R else "—",
            "Beats random": ["✅" if w > r else "❌" for w, r in zip(R["win_rate"], R["random"])] if "random" in R else "—",
        })
        st.dataframe(table, hide_index=True, width="stretch", height=36 * (len(table) + 1) + 4)
        st.caption("Each model calls BUY or SELL only when its probability is far enough from 50% (its most confident 20% of 2024 calls "
                   "set the bar). Random = how often a random trade on the same side won in that period. 2024 set the bar, so 2025 "
                   "and 2026 are the fair tests.")

    # ----- how it works
    with tab_how:
        steps = [
            ("Collect", f"17 years of gold 1-minute prices (2009–2025), turned into {core.tf_label()} candles."),
            ("Shape", f"Every {core.SHAPE_LENGTH}-candle sequence becomes a shape: it starts at 0 and is measured in average candle sizes."),
            ("Sort (K-Means tool)", f"K-Means sorts the 2009–2023 shapes into {kmeans.n_clusters} families of look-alike sequences."),
            ("Predict (3 models)", "CNN, LSTM and GRU learn from the same shapes (2009–2023) whether a BUY or a SELL wins 5 candles later."),
            ("Confidence bar", "Each model calls only when its probability is as far from 50% as its most confident 20% of 2024 calls."),
            ("Live app", f"The app loads the trained GRU, the best of the three on 2025, and gives its confident call on live candles: "
                         f"BUY, SELL or WAIT for {H} candles."),
        ]
        cols = st.columns(3)
        for k, (name, text) in enumerate(steps):
            with cols[k % 3]:
                st.markdown(f"<div class='step'><div class='n'>{k + 1}</div><b>{name}</b><p>{text}</p></div>",
                            unsafe_allow_html=True)
                st.write("")
        st.markdown(card("Honest limits", f"GRU 2025 test: {rec_text(test25)}",
                         "Gold rose strongly in 2025 and the models almost only say BUY, so a random BUY was already a high bar · "
                         + (f"2026 forward test: {rec_text(fwd26)} · " if fwd26 else "")
                         + "results ignore spread, fees and stop-losses · neural networks change a little with every training run."),
                    unsafe_allow_html=True)


dashboard()

st.markdown("<div class='foot'>NextBar · General Assembly Data Science capstone · Data: HistData (training), "
            "Yahoo Finance (live) · Not financial advice</div>", unsafe_allow_html=True)
