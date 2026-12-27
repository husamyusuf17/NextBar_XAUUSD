"""
NextBar core: from gold (XAUUSD) candles to a BUY / SELL / WAIT answer.
The candle size (4h, 15min, 5min, 3min...) comes from the trained models.
The SIGNAL comes from the trained GRU (gru_model.keras): it reads the last 6 candles and gives the probability of BUY.
  BUY or SELL when that probability is beyond the GRU's confidence bar (set on 2024 in the notebook), otherwise WAIT.
K-Means (in nextbar_model.pkl, step 10b) is the sorting tool: it puts the live shape in its family, shown in the app.
models_record.csv (step 10 and step 11) holds the track record of CNN, LSTM and GRU: 2024 (sets the bar), 2025 (test), 2026.
Older saves without nextbar_model.pkl use kmeans_model.pkl + pattern_info.pkl.
The models themselves are loaded in app.py with st.cache_resource.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).parent

# ---------------------------------------------------------------- the trained model
MODEL_FILE = HERE / "nextbar_model.pkl"
MODEL = joblib.load(MODEL_FILE) if MODEL_FILE.exists() else None    # K-Means + best check + confidence
if MODEL is not None:
    INFO = {**MODEL["settings"], "chosen": MODEL["chosen"]}
else:                                                                # older saves: settings only, no confidence
    INFO = joblib.load(HERE / "pattern_info.pkl")


def load_models():
    """Load the trained K-Means (from the one model file when it exists) and the GRU."""
    from keras.models import load_model
    kmeans = MODEL["kmeans"] if MODEL is not None else joblib.load(HERE / "kmeans_model.pkl")
    gru = load_model(HERE / "gru_model.keras")
    return kmeans, gru


FOCUS = INFO.get("focus", "XAUUSD")
TIMEFRAME = INFO["timeframe"]
SHAPE_LENGTH = INFO["shape_length"]
HORIZON = INFO["horizon"]
CHOSEN = {int(k): v for k, v in INFO["chosen"].items()}   # {family: "BUY" or "SELL"}
GRU_LEVEL = INFO["gru_level"]                       # how far from 50% the GRU must be to trade

YAHOO_TICKER = "GC=F"                  # gold futures: Yahoo has no XAUUSD spot ticker
CLOCK_SHIFT = pd.Timedelta(hours=5)   # the training files use UTC-5, so Yahoo's UTC times are shifted the same way
PIP = 0.1                              # one pip on gold = $0.10

# ---------------------------------------------------------------- the timeframe, read from the trained models
CANDLE = pd.Timedelta(TIMEFRAME)                       # e.g. 4h, 15min, 5min, 3min
CANDLES_PER_DAY = max(1, round(pd.Timedelta("1D") / CANDLE))

# Yahoo intervals, biggest first: (Yahoo name, minutes, how many days Yahoo gives)
YAHOO_INTERVALS = [("1h", 60, 730), ("30m", 30, 60), ("15m", 15, 60), ("5m", 5, 60), ("2m", 2, 60), ("1m", 1, 7)]
_minutes = CANDLE.total_seconds() / 60
YAHOO_INTERVAL, _, YAHOO_LIMIT = next((name, m, d) for name, m, d in YAHOO_INTERVALS if _minutes % m == 0)

SIGNAL_DAYS = 120                                              # the app lists the signals of the last 120 days
WARM_UP_DAYS = 10                                              # a few extra days so the first shapes are complete
DATA_DAYS = min(YAHOO_LIMIT, SIGNAL_DAYS + WARM_UP_DAYS)      # what we download from Yahoo
SIGNAL_DAYS_SHOWN = min(SIGNAL_DAYS, YAHOO_LIMIT - WARM_UP_DAYS) if YAHOO_LIMIT > WARM_UP_DAYS else YAHOO_LIMIT


def duration(n_candles):
    """How long n candles last, in words: '20h', '1h 15min', '25 min'."""
    total = n_candles * CANDLE
    hours, minutes = int(total.total_seconds() // 3600), int(total.total_seconds() % 3600 // 60)
    if hours and minutes:
        return f"{hours}h {minutes}min"
    return f"{hours}h" if hours else f"{minutes} min"


def tf_label():
    """'4-hour', '15-minute', '5-minute', '3-minute'..."""
    m = int(_minutes)
    return f"{m // 60}-hour" if m % 60 == 0 else f"{m}-minute"


# ---------------------------------------------------------------- data
def candles_from_yahoo(days=None):
    """Gold candles from Yahoo Finance at the right interval, combined into finished TIMEFRAME candles."""
    import yfinance as yf
    days = days or DATA_DAYS                     # Yahoo keeps 1-hour data 730 days, 1-minute 7 days, the rest 60
    raw = yf.download(YAHOO_TICKER, period=f"{days}d", interval=YAHOO_INTERVAL, progress=False, auto_adjust=False)
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no data for gold (GC=F)")
    if isinstance(raw.columns, pd.MultiIndex):                  # newer yfinance versions return 2-level columns
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    raw.index = raw.index.tz_convert("UTC").tz_localize(None) - CLOCK_SHIFT
    bars = raw.resample(TIMEFRAME).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    now = pd.Timestamp.now(tz="UTC").tz_localize(None) - CLOCK_SHIFT
    return bars[bars.index + CANDLE <= now]                       # drop the candle that is still forming


# ---------------------------------------------------------------- shapes (same steps as the notebook)
def shape_of(seq):
    """seq: SHAPE_LENGTH rows x [open, high, low, close] -> one shape (start at 0, divided by the average range)."""
    seq = np.asarray(seq, dtype=float)
    avg_range = (seq[:, 1] - seq[:, 2]).mean()
    if avg_range <= 0:
        return None
    return ((seq - seq[0, 0]) / avg_range).ravel()


def families(bars, kmeans):
    """The trained K-Means puts every SHAPE_LENGTH-candle window in its family (kmeans.predict)."""
    values = bars[["open", "high", "low", "close"]].values
    out = pd.Series([None] * len(bars), index=bars.index, dtype="object")
    rows, where = [], []
    for i in range(SHAPE_LENGTH - 1, len(bars)):
        shape = shape_of(values[i - SHAPE_LENGTH + 1: i + 1])
        if shape is not None:
            rows.append(shape)
            where.append(i)
    if rows:
        out.iloc[where] = kmeans.predict(np.array(rows)).astype(int)
    return out


def gru_signal(bars, gru):
    """The trained GRU reads the last SHAPE_LENGTH candles and gives the probability that a BUY wins."""
    shape = shape_of(bars[["open", "high", "low", "close"]].values[-SHAPE_LENGTH:])
    if shape is None:
        return None
    X = shape.reshape(1, SHAPE_LENGTH, 4).clip(-10, 10)        # same input as in the notebook
    prob_buy = float(gru.predict(X, verbose=0)[0, 0])
    confident = abs(prob_buy - 0.5) >= GRU_LEVEL
    call = ("BUY" if prob_buy > 0.5 else "SELL") if confident else "WAIT"
    return {"prob_buy": prob_buy, "confident": confident, "call": call}


# ---------------------------------------------------------------- track record of the 3 prediction models (saved by the notebook)
MODEL_NAMES = ["CNN", "LSTM", "GRU"]


def _models_record():
    """One row per model and period: trades, BUY calls, SELL calls, win rate, random. 2024 sets the bar, 2025 is the test."""
    f = HERE / "models_record.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"period": str})
    old = pd.read_csv(HERE / "results_2025.csv")                        # older saves: the 2025 test only
    old = old[old["model"].str.split().str[0].isin(MODEL_NAMES)].copy()
    old["model"] = old["model"].str.split().str[0]
    old["period"] = "2025"
    return old


MODELS_RECORD = _models_record()


def model_record(model="GRU", period="2025"):
    """The confident calls of one model in one period, or None."""
    r = MODELS_RECORD[(MODELS_RECORD["model"] == model) & (MODELS_RECORD["period"].astype(str) == str(period))]
    return None if r.empty else r.iloc[0].to_dict()


def next_candle_close(last_candle):
    """When the candle that is forming now will close (UTC-5 clock)."""
    return last_candle + 2 * pd.Timedelta(TIMEFRAME)


def gru_calls(bars, gru):
    """The GRU's probability of BUY for every 6-candle window, and its call: BUY / SELL beyond the bar, else WAIT."""
    values = bars[["open", "high", "low", "close"]].values
    rows, where = [], []
    for i in range(SHAPE_LENGTH - 1, len(bars)):
        shape = shape_of(values[i - SHAPE_LENGTH + 1: i + 1])
        if shape is not None:
            rows.append(shape.reshape(SHAPE_LENGTH, 4).clip(-10, 10))
            where.append(i)
    prob = pd.Series(np.nan, index=bars.index)
    if rows:
        prob.iloc[where] = gru.predict(np.array(rows), verbose=0).ravel()
    call = pd.Series("WAIT", index=bars.index, dtype="object")
    confident = (prob - 0.5).abs() >= GRU_LEVEL
    call[confident & (prob > 0.5)] = "BUY"
    call[confident & (prob < 0.5)] = "SELL"
    return prob, call


def past_signals(bars, calls):
    """The GRU's past calls as TRADES: one trade at a time, each lasting HORIZON candles.
    A confident call while a trade is still open is the same move, so it is skipped (like the notebook's step 7)."""
    rows = []
    close = bars["close"].values
    busy_until = -1
    for i, (time, side) in enumerate(calls.items()):
        if side not in ("BUY", "SELL") or i < busy_until:
            continue
        busy_until = i + HORIZON
        if i + HORIZON < len(bars):
            move = close[i + HORIZON] - close[i]
            if side == "SELL":
                move = -move
            result = "WIN" if move > 0 else "LOSS"
            pips = move / PIP
        else:
            result, pips = "OPEN", np.nan
        rows.append({"time": time, "side": side, "entry": close[i], "result": result, "pips": pips})
    return pd.DataFrame(rows, columns=["time", "side", "entry", "result", "pips"])


# ---------------------------------------------------------------- confidence of the GRU's call
def confidence(prob_buy):
    """How far the GRU's probability is from 50%, compared with its confidence bar (both in percentage points)."""
    if prob_buy is None or np.isnan(prob_buy):
        return None
    distance = abs(prob_buy - 0.5)
    return {"prob_buy": float(prob_buy), "distance": float(distance), "bar": float(GRU_LEVEL),
            "times_bar": float(distance / GRU_LEVEL) if GRU_LEVEL > 0 else np.nan,
            "test_2025": model_record("GRU", "2025"), "forward_2026": model_record("GRU", "2026")}


def recent(history, last_candle, days=None):
    """Only the signals of the last SIGNAL_DAYS_SHOWN days (120 on 4-hour candles)."""
    days = days or SIGNAL_DAYS_SHOWN
    return history[history["time"] > last_candle - pd.Timedelta(days=days)].reset_index(drop=True)


def predict(bars, kmeans, gru):
    """The GRU makes the call; K-Means tells which family the shape belongs to (shown, not used for the call)."""
    if len(bars) < SHAPE_LENGTH:
        raise RuntimeError(f"Need at least {SHAPE_LENGTH} finished candles; got {len(bars)}.")
    fams = families(bars, kmeans)
    prob, calls = gru_calls(bars, gru)
    last_prob = prob.iloc[-1]
    return {
        "signal": calls.iloc[-1],
        "prob_buy": None if np.isnan(last_prob) else float(last_prob),
        "confidence": confidence(last_prob),
        "family": fams.iloc[-1],
        "last_candle": bars.index[-1],
        "history": recent(past_signals(bars, calls), bars.index[-1]),
        "calls": calls,
        "prob": prob,
        "families": fams,
        "bars": bars,
    }
