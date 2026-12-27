"""NextBar engine: live gold candles -> the trained GRU's call (BUY, SELL or WAIT).

Files saved by the notebook (step 10):
  gru_model.keras    the trained GRU, which makes the call
  nextbar_model.pkl  the trained K-Means (sorts shapes into families) and the settings
  models_record.csv  CNN, LSTM and GRU results for 2024, 2025 and 2026
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
MODEL = joblib.load(HERE / "nextbar_model.pkl")
KMEANS = MODEL["kmeans"]
SHAPE_LENGTH = MODEL["settings"]["shape_length"]   # 6 candles
HORIZON = MODEL["settings"]["horizon"]             # trade for 5 candles
GRU_LEVEL = MODEL["settings"]["gru_level"]         # how far from 50% the GRU must be to trade
RECORD = pd.read_csv(HERE / "models_record.csv", dtype={"period": str})

PIP = 0.1            # one pip on gold = $0.10
SIGNAL_DAYS = 120    # the app shows the trades of the last 120 days


def load_gru():
    from keras.models import load_model
    return load_model(HERE / "gru_model.keras")


def get_candles(days=SIGNAL_DAYS + 10):
    """Finished 4-hour gold candles from Yahoo Finance (gold futures, GC=F), on the training files' clock (UTC-5)."""
    import yfinance as yf
    raw = yf.download("GC=F", period=f"{days}d", interval="1h", progress=False, auto_adjust=False, multi_level_index=False)
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no data for gold (GC=F)")
    raw.index = raw.index.tz_convert("UTC").tz_localize(None) - pd.Timedelta(hours=5)
    bars = raw.rename(columns=str.lower).resample("4h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    now = pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(hours=5)
    return bars[bars.index + pd.Timedelta("4h") <= now]          # drop the candle that is still forming


def shape_of(seq):
    """6 candles x [open, high, low, close] -> start at 0, measured in average candle ranges (as in the notebook)."""
    seq = np.asarray(seq, dtype=float)
    avg_range = (seq[:, 1] - seq[:, 2]).mean()
    return (seq - seq[0, 0]) / avg_range if avg_range > 0 else None


def gru_calls(bars, gru):
    """The GRU's probability of BUY for every 6-candle window, and its call: BUY / SELL beyond the bar, else WAIT."""
    values = bars[["open", "high", "low", "close"]].values
    windows = {i: shape_of(values[i - SHAPE_LENGTH + 1: i + 1]) for i in range(SHAPE_LENGTH - 1, len(bars))}
    windows = {i: s for i, s in windows.items() if s is not None}
    prob = pd.Series(np.nan, index=bars.index)
    prob.iloc[list(windows)] = gru.predict(np.clip(list(windows.values()), -10, 10), verbose=0).ravel()
    call = np.where(prob - 0.5 >= GRU_LEVEL, "BUY", np.where(0.5 - prob >= GRU_LEVEL, "SELL", "WAIT"))
    return prob, pd.Series(call, index=bars.index)


def past_trades(bars, calls):
    """One trade at a time: a call opens a trade for HORIZON candles; calls while it is open are skipped."""
    close, rows, busy_until = bars["close"].values, [], -1
    for i, side in enumerate(calls):
        if side == "WAIT" or i < busy_until:
            continue
        busy_until = i + HORIZON
        if i + HORIZON < len(bars):
            pips = (close[i + HORIZON] - close[i]) * (1 if side == "BUY" else -1) / PIP
            result = "WIN" if pips > 0 else "LOSS"
        else:
            pips, result = np.nan, "OPEN"
        rows.append({"time": bars.index[i], "side": side, "entry": close[i], "result": result, "pips": pips})
    trades = pd.DataFrame(rows, columns=["time", "side", "entry", "result", "pips"])
    return trades[trades["time"] > bars.index[-1] - pd.Timedelta(days=SIGNAL_DAYS)].reset_index(drop=True)


def family_of(bars):
    """The K-Means family of the last 6 candles (shown in the app; it does not make the call)."""
    shape = shape_of(bars[["open", "high", "low", "close"]].values[-SHAPE_LENGTH:])
    return None if shape is None else int(KMEANS.predict(shape.reshape(1, -1))[0])


def record(model, period):
    """The confident calls of one model in one period, as a dict (or {} if missing)."""
    r = RECORD[(RECORD["model"] == model) & (RECORD["period"] == period)]
    return {} if r.empty else r.iloc[0].to_dict()
