# NextBar app

A Streamlit app that gives the trained GRU's call (BUY, SELL or WAIT) on live gold (XAUUSD) 4-hour candles.

| File | What it is |
|---|---|
| `app.py` | the web page (Streamlit) |
| `nextbar_core.py` | the engine: downloads gold candles from Yahoo Finance (GC=F), builds the 6-candle shapes, asks the GRU, lists its past trades |
| `gru_model.keras` | the trained GRU; it makes the call |
| `nextbar_model.pkl` | the trained K-Means (shows the shape's family) and the settings, including the GRU's confidence bar |
| `models_record.csv` | CNN, LSTM and GRU results for 2024, 2025 and 2026 (the Track record tab) |

The three model files are saved by the notebook (steps 10 and 11). Run the notebook again to replace them.

Start: `pip install -r requirements.txt`, then `streamlit run app.py`
(or double-click `Start_NextBar.bat` in the project folder on Windows).

Research project for General Assembly. Not financial advice.
