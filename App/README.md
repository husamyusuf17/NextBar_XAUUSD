# NextBar: gold (XAUUSD) Streamlit app

The app gives the trained **GRU**'s confident call (BUY or SELL, otherwise WAIT) on live gold candles. It loads what the notebook saves in steps 10, 10b and 11:

| File | What it is | How the app uses it |
|---|---|---|
| `gru_model.keras` | the trained GRU (Keras) | **the signal**: `gru.predict()` gives the probability of BUY; beyond its confidence bar (set on 2024) it calls BUY or SELL, otherwise WAIT |
| `nextbar_model.pkl` | fitted K-Means + family statistics + settings (including the GRU's confidence bar) | K-Means shows which family the live shape belongs to (the sorting tool) |
| `models_record.csv` | confident calls of CNN, LSTM and GRU: 2024 (sets the bar), 2025 (test), 2026 (step 11) | the Track record tab |
| `kmeans_model.pkl`, `pattern_info.pkl`, `results_2025.csv` | older format | used only when the files above are missing |

The models are loaded once with `@st.cache_resource` in `app.py`.

Start: double-click `Start_NextBar.bat` in the project folder, or run `streamlit run app.py` here.
Update: run `NextBar_XAUUSD_Family.ipynb` again (all steps, including 11 for 2026); it overwrites these files and the app uses the new models.

Live prices: Yahoo Finance, gold futures (GC=F). Research project for General Assembly. Not financial advice.

## Timeframe
The app follows the timeframe of the trained models. To use 15, 5 or 3-minute candles, set `TIMEFRAME = "15min"`
(or `"5min"`, `"3min"`) in the notebook's step 1 and run it again. The app then downloads the matching Yahoo data
(1-hour data for 4-hour candles, enough for the last 120 days of signals; 5m or 15m data for those candles, the last 60 days; 1-minute data for 3-minute candles, the last 7 days) and adjusts every label.
Recent signals: the app lists the signals of the last 120 days (`SIGNAL_DAYS` in `nextbar_core.py`), or as many days as Yahoo gives for smaller candles.
