# NextBar: predicting the next move of gold (XAUUSD)

**General Assembly Data Science Bootcamp · Capstone project · Husam Yusuf**

🔗 **Live app:** https://nextbar-xauusd.streamlit.app
📊 **Presentation:** [Slides/NextBar_Presentation.pdf](Slides/NextBar_Presentation.pdf) (also as [PowerPoint](Slides/NextBar_Presentation.pptx) and [HTML](Slides/NextBar_Presentation.html))
📓 **Notebook:** [NextBar_XAUUSD_Family.ipynb](NextBar_XAUUSD_Family.ipynb)

---

## Purpose

At the close of a 4-hour gold candle, will the price be **higher or lower 5 candles (20 hours) later**?

The direction of a single candle is close to a coin flip, so NextBar does not try to call every candle. It reads the
**shape of the last 6 candles** and only trades when a model is confident:

- **BUY** if it expects gold to be higher in 20 hours
- **SELL** if it expects gold to be lower
- **WAIT** otherwise (no trade)

## Data

| | |
|---|---|
| Source | [HistData.com](https://www.histdata.com/download-free-forex-data/?/metatrader/1-minute-bar-quotes/xauusd) one-minute XAUUSD quotes (MetaTrader format), 2009 to 2025 |
| Size | 5,880,521 one-minute prices → **26,837 four-hour candles** |
| Live data | Yahoo Finance gold futures (`GC=F`), used for the 2026 forward test and the app |

The raw files (about 300 MB) are not stored in this repository. See [Data/README.md](Data/README.md) to download them.

**Split by time, never shuffled:** learn on 2009–2023 · confirm and set the confidence bar on 2024 · final test on 2025 ·
forward test on 2026 with live data the models never saw.

## Method

1. **Shapes:** every 6-candle window becomes 24 numbers (open, high, low, close relative to the first open, divided by the
   average candle range), so a shape looks the same at $1,000 or $4,000 gold.
2. **K-Means (60 families):** sorts the shapes into families. A binomial test on 2009–2023 and a check on 2024 pick the best
   BUY family and the best SELL family. K-Means is the sorting tool, not the predictor.
3. **Prediction models (Keras):** a **CNN**, an **LSTM** and a **GRU** read the same shapes and give the probability that gold is
   higher in 20 hours. Each one only trades its **most confident 20%** of calls (the bar is set on 2024).

## Results (most confident calls)

| Model | 2025 test win rate | Trades | Random trade on the same side | 2026 forward test |
|---|---|---|---|---|
| **GRU** | **63.2%** | 239 | 59.0% | 49.6% (284 trades) |
| LSTM | 58.1% | 320 | 59.3% | 52.8% (371 trades) |
| CNN | 55.6% | 275 | 59.2% | 55.3% (333 trades) |

- All three models passed 52% on 2025, but gold rose strongly that year, so a random BUY already won about 59%.
  **Only the GRU beat a random trade**, which is why the app uses the GRU.
- The models call almost only BUY, because gold mostly rose in the training years.
- The 2026 forward test is a small, growing sample. A model has to keep being tested on new data before anyone trades it.
- Results ignore spread and trading costs. **This is a research project, not financial advice.**

## Repository structure

```
NextBar_XAUUSD/
├── NextBar_XAUUSD_Family.ipynb   # the full project: data, EDA, shapes, K-Means, CNN/LSTM/GRU, results
├── App/                          # the Streamlit app
│   ├── app.py                    #   web page (Streamlit)
│   ├── nextbar_core.py           #   engine: live data, shapes, GRU signal, track record
│   ├── requirements.txt
│   ├── .streamlit/config.toml    #   theme
│   ├── gru_model.keras           #   trained GRU (makes the signal)
│   ├── nextbar_model.pkl         #   trained K-Means + family statistics + settings
│   ├── models_record.csv         #   CNN/LSTM/GRU results for 2024, 2025 and 2026
│   └── ...                       #   older-format files the app can fall back to
├── Slides/                       # final presentation (PDF, PowerPoint, HTML)
├── Data/                         # put the HistData CSV files here (see Data/README.md)
└── Start_NextBar.bat             # Windows: double-click to install the packages and start the app
```

## How to use the app

**Online:** open https://nextbar-xauusd.streamlit.app. It downloads the latest gold candles from Yahoo Finance and refreshes every minute.

- The top card shows the **GRU signal** (BUY, SELL or WAIT) for the next 5 candles, its probability and its track record.
- **Live chart:** recent candles with the GRU's past trades of the last 120 days (one trade at a time).
- **The shape:** the current 6-candle shape next to the centre of its K-Means family.
- **Track record:** CNN, LSTM and GRU on 2024, 2025 and 2026, compared with a random trade.
- **How it works:** the steps behind the signal and its honest limits.

**On your computer** (Python 3.11 or 3.12):

```bash
git clone https://github.com/husamyusuf17/NextBar_XAUUSD.git
cd NextBar_XAUUSD/App
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. On Windows you can instead double-click `Start_NextBar.bat`.

## How to reproduce the models

1. Download the data into `Data/XAUUSD/` (see [Data/README.md](Data/README.md)).
2. Install the notebook packages: `pip install pandas numpy matplotlib scipy scikit-learn tensorflow keras joblib yfinance`
3. Open `NextBar_XAUUSD_Family.ipynb` from the repository root and run all cells. It saves the trained models into `App/`
   (and a spare copy into `Model/`), so the app uses them straight away. Seeds are fixed, so results should match closely.

## Tools

Python · pandas · NumPy · Matplotlib · SciPy · scikit-learn (K-Means) · Keras / TensorFlow (CNN, LSTM, GRU) ·
Streamlit · Plotly · yfinance
