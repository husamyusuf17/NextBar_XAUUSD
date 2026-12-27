# Data

The notebook reads one-minute gold prices from HistData.com. The files are about 300 MB in total, so they are not stored in this repository.

## Download

1. Go to https://www.histdata.com/download-free-forex-data/?/metatrader/1-minute-bar-quotes/xauusd
2. Download every year from **2009 to 2025** (MetaTrader format, 1-minute bars).
3. Unzip each file and put the CSV files here, in a folder named `XAUUSD`:

```
Data/
└── XAUUSD/
    ├── DAT_MT_XAUUSD_M1_2009.csv
    ├── DAT_MT_XAUUSD_M1_2010.csv
    ├── ...
    └── DAT_MT_XAUUSD_M1_2025.csv
```

## Format

Each row is one minute: `date, time, open, high, low, close, volume` (no header).
HistData's clock is UTC-5 with no daylight saving. The notebook resamples the minutes into 4-hour candles.

The Streamlit app does not need these files: it uses live data from Yahoo Finance (`GC=F`).
