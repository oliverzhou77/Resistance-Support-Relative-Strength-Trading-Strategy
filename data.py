"""Load daily OHLC data into a DataFrame with columns open, high, low, close."""

import pandas as pd

COLUMNS = ["open", "high", "low", "close"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize columns, sort by date and drop bad rows."""
    df = df.rename(columns=str.lower)
    # Keep volume when the source has it; only the volume-filter variant uses it.
    keep = COLUMNS + (["volume"] if "volume" in df.columns else [])
    df = df[keep].astype(float)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    # Drop days with missing prices or a zero range from a bad print.
    df = df.dropna()
    df = df[(df["high"] >= df["low"]) & (df[COLUMNS] > 0).all(axis=1)]
    return df


def load_yahoo(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download daily bars from Yahoo Finance (dividend-adjusted for ETFs)."""
    import yfinance as yf

    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError(f"No data returned for {ticker}")
    # Newer yfinance versions return (field, ticker) MultiIndex columns.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return _clean(raw)


def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV with a date column and open/high/low/close (e.g. a Wind export)."""
    raw = pd.read_csv(path, index_col=0, parse_dates=True)
    return _clean(raw)


def load_wind(code: str, start: str, end: str) -> pd.DataFrame:
    """Download daily bars from Wind (needs the Wind terminal and WindPy)."""
    from WindPy import w

    if not w.isconnected():
        w.start()
    res = w.wsd(code, "open,high,low,close", start, end)
    if res.ErrorCode != 0:
        raise ValueError(f"Wind error {res.ErrorCode} for {code}: {res.Data}")
    raw = pd.DataFrame(res.Data, index=COLUMNS, columns=res.Times).T
    return _clean(raw)


def load_akshare(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Download daily index bars from AKShare (free, no login), e.g. symbol "sh000300".

    The function was renamed in AKShare 1.20.44, so try the new name first and fall
    back to the old one. Column names can be English or Chinese depending on version.
    """
    import akshare as ak

    fetch = getattr(ak, "index_zh_daily_sina", None) or ak.stock_zh_index_daily
    raw = fetch(symbol=symbol)
    if raw is None or raw.empty:
        raise ValueError(f"No data returned for {symbol}")

    raw = raw.rename(columns={
        "日期": "date", "trade_date": "date",
        "开盘": "open", "最高": "high", "最低": "low", "收盘": "close",
    })
    raw = raw.rename(columns=str.lower)
    if "date" not in raw.columns:
        raise ValueError(f"Unexpected AKShare columns for {symbol}: {list(raw.columns)}")
    raw = raw.set_index(pd.to_datetime(raw["date"]))
    raw = raw.loc[start:end]
    return _clean(raw)
