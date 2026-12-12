"""Project settings: markets, strategy parameters, costs and the sample split."""

# Markets to test. `signal` is the series the RSRS signal is computed on;
# `cost` is the one-way trading cost (commission + slippage) as a fraction.
MARKETS = {
    # source "akshare" or "wind" for A-share indices; anything else uses Yahoo Finance.
    # Wind codes, if you switch back: 000300.SH, 000905.SH, 000016.SH.
    "CSI300": {"ticker": "sh000300", "source": "akshare", "cost": 0.0010},
    "CSI500": {"ticker": "sh000905", "source": "akshare", "cost": 0.0010},
    "SSE50":  {"ticker": "sh000016", "source": "akshare", "cost": 0.0010},
    "SPY":    {"ticker": "SPY",       "cost": 0.0005},
    "QQQ":    {"ticker": "QQQ",       "cost": 0.0005},
    "Nikkei": {"ticker": "^N225",     "cost": 0.0008},
    "HSI":    {"ticker": "^HSI",      "cost": 0.0010},
}

START_DATE = "2005-01-01"
END_DATE = "2026-12-01"

# RSRS parameters (same as the original Wind version).
PARAMS = {
    "N": 15,             # window for the high-on-low regression
    "M": 300,            # window for standardizing the slope
    "buy_thre": 0.6,     # enter long when the modified score is above this
    "sell_thre": -0.6,   # exit when the modified score is below this
    "ma_window": 20,     # moving-average trend filter
    "score": "modified", # which RSRS score to trade (see rsrs_signal.py)
    "ma_filter": "both", # "both", "entry" or "none"
    "volume_filter": False,
    "allow_short": False,  # False = long/flat (as in the original); True = long/short
}

# Score variants compared by `python run.py --variants`. Each one overrides
# PARAMS with the keys given; everything else (N, M, thresholds) stays the same,
# so differences come from the score and filters only.
VARIANTS = {
    "standard":          {"score": "standard",   "ma_filter": "none"},
    "modified":          {"score": "modified",   "ma_filter": "none"},
    "right_skew":        {"score": "right_skew", "ma_filter": "none"},
    "passivated":        {"score": "passivated", "ma_filter": "none"},
    "modified_ma":       {"score": "modified",   "ma_filter": "both"},   # the main strategy
    "right_skew_ma":     {"score": "right_skew", "ma_filter": "entry"},
    "passivated_ma":     {"score": "passivated", "ma_filter": "both"},
    "right_skew_volume": {"score": "right_skew", "ma_filter": "none", "volume_filter": True},
}

# RSRS was published in 2017, so everything from 2017 on is out-of-sample.
SPLIT_DATE = "2017-01-01"

TRADING_DAYS = 252
# Separate folders so the long/short run does not overwrite the long/flat results.
OUTPUT_DIR = "output_long_short" if PARAMS["allow_short"] else "output"
