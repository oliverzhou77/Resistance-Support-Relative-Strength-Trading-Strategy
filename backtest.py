"""Daily backtest with next-open execution and trading costs.

Timing: the signal is computed after the close on day t (it needs that day's
high, low and close), so the trade happens at the open of day t+1.

Each day's return is split into two pieces:
  overnight  = open[t] / close[t-1] - 1   earned by the position held overnight
  intraday   = close[t] / open[t] - 1     earned by the position after the open trade
"""

import pandas as pd


def run_backtest(df: pd.DataFrame, target: pd.Series, cost: float) -> pd.DataFrame:
    """Return a daily frame with positions, gross/net returns and equity curves."""
    out = pd.DataFrame(index=df.index)

    # Position held from today's open: decided at yesterday's close.
    out["pos"] = target.shift(1).fillna(0)
    # Position held through last night: what was held after yesterday's open.
    pos_overnight = out["pos"].shift(1).fillna(0)

    overnight = df["open"] / df["close"].shift(1) - 1
    intraday = df["close"] / df["open"] - 1

    gross = (1 + pos_overnight * overnight.fillna(0)) * (1 + out["pos"] * intraday) - 1
    # Cost is charged on the size of the trade at today's open.
    trade_size = (out["pos"] - pos_overnight).abs()

    out["ret_gross"] = gross
    out["ret_net"] = gross - trade_size * cost
    out["ret_bh"] = df["close"].pct_change().fillna(0)
    out["trade"] = trade_size
    out["equity"] = (1 + out["ret_net"]).cumprod()
    out["equity_bh"] = (1 + out["ret_bh"]).cumprod()
    return out
