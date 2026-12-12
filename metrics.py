"""Performance statistics for a daily return series."""

import numpy as np
import pandas as pd


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough fall of the equity curve (a negative number)."""
    equity = (1 + returns).cumprod()
    return float((equity / equity.cummax() - 1).min())


def trade_returns(bt: pd.DataFrame) -> pd.Series:
    """Compounded net return of each completed or open trade (a run of non-zero position)."""
    pos = bt["pos"]
    # A new trade starts whenever the position changes to a non-zero value.
    trade_id = (pos != pos.shift(1)).cumsum()
    in_trade = pos != 0
    grouped = (1 + bt.loc[in_trade, "ret_net"]).groupby(trade_id[in_trade])
    return grouped.prod() - 1


def summarize(bt: pd.DataFrame, days_per_year: int = 252) -> dict:
    """Return the headline statistics for the strategy and buy-and-hold."""
    r = bt["ret_net"]
    bh = bt["ret_bh"]
    years = len(r) / days_per_year

    def ann_return(x):
        return float((1 + x).prod() ** (1 / years) - 1) if years > 0 else np.nan

    def sharpe(x):
        sd = x.std()
        return float(x.mean() / sd * np.sqrt(days_per_year)) if sd > 0 else np.nan

    trades = trade_returns(bt)
    ann = ann_return(r)
    mdd = max_drawdown(r)
    return {
        "start": bt.index[0].date(),
        "end": bt.index[-1].date(),
        "ann_return": ann,
        "ann_vol": float(r.std() * np.sqrt(days_per_year)),
        "sharpe": sharpe(r),
        "max_dd": mdd,
        "calmar": ann / abs(mdd) if mdd < 0 else np.nan,
        "n_trades": int(len(trades)),
        "win_rate": float((trades > 0).mean()) if len(trades) else np.nan,
        "exposure": float((bt["pos"] != 0).mean()),
        "bh_ann_return": ann_return(bh),
        "bh_sharpe": sharpe(bh),
        "bh_max_dd": max_drawdown(bh),
    }
