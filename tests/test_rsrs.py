"""Checks for the signal maths and the backtest timing. Run with: pytest -q"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtest import run_backtest  # noqa: E402
import config  # noqa: E402
from rsrs_signal import rolling_beta_r2, rsrs_score, target_positions  # noqa: E402

PARAMS = {"N": 15, "M": 60, "buy_thre": 0.6, "sell_thre": -0.6, "ma_window": 20}


def fake_ohlc(n=800, seed=0) -> pd.DataFrame:
    """Random-walk prices with a plausible daily high/low range."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    open_ = close * np.exp(rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
    idx = pd.bdate_range("2010-01-01", periods=n)
    volume = rng.lognormal(15, 0.3, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)


def test_beta_matches_ols():
    df = fake_ohlc()
    beta, r2 = rolling_beta_r2(df["high"], df["low"], 15)
    window = df.iloc[100:115]
    slope, intercept = np.polyfit(window["low"], window["high"], 1)
    fitted = slope * window["low"] + intercept
    ss_res = ((window["high"] - fitted) ** 2).sum()
    ss_tot = ((window["high"] - window["high"].mean()) ** 2).sum()
    assert np.isclose(beta.iloc[114], slope)
    assert np.isclose(r2.iloc[114], 1 - ss_res / ss_tot)


@pytest.mark.parametrize("variant", list(config.VARIANTS))
def test_no_lookahead(variant):
    """Changing future prices and volume must not change any earlier position, for every variant."""
    params = {**PARAMS, **config.VARIANTS[variant]}
    df = fake_ohlc()
    base = target_positions(df, params)
    cut = 500
    shocked = df.copy()
    shocked.iloc[cut:] *= 1.5
    after = target_positions(shocked, params)
    pd.testing.assert_series_equal(base.iloc[:cut], after.iloc[:cut])


def test_score_definitions():
    df = fake_ohlc()
    out = {k: rsrs_score(df, 15, 60, k) for k in ("standard", "modified", "right_skew", "passivated")}
    m = out["modified"]
    pd.testing.assert_series_equal(out["standard"]["score"], m["z"], check_names=False)
    pd.testing.assert_series_equal(m["score"], m["r2"] * m["z"], check_names=False)
    pd.testing.assert_series_equal(out["right_skew"]["score"], m["beta"] * m["r2"] * m["z"], check_names=False)
    # Passivated: |score| never exceeds |z|, since R^2 <= 1 and the exponent is >= 0.
    p = out["passivated"].dropna()
    assert len(p) > 0 and (p["score"].abs() <= p["z"].abs() + 1e-12).all()


def test_unknown_score_rejected():
    with pytest.raises(ValueError):
        rsrs_score(fake_ohlc(), 15, 60, "nope")


def test_trade_executes_next_open():
    """A signal at day t's close earns nothing on day t and trades at day t+1's open."""
    df = fake_ohlc(10)
    target = pd.Series(0.0, index=df.index)
    target.iloc[4:] = 1.0  # signal fires at the close of day 4
    bt = run_backtest(df, target, cost=0.0)
    assert bt["ret_gross"].iloc[4] == 0
    expected = df["close"].iloc[5] / df["open"].iloc[5] - 1
    assert np.isclose(bt["ret_gross"].iloc[5], expected)
    # From day 6 on, a full long position earns close-to-close.
    expected = df["close"].iloc[6] / df["close"].iloc[5] - 1
    assert np.isclose(bt["ret_gross"].iloc[6], expected)


def test_costs_charged_on_trades():
    df = fake_ohlc(10)
    target = pd.Series(0.0, index=df.index)
    target.iloc[4:7] = 1.0
    bt = run_backtest(df, target, cost=0.001)
    diff = bt["ret_gross"] - bt["ret_net"]
    assert np.isclose(diff.sum(), 0.002)  # one entry and one exit
