"""RSRS (Resistance Support Relative Strength) signal and position rules.

For each day, regress the last N highs on the last N lows. The slope (beta)
measures how strongly resistance moves relative to support. The slope is
standardized over the last M days (z-score) and then turned into one of four
scores:

  standard     z
  modified     R^2 * z                     (down-weights noisy fits)
  right_skew   beta * R^2 * z              (modified score scaled by the slope)
  passivated   z * R^2 ** (2 * q)          ("钝化": q is the percentile of today's
                                            beta volatility in its own history, so
                                            the R^2 penalty grows when beta is unstable)

Two optional filters can be added to the threshold rule:
  ma_filter      "both": 20-day MA must be rising to enter and falling to exit
                 "entry": MA must be rising to enter; exits ignore it
                 "none": no MA condition
  volume_filter  enter only when the 10-day correlation between volume and the
                 modified score is positive (needs a volume column)
"""

import numpy as np
import pandas as pd

SCORES = ("standard", "modified", "right_skew", "passivated")


def rolling_beta_r2(high: pd.Series, low: pd.Series, n: int):
    """Rolling OLS slope of high on low, and its R^2, over n days.

    With an intercept, the OLS slope is cov(high, low) / var(low) and R^2 is the
    squared correlation, so no regression fit is needed inside the loop.
    """
    cov = high.rolling(n).cov(low)
    var = low.rolling(n).var()
    beta = cov / var
    r2 = high.rolling(n).corr(low) ** 2
    return beta, r2


def rsrs_score(df: pd.DataFrame, n: int, m: int, kind: str = "modified") -> pd.DataFrame:
    """Return beta, R^2, the z-score, the modified score and the chosen score."""
    if kind not in SCORES:
        raise ValueError(f"unknown score {kind!r}; choose from {SCORES}")
    beta, r2 = rolling_beta_r2(df["high"], df["low"], n)
    # Require a full M-day history so early z-scores are not based on a few points.
    beta_sd = beta.rolling(m).std()
    z = (beta - beta.rolling(m).mean()) / beta_sd
    modified = r2 * z

    if kind == "standard":
        score = z
    elif kind == "modified":
        score = modified
    elif kind == "right_skew":
        score = beta * modified
    else:
        # Percentile of today's beta volatility among all values up to today.
        # Uses only the past, unlike a full-sample quantile.
        q = beta_sd.expanding(min_periods=60).rank(pct=True)
        score = z * r2 ** (2 * q)

    return pd.DataFrame({"beta": beta, "r2": r2, "z": z, "modified": modified, "score": score})


def target_positions(df: pd.DataFrame, params: dict) -> pd.Series:
    """Position wanted at each close, using only data up to that close.

    Rules:
      enter long  when score > buy_thre (plus the MA / volume conditions in use)
      exit        when score < sell_thre (plus the MA condition if ma_filter="both")
    With allow_short, the exit signal flips the position to short instead of flat,
    and the entry signal covers the short.
    """
    kind = params.get("score", "modified")
    ma_mode = params.get("ma_filter", "both")
    use_volume = params.get("volume_filter", False)

    scores = rsrs_score(df, params["N"], params["M"], kind)
    s_arr = scores["score"].to_numpy()
    ma = df["close"].rolling(params["ma_window"]).mean().to_numpy()

    if use_volume:
        if "volume" not in df.columns:
            raise ValueError("volume_filter needs a volume column in the data")
        vol_corr = df["volume"].rolling(10).corr(scores["modified"]).to_numpy()

    low_pos = -1 if params.get("allow_short", False) else 0
    pos = np.zeros(len(df))
    current = 0
    for i in range(3, len(df)):
        s = s_arr[i]
        # The MA trend uses yesterday's MA against the two days before it, as in the original.
        ma_up = ma[i - 1] > ma[i - 2] and ma[i - 1] > ma[i - 3]
        ma_down = ma[i - 1] < ma[i - 2] and ma[i - 1] < ma[i - 3]
        enter_ok = ma_up if ma_mode in ("both", "entry") else True
        exit_ok = ma_down if ma_mode == "both" else True
        if use_volume:
            enter_ok = enter_ok and vol_corr[i] > 0

        if np.isnan(s):
            pass
        elif current <= 0 and s > params["buy_thre"] and enter_ok:
            current = 1
        elif current == 1 and s < params["sell_thre"] and exit_ok:
            current = low_pos
        pos[i] = current

    return pd.Series(pos, index=df.index, name="target")
