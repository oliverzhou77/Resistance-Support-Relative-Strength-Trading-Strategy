"""Run the RSRS strategy on every market in config.py and save results.

Outputs (in OUTPUT_DIR):
  summary.csv            statistics per market for full / in-sample / out-of-sample
  equity_<market>.png    strategy vs buy-and-hold, with the sample split marked
  sensitivity_<market>.csv  in-sample Sharpe over a grid of N and thresholds

With --variants, it instead compares the score variants in config.VARIANTS and
writes to OUTPUT_DIR/variants/:
  variants_summary.csv          statistics per market, variant and period
  variants_<market>.png         equity curves of every variant vs buy-and-hold
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

import config
from backtest import run_backtest
from data import load_akshare, load_csv, load_wind, load_yahoo
from metrics import summarize
from rsrs_signal import target_positions


def load_market(name: str, spec: dict, csv_dir: str | None) -> pd.DataFrame:
    """Use <csv_dir>/<name>.csv if given, otherwise the source set in config."""
    if csv_dir:
        return load_csv(os.path.join(csv_dir, f"{name}.csv"))
    if spec.get("source") == "akshare":
        return load_akshare(spec["ticker"], config.START_DATE, config.END_DATE)
    if spec.get("source") == "wind":
        return load_wind(spec["ticker"], config.START_DATE, config.END_DATE)
    return load_yahoo(spec["ticker"], config.START_DATE, config.END_DATE)


def evaluate(df: pd.DataFrame, params: dict, cost: float) -> pd.DataFrame:
    """Signal on the full history, then backtest (the signal only looks backward)."""
    return run_backtest(df, target_positions(df, params), cost)


def first_signal_date(df: pd.DataFrame, params: dict) -> pd.Timestamp:
    """First day with a complete RSRS score, so warm-up days are not counted."""
    warmup = params["N"] + params["M"]
    return df.index[min(warmup, len(df) - 1)]


def split_stats(bt: pd.DataFrame, start: pd.Timestamp) -> list[dict]:
    """Statistics for the full, in-sample and out-of-sample periods."""
    bt = bt.loc[start:]
    split = pd.Timestamp(config.SPLIT_DATE)
    periods = {
        "full": bt,
        "in_sample": bt[bt.index < split],
        "out_of_sample": bt[bt.index >= split],
    }
    rows = []
    for label, part in periods.items():
        if len(part) > config.TRADING_DAYS:
            rows.append({"period": label, **summarize(part, config.TRADING_DAYS)})
    return rows


def sensitivity(df, params, cost, start) -> pd.DataFrame:
    """In-sample Sharpe for a grid of N and symmetric thresholds.

    A strategy that only works at one parameter setting is probably overfit;
    a broad area of similar Sharpe is more convincing.
    """
    in_sample_end = pd.Timestamp(config.SPLIT_DATE)
    grid = {}
    for n in [10, 12, 15, 18, 21, 24]:
        for thre in [0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
            p = {**params, "N": n, "buy_thre": thre, "sell_thre": -thre}
            bt = evaluate(df, p, cost).loc[start:]
            bt = bt[bt.index < in_sample_end]
            grid[(n, thre)] = summarize(bt, config.TRADING_DAYS)["sharpe"]
    table = pd.Series(grid).unstack()
    table.index.name, table.columns.name = "N", "threshold"
    return table


def plot_equity(name: str, bt: pd.DataFrame, path: str) -> None:
    """Equity curves (log scale) on top and drawdowns below, out-of-sample start marked."""
    eq = bt["equity"] / bt["equity"].iloc[0]
    eq_bh = bt["equity_bh"] / bt["equity_bh"].iloc[0]
    split = pd.Timestamp(config.SPLIT_DATE)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(eq.index, eq, label="RSRS (net of costs)", color="#1F5FAD", lw=1.6)
    ax1.plot(eq_bh.index, eq_bh, label="Buy and hold", color="#8DB6EA", lw=1.2)
    ax1.set_yscale("log")
    # Show plain growth multiples (1, 2, 4...) instead of scientific notation.
    ax1.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=[1, 2, 3, 5]))
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}x"))
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_ylabel("Growth of 1")
    ax1.set_title(f"RSRS timing: {name}")
    ax1.legend(loc="upper left")

    # Drawdowns show where the timing rule avoided (or missed) large falls.
    ax2.fill_between(eq_bh.index, eq_bh / eq_bh.cummax() - 1, 0, color="#8DB6EA", alpha=0.35, label="Buy and hold")
    ax2.plot(eq.index, eq / eq.cummax() - 1, color="#1F5FAD", lw=1.2, label="RSRS")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax2.set_ylabel("Drawdown")
    ax2.legend(loc="lower left")

    for ax in (ax1, ax2):
        ax.axvline(split, color="grey", ls="--", lw=1)
        ax.grid(alpha=0.3)
    ax1.text(split, ax1.get_ylim()[1], " out-of-sample", va="top", color="grey")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_variants(name: str, curves: dict, bh: pd.Series, path: str) -> None:
    """Log-scale equity curves of every variant, with buy-and-hold dotted."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(bh.index, bh / bh.iloc[0], color="#1B1B2F", lw=1.4, ls=":", label="Buy and hold")
    for label, eq in curves.items():
        # The main strategy is drawn thicker so it stands out.
        lw = 2.2 if label == "modified_ma" else 1.2
        ax.plot(eq.index, eq / eq.iloc[0], lw=lw, label=label)
    ax.axvline(pd.Timestamp(config.SPLIT_DATE), color="grey", ls="--", lw=1)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=[1, 2, 3, 5]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}x"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(f"RSRS variants: {name} (net of costs; dashed line = out-of-sample start)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_variants(names: list[str], csv_dir: str | None) -> None:
    """Backtest every variant in config.VARIANTS on every market, from a common start date."""
    out_dir = os.path.join(config.OUTPUT_DIR, "variants")
    os.makedirs(out_dir, exist_ok=True)
    rows = []

    for name in names:
        spec = config.MARKETS[name]
        try:
            df = load_market(name, spec, csv_dir)
        except Exception as exc:  # keep going if one market fails to load
            print(f"[skip] {name}: {exc}")
            continue

        # All variants start on the same day; the passivated score needs 60 extra
        # days of beta volatility history before its percentile is defined.
        warmup = config.PARAMS["N"] + config.PARAMS["M"] + 60
        start = df.index[min(warmup, len(df) - 1)]
        curves, bh = {}, None
        for label, overrides in config.VARIANTS.items():
            params = {**config.PARAMS, **overrides}
            if params.get("volume_filter") and "volume" not in df.columns:
                print(f"[skip] {name} / {label}: no volume data")
                continue
            bt = evaluate(df, params, spec["cost"]).loc[start:]
            if params.get("volume_filter") and (df["volume"].loc[start:] <= 0).mean() > 0.5:
                print(f"[note] {name} / {label}: volume is mostly zero, so this filter rarely lets a trade in")
            curves[label] = bt["equity"]
            bh = bt["equity_bh"]
            rows += [{"market": name, "variant": label, **r} for r in split_stats(bt, start)]

        if curves:
            plot_variants(name, curves, bh, os.path.join(out_dir, f"variants_{name}.png"))
        print(f"[done] {name}: {len(curves)} variants")

    if not rows:
        print("No market loaded; nothing to summarize.")
        return

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, "variants_summary.csv"), index=False)

    # Sharpe ratio table: one row per variant, columns market x period.
    table = summary.pivot_table(index="variant", columns=["market", "period"], values="sharpe")
    table = table.reindex([v for v in config.VARIANTS if v in table.index])
    bh = summary.drop_duplicates(["market", "period"]).set_index(["market", "period"])["bh_sharpe"]
    table.loc["buy_and_hold"] = bh.reindex(table.columns).to_numpy()
    with pd.option_context("display.width", 250, "display.float_format", "{:.2f}".format):
        print("\nSharpe ratio by variant (net of costs):")
        print(table.to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", help="folder of <market>.csv files instead of Yahoo")
    parser.add_argument("--markets", nargs="*", help="subset of markets from config.MARKETS")
    parser.add_argument("--no-sensitivity", action="store_true", help="skip the parameter grid")
    parser.add_argument("--variants", action="store_true", help="compare the score variants in config.VARIANTS")
    args = parser.parse_args()

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    names = args.markets or list(config.MARKETS)
    if args.variants:
        run_variants(names, args.csv_dir)
        return
    rows = []

    for name in names:
        spec = config.MARKETS[name]
        try:
            df = load_market(name, spec, args.csv_dir)
        except Exception as exc:  # keep going if one market fails to load
            print(f"[skip] {name}: {exc}")
            continue

        start = first_signal_date(df, config.PARAMS)
        bt = evaluate(df, config.PARAMS, spec["cost"])
        rows += [{"market": name, **r} for r in split_stats(bt, start)]
        plot_equity(name, bt.loc[start:], os.path.join(config.OUTPUT_DIR, f"equity_{name}.png"))

        if not args.no_sensitivity:
            table = sensitivity(df, config.PARAMS, spec["cost"], start)
            table.round(2).to_csv(os.path.join(config.OUTPUT_DIR, f"sensitivity_{name}.csv"))

        print(f"[done] {name}: {len(df)} days")

    if not rows:
        print("No market loaded; nothing to summarize.")
        return

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(config.OUTPUT_DIR, "summary.csv"), index=False)

    cols = ["market", "period", "ann_return", "sharpe", "max_dd", "win_rate",
            "n_trades", "exposure", "bh_ann_return", "bh_sharpe"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(summary[cols].to_string(index=False))


if __name__ == "__main__":
    main()
