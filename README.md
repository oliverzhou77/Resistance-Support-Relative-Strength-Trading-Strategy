# RSRS Market Timing

Long/flat timing strategy based on RSRS (resistance-support relative strength), tested on several equity indices with next-open execution, trading costs and a 2017 in-sample / out-of-sample split.

## Files
| File | Purpose |
|---|---|
| `config.py` | markets, tickers, costs, parameters, split date |
| `data.py` | load daily OHLC from AKShare or Wind (A-share indices), Yahoo Finance or a CSV |
| `rsrs_signal.py` | rolling high-on-low slope; standard, modified, right-skew and passivated scores; MA and volume filters; position rules |
| `backtest.py` | next-open execution, overnight/intraday split, costs |
| `metrics.py` | annual return, Sharpe, max drawdown, Calmar, trade win rate |
| `run.py` | runs everything and writes results to `output/` |
| `tests/test_rsrs.py` | checks the regression maths, look-ahead, timing and costs |

## How to use
```bash
pip install -r requirements.txt
python run.py                       # all markets, data from Yahoo
python run.py --markets CSI300 SPY  # a subset
python run.py --csv-dir data        # use data/<market>.csv instead (e.g. Wind exports)
python run.py --variants            # compare the score variants (see below)
pytest -q                           # run the checks
```
A-share indices (CSI300, CSI500, SSE50) load from AKShare by default. To use Wind instead, set `source` to `"wind"` in `config.py` and run with the Python that has WindPy installed.

CSV files need a date index column and `open, high, low, close` columns.

## Outputs (`output/`)
- `summary.csv`: statistics per market for the full, in-sample and out-of-sample periods
- `equity_<market>.png`: strategy vs buy-and-hold (log scale), split date marked
- `sensitivity_<market>.csv`: in-sample Sharpe over a grid of N and thresholds

## Changes from the original Wind script
- The signal at day t's close trades at day t+1's open (the original traded at the close it was computed on).
- One-way trading costs per market.
- The rolling regression is computed as cov/var, which is much faster than fitting a model each day.
- The z-score needs a full M-day history before trading starts.
- Results are reported separately for 2017 onward (after RSRS was published).

## Score variants (`python run.py --variants`)
The scripts in `RSRS/` explore several versions of the signal. They are all built into `rsrs_signal.py` and listed in `config.VARIANTS`, so they run on the same data, costs and timing as the main strategy:

| Variant | Score | Filter |
|---|---|---|
| `standard` | z | none |
| `modified` | R² · z | none |
| `right_skew` | β · R² · z | none |
| `passivated` (钝化) | z · (R²)^(2q), q = percentile of β volatility so far | none |
| `modified_ma` | R² · z | MA20 rising to enter, falling to exit (the main strategy) |
| `right_skew_ma` | β · R² · z | MA20 rising to enter |
| `passivated_ma` | passivated | MA20 on entry and exit |
| `right_skew_volume` | β · R² · z | 10-day corr(volume, R² · z) > 0 to enter |

Results go to `output/variants/`: `variants_summary.csv` and one chart per market. All variants share N, M and the thresholds from `PARAMS`, and start on the same day.

Differences from the original scripts in `RSRS/`:
- The passivated score's q uses only past data. The original took one quantile from the whole sample, which looks ahead.
- Trades happen at the next open with costs, as in the main backtest.
- The volume variant exits below `sell_thre` (the original compared against the buy threshold).
- Indices with little or no volume data (e.g. ^N225 on Yahoo) can't use the volume filter.
