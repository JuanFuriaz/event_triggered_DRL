"""Metrics and result tables, used by the notebooks, the valuation correction and the trading-date fraction.

    compute_metrics            return, Sharpe ratio, drawdown and other metrics of one value curve
    make_metrics_table         means and 95% intervals per window, dataset and algorithm
    compute_trade_stats        trades, counted from the changes in the holdings
    make_data_reduction_table  dates and input values of each dataset
    make_state_space_table     input size of each dataset
"""
from __future__ import annotations

import os
import re
from typing import Optional

import numpy as np
import pandas as pd

try:
    import quantstats as qs
except ImportError:
    qs = None


# ---------------------------------------------------------------------------
# Core metric computation
# ---------------------------------------------------------------------------

def compute_metrics(
    equity_curve: pd.Series,
    initial_amount: float = 1_000_000,
    risk_free_rate: float = 0.02,
    baselines: Optional[dict] = None,
) -> dict:
    """
    Compute portfolio metrics from an equity-curve Series (account values).

    Parameters
    ----------
    equity_curve : pd.Series
        Daily account values, date-indexed.
    initial_amount : float
        Starting capital (informational only).
    risk_free_rate : float
        Annual risk-free rate (default 2%).
    baselines : dict, optional
        Reference equity curves, e.g. {"DJIA": Series, "MVO": Series, "all": Series}.
        Each gets a Corr_<key> column (Pearson) and a Beta_<key> column (cov/var of
        daily returns against that baseline) on overlapping daily returns.

    Returns
    -------
    dict with keys:
        Return%, CAGR, Sharpe, Sortino, Calmar, MaxDD%, Volatility%,
        [Corr_<key>, Beta_<key>] for each baseline provided.
    """
    ec = equity_curve.dropna()
    nan_keys = ["Return%", "CAGR", "Sharpe", "Sortino", "Calmar", "MaxDD%", "Volatility%"]
    if len(ec) < 5:
        nans = {k: np.nan for k in nan_keys}
        if baselines:
            for k in baselines:
                nans[f"Corr_{k}"] = np.nan
        return nans

    daily_ret = ec.pct_change().dropna()

    total_return = (ec.iloc[-1] - ec.iloc[0]) / ec.iloc[0] * 100
    n_years = len(ec) / 252.0
    cagr = ((ec.iloc[-1] / ec.iloc[0]) ** (1.0 / max(n_years, 1e-6)) - 1) * 100
    volatility = daily_ret.std() * np.sqrt(252) * 100
    cummax = ec.cummax()
    drawdown = (ec - cummax) / cummax
    max_dd = drawdown.min() * 100
    rf_daily = risk_free_rate / 252

    if qs is not None:
        try:
            sharpe = float(qs.stats.sharpe(daily_ret, rf=rf_daily, periods=252, annualize=True))
        except Exception:
            sharpe = _manual_sharpe(daily_ret, rf_daily)
        try:
            sortino = float(qs.stats.sortino(daily_ret, rf=rf_daily, periods=252))
        except Exception:
            sortino = _manual_sortino(daily_ret, rf_daily)
        try:
            calmar = float(qs.stats.calmar(daily_ret))
        except Exception:
            calmar = (cagr / 100) / abs(max_dd / 100) if max_dd != 0 else np.nan
    else:
        sharpe  = _manual_sharpe(daily_ret, rf_daily)
        sortino = _manual_sortino(daily_ret, rf_daily)
        calmar  = (cagr / 100) / abs(max_dd / 100) if max_dd != 0 else np.nan

    result = {
        "Return%":     round(total_return, 2),
        "CAGR":        round(cagr, 2),
        "Sharpe":      round(float(sharpe),  3) if not (sharpe  is None or (isinstance(sharpe,  float) and np.isnan(sharpe)))  else np.nan,
        "Sortino":     round(float(sortino), 3) if not (sortino is None or (isinstance(sortino, float) and np.isnan(sortino))) else np.nan,
        "Calmar":      round(float(calmar),  3) if not (calmar  is None or (isinstance(calmar,  float) and np.isnan(calmar)))  else np.nan,
        "MaxDD%":      round(max_dd, 2),
        "Volatility%": round(volatility, 2),
    }

    # Baseline correlations — normalize both indices to DatetimeIndex before join
    if baselines:
        strat_ret = daily_ret.rename("strat").copy()
        try:
            strat_ret.index = pd.to_datetime(strat_ret.index, errors="coerce")
        except Exception:
            pass

        for bname, bec in baselines.items():
            if bec is None:
                result[f"Corr_{bname}"] = np.nan
                result[f"Beta_{bname}"] = np.nan
                continue
            bec_s = bec.iloc[:, 0] if isinstance(bec, pd.DataFrame) else bec
            bec_s = bec_s.copy()
            try:
                bec_s.index = pd.to_datetime(bec_s.index, errors="coerce")
            except Exception:
                pass
            b_ret = bec_s.pct_change().dropna().rename("bsln")
            combined = pd.concat([strat_ret, b_ret], axis=1, join="inner")
            if len(combined) < 5:
                result[f"Corr_{bname}"] = np.nan
                result[f"Beta_{bname}"] = np.nan
            else:
                result[f"Corr_{bname}"] = round(float(combined.corr().iloc[0, 1]), 3)
                bench_var = combined["bsln"].var()
                result[f"Beta_{bname}"] = (
                    round(float(combined.cov().iloc[0, 1] / bench_var), 3)
                    if bench_var > 0 else np.nan
                )

    return result


def _manual_sharpe(daily_ret: pd.Series, rf_daily: float) -> float:
    excess = daily_ret - rf_daily
    std = daily_ret.std()
    return float(excess.mean() / std * np.sqrt(252)) if std > 0 else np.nan


def _manual_sortino(daily_ret: pd.Series, rf_daily: float) -> float:
    excess = daily_ret - rf_daily
    downside = daily_ret[daily_ret < rf_daily]
    dstd = downside.std()
    return float(excess.mean() / dstd * np.sqrt(252)) if (len(downside) > 0 and dstd > 0) else np.nan


# ---------------------------------------------------------------------------
# Per-seed CI helpers
# ---------------------------------------------------------------------------

_CI_METRICS = ["Return%", "Sharpe", "MaxDD%"]

_T95_TABLE = {
    2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
    7: 2.447,  8: 2.365, 9: 2.306, 10: 2.262,
}


def _t_crit(n: int) -> float:
    """Two-tailed t critical value for 95% CI, df = n-1."""
    if n < 2:
        return float("nan")
    try:
        from scipy.stats import t as _t
        return float(_t.ppf(0.975, df=n - 1))
    except ImportError:
        return _T95_TABLE.get(n, 2.0)


def _seed_ci_stats(
    seed_list: list,
    initial_amount: float = 1_000_000,
    metrics: list = _CI_METRICS,
) -> dict:
    """
    Compute per-seed scalar metrics and return mean/std/ci_lo/ci_hi/n columns.

    Parameters
    ----------
    seed_list : list of equity-curve Series
        results[window][dataset][algo] — one Series per seed.

    `{m}_n` is the number of seeds with a non-NaN value for that specific metric --
    tracked per metric rather than once overall because metrics can go NaN
    independently of each other (e.g. Sharpe on a zero-volatility seed while
    Return%/MaxDD% stay valid), so two metrics computed from the same seed_list can
    legitimately have different valid counts.
    """
    if not seed_list:
        return _nan_ci_cols(metrics)

    per_seed = [
        compute_metrics(curve, initial_amount=initial_amount)
        for curve in seed_list
    ]

    n = len(per_seed)
    t = _t_crit(n)
    out: dict = {}

    for m in metrics:
        vals = np.array([float(s.get(m, np.nan)) for s in per_seed])
        valid = vals[~np.isnan(vals)]
        out[f"{m}_n"] = int(len(valid))
        if len(valid) == 0:
            out[f"{m}_mean"]  = np.nan
            out[f"{m}_std"]   = np.nan
            out[f"{m}_ci_lo"] = np.nan
            out[f"{m}_ci_hi"] = np.nan
        elif len(valid) == 1:
            out[f"{m}_mean"]  = round(float(valid[0]), 3)
            out[f"{m}_std"]   = np.nan
            out[f"{m}_ci_lo"] = np.nan
            out[f"{m}_ci_hi"] = np.nan
        else:
            mean = np.mean(valid)
            std  = np.std(valid, ddof=1)
            se   = std / np.sqrt(len(valid))
            out[f"{m}_mean"]  = round(mean,          3)
            out[f"{m}_std"]   = round(std,           3)
            out[f"{m}_ci_lo"] = round(mean - t * se, 3)
            out[f"{m}_ci_hi"] = round(mean + t * se, 3)

    return out


def trades_ci_stats(seed_trades: list) -> dict:
    """
    Mean/std/95% CI/n for a list of per-seed trade counts (scalars), formatted as
    Trades_mean/_std/_ci_lo/_ci_hi/_n -- same _t_crit-based formula as
    _seed_ci_stats, just applied to trade counts directly instead of deriving a
    metric from an equity curve first. Trade counts are never NaN (compute_trade_stats
    always returns an int), so Trades_n is simply len(seed_trades). Shared by
    dow_3_backtest.ipynb (5-seed trades sweep) and dow_4_ablations.ipynb
    (scheduler-ladder / 2x2 / random-2x2 trades sweeps).
    """
    if not seed_trades:
        return dict(Trades_mean=np.nan, Trades_std=np.nan, Trades_ci_lo=np.nan, Trades_ci_hi=np.nan, Trades_n=0)
    vals = np.array(seed_trades, dtype=float)
    n = len(vals)
    mean = vals.mean()
    if n < 2:
        return dict(Trades_mean=round(float(mean), 3), Trades_std=np.nan,
                     Trades_ci_lo=np.nan, Trades_ci_hi=np.nan, Trades_n=n)
    std = vals.std(ddof=1)
    se = std / np.sqrt(n)
    t = _t_crit(n)
    return dict(Trades_mean=round(float(mean), 3), Trades_std=round(float(std), 3),
                Trades_ci_lo=round(float(mean - t * se), 3), Trades_ci_hi=round(float(mean + t * se), 3),
                Trades_n=n)


def _nan_ci_cols(metrics: list = _CI_METRICS) -> dict:
    """All CI columns as NaN (n=0) — for baselines and when results=None."""
    out = {
        f"{m}{s}": np.nan
        for m in metrics
        for s in ("_mean", "_std", "_ci_lo", "_ci_hi")
    }
    out.update({f"{m}_n": 0 for m in metrics})
    return out


# ---------------------------------------------------------------------------
# Metrics table
# ---------------------------------------------------------------------------

def make_metrics_table(
    agg: dict,
    windows: list,
    datasets: list,
    algos: list,
    baselines: Optional[dict] = None,
    initial_amount: float = 1_000_000,
    save: bool = False,
    save_dir: str = "tables",
    results: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Full metrics table across windows × datasets × algorithms.

    Parameters
    ----------
    agg : dict
        agg[window][dataset][algo] = {'mean': Series, 'std': Series, 'n': int}
    baselines : dict
        baselines[window] = {'DJIA': Series, 'MVO': pd.DataFrame or Series}

    Returns
    -------
    pd.DataFrame with MultiIndex (window, dataset, algo).
    """
    os.makedirs(save_dir, exist_ok=True)
    rows = []
    index = []

    for w in windows:
        if w not in agg:
            continue
        bl = baselines.get(w, {}) if baselines else {}

        # Pre-compute 'all' baseline equity curves per algo for Corr_all
        all_curves: dict[str, pd.Series] = {}
        if "all" in agg[w]:
            for algo in algos:
                if algo in agg[w]["all"]:
                    all_curves[algo] = agg[w]["all"][algo]["mean"]

        for ds in datasets:
            if ds not in agg[w]:
                continue
            for algo in algos:
                if algo not in agg[w][ds]:
                    continue
                ec = agg[w][ds][algo]["mean"]
                n_seeds = agg[w][ds][algo].get("n", np.nan)

                row_baselines = dict(bl)
                if ds != "all" and algo in all_curves:
                    row_baselines["all"] = all_curves[algo]

                metrics = compute_metrics(ec, initial_amount=initial_amount,
                                          baselines=row_baselines if row_baselines else None)
                if ds == "all":
                    metrics["Corr_all"] = 1.0
                metrics["Seeds"] = n_seeds

                # Per-seed CI columns
                if results is not None:
                    seed_list = results.get(w, {}).get(ds, {}).get(algo, [])
                    metrics.update(_seed_ci_stats(seed_list, initial_amount=initial_amount))
                else:
                    metrics.update(_nan_ci_cols())

                rows.append(metrics)
                index.append((w, ds, algo))

        # Append baseline rows (DJIA, MVO)
        if bl:
            for bname, bec in bl.items():
                bec_s = bec.iloc[:, 0] if isinstance(bec, pd.DataFrame) else bec
                metrics = compute_metrics(bec_s, initial_amount=initial_amount)
                metrics["Corr_DJIA"] = 1.0 if bname == "DJIA" else np.nan
                metrics["Corr_MVO"]  = 1.0 if bname == "MVO"  else np.nan
                metrics["Corr_all"]  = np.nan
                metrics["Seeds"]     = np.nan
                metrics.update(_nan_ci_cols())
                rows.append(metrics)
                index.append((w, f"[{bname}]", "—"))

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows,
                      index=pd.MultiIndex.from_tuples(index,
                                                      names=["window", "dataset", "algo"]))
    if save:
        path = os.path.join(save_dir, "metrics_table.csv")
        df.to_csv(path)
        print(f"Saved: {path}")

    return df


# ---------------------------------------------------------------------------
# Trade Statistics
# ---------------------------------------------------------------------------


def compute_trade_stats(actions_df: pd.DataFrame) -> dict:
    """
    Compute trade-event counts from a position DataFrame.

    Parameters
    ----------
    actions_df : pd.DataFrame
        Index=dates, columns=tickers, values=share positions (integer or float).

    Returns
    -------
    dict with keys:
        total_by_ticker, buys_by_ticker, sells_by_ticker,
        total_trades, total_buys, total_sells,
        n_long_days, n_short_days.
    """
    thresh = 0.5
    delta  = actions_df.diff().fillna(0)
    buys   = (delta >  thresh).sum()
    sells  = (delta < -thresh).sum()
    total  = buys + sells

    long_days  = (actions_df >  thresh).sum()
    short_days = (actions_df < -thresh).sum()

    return {
        "total_by_ticker":  total,
        "buys_by_ticker":   buys,
        "sells_by_ticker":  sells,
        "total_trades":     int(total.sum()),
        "total_buys":       int(buys.sum()),
        "total_sells":      int(sells.sum()),
        "n_long_days":      int(long_days.sum()),
        "n_short_days":     int(short_days.sum()),
    }


# ---------------------------------------------------------------------------
# Data Reduction Table
# ---------------------------------------------------------------------------

_BASE_COLS = {"date", "open", "high", "low", "close", "volume", "tic", "day"}


def make_data_reduction_table(
    datasets: list,
    data: Optional[dict] = None,
    windows: Optional[list] = None,
    data_dir: Optional[str] = None,
    stock_dim: int = 30,
    save: bool = False,
    save_dir: str = "tables",
) -> pd.DataFrame:
    """
    Data reduction table: actual row counts and indicator columns per dataset.

    Quantifies how much less data (timesteps × indicator columns) is needed
    with crossover inputs or crossover dates than with the daily benchmark (`all`).

    Two modes (tried in order):
    1. ``data`` dict — data[window][ds]['train']['df'] + ['test']['df'] shapes.
       If ``windows`` is provided, aggregates train+test rows across all windows.
    2. CSV fallback — reads header + row count from
       ``{data_dir}/dow_chlovtd_{ds}_*.csv`` (largest file for each dataset).

    Columns
    -------
    Family, Timesteps, Ind_Cols, Data_Cells,
    Δ_Timesteps_%, Δ_Data_Cells_%
    (all relative to the ``all`` baseline row).
    """
    if data_dir is None:
        _fpath = os.environ.get("FINRL_PATH", "")
        data_dir = os.path.join(_fpath, "data", "dow") if _fpath else None

    def _shape_from_data(ds: str) -> Optional[tuple[int, int]]:
        """Returns (total_rows, n_ind_cols) by summing train+test across windows."""
        if data is None:
            return None
        wins = windows or list(data.keys())
        total_rows = 0
        n_ind: Optional[int] = None
        for w in wins:
            for split in ("train", "test"):
                entry = data.get(w, {}).get(ds, {}).get(split, {})
                df = entry.get("df") if isinstance(entry, dict) else None
                if df is None:
                    continue
                total_rows += len(df)
                if n_ind is None:
                    n_ind = len([c for c in df.columns if c not in _BASE_COLS])
        return (total_rows, n_ind) if n_ind is not None else None

    def _shape_from_csv(ds: str) -> Optional[tuple[int, int]]:
        """Reads largest matching CSV for this dataset."""
        if data_dir is None or not os.path.isdir(data_dir):
            return None
        pattern = os.path.join(data_dir, f"dow_chlovtd_{ds}_*.csv")
        import glob as _glob
        files = sorted(_glob.glob(pattern), key=os.path.getsize, reverse=True)
        if not files:
            return None
        df = pd.read_csv(files[0], nrows=2)   # header only for col detection
        n_ind = len([c for c in df.columns if c not in _BASE_COLS])
        # count rows efficiently
        with open(files[0]) as fh:
            n_rows = sum(1 for _ in fh) - 1   # subtract header
        return n_rows, n_ind

    # Build raw shapes dict
    shapes: dict[str, tuple[int, int]] = {}
    for ds in datasets:
        shape = _shape_from_data(ds) or _shape_from_csv(ds)
        if shape is not None:
            shapes[ds] = shape

    if "all" not in shapes:
        print("[WARN] 'all' baseline not found — reduction % will be NaN")

    all_rows, all_ind   = shapes.get("all", (None, None))
    all_ts   = (all_rows // stock_dim) if all_rows else None
    all_cells = (all_rows * all_ind) if (all_rows and all_ind) else None

    rows = []
    for ds in datasets:
        if ds not in shapes:
            continue
        n_rows, n_ind = shapes[ds]
        timesteps  = n_rows // stock_dim
        data_cells = n_rows * n_ind

        def _pct(val, ref):
            return round((val - ref) / ref * 100, 1) if ref else float("nan")

        rows.append({
            "Dataset":        ds,
            "Family":         _ds_family(ds),
            "Timesteps":      timesteps,
            "Ind_Cols":       n_ind,
            "Data_Cells":     data_cells,
            "Δ_Timesteps_%":  _pct(timesteps, all_ts),
            "Δ_Data_Cells_%": _pct(data_cells, all_cells),
        })

    df = pd.DataFrame(rows).set_index("Dataset")

    if save:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "data_reduction.csv")
        df.to_csv(path)
        print(f"Saved: {path}")

    return df


# ---------------------------------------------------------------------------
# State Space Reduction Table
# ---------------------------------------------------------------------------

_DS_FAMILY: dict[str, str] = {
    "all":        "Baseline",
    "mv":         "MA-continuous",
    "mvx":        "MA-hybrid",   "mvx2":      "MA-hybrid",   "dbmvx":     "MA-hybrid",
    "3mvx1":      "MA-triple",   "3mvx2":     "MA-triple",
    "mvx_trg":    "MA-trigger",  "mvx2_trg":  "MA-trigger",
    "mvxall":     "MA-all-cont", "mvx2all":   "MA-all-cont",
    "boll":       "Boll-continuous",
    "bollx":      "Boll-hybrid", "bollrsix1": "Boll-hybrid", "bollrsix2": "Boll-hybrid",
    "bollx_trg":  "Boll-trigger",
    "bollxall":   "Boll-all-cont",
    "bollmvx":    "Combined",    "bollmvx2":  "Combined",
}

_TRIG_COL_PAT = re.compile(
    r'(_xu_|_xd_|bb_xrsi|bb_rsi_short|bb_breakout|ema_xu|ema_xd)', re.IGNORECASE
)


def _ds_family(ds: str) -> str:
    base = ds.removeprefix("flt_")
    base_ntrg = base[:-4] if base.endswith("_trg") else base
    fam = _DS_FAMILY.get(base_ntrg, "Other")
    return ("Filtered " if ds.startswith("flt_") else "") + fam


def make_state_space_table(
    datasets: list,
    data: Optional[dict] = None,
    window: Optional[str] = None,
    stock_dim: int = 30,
    save: bool = False,
    save_dir: str = "tables",
) -> pd.DataFrame:
    """
    State space size and reduction table.

    For each dataset shows: n_indicators, state_space (1 + 2*D + n*D),
    Δ_vs_all, and Reduction_% relative to the `all` continuous baseline.

    Parameters
    ----------
    datasets : list of dataset names to include
    data     : optional data dict — data[window][ds]['test']['df']
               Required only for _trg variants to count boolean columns exactly.
    window   : window key (e.g. 'w1') used to look up in `data`
    stock_dim: number of tickers (default 30)
    """
    from utils.config import INDICATORS_BASE  # local import to avoid circular deps

    def _n_ind(ds: str) -> int:
        base = ds.removeprefix("flt_")
        if base.endswith("_trg"):
            # Try exact boolean column count from loaded data
            if data is not None and window is not None:
                w_data = data.get(window, {})
                for key in (ds, base[:-4]):  # try filtered then base
                    entry = w_data.get(key)
                    if entry is not None:
                        df = entry.get("test", {}).get("df")
                        if df is not None:
                            return len(df.select_dtypes(include=["bool", "boolean"]).columns)
            # Fallback: count trigger-type cols in the base indicator list
            base2 = base[:-4]
            return sum(1 for c in INDICATORS_BASE.get(base2, [])
                       if _TRIG_COL_PAT.search(c))
        return len(INDICATORS_BASE.get(base, []))

    n_all = len(INDICATORS_BASE.get("all", []))
    ss_all = 1 + 2 * stock_dim + n_all * stock_dim

    rows = []
    for ds in datasets:
        n_ind = _n_ind(ds)
        ss    = 1 + 2 * stock_dim + n_ind * stock_dim
        delta = ss - ss_all
        pct   = delta / ss_all * 100 if ss_all > 0 else float("nan")
        rows.append({
            "Dataset":      ds,
            "Family":       _ds_family(ds),
            "N_Indicators": n_ind,
            "State_Space":  ss,
            "Δ_vs_all":     delta,
            "Reduction_%":  round(pct, 1),
        })

    df = pd.DataFrame(rows).set_index("Dataset")

    if save:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "state_space_reduction.csv")
        df.to_csv(path)
        print(f"Saved: {path}")

    return df
