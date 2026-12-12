"""
Trading-date fraction experiment: schedule generator, manifest and checks, and the
evaluation path (step 3).

Protocol (prespecified, authoritative):
/home/main/Dropbox/phd/ResearchFinRL/paper/docs/experiments/trading_date_fraction_protocol.md
(Section 4 "Random schedules", Section 5 check A4).

This module holds the step-2 code (random schedules and the schedule manifest) and the
step-3 evaluation path (`load_policy`, `evaluate_schedule`: one rollout, both valuations of
protocol Section 3a). The step-4 analysis code (contrast curves, block aggregation, theta and b, Holm
families, summary tables, completeness check C1, Monte Carlo diagnostic C2) is the last section of this
module ("Step 4: analysis"); it is pure pandas/numpy/scipy, free of notebook state and of any
dependency on trained models, and runs on the runs table `tdf_runs.csv`.

Specification (fixed):
  * families 'moving_average' and 'bollinger'; windows 'w1', 'w4', 'w3';
    seeds 42, 123, 456, 789, 1234; draws numbered 1..20;
  * ordering seed = int(sha256(f"tdf|{family}|{window}|test|{seed}|{draw}")[:8], 16);
  * ordering = numpy.random.default_rng(ordering_seed).permutation(eligible dates);
  * the schedule with n dates = the first n dates of the ordering, sorted
    chronologically (so every smaller schedule is contained in every larger one);
  * n_f = floor(f*N + 0.5) for f in 0.1, 0.2, 0.4, 0.6, 0.8; 'obs' = the family's
    crossover-date count in that window; 'daily' = all N eligible dates (not stored
    as a draw).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import math
import pickle
import time
import warnings
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

FAMILIES = ('moving_average', 'bollinger')
WINDOWS = ('w1', 'w4', 'w3')
SEEDS = (42, 123, 456, 789, 1234)
DRAWS = tuple(range(1, 21))

FRACTIONS = {'f10': Fraction('0.1'), 'f20': Fraction('0.2'), 'f40': Fraction('0.4'),
             'f60': Fraction('0.6'), 'f80': Fraction('0.8')}
LABELS = ('f10', 'f20', 'f40', 'f60', 'f80', 'obs')
COUNT_COLUMNS = tuple(f'n_{label}' for label in LABELS)
MANIFEST_COLUMNS = ('family', 'window', 'seed', 'draw', 'ordering_seed', 'N',
                    *COUNT_COLUMNS, 'ordering', 'checksum')
KEY_COLUMNS = ('family', 'window', 'seed', 'draw')
INT_COLUMNS = ('seed', 'draw', 'ordering_seed', 'N', *COUNT_COLUMNS)


def ordering_seed(family: str, window: str, seed: int, draw: int) -> int:
    key = f"tdf|{family}|{window}|test|{seed}|{draw}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def eligible_dates(daily_test_df: pd.DataFrame, n_tickers: int = 30) -> list[str]:
    """Dates of the daily test split on which all `n_tickers` tickers have a row,
    as sorted 'YYYY-MM-DD' strings."""
    per_date = daily_test_df.groupby('date')['tic'].count()
    return sorted(str(d) for d in per_date[per_date == n_tickers].index)


def target_counts(N: int, obs: int) -> dict[str, int]:
    """Number of dates per label: n_f = floor(f*N + 0.5) (exact arithmetic) and obs."""
    counts = {label: int(math.floor(f * N + Fraction(1, 2))) for label, f in FRACTIONS.items()}
    counts['obs'] = int(obs)
    return counts


def ordering(eligible: list[str], family: str, window: str, seed: int, draw: int) -> np.ndarray:
    """Random ordering of the (sorted, unique) eligible dates for one draw."""
    dates = np.asarray(eligible)
    assert list(dates) == sorted(set(eligible)), 'eligible dates must be sorted and unique'
    rng = np.random.default_rng(ordering_seed(family, window, seed, draw))
    return rng.permutation(dates)


def schedule_dates(ordering_array, n: int) -> list[str]:
    """First n dates of the ordering, chronologically sorted."""
    return sorted(str(d) for d in list(ordering_array)[:n])


def _checksum(ordering_string: str) -> str:
    return hashlib.sha256(ordering_string.encode()).hexdigest()


def build_manifest(eligible_by_window: dict[str, list[str]],
                   obs_by_family_window: dict[tuple[str, str], int]) -> pd.DataFrame:
    """One row per family x window x seed x draw (2 x 3 x 5 x 20 = 600 rows)."""
    rows = []
    for family in FAMILIES:
        for window in WINDOWS:
            eligible = eligible_by_window[window]
            counts = target_counts(len(eligible), obs_by_family_window[(family, window)])
            for seed in SEEDS:
                for draw in DRAWS:
                    order = ordering(eligible, family, window, seed, draw)
                    joined = ';'.join(str(d) for d in order)
                    row = {'family': family, 'window': window, 'seed': seed, 'draw': draw,
                           'ordering_seed': ordering_seed(family, window, seed, draw),
                           'N': len(eligible)}
                    row.update({f'n_{label}': counts[label] for label in LABELS})
                    row.update({'ordering': joined, 'checksum': _checksum(joined)})
                    rows.append(row)
    return pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))


def read_manifest(path) -> pd.DataFrame:
    """Load a manifest CSV with integer columns restored."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in INT_COLUMNS:
        df[col] = df[col].astype(int)
    return df[list(MANIFEST_COLUMNS)]


def write_or_verify_manifest(manifest: pd.DataFrame, path) -> str:
    """Write `manifest` to `path` if it does not exist; otherwise load the file and
    verify it is identical to `manifest`. An existing manifest is never overwritten.
    Returns 'written' or 'verified'."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(path, index=False, lineterminator='\n')
        return 'written'
    existing = pd.read_csv(path, dtype=str, keep_default_na=False)
    fresh = manifest.astype(str).reset_index(drop=True)
    problems = []
    if list(existing.columns) != list(fresh.columns):
        problems.append(f'columns differ: file {list(existing.columns)} vs fresh {list(fresh.columns)}')
    elif len(existing) != len(fresh):
        problems.append(f'row count differs: file {len(existing)} vs fresh {len(fresh)}')
    else:
        diff = existing != fresh
        if diff.values.any():
            bad_rows = np.flatnonzero(diff.any(axis=1).values)
            bad_cols = [c for c in fresh.columns if diff[c].any()]
            problems.append(f'{len(bad_rows)} rows differ (first row index {bad_rows[0]}) '
                            f'in columns {bad_cols}')
    if problems:
        raise ValueError(f'existing manifest {path} is NOT identical to the freshly built manifest: '
                         + '; '.join(problems) + '. The existing manifest is never overwritten.')
    return 'verified'


def check_schedules(manifest: pd.DataFrame, eligible_by_window: dict[str, list[str]]) -> pd.DataFrame:
    """Protocol check A4: exact counts, nesting, eligible dates only, no duplicates,
    each ordering a permutation of the eligible dates, checksums and ordering seeds
    recompute, and the manifest covers the full family x window x seed x draw grid.
    Returns a summary table per family x window; raises AssertionError on any failure."""
    failures: list[str] = []

    def fail(msg):
        failures.append(msg)

    if list(manifest.columns) != list(MANIFEST_COLUMNS):
        raise AssertionError(f'A4 failed: manifest columns {list(manifest.columns)}')
    expected_keys = {(f, w, s, d) for f in FAMILIES for w in eligible_by_window
                     for s in SEEDS for d in DRAWS}
    keys = list(zip(manifest['family'], manifest['window'], manifest['seed'].astype(int),
                    manifest['draw'].astype(int)))
    if len(keys) != len(set(keys)):
        fail('duplicate family x window x seed x draw rows')
    if set(keys) != expected_keys:
        fail(f'row grid differs from the full grid: {len(set(keys) - expected_keys)} unexpected, '
             f'{len(expected_keys - set(keys))} missing')

    n_by_group: dict[tuple[str, str], set] = {}
    for r in manifest.itertuples(index=False):
        tag = f'{r.family}/{r.window}/seed{r.seed}/draw{r.draw}'
        if r.window not in eligible_by_window:
            fail(f'{tag}: unknown window')
            continue
        eligible = eligible_by_window[r.window]
        eligible_set = set(eligible)
        order = r.ordering.split(';')
        n_by_group.setdefault((r.family, r.window), set()).add(int(r.n_obs))
        if int(r.ordering_seed) != ordering_seed(r.family, r.window, int(r.seed), int(r.draw)):
            fail(f'{tag}: ordering seed does not recompute')
        if r.checksum != _checksum(r.ordering):
            fail(f'{tag}: checksum does not recompute')
        if int(r.N) != len(eligible):
            fail(f'{tag}: N={r.N} != {len(eligible)} eligible dates')
        if len(order) != len(set(order)):
            fail(f'{tag}: ordering has duplicate dates')
        if sorted(order) != list(eligible):
            fail(f'{tag}: ordering is not a permutation of the eligible dates')
            continue
        if not set(order) <= eligible_set:
            fail(f'{tag}: ordering contains non-eligible dates')
        expected_counts = target_counts(len(eligible), int(r.n_obs))
        schedules = {}
        for label in LABELS:
            n = int(getattr(r, f'n_{label}'))
            if n != expected_counts[label]:
                fail(f'{tag}: n_{label}={n} != expected {expected_counts[label]}')
            sched = schedule_dates(order, n)
            if len(sched) != n:
                fail(f'{tag}: schedule {label} has {len(sched)} dates, expected {n}')
            if len(set(sched)) != len(sched):
                fail(f'{tag}: schedule {label} has duplicate dates')
            if not set(sched) <= eligible_set:
                fail(f'{tag}: schedule {label} contains non-eligible dates')
            if sched != sorted(sched):
                fail(f'{tag}: schedule {label} is not chronological')
            schedules[label] = set(sched)
        for a, b in combinations(LABELS, 2):
            small, large = (a, b) if len(schedules[a]) <= len(schedules[b]) else (b, a)
            if not schedules[small] <= schedules[large]:
                fail(f'{tag}: schedule {small} is not a subset of schedule {large}')
    for (family, window), obs_values in n_by_group.items():
        if len(obs_values) != 1:
            fail(f'{family}/{window}: n_obs is not constant ({sorted(obs_values)})')

    if failures:
        shown = failures[:20]
        raise AssertionError(f'A4 failed with {len(failures)} problem(s):\n  ' + '\n  '.join(shown)
                             + ('\n  ...' if len(failures) > len(shown) else ''))

    rows = []
    for (family, window), g in manifest.groupby(['family', 'window'], sort=False):
        first = g.iloc[0]
        rows.append({'family': family, 'window': window, 'orderings': len(g), 'N': int(first['N']),
                     **{c: int(first[c]) for c in COUNT_COLUMNS}, 'all checks': 'PASS'})
    return pd.DataFrame(rows)


def schedule_gap_stats(manifest: pd.DataFrame, eligible_by_window: dict[str, list[str]]) -> pd.DataFrame:
    """Descriptive statistics per ordering and label (plus the daily schedule).

    first_gap: trading days (eligible dates) from the window's first eligible date to the
    schedule's first date, i.e. the days before any position can be held.
    mean_gap: mean number of trading days between consecutive schedule dates
    ((last index - first index) / (n - 1))."""
    rows = []
    for r in manifest.itertuples(index=False):
        eligible = eligible_by_window[r.window]
        position = {d: i for i, d in enumerate(eligible)}
        order = r.ordering.split(';')
        for label in LABELS:
            n = int(getattr(r, f'n_{label}'))
            idx = sorted(position[d] for d in order[:n])
            rows.append({'family': r.family, 'window': r.window, 'seed': int(r.seed), 'draw': int(r.draw),
                         'label': label, 'n': n, 'first_gap': idx[0],
                         'mean_gap': (idx[-1] - idx[0]) / (n - 1) if n > 1 else float('nan')})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 3: evaluation path (protocol Sections 3, 3a and 4)
# ---------------------------------------------------------------------------
# One rollout = one policy on one schedule, evaluated under BOTH valuations of protocol
# Section 3a from the same environment run:
#   * legacy    : reconstruct_daily_curve on FinRL's own (aliased) env.state_memory, the
#                 convention of the existing exports that came from run_prediction_vecnorm_reconstructed;
#   * corrected : reconstruct_daily_curve_corrected on a copy of env.state taken after every
#                 step (entry k = position after the trade on d_k).
# The loop replicates utils.common.run_prediction_vecnorm_reconstructed exactly (same
# df preparation, same env kwargs, VecNormalize with training=False and norm_reward=False,
# deterministic predict, the same n_steps iterations); the only additions are the
# per-step state copies and a model/VecNormalize load that is done once per policy.

MONEY_RTOL = 1e-6          # corrected curve vs FinRL's asset_memory on selected dates
RETURN_RTOL = 1e-9         # legacy vs corrected final value (Return%)


@dataclass
class LoadedPolicy:
    """A saved SB3 model plus the bytes of its VecNormalize statistics.

    The VecNormalize pickle is read once; every rollout un-pickles a fresh copy from the
    bytes and attaches it to a new environment (exactly what VecNormalize.load does), so no
    normalisation state can leak between rollouts."""
    model: object
    vecnorm_bytes: bytes
    indicators: list
    name: str = ''


def load_policy(model_path, vecnorm_path, algo_cls, indicators, device='cpu', name='') -> LoadedPolicy:
    """Load an SB3 model and its VecNormalize statistics once (protocol Section 4: a faster
    helper that loads each model once is allowed if it gives identical results)."""
    model = algo_cls.load(str(model_path), device=device)
    vecnorm_bytes = Path(vecnorm_path).read_bytes()
    return LoadedPolicy(model=model, vecnorm_bytes=vecnorm_bytes, indicators=list(indicators),
                        name=name or Path(str(model_path)).name)


def _env_kwargs_quiet(df, indicators) -> dict:
    """utils.common.make_env_kwargs without its print()."""
    from utils.common import make_env_kwargs
    with contextlib.redirect_stdout(io.StringIO()):
        return make_env_kwargs(df, indicators)


def select_schedule_rows(daily_df: pd.DataFrame, schedule_dates, stock_dim: int | None = None) -> pd.DataFrame:
    """Rows of the daily test dataframe on the schedule's dates (all tickers); checks that the
    selection contains exactly the schedule's dates, each with a full ticker panel."""
    wanted = {str(d) for d in schedule_dates}
    sparse = daily_df[daily_df['date'].astype(str).isin(wanted)].copy()
    found = set(sparse['date'].astype(str).unique())
    if found != wanted:
        raise ValueError(f'{len(wanted - found)} schedule dates are missing from the daily dataframe '
                         f'and {len(found - wanted)} are unexpected')
    if stock_dim is not None:
        counts = sparse.groupby('date')['tic'].nunique()
        if not (counts == stock_dim).all():
            raise ValueError('some schedule dates do not have a full ticker panel')
    return sparse


def _rollout(policy: LoadedPolicy, sparse_df: pd.DataFrame) -> dict:
    """Replicates run_prediction_vecnorm_reconstructed's environment loop and, in addition,
    copies env.state after every non-terminal step.

    DummyVecEnv resets the environment on the terminal step (which clears asset_memory,
    date_memory and actions_memory), so everything is captured at i == n_steps - 2, before
    that step; the snapshots are taken for steps 0 .. n_steps-2 only."""
    import torch
    from stable_baselines3.common.vec_env import VecNormalize
    from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv

    env_kwargs = _env_kwargs_quiet(sparse_df, policy.indicators)
    df_eval = sparse_df.copy().sort_values(['date', 'tic'], ignore_index=True)
    df_eval['day'] = df_eval['date'].factorize()[0]
    df_indexed = df_eval.set_index('day')

    plain_env = StockTradingEnv(df=df_indexed, **env_kwargs)
    test_venv, _ = plain_env.get_sb_env()
    assert test_venv.envs[0] is plain_env
    vecnorm = pickle.loads(policy.vecnorm_bytes)
    vecnorm.set_venv(test_venv)
    vecnorm.training = False
    vecnorm.norm_reward = False

    n_steps = len(plain_env.df.index.unique())
    if n_steps < 2:
        raise ValueError('a schedule needs at least two dates (n dates give n-1 decisions)')
    obs = vecnorm.reset()
    snapshots = []
    captured = None
    with torch.no_grad():
        for i in range(n_steps):
            action, _ = policy.model.predict(obs, deterministic=True)
            obs, _, _, _ = vecnorm.step(action)
            if i <= n_steps - 2:
                snapshots.append(np.array(plain_env.state, dtype=float))
            if i == n_steps - 2:
                captured = {
                    'date_memory': list(plain_env.date_memory),
                    'state_memory': list(plain_env.state_memory),      # FinRL's aliased entries
                    'asset_memory': [float(v) for v in plain_env.asset_memory],
                    'actions_memory': [np.array(a) for a in plain_env.actions_memory],
                }
    captured['snapshots'] = snapshots
    captured['env_kwargs'] = env_kwargs
    captured['n_steps'] = n_steps
    return captured


def curve_metrics(curve: pd.Series) -> dict:
    """Return%, Sharpe, MaxDD% of a daily equity curve (utils.tables.compute_metrics).
    Protocol Section 3: a curve with zero volatility (an all-cash run) keeps its return and
    gets Sharpe = NaN."""
    from utils.tables import compute_metrics
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        m = compute_metrics(curve)
    daily_ret = curve.pct_change().dropna()
    sharpe = float(m['Sharpe'])
    if not (daily_ret.std() > 0):
        sharpe = float('nan')
    return {'Return%': float(m['Return%']), 'Sharpe': sharpe, 'MaxDD%': float(m['MaxDD%'])}


def count_trades(holdings_levels: np.ndarray) -> int:
    """Ticker-level trades: every change in a ticker's holdings along the rows of
    `holdings_levels` (first row = the holdings BEFORE the first trade, normally zeros).
    This is utils.tables.compute_trade_stats(...)['total_trades'], the rule of all existing exports."""
    from utils.tables import compute_trade_stats
    return int(compute_trade_stats(pd.DataFrame(np.asarray(holdings_levels, dtype=float)))['total_trades'])


def evaluate_schedule(policy: LoadedPolicy, daily_df: pd.DataFrame, schedule_dates,
                      full_price_wide: pd.DataFrame, full_dates, keep_raw: bool = False) -> dict:
    """One rollout of `policy` on `schedule_dates` (rows taken from `daily_df`), both valuations.

    Parameters
    ----------
    policy          : LoadedPolicy (indicator columns in policy.indicators).
    daily_df        : daily test dataframe of the window (the mvx2 / bollx data); restricted here to the
                      schedule's dates (protocol step 1, section 6b: crossover-date rows equal daily rows).
    schedule_dates  : the dates on which the policy may act (n dates give n-1 decisions).
    full_price_wide : (date x ticker) close prices of the full daily calendar (build_full_price_wide).
    full_dates      : that calendar's DatetimeIndex.

    Returns a dict with keys n_dates, n_decisions, all_cash, 'legacy' and 'corrected'; each of the last
    two holds Return%, Sharpe, MaxDD%, trades, invested_fraction (mean over the daily calendar, as a
    fraction in [0, 1]). With keep_raw=True also 'raw' (curves, FinRL memories, snapshots).

    Assertions: the corrected curve equals FinRL's asset_memory on every selected date (relative
    tolerance MONEY_RTOL), and legacy and corrected give the same final account value (so the same Return%).
    """
    from utils.common import (reconstruct_daily_curve, reconstruct_daily_curve_corrected,
                              legacy_invested_fraction_series)

    full_dates = pd.DatetimeIndex(full_dates)
    stock_dim = full_price_wide.shape[1]
    sparse_df = select_schedule_rows(daily_df, schedule_dates, stock_dim=stock_dim)
    r = _rollout(policy, sparse_df)
    date_mem, aliased, snaps = r['date_memory'], r['state_memory'], r['snapshots']
    initial = r['env_kwargs']['initial_amount']
    n_dates = len(date_mem)
    assert n_dates == r['n_steps'] == len(set(str(d) for d in schedule_dates))
    assert len(snaps) == len(aliased) == n_dates - 1

    # ---- legacy valuation: FinRL's aliased state_memory, existing sparse-path conventions ----
    legacy_curve = reconstruct_daily_curve(date_mem, aliased, stock_dim, initial, full_price_wide, full_dates)
    assert legacy_curve.index.min() == full_dates.min() and legacy_curve.index.max() == full_dates.max()
    legacy_inv = float(legacy_invested_fraction_series(date_mem, aliased, stock_dim, initial,
                                                       full_price_wide, full_dates).mean())
    legacy_holdings = np.vstack([np.zeros(stock_dim)] +
                                [np.asarray(s, dtype=float)[1 + stock_dim:1 + 2 * stock_dim] for s in aliased])
    legacy = {**curve_metrics(legacy_curve), 'trades': count_trades(legacy_holdings), 'invested_fraction': legacy_inv}

    # ---- corrected valuation: per-step snapshots ----
    corr = reconstruct_daily_curve_corrected(date_mem, snaps, stock_dim, initial, full_price_wide, full_dates)
    corr_curve = corr['total_value']
    snap_holdings = np.vstack([np.zeros(stock_dim)] +
                              [s[1 + stock_dim:1 + 2 * stock_dim] for s in snaps])
    corrected = {**curve_metrics(corr_curve), 'trades': count_trades(snap_holdings),
                 'invested_fraction': float(corr['invested_fraction'].mean())}

    # ---- assertions (protocol Section 5, B) ----
    selected_ts = pd.to_datetime(date_mem)
    np.testing.assert_allclose(corr_curve.loc[selected_ts].values, np.asarray(r['asset_memory']),
                               rtol=MONEY_RTOL, atol=0.0,
                               err_msg='corrected curve differs from FinRL asset_memory on selected dates')
    np.testing.assert_allclose(legacy_curve.iloc[-1], corr_curve.iloc[-1], rtol=RETURN_RTOL, atol=0.0,
                               err_msg='legacy and corrected final account value differ')
    np.testing.assert_allclose(legacy_curve.iloc[0], corr_curve.iloc[0], rtol=0.0, atol=0.0)

    out = {'n_dates': n_dates, 'n_decisions': n_dates - 1,
           'all_cash': bool(not np.any(snap_holdings != 0)),
           'legacy': legacy, 'corrected': corrected}
    if keep_raw:
        out['raw'] = {'legacy_curve': legacy_curve, 'corrected_frame': corr, 'date_memory': date_mem,
                      'state_memory': aliased, 'snapshots': snaps, 'asset_memory': r['asset_memory'],
                      'actions_memory': r['actions_memory'], 'legacy_holdings': legacy_holdings,
                      'corrected_holdings': snap_holdings, 'initial_amount': initial}
    return out


def evaluate_many(policy: LoadedPolicy, daily_df: pd.DataFrame, schedules: dict,
                  full_price_wide: pd.DataFrame, full_dates) -> dict:
    """Evaluate one loaded policy on many schedules {label: dates}. Returns {label: (result, seconds)}."""
    out = {}
    for label, dates in schedules.items():
        t0 = time.perf_counter()
        res = evaluate_schedule(policy, daily_df, dates, full_price_wide, full_dates)
        out[label] = (res, time.perf_counter() - t0)
    return out


def timing_task(task: dict) -> dict:
    """Process-pool worker used for the runtime estimate: load one checkpoint, evaluate it on the given
    schedules, return timings only (no metric values). `task` holds model_path, vecnorm_path, algo,
    indicators, daily_df, full_price_wide, full_dates and schedules {label: dates}."""
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import A2C, PPO, SAC
    algo_cls = {'a2c': A2C, 'ppo': PPO, 'sac': SAC}[task['algo']]
    t0 = time.perf_counter()
    policy = load_policy(task['model_path'], task['vecnorm_path'], algo_cls, task['indicators'])
    load_s = time.perf_counter() - t0
    res = evaluate_many(policy, task['daily_df'], task['schedules'], task['full_price_wide'], task['full_dates'])
    return {'name': task.get('name', ''), 'algo': task['algo'], 'load_s': load_s,
            'rollout_s': {label: sec for label, (_, sec) in res.items()}}


# =====================================================================================================
# Step 4: analysis
# =====================================================================================================
# Protocol Sections 2, 3, 4 ("Aggregation", "Multiple testing"), 5C and 7. Pure pandas/numpy/scipy: input
# is the runs table `tdf_runs.csv` (one row per rollout and valuation), output are the tables
# `tdf_blocks.csv` and `tdf_summary.csv` plus the check-C1 report and the check-C2 diagnostic.
# Only `valuation == 'corrected'` rows are analysed.
#
# Pipeline (each stage is a function and can be used alone):
#   paired_differences  runs -> one row per paired run difference (question, contrast, label, draw, 5 metrics)
#   block_values        mean over draws within (block, algo, label), then mean over the three algos
#   block_statistics    per block: value at each label, level theta, trend b           -> `tdf_blocks`
#   summarize           t intervals, pooled (15 blocks of a family) and per window, Holm -> `tdf_summary`
#   monte_carlo_ratio   check C2
#   analyse             all of the above on a runs table
#
# Column conventions of the output tables. `contrast` is the policy or contrast name (e.g. 'DC-DI').
# `statistic` is 'level' (theta), 'trend' (b per 10 pp of fraction), 'crossover_point' (Q3), 'estimate'
# (Q4), or 'at_<label>' (the block value at one fraction or label).
from collections import OrderedDict

from scipy import stats

try:                                                  # package import (notebook, tests)
    from .seed_paired_stats import holm
except ImportError:                                   # module put on sys.path directly
    from seed_paired_stats import holm

ALGOS = ('a2c', 'ppo', 'sac')
POLICIES = ('DI', 'DC', 'EC', 'RC')
SCHEDULES = ('daily', 'crossover', 'random')
VALUATIONS = ('corrected', 'legacy')
RUN_COLUMNS = ('family', 'window', 'seed', 'algo', 'policy', 'schedule', 'label', 'fraction', 'n_dates',
               'draw', 'valuation', 'all_cash', 'Return%', 'Sharpe', 'MaxDD%', 'trades', 'invested_fraction')
# metric in the runs table -> (factor applied to every difference, reported unit)
METRICS = OrderedDict([('Return%', (1.0, 'pp')), ('Sharpe', (1.0, 'Sharpe units')), ('MaxDD%', (1.0, 'pp')),
                       ('trades', (1.0, 'trades')), ('invested_fraction', (100.0, 'pp'))])
REDUCED = ('f10', 'f20', 'f40', 'f60', 'f80')
CURVE = REDUCED + ('daily',)                          # the six points of every contrast curve
CURVE_F = {'f10': 0.1, 'f20': 0.2, 'f40': 0.4, 'f60': 0.6, 'f80': 0.8, 'daily': 1.0}   # nominal, not n/N
BLOCK = ['family', 'window', 'seed']
PAIR_KEY = ['family', 'window', 'seed', 'algo']
DEFAULT_OUT_DIR = Path('tables_mv2boll/trading_date_fraction/v1')
BLOCK_COLUMNS = ('question', 'metric', 'family', 'contrast', 'window', 'seed', 'statistic', 'value',
                 'n_pairs', 'n_dropped_pairs')
SUMMARY_COLUMNS = ('question', 'metric', 'unit', 'family', 'contrast', 'statistic', 'scope', 'n_blocks',
                   'estimate', 'ci_low', 'ci_high', 'p', 'p_holm', 'holm_family', 'holm_m', 'tested',
                   'n_dropped_pairs')
MC_COLUMNS = ('question', 'metric', 'family', 'contrast', 'label', 'n_blocks', 'mc_se', 'between_block_sd',
              'ratio')


def _spec(question, name, left, right, labels, ref=None, curve=True, tested=()):
    """One contrast. At each label x the pair is (left policy @ x) - (right policy @ (ref or x)).
    `curve`: the labels REDUCED + daily form a curve with a level and a trend. `tested`: the statistics that
    enter Holm (pooled only)."""
    return dict(question=question, name=name, left=left, right=right, labels=tuple(labels), ref=ref,
                curve=curve, tested=tuple(tested))


SPECS = ([_spec('Q1', 'DC-DI', 'DC', 'DI', CURVE + ('obs',), tested=('level', 'trend'))]
         + [_spec('Q2', f'{p}@f-{p}@daily', p, p, CURVE, ref='daily',
                  tested=('level', 'trend') if p in ('DI', 'DC') else ()) for p in POLICIES]
         + [_spec('Q3', 'EC-RC', 'EC', 'RC', CURVE + ('crossover',),
                  tested=('level', 'trend', 'crossover_point'))]
         + [_spec('Q4', f'{p}@obs-{p}@crossover', p, p, ('obs',), ref='crossover', curve=False,
                  tested=('estimate',)) for p in ('DI', 'DC')]
         + [_spec('X', 'EC-DC', 'EC', 'DC', CURVE), _spec('X', 'RC-DC', 'RC', 'DC', CURVE)])


def _stat_name(spec, label):
    if label == 'crossover':
        return 'crossover_point'
    return f'at_{label}' if spec['curve'] else 'estimate'


def _as_bool(series):
    if series.dtype == object:
        series = series.map({True: True, False: False, 'True': True, 'False': False})
    return series.astype(bool)


def _sorted(df, specs, columns):
    """Stable, readable row order: spec order of the contrasts, then family, metric, statistic, scope."""
    order = {'contrast': [sp['name'] for sp in specs], 'family': list(FAMILIES), 'metric': list(METRICS),
             'statistic': ['level', 'trend', 'crossover_point', 'estimate'] + [f'at_{lab}' for lab in CURVE + ('obs',)],
             'window': list(WINDOWS), 'scope': ['pooled'] + list(WINDOWS)}
    def key(col):
        return col.map({v: i for i, v in enumerate(order[col.name])}) if col.name in order else col
    return df.sort_values(columns, key=key, kind='stable', ignore_index=True)


# ---------------------------------------------------------------------------------------------- check C1
def check_runs_complete(runs: pd.DataFrame, window: str) -> dict:
    """Check C1 (protocol Section 5C) for one window, corrected valuation. Raises ValueError listing every
    failure. Requires: 14,640 rows; unique key (family, window, seed, algo, policy, label, draw, valuation);
    every expected key present and no other; no missing Return%, MaxDD%, trades, invested_fraction;
    Sharpe NaN exactly where all_cash is True. Also checks that schedule matches label and that
    invested_fraction lies in [0, 1]. Returns the report as a dict."""
    missing_cols = [c for c in RUN_COLUMNS if c not in runs.columns]
    if missing_cols:
        raise ValueError(f'C1 {window}: runs table lacks columns {missing_cols}')
    df = runs[(runs['window'] == window) & (runs['valuation'] == 'corrected')]
    cells = [('daily', 0), ('crossover', 0)] + [(lab, d) for lab in LABELS for d in DRAWS]
    expected = pd.MultiIndex.from_tuples(
        [(f, window, s, a, p, lab, d) for f in FAMILIES for s in SEEDS for a in ALGOS for p in POLICIES
         for lab, d in cells], names=['family', 'window', 'seed', 'algo', 'policy', 'label', 'draw'])
    key = ['family', 'window', 'seed', 'algo', 'policy', 'label', 'draw']
    got = pd.MultiIndex.from_frame(df[key])
    all_cash = _as_bool(df['all_cash']).to_numpy()
    sharpe_nan = df['Sharpe'].isna().to_numpy()
    sched_ok = df['schedule'].eq(np.where(df['label'] == 'daily', 'daily',
                                          np.where(df['label'] == 'crossover', 'crossover', 'random')))
    required = ['Return%', 'MaxDD%', 'trades', 'invested_fraction']
    report = dict(window=window, n_rows=len(df), n_expected=len(expected),
                  n_duplicate_keys=int(got.duplicated().sum()),
                  n_missing_keys=len(expected.difference(got)), n_unexpected_keys=len(got.difference(expected)),
                  n_missing_values=int(df[required].isna().sum().sum()),
                  n_sharpe_nan=int(sharpe_nan.sum()), n_all_cash=int(all_cash.sum()),
                  n_sharpe_nan_without_all_cash=int((sharpe_nan & ~all_cash).sum()),
                  n_all_cash_with_sharpe=int((all_cash & ~sharpe_nan).sum()),
                  n_schedule_label_mismatch=int((~sched_ok).sum()),
                  n_invested_outside_01=int(((df['invested_fraction'] < -1e-9)
                                            | (df['invested_fraction'] > 1 + 1e-9)).sum()))
    failures = [f'{k}={v}' for k, v in report.items()
                if k in ('n_duplicate_keys', 'n_missing_keys', 'n_unexpected_keys', 'n_missing_values',
                         'n_sharpe_nan_without_all_cash', 'n_all_cash_with_sharpe',
                         'n_schedule_label_mismatch', 'n_invested_outside_01') and v]
    if report['n_rows'] != report['n_expected']:
        failures.insert(0, f"n_rows={report['n_rows']} (expected {report['n_expected']})")
    if failures:
        raise ValueError(f'C1 failed for window {window}: ' + '; '.join(failures))
    return report


# --------------------------------------------------------------------------------- paired differences
def _cell(runs, policy, label):
    d = runs[(runs['policy'] == policy) & (runs['label'] == label)]
    if d.empty:
        raise ValueError(f'No corrected runs for policy {policy} at label {label}')
    return d[PAIR_KEY + ['draw'] + list(METRICS)]


def paired_differences(runs: pd.DataFrame, specs=SPECS) -> pd.DataFrame:
    """Run-level paired differences (left - right) for every contrast in `specs`, corrected valuation only.

    Pairing key: family, window, seed, algo, plus the draw when both sides have draws; a single fixed run
    (daily or crossover) is paired with every draw of the other side. Differences are multiplied by the
    metric's scale (invested fraction in percentage points). A NaN Sharpe on either side gives a NaN
    difference, which later stages drop and count; any other NaN raises."""
    corrected = runs[runs['valuation'] == 'corrected']
    frames = []
    for spec in specs:
        for label in spec['labels']:
            left = _cell(corrected, spec['left'], label)
            right = _cell(corrected, spec['right'], spec['ref'] or label)
            left_draws, right_draws = left['draw'].max() > 0, right['draw'].max() > 0
            if left_draws and right_draws:                         # draw-by-draw pairs
                m = left.merge(right, on=PAIR_KEY + ['draw'], suffixes=('_l', '_r'), validate='one_to_one')
                draw = m['draw']
            else:                                                  # one fixed run paired with every draw
                m = left.merge(right, on=PAIR_KEY, suffixes=('_l', '_r'),
                               validate='many_to_one' if left_draws else
                               ('one_to_many' if right_draws else 'one_to_one'))
                draw = np.maximum(m['draw_l'], m['draw_r'])
            if len(m) != max(len(left), len(right)):
                raise ValueError(f"Unmatched pairs in {spec['name']} at {label}: {len(m)} of "
                                 f'{len(left)} / {len(right)} runs')
            out = m[PAIR_KEY].copy()
            out['draw'] = draw
            for metric, (scale, _) in METRICS.items():
                out[metric] = (m[f'{metric}_l'] - m[f'{metric}_r']) * scale
                if metric != 'Sharpe' and out[metric].isna().any():
                    raise ValueError(f"NaN {metric} difference in {spec['name']} at {label}")
            out.insert(0, 'label', label)
            out.insert(0, 'contrast', spec['name'])
            out.insert(0, 'question', spec['question'])
            frames.append(out)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------------- block aggregation
def block_values(pairs: pd.DataFrame) -> pd.DataFrame:
    """Mean over the valid draws within (block, algo, label), then mean over the algos with a valid value.
    Long table: question, contrast, family, window, seed, label, metric, value (NaN if no valid pair),
    n_pairs, n_dropped_pairs (NaN-difference pairs, Sharpe only)."""
    metrics = list(METRICS)
    keys = ['question', 'contrast', 'family', 'window', 'seed', 'label']
    per_algo = pairs.groupby(keys + ['algo'], sort=False)[metrics].mean()          # draws first
    value = per_algo.groupby(keys, sort=False).mean()                              # then algos
    total = pairs.groupby(keys, sort=False).size()
    valid = pairs.groupby(keys, sort=False)[metrics].count()
    out = []
    for metric in metrics:
        out.append(pd.DataFrame({'metric': metric, 'value': value[metric], 'n_pairs': total,
                                 'n_dropped_pairs': total - valid[metric]}).reset_index())
    return pd.concat(out, ignore_index=True)


def block_statistics(bv: pd.DataFrame, specs=SPECS) -> pd.DataFrame:
    """Per block: the value at each label, and for curves the level theta (mean over the five reduced
    fractions) and the trend b (OLS slope over the six nominal fractions, times 0.1 = per 10 pp). theta is
    NaN if a reduced point is NaN; b is NaN if any of the six points is NaN. Returns BLOCK_COLUMNS."""
    idx = ['family', 'window', 'seed', 'metric']
    x = np.array([CURVE_F[lab] for lab in CURVE])
    xc = x - x.mean()
    frames = []
    for spec in specs:
        sub = bv[(bv['question'] == spec['question']) & (bv['contrast'] == spec['name'])]
        if sub.empty:
            raise ValueError(f"No block values for {spec['question']} {spec['name']}")
        val = sub.pivot(index=idx, columns='label', values='value')
        npair = sub.pivot(index=idx, columns='label', values='n_pairs')
        ndrop = sub.pivot(index=idx, columns='label', values='n_dropped_pairs')

        def add(statistic, values, labels):
            frames.append(pd.DataFrame({'question': spec['question'], 'contrast': spec['name'],
                                        'statistic': statistic, 'value': values,
                                        'n_pairs': npair[list(labels)].sum(axis=1),
                                        'n_dropped_pairs': ndrop[list(labels)].sum(axis=1)}).reset_index())
        for label in spec['labels']:
            add(_stat_name(spec, label), val[label], [label])
        if spec['curve']:
            absent = [lab for lab in CURVE if lab not in val.columns]
            if absent:
                raise ValueError(f"{spec['name']}: curve labels missing: {absent}")
            y = val[list(CURVE)].to_numpy()
            add('level', pd.Series(y[:, :5].mean(axis=1), index=val.index), REDUCED)
            add('trend', pd.Series((xc * y).sum(axis=1) / (xc ** 2).sum() * 0.1, index=val.index), CURVE)
    out = pd.concat(frames, ignore_index=True)[list(BLOCK_COLUMNS)]
    return _sorted(out, specs, ['question', 'contrast', 'family', 'metric', 'statistic', 'window', 'seed'])


# ---------------------------------------------------------------------------------------- inference
def contrast(values) -> dict:
    """Mean of the block values with a 95% Student-t interval and a two-sided p, as `contrast()` in
    docs/analysis/feature_timing_returns.py (`ttest_1samp(values, 0)`, `confidence_interval()`).
    NaN blocks are dropped (n_blocks counts the rest). With one block only the estimate is reported;
    with zero variance the interval collapses to [estimate, estimate] and p is NaN (undefined)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    out = dict(n_blocks=len(v), estimate=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan)
    if len(v) == 0:
        return out
    out['estimate'] = float(v.mean())
    if len(v) < 2:
        return out
    if np.ptp(v) == 0:
        out['ci_low'] = out['ci_high'] = out['estimate']
        return out
    test = stats.ttest_1samp(v, 0)
    ci = test.confidence_interval()
    out.update(ci_low=float(ci.low), ci_high=float(ci.high), p=float(test.pvalue))
    return out


def summarize(blocks: pd.DataFrame, specs=SPECS) -> pd.DataFrame:
    """`tdf_summary`: one row per question, metric, family, contrast, statistic and scope (pooled = all
    blocks of the family; w1/w4/w3 = that window's blocks). Holm (`seed_paired_stats.holm`) is applied to
    the pooled tested rows only, separately per (question, metric); the rest are descriptive (tested False,
    p_holm NaN). A NaN p is excluded from its Holm family (holm_m = number of p-values used) with a warning."""
    tested = {(s['question'], s['name']): set(s['tested']) for s in specs}
    windows = [w for w in WINDOWS if w in set(blocks['window'])]
    rows = []
    group_cols = ['question', 'metric', 'family', 'contrast', 'statistic']
    for (question, metric, family, name, statistic), g in blocks.groupby(group_cols, sort=False):
        for scope in ['pooled'] + windows:
            sub = g if scope == 'pooled' else g[g['window'] == scope]
            if sub.empty:
                continue
            rows.append(dict(question=question, metric=metric, unit=METRICS[metric][1], family=family,
                             contrast=name, statistic=statistic, scope=scope, **contrast(sub['value']),
                             tested=bool(scope == 'pooled' and statistic in tested[(question, name)]),
                             n_dropped_pairs=int(sub['n_dropped_pairs'].sum())))
    summary = pd.DataFrame(rows)
    summary['p_holm'] = np.nan
    summary['holm_family'] = pd.Series([None] * len(summary), dtype=object)
    summary['holm_m'] = pd.array([pd.NA] * len(summary), dtype='Int64')
    for (question, metric), g in summary[summary['tested']].groupby(['question', 'metric']):
        usable = g[g['p'].notna()]
        if len(usable) < len(g):
            warnings.warn(f'Holm family {question}|{metric}: {len(g) - len(usable)} NaN p-value(s) excluded')
        summary.loc[usable.index, 'p_holm'] = holm(usable['p'].to_numpy())
        summary.loc[usable.index, 'holm_family'] = f'{question}|{metric}'
        summary.loc[usable.index, 'holm_m'] = len(usable)
    return _sorted(summary[list(SUMMARY_COLUMNS)], specs,
                   ['question', 'contrast', 'family', 'metric', 'statistic', 'scope'])


# ------------------------------------------------------------------------------------------ check C2
def monte_carlo_ratio(pairs: pd.DataFrame, bv: pd.DataFrame | None = None) -> pd.DataFrame:
    """Check C2 (diagnostic only). For each question, metric, family, contrast and label that has draws:
    within each block the SD across draws of the algo-averaged difference, divided by sqrt(number of
    draws), is the Monte Carlo standard error of the block value; `mc_se` is the root mean square of these
    over blocks, `between_block_sd` the SD of the block values across blocks, `ratio` = mc_se / between."""
    if bv is None:
        bv = block_values(pairs)
    drawn = pairs[pairs['draw'] > 0]
    keys = ['question', 'contrast', 'family', 'window', 'seed', 'label']
    per_draw = drawn.groupby(keys + ['draw'], sort=False)[list(METRICS)].mean()    # average over algos
    se = per_draw.groupby(keys, sort=False).agg(['std', 'count'])
    rows = []
    for metric in METRICS:
        s = (se[(metric, 'std')] / np.sqrt(se[(metric, 'count')])).rename('se').reset_index()
        s['se2'] = s['se'] ** 2
        mc = s.groupby(['question', 'contrast', 'family', 'label'], sort=False)['se2'].mean().pow(0.5)
        b = bv[bv['metric'] == metric]
        between = b.groupby(['question', 'contrast', 'family', 'label'], sort=False)['value'].agg(['std', 'count'])
        d = pd.DataFrame({'mc_se': mc}).join(between.rename(columns={'std': 'between_block_sd',
                                                                      'count': 'n_blocks'}))
        d['ratio'] = d['mc_se'] / d['between_block_sd'].where(d['between_block_sd'] > 0)
        d.insert(0, 'metric', metric)
        rows.append(d.reset_index())
    out = pd.concat(rows, ignore_index=True)
    return out[list(MC_COLUMNS)]


# --------------------------------------------------------------------------------------- driver, I/O
def analyse(runs: pd.DataFrame, specs=SPECS, check: bool = True) -> dict:
    """Run the whole analysis on a runs table. With `check`, check C1 must pass for every window present.
    Returns dict(pairs, block_values, blocks, summary, monte_carlo, c1)."""
    c1 = [check_runs_complete(runs, w) for w in WINDOWS if (runs['window'] == w).any()] if check else []
    pairs = paired_differences(runs, specs)
    bv = block_values(pairs)
    blocks = block_statistics(bv, specs)
    return dict(pairs=pairs, block_values=bv, blocks=blocks, summary=summarize(blocks, specs),
                monte_carlo=monte_carlo_ratio(pairs, bv), c1=pd.DataFrame(c1))


def write_tables(blocks, summary, monte_carlo=None, out_dir=DEFAULT_OUT_DIR) -> list:
    """Write tdf_blocks.csv and tdf_summary.csv (and tdf_monte_carlo.csv if given) into `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, frame in (('tdf_blocks.csv', blocks), ('tdf_summary.csv', summary),
                        ('tdf_monte_carlo.csv', monte_carlo)):
        if frame is not None:
            frame.to_csv(out_dir / name, index=False, float_format='%.12g')
            written.append(out_dir / name)
    return written


# ------------------------------------------------------------------------------------ synthetic data
SYNTHETIC_N = {'w1': 213, 'w4': 251, 'w3': 250}
SYNTHETIC_OBS = {('moving_average', 'w1'): 82, ('moving_average', 'w4'): 111, ('moving_average', 'w3'): 105,
                 ('bollinger', 'w1'): 120, ('bollinger', 'w4'): 146, ('bollinger', 'w3'): 170}
_BASE = {'Return%': 5.0, 'Sharpe': 0.5, 'MaxDD%': -10.0, 'trades': 100.0, 'invested_fraction': 0.5}
_NOISE_SCALE = {'Return%': 1.0, 'Sharpe': 0.1, 'MaxDD%': 1.0, 'trades': 5.0, 'invested_fraction': 0.01}


def synthetic_runs(effects=None, noise=1.0, rng_seed=0, shared_noise=None, legacy=False,
                   windows=WINDOWS, families=FAMILIES, seeds=SEEDS, draws=DRAWS) -> pd.DataFrame:
    """SYNTHETIC runs table (the `tdf_runs.csv` schema), complete for the given subsets (default: the full
    3-window grid, 14,640 corrected rows per window). Every metric is a constant plus Gaussian noise
    (`noise` times a per-metric scale) plus planted effects.
    effects: {(policy, label): shift}; a float shifts Return%, a dict {metric: shift} shifts those metrics
             (in the metric's own units, e.g. invested_fraction 0.01 = one percentage point).
    shared_noise: None (independent per row), 'key' (identical for all policies at one family, window, seed,
             algo, label, draw: cancels in same-label contrasts) or 'block' (identical for all rows of one
             family, window, seed, algo: cancels in every contrast).
    legacy: add a 'legacy' valuation copy with shifted Sharpe and trades (to prove it is ignored).
    No run is all-cash. Not related to any real result."""
    cells = [('daily', 'daily', 0), ('crossover', 'crossover', 0)] + [
        (lab, 'random', d) for lab in LABELS for d in draws]
    rows = [(f, w, s, a, p, sched, lab, d) for f in families for w in windows for s in seeds for a in ALGOS
            for p in POLICIES for lab, sched, d in cells]
    df = pd.DataFrame(rows, columns=['family', 'window', 'seed', 'algo', 'policy', 'schedule', 'label', 'draw'])
    rng = np.random.default_rng(rng_seed)
    n = len(df)
    metrics = list(METRICS)
    if shared_noise is None:
        eps = rng.normal(size=(n, len(metrics)))
    else:
        cols = {'key': PAIR_KEY + ['label', 'draw'], 'block': PAIR_KEY}[shared_noise]
        codes = df.groupby(cols, sort=False).ngroup().to_numpy()
        eps = rng.normal(size=(codes.max() + 1, len(metrics)))[codes]
    for j, metric in enumerate(metrics):
        df[metric] = _BASE[metric] + noise * _NOISE_SCALE[metric] * eps[:, j]
    for (policy, label), shift in (effects or {}).items():
        shift = {'Return%': shift} if not isinstance(shift, dict) else shift
        mask = (df['policy'] == policy) & (df['label'] == label)
        for metric, value in shift.items():
            df.loc[mask, metric] += value
    df['invested_fraction'] = df['invested_fraction'].clip(0, 1)
    N = df['window'].map(SYNTHETIC_N)
    obs = pd.Series(list(zip(df['family'], df['window']))).map(SYNTHETIC_OBS)
    df['n_dates'] = np.select(
        [df['label'] == 'daily', df['label'] == 'crossover', df['label'] == 'obs'],
        [N, obs, obs], default=np.floor(df['label'].map(
            {k: float(v) for k, v in FRACTIONS.items()}).fillna(0) * N + 0.5)).astype(int)
    df['fraction'] = df['n_dates'] / N
    df['all_cash'] = False
    df['valuation'] = 'corrected'
    if legacy:
        old = df.copy()
        old['valuation'] = 'legacy'
        old['Sharpe'] += 0.25
        old['trades'] -= 1.0
        df = pd.concat([df, old], ignore_index=True)
    return df[list(RUN_COLUMNS)]
