"""
Trading-date fraction experiment: schedule generator, manifest and checks, and the
evaluation path (step 3).

Protocol (prespecified, authoritative):
/home/main/Dropbox/phd/ResearchFinRL/paper/docs/experiments/trading_date_fraction_protocol.md
(Section 4 "Random schedules", Section 5 check A4).

This module holds the step-2 code (random schedules and the schedule manifest) and the
step-3 evaluation path (`load_policy`, `evaluate_schedule`: one rollout, both valuations of
protocol Section 3a). The step-4 analysis code (contrast curves, block aggregation, theta and b, Holm
families, summary tables) will be added to this same module, so keep it free of
notebook state and of any dependency on trained models.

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
