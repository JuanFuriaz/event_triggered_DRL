"""
Trading-date fraction experiment: schedule generator, manifest and checks.

Protocol (prespecified, authoritative):
/home/main/Dropbox/phd/ResearchFinRL/paper/docs/experiments/trading_date_fraction_protocol.md
(Section 4 "Random schedules", Section 5 check A4).

This module holds the step-2 code (random schedules and the schedule manifest).
The step-4 analysis code (contrast curves, block aggregation, theta and b, Holm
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

import hashlib
import math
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
