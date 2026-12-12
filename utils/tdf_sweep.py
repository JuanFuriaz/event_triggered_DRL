"""
Trading-date fraction experiment, step 5: the sweep driver.

Protocol (frozen at git tag `tdf-v1-freeze`; authoritative):
/home/main/Dropbox/phd/ResearchFinRL/paper/docs/experiments/trading_date_fraction_protocol.md
(Sections 1, 3, 3a, 4 "Rollouts", 5C, 6 step 5, 7).

This module evaluates every saved policy of one window on every schedule of the grid and
collects the runs table that the frozen analysis code (`utils.trading_date_fraction`, "Step 4:
analysis") reads. It contains no statistics and changes none of the frozen code; it only imports
`load_policy`, `evaluate_schedule`, the manifest helpers and `RUN_COLUMNS` / `check_runs_complete`.

One TASK = one checkpoint = (family, window, policy kind, algo, seed): 2 x 4 x 3 x 5 = 120 tasks per
window. A task loads its policy once and evaluates 122 schedules:
    daily (draw 0), crossover (draw 0), and the six random labels f10, f20, f40, f60, f80, obs x 20 draws
(the schedules depend on family, window, seed and draw only, so they are identical for all policies and
algorithms). Each schedule gives two rows (corrected and legacy valuation): 244 rows per task, 14,640
corrected rows per window.

SHARDS. A finished task writes one CSV shard, atomically (temp file, then rename), to
    <runs root>/{window}/{family}_{policy}_{algo}_{seed}.csv
A task whose shard exists and is valid (columns, 244 rows, expected keys, no NaN except Sharpe where
all_cash) is skipped on a rerun, and a valid shard is never overwritten. Per-task timing (model load, rollouts)
goes to a sidecar <runs root>/{window}/_timing/{shard stem}.json, not into the runs schema.

COMMAND LINE (run from the repository root, FINRL_PATH set)
    uv run --frozen python -m utils.tdf_sweep --window w3 --workers 12
        [--out-root DIR] [--limit-tasks K] [--families ...] [--seeds ...] [--algos ...] [--policies ...]
Default locations: shards in $FINRL_PATH/results/dow/experiment_tdf_v1/runs/{window}/ and tables in
tables_mv2boll/trading_date_fraction/v1/. `--out-root DIR` redirects both (DIR/runs, DIR/tables).
When the window is complete (all 120 valid shards) and check C1 passes, `tdf_runs.csv` (every window that is
complete so far, sorted by the key) and `tdf_run_log.json` are written. A subset run (--limit-tasks or any
filter) never writes `tdf_runs.csv`, and writes `tdf_run_log.json` only when --out-root is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from utils import trading_date_fraction as tdf
from utils.trading_date_fraction import RUN_COLUMNS, check_runs_complete

REPO_ROOT = Path(__file__).resolve().parents[1]

FAMILIES = tdf.FAMILIES
WINDOWS = tdf.WINDOWS
SEEDS = tdf.SEEDS
DRAWS = tdf.DRAWS
ALGOS = tdf.ALGOS                                   # ('a2c', 'ppo', 'sac')
POLICIES = tdf.POLICIES                             # ('DI', 'DC', 'EC', 'RC')
RANDOM_LABELS = tdf.LABELS                          # f10, f20, f40, f60, f80, obs
VALUATIONS = ('corrected', 'legacy')
N_TICKERS = 30

# protocol Section 4 (the table) and Section 1 (policy checkpoints)
PROTOCOL_N = {'w1': 213, 'w4': 251, 'w3': 250}
PROTOCOL_OBS = {('moving_average', 'w1'): 82, ('moving_average', 'w4'): 111, ('moving_average', 'w3'): 105,
                ('bollinger', 'w1'): 120, ('bollinger', 'w4'): 146, ('bollinger', 'w3'): 170}
PROTOCOL_NF = {'w1': [21, 43, 85, 128, 170], 'w4': [25, 50, 100, 151, 201], 'w3': [25, 50, 100, 150, 200]}

# family -> dataset names (as in the notebook, cell 2)
FAMILY_DATASETS = {
    'moving_average': dict(DI='mv2', DC='mvx2', EC='flt_mvx2', RC_family='moving_average',
                           crossover_cols=['close_30_sma_xu_close_60_sma', 'close_30_sma_xd_close_60_sma']),
    'bollinger': dict(DI='boll', DC='bollx', EC='flt_bollx', RC_family='bollinger',
                      crossover_cols=['close_xu_boll_lb', 'close_xu_boll_ub']),
}
# policy code -> (key giving the dataset that fixes the indicator list, checkpoint directory name under models/dow)
POLICY_SPEC = {'DI': ('DI', 'experiment_1'), 'DC': ('DC', 'experiment_1'), 'EC': ('EC', 'experiment_1'),
               'RC': ('EC', 'experiment_smrsc_hybrid_v1')}
RANDOM_TAG_INFIX = 'placebo_hybrid'
ALL_DATASETS = sorted({v for f in FAMILY_DATASETS.values() for k, v in f.items() if k in ('DI', 'DC', 'EC')})

CELLS_PER_TASK = [('daily', 'daily', 0), ('crossover', 'crossover', 0)] + \
                 [('random', label, draw) for label in RANDOM_LABELS for draw in DRAWS]
SCHEDULES_PER_TASK = len(CELLS_PER_TASK)            # 122
ROWS_PER_TASK = SCHEDULES_PER_TASK * len(VALUATIONS)   # 244
TASKS_PER_WINDOW = len(FAMILIES) * len(POLICIES) * len(ALGOS) * len(SEEDS)    # 120

LABEL_ORDER = ('daily', 'crossover') + tuple(RANDOM_LABELS)
SORT_ORDER = {'family': FAMILIES, 'window': WINDOWS, 'algo': ALGOS, 'policy': POLICIES,
              'label': LABEL_ORDER, 'valuation': VALUATIONS}

TAG = 'tdf-v1-freeze'


# ------------------------------------------------------------------------------------------ locations
def finrl_path() -> Path:
    return Path(os.environ['FINRL_PATH'])


def master_manifest_path() -> Path:
    return finrl_path() / 'results' / 'dow' / 'experiment_tdf_v1' / 'schedules' / 'tdf_manifest.csv'


def runs_root(out_root=None) -> Path:
    if out_root is None:
        return finrl_path() / 'results' / 'dow' / 'experiment_tdf_v1' / 'runs'
    return Path(out_root) / 'runs'


def tables_root(out_root=None) -> Path:
    if out_root is None:
        return REPO_ROOT / tdf.DEFAULT_OUT_DIR
    return Path(out_root) / 'tables'


def shard_name(task: dict) -> str:
    return f"{task['family']}_{task['policy']}_{task['algo']}_{task['seed']}.csv"


def shard_path(task: dict, out_root=None) -> Path:
    return runs_root(out_root) / task['window'] / shard_name(task)


def timing_path(task: dict, out_root=None) -> Path:
    return runs_root(out_root) / task['window'] / '_timing' / (Path(shard_name(task)).stem + '.json')


# ------------------------------------------------------------------------------------------- tasks
def sweep_tasks(window: str, families=None, seeds=None, algos=None, policies=None,
                limit: int | None = None) -> list[dict]:
    """The checkpoint tasks of one window, in a fixed order (family, policy, algo, seed). No data needed.
    Without filters: 2 x 4 x 3 x 5 = 120 unique tasks. Filters select a subset; `limit` keeps the first K."""
    if window not in WINDOWS:
        raise ValueError(f'unknown window {window!r}; valid: {WINDOWS}')
    families = tuple(families) if families else FAMILIES
    seeds = tuple(int(s) for s in seeds) if seeds else SEEDS
    algos = tuple(algos) if algos else ALGOS
    policies = tuple(policies) if policies else POLICIES
    for name, chosen, valid in (('families', families, FAMILIES), ('seeds', seeds, SEEDS),
                                ('algos', algos, ALGOS), ('policies', policies, POLICIES)):
        bad = [c for c in chosen if c not in valid]
        if bad:
            raise ValueError(f'unknown {name} {bad}; valid: {valid}')
    tasks = [{'family': f, 'window': window, 'policy': p, 'algo': a, 'seed': s}
             for f in FAMILIES if f in families
             for p in POLICIES if p in policies
             for a in ALGOS if a in algos
             for s in SEEDS if s in seeds]
    return tasks[:limit] if limit is not None else tasks


def task_key(task: dict) -> str:
    return f"{task['family']}/{task['window']}/{task['policy']}/{task['algo']}/s{task['seed']}"


# -------------------------------------------------------------------------------------- schedules
def build_schedules(family: str, window: str, seed: int, manifest: pd.DataFrame,
                    eligible: list[str], crossover: list[str]) -> list[dict]:
    """The 122 schedules of one (family, window, seed), straight from the frozen manifest:
    daily (all eligible dates, draw 0), crossover (the family's crossover dates, draw 0) and, for each
    random label and draw 1..20, the first n_label dates of the manifest ordering in chronological order
    (tdf.schedule_dates). Returns dicts {schedule, label, draw, dates} in the order of CELLS_PER_TASK."""
    g = manifest[(manifest['family'] == family) & (manifest['window'] == window) & (manifest['seed'] == seed)]
    by_draw = {int(r.draw): r for r in g.itertuples(index=False)}
    if sorted(by_draw) != list(DRAWS):
        raise ValueError(f'manifest lacks draws for {family}/{window}/seed {seed}: has {sorted(by_draw)}')
    out = []
    for schedule, label, draw in CELLS_PER_TASK:
        if schedule == 'daily':
            dates = list(eligible)
        elif schedule == 'crossover':
            dates = list(crossover)
        else:
            row = by_draw[draw]
            dates = tdf.schedule_dates(row.ordering.split(';'), int(getattr(row, f'n_{label}')))
            assert len(dates) == int(getattr(row, f'n_{label}'))
        out.append({'schedule': schedule, 'label': label, 'draw': draw, 'dates': dates})
    return out


# ------------------------------------------------------------------------------------- window setup
class WindowSetup:
    """Everything one window needs, built from files only (no notebook state).

    Attributes
      window, N, eligible (sorted 'YYYY-MM-DD' strings)
      daily_df[(family, policy)]   daily test dataframe on which the policy's schedule rows are selected.
                                   This is the family's Indicators & crossovers dataframe (mvx2 / bollx) for
                                   all four policy kinds: the code path validated in step 3 (check B), and the
                                   Indicators-only dataframe has identical values in the I columns (checked here, A2).
      indicators[(family, policy)] indicator column list (the policy's input columns)
      crossover_dates[family], obs[family]   the `flt_*` test dates (protocol: crossover schedule)
      full_price_wide[family], full_dates[family]   close prices of the full daily calendar and its index
      manifest                     the window's rows of the frozen master manifest
      run_names[(family, policy, algo, seed)], model_dir[policy]
    """

    def __init__(self, window, N, eligible, daily_df, indicators, crossover_dates, full_price_wide, full_dates,
                 manifest, run_names, model_dirs, tags):
        self.window, self.N, self.eligible = window, N, eligible
        self.daily_df, self.indicators = daily_df, indicators
        self.crossover_dates = crossover_dates
        self.obs = {f: len(d) for f, d in crossover_dates.items()}
        self.full_price_wide, self.full_dates = full_price_wide, full_dates
        self.manifest, self.run_names, self.model_dirs, self.tags = manifest, run_names, model_dirs, tags

    def checkpoint_paths(self, task: dict) -> tuple[Path, Path]:
        name = self.run_names[(task['family'], task['policy'], task['algo'], task['seed'])]
        d = self.model_dirs[task['policy']]
        return d / f'{name}.zip', d / f'{name}_vecnorm.pkl'

    def schedules(self, family: str, seed: int) -> list[dict]:
        return build_schedules(family, self.window, seed, self.manifest, self.eligible, self.crossover_dates[family])


def _policy_dataset(family: str, policy: str) -> str:
    return FAMILY_DATASETS[family][POLICY_SPEC[policy][0]]


def window_setup(window: str, manifest_path=None, full_checks: bool = True, check_files: bool = True) -> WindowSetup:
    """Build the setup of one window from files and validate it against the protocol.

    Validates: N (Section 4 table), obs, n_f and the manifest's counts; that every crossover date is
    an eligible date and the bollx / mvx2 daily datasets span the same dates; that the C policies' input
    columns are the I columns plus exactly the family's two crossover columns and the I columns hold the
    same values in the I and C dataframes (checks A1, A2); that the daily calendar has no partial dates;
    that the window's manifest rows carry N and obs of the protocol and recompute their checksums. With
    `full_checks` the manifest also passes check A4 (tdf.check_schedules) for this window. With
    `check_files` every one of the window's 120 checkpoints (model and VecNormalize file) must exist."""
    from utils.common import build_full_price_wide, control_model_run_name, get_indicators, make_window_data

    if window not in WINDOWS:
        raise ValueError(f'unknown window {window!r}')
    models_dir = finrl_path() / 'models' / 'dow'
    model_dirs = {p: models_dir / POLICY_SPEC[p][1] for p in POLICIES}
    data = make_window_data(ALL_DATASETS, windows=[window], cvtd=False, splits=['train', 'test'])[window]

    # ---- eligible dates and N
    dc_df = {f: data[FAMILY_DATASETS[f]['DC']]['test']['df'] for f in FAMILIES}
    eligible = tdf.eligible_dates(data['mvx2']['test']['df'], n_tickers=N_TICKERS)
    N = len(eligible)
    if N != PROTOCOL_N[window]:
        raise AssertionError(f'{window}: N={N}, protocol Section 4 says {PROTOCOL_N[window]}')
    nf = [int(math.floor(f * N + 0.5)) for f in (0.1, 0.2, 0.4, 0.6, 0.8)]
    if nf != PROTOCOL_NF[window]:
        raise AssertionError(f'{window}: n_f={nf}, protocol says {PROTOCOL_NF[window]}')
    for family in FAMILIES:
        df = dc_df[family]
        per_date = df.groupby('date')['tic'].count()
        if df['tic'].nunique() != N_TICKERS or len(per_date) != N:
            raise AssertionError(f'{window}/{family}: daily calendar has partial dates or {df["tic"].nunique()} tickers')
        if tdf.eligible_dates(df, n_tickers=N_TICKERS) != eligible:
            raise AssertionError(f'{window}/{family}: daily dataset spans different dates than mvx2')

    # ---- crossover dates, calendar and indicator columns
    crossover, price_wide, dates_index, indicators = {}, {}, {}, {}
    for family in FAMILIES:
        spec = FAMILY_DATASETS[family]
        crossover[family] = sorted(str(d) for d in data[spec['EC']]['test']['df']['date'].unique())
        if len(crossover[family]) != PROTOCOL_OBS[(family, window)]:
            raise AssertionError(f'{window}/{family}: obs={len(crossover[family])}, '
                                 f'protocol says {PROTOCOL_OBS[(family, window)]}')
        if not set(crossover[family]) <= set(eligible):
            raise AssertionError(f'{window}/{family}: crossover dates outside the eligible dates')
        price_wide[family], dates_index[family] = build_full_price_wide(dc_df[family])
        if [str(d.date()) for d in dates_index[family]] != eligible:
            raise AssertionError(f'{window}/{family}: valuation calendar differs from the eligible dates')
        di_cols = get_indicators(spec['DI'], df=data[spec['DI']]['test']['df'])
        for policy in POLICIES:
            ds = _policy_dataset(family, policy)
            cols = get_indicators(ds, df=data[ds]['test']['df'])
            if policy == 'DI':
                if set(spec['crossover_cols']) & set(cols):
                    raise AssertionError(f'{window}/{family}: DI inputs contain crossover columns')
            elif cols != di_cols + spec['crossover_cols']:
                raise AssertionError(f'{window}/{family}/{policy}: input columns are not I columns + the two crossovers')
            missing = [c for c in cols if c not in dc_df[family].columns]
            if missing:
                raise AssertionError(f'{window}/{family}/{policy}: daily dataframe lacks {missing}')
            indicators[(family, policy)] = cols
        # A2: the I columns hold the same values in the Indicators-only and the Indicators & crossovers data
        a = data[spec['DI']]['test']['df'].sort_values(['date', 'tic'], ignore_index=True)
        b = dc_df[family].sort_values(['date', 'tic'], ignore_index=True)
        pd.testing.assert_frame_equal(a[di_cols], b[di_cols], check_exact=True)
        if not (a['date'].astype(str).equals(b['date'].astype(str)) and a['tic'].equals(b['tic'])):
            raise AssertionError(f'{window}/{family}: I and C dataframes differ in dates or tickers')

    daily_df = {(f, p): dc_df[f] for f in FAMILIES for p in POLICIES}

    # ---- manifest
    manifest_path = Path(manifest_path) if manifest_path else master_manifest_path()
    manifest = tdf.read_manifest(manifest_path)
    manifest = manifest[manifest['window'] == window].reset_index(drop=True)
    if len(manifest) != len(FAMILIES) * len(SEEDS) * len(DRAWS):
        raise AssertionError(f'{window}: manifest has {len(manifest)} rows')
    for family in FAMILIES:
        g = manifest[manifest['family'] == family]
        if set(g['N']) != {N} or set(g['n_obs']) != {PROTOCOL_OBS[(family, window)]}:
            raise AssertionError(f'{window}/{family}: manifest N/obs differ from the protocol table')
        for label, n in zip(('f10', 'f20', 'f40', 'f60', 'f80'), nf):
            if set(g[f'n_{label}']) != {n}:
                raise AssertionError(f'{window}/{family}: manifest n_{label} differs from the protocol table')
    if full_checks:
        tdf.check_schedules(manifest, {window: eligible})
    else:
        for r in manifest.itertuples(index=False):
            if r.checksum != hashlib.sha256(r.ordering.encode()).hexdigest():
                raise AssertionError(f'manifest checksum does not recompute: {r.family}/{r.window}/{r.seed}/{r.draw}')

    # ---- run names and checkpoint files
    tags, run_names = {}, {}
    for family in FAMILIES:
        spec = FAMILY_DATASETS[family]
        for policy in POLICIES:
            for algo in ALGOS:
                for seed in SEEDS:
                    if policy == 'RC':
                        treatment_tag = data[spec['EC']]['train']['tag']
                        name = control_model_run_name(treatment_tag, spec['EC'], RANDOM_TAG_INFIX,
                                                      spec['RC_family'], algo, seed)
                    else:
                        name = f"{data[_policy_dataset(family, policy)]['train']['tag']}_{algo}_s{seed}"
                    run_names[(family, policy, algo, seed)] = name
    setup = WindowSetup(window, N, eligible, daily_df, indicators, crossover, price_wide, dates_index,
                        manifest, run_names, model_dirs, tags)
    if check_files:
        missing = []
        for (family, policy, algo, seed) in run_names:
            zp, vp = setup.checkpoint_paths({'family': family, 'policy': policy, 'algo': algo, 'seed': seed})
            missing += [str(p) for p in (zp, vp) if not p.exists()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} checkpoint files missing, first: {missing[:3]}')
    return setup


@lru_cache(maxsize=2)
def _cached_setup(window: str) -> WindowSetup:
    """Per-process setup used by the workers (built once per process; the parent has already run the full checks)."""
    return window_setup(window, full_checks=False, check_files=False)


# ----------------------------------------------------------------------------------------- shards
def _expected_cells(task: dict) -> set:
    return {(schedule, label, draw, v) for schedule, label, draw in CELLS_PER_TASK for v in VALUATIONS}


def shard_problems(df: pd.DataFrame, task: dict) -> list[str]:
    """Reasons why `df` is not a valid shard of `task` (empty list = valid)."""
    problems = []
    if tuple(df.columns) != tuple(RUN_COLUMNS):
        return [f'columns {list(df.columns)} differ from RUN_COLUMNS']
    if len(df) != ROWS_PER_TASK:
        problems.append(f'{len(df)} rows, expected {ROWS_PER_TASK}')
    for col in ('family', 'window', 'seed', 'algo', 'policy'):
        if not (df[col].astype(str) == str(task[col])).all():
            problems.append(f'column {col} is not constant {task[col]!r}')
    cells = list(zip(df['schedule'], df['label'], df['draw'].astype(int), df['valuation']))
    if len(set(cells)) != len(cells):
        problems.append('duplicate (schedule, label, draw, valuation) rows')
    if set(cells) != _expected_cells(task):
        problems.append(f'{len(set(cells) - _expected_cells(task))} unexpected and '
                        f'{len(_expected_cells(task) - set(cells))} missing schedule cells')
    required = ['fraction', 'n_dates', 'Return%', 'MaxDD%', 'trades', 'invested_fraction']
    if df[required].isna().any().any():
        problems.append('missing values outside Sharpe')
    all_cash = tdf._as_bool(df['all_cash']).to_numpy()
    if not np.array_equal(df['Sharpe'].isna().to_numpy(), all_cash):
        problems.append('Sharpe is not NaN exactly where all_cash')
    inv = df['invested_fraction']
    if ((inv < -1e-9) | (inv > 1 + 1e-9)).any():
        problems.append('invested_fraction outside [0, 1]')
    expected_sched = np.where(df['label'] == 'daily', 'daily', np.where(df['label'] == 'crossover', 'crossover', 'random'))
    if not (df['schedule'].to_numpy() == expected_sched).all():
        problems.append('schedule does not match label')
    N = PROTOCOL_N.get(task['window'])
    if N is not None and not np.allclose(df['fraction'].astype(float), df['n_dates'].astype(float) / N, rtol=0, atol=1e-12):
        problems.append('fraction != n_dates / N')
    if (df['n_dates'] < 2).any():
        problems.append('a schedule has fewer than two dates')
    return problems


def read_shard(path) -> pd.DataFrame:
    # float_precision='round_trip': the default C parser can differ from the written repr in the last digit
    return pd.read_csv(path, float_precision='round_trip')


def shard_is_valid(path, task: dict) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    try:
        return not shard_problems(read_shard(path), task)
    except Exception:
        return False


def atomic_write_csv(df: pd.DataFrame, path) -> None:
    """Write to a temporary file in the same directory, then rename (atomic on POSIX)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        df.to_csv(tmp, index=False, lineterminator='\n')
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write_text(text: str, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_shard(df: pd.DataFrame, task: dict, out_root=None) -> str:
    """Validate and atomically write one shard. A valid existing shard is never overwritten: returns
    'exists' then; otherwise 'written'. Raises ValueError if `df` is not a valid shard of `task`."""
    problems = shard_problems(df, task)
    if problems:
        raise ValueError(f'{task_key(task)}: invalid shard: ' + '; '.join(problems))
    path = shard_path(task, out_root)
    if shard_is_valid(path, task):
        return 'exists'
    atomic_write_csv(df, path)
    return 'written'


def pending_tasks(tasks: list[dict], out_root=None) -> tuple[list[dict], list[dict]]:
    """(todo, done): a task is done when its shard exists and is valid."""
    todo, done = [], []
    for t in tasks:
        (done if shard_is_valid(shard_path(t, out_root), t) else todo).append(t)
    return todo, done


# ------------------------------------------------------------------------------------------ rows
def result_rows(task: dict, N: int, schedules: list[dict], results: list[dict]) -> pd.DataFrame:
    """Rows of one task in the RUN_COLUMNS schema: two rows (corrected, legacy) per schedule.
    `results[i]` is the dict returned by tdf.evaluate_schedule for `schedules[i]`."""
    rows = []
    for s, res in zip(schedules, results):
        n = int(res['n_dates'])
        if n != len(s['dates']):
            raise AssertionError(f"{task_key(task)} {s['label']}/{s['draw']}: {n} dates evaluated, {len(s['dates'])} scheduled")
        for valuation in VALUATIONS:
            m = res[valuation]
            rows.append({'family': task['family'], 'window': task['window'], 'seed': int(task['seed']),
                         'algo': task['algo'], 'policy': task['policy'], 'schedule': s['schedule'],
                         'label': s['label'], 'fraction': 1.0 if s['schedule'] == 'daily' else n / N,
                         'n_dates': n, 'draw': int(s['draw']), 'valuation': valuation,
                         'all_cash': bool(res['all_cash']), 'Return%': float(m['Return%']),
                         'Sharpe': float(m['Sharpe']), 'MaxDD%': float(m['MaxDD%']),
                         'trades': int(m['trades']), 'invested_fraction': float(m['invested_fraction'])})
    return pd.DataFrame(rows, columns=list(RUN_COLUMNS))


# ---------------------------------------------------------------------------------------- worker
def sweep_worker(task: dict) -> dict:
    """Evaluate one checkpoint on its 122 schedules and write its shard. Never raises: returns a status dict
    {key, status: done|skipped|error, load_s, rollout_s, wall_s, n_rows, error}. `task` holds family, window,
    policy, algo, seed and optionally out_root."""
    t_start = time.perf_counter()
    out_root = task.get('out_root')
    info = {'key': task_key(task), 'task': {k: task[k] for k in ('family', 'window', 'policy', 'algo', 'seed')},
            'status': 'error', 'load_s': None, 'rollout_s': None, 'wall_s': None, 'n_rows': 0, 'error': None}
    try:
        if shard_is_valid(shard_path(task, out_root), task):
            info.update(status='skipped', n_rows=ROWS_PER_TASK)
            return info
        import pickle
        import torch
        torch.set_num_threads(1)
        from stable_baselines3 import A2C, PPO, SAC
        setup = _cached_setup(task['window'])
        family, policy_code = task['family'], task['policy']
        indicators = setup.indicators[(family, policy_code)]
        model_path, vecnorm_path = setup.checkpoint_paths(task)
        t0 = time.perf_counter()
        policy = tdf.load_policy(model_path, vecnorm_path, {'a2c': A2C, 'ppo': PPO, 'sac': SAC}[task['algo']],
                                 indicators, device='cpu', name=model_path.stem)
        info['load_s'] = time.perf_counter() - t0
        # check A1 for this checkpoint: observation size and VecNormalize statistics match the input columns
        state_size = 1 + 2 * N_TICKERS + len(indicators) * N_TICKERS
        vn = pickle.loads(policy.vecnorm_bytes)
        if (policy.model.observation_space.shape[0] != state_size or vn.obs_rms.mean.shape != (state_size,)
                or vn.observation_space.shape[0] != state_size):
            raise AssertionError(f'{model_path.name}: observation size does not match {state_size} '
                                 f'({len(indicators)} input columns)')
        del vn
        schedules = setup.schedules(family, int(task['seed']))
        df = setup.daily_df[(family, policy_code)]
        results = []
        t0 = time.perf_counter()
        for s in schedules:
            res = tdf.evaluate_schedule(policy, df, s['dates'], setup.full_price_wide[family], setup.full_dates[family])
            results.append(res)
        info['rollout_s'] = time.perf_counter() - t0
        rows = result_rows(task, setup.N, schedules, results)
        status = write_shard(rows, task, out_root)
        info.update(status='done' if status == 'written' else 'skipped', n_rows=len(rows))
        info['wall_s'] = time.perf_counter() - t_start
        if status == 'written':
            tp = timing_path(task, out_root)
            atomic_write_text(json.dumps({**info, 'finished_at': _now()}, indent=1), tp)
    except Exception:
        info['error'] = traceback.format_exc()
    info['wall_s'] = time.perf_counter() - t_start
    return info


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


# ------------------------------------------------------------------------------------------ pool
def run_tasks(tasks: list[dict], workers: int, out_root=None, worker=sweep_worker, progress=print) -> dict:
    """Run the pending tasks (shards that are not yet valid) with a spawn-context process pool and report
    progress. `workers <= 1` runs serially in this process (tests, debugging). Returns
    {'n_tasks', 'n_skipped_before', 'results': [info, ...], 'errors': [info, ...], 'wall_s'}."""
    t0 = time.perf_counter()
    todo, done = pending_tasks(tasks, out_root)
    progress(f'{len(tasks)} tasks: {len(done)} already have a valid shard (skipped), {len(todo)} to run '
             f'on {max(1, workers)} worker(s)')
    jobs = [{**t, 'out_root': None if out_root is None else str(out_root)} for t in todo]
    results = []

    def report(info):
        results.append(info)
        k = len(results)
        elapsed = time.perf_counter() - t0
        eta = elapsed / k * (len(jobs) - k)
        tag = info['status'].upper()
        extra = f" load {info['load_s']:.1f}s rollouts {info['rollout_s']:.0f}s" if info['rollout_s'] else ''
        progress(f"[{k}/{len(jobs)}] {tag:7s} {info['key']} wall {info['wall_s']:.0f}s{extra} "
                 f"| elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min")
        if info['error']:
            progress(info['error'])

    if jobs:
        if workers <= 1:
            for job in jobs:
                report(worker(job))
        else:
            import multiprocessing as mp
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
                futures = [pool.submit(worker, job) for job in jobs]
                for fut in as_completed(futures):
                    report(fut.result())
    return {'n_tasks': len(tasks), 'n_skipped_before': len(done), 'results': results,
            'errors': [r for r in results if r['status'] == 'error'], 'wall_s': time.perf_counter() - t0}


# --------------------------------------------------------------------------------------- collect
def sort_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by the key family, window, seed, algo, policy, label (daily, crossover, f10..obs), draw, valuation."""
    key_cols = ['family', 'window', 'seed', 'algo', 'policy', 'label', 'draw', 'valuation']
    def key(col):
        if col.name in SORT_ORDER:
            return col.map({v: i for i, v in enumerate(SORT_ORDER[col.name])})
        return col
    return df.sort_values(key_cols, key=key, kind='stable', ignore_index=True)


def collect(window: str, out_root=None, tasks: list[dict] | None = None, require_complete: bool = True):
    """Concatenate the valid shards of a window and run C1 (check_runs_complete) on the corrected rows.
    Returns the runs table (both valuations, sorted by the key). With require_complete (default) all 120
    shards must exist and be valid and C1 must pass, else ValueError. With require_complete=False only the
    shards of `tasks` (default all 120) that exist are read, C1 is not run, and the table may be partial."""
    tasks = tasks if tasks is not None else sweep_tasks(window)
    frames, bad = [], []
    for t in tasks:
        p = shard_path(t, out_root)
        if not p.exists():
            bad.append(f'{shard_name(t)}: missing')
            continue
        df = read_shard(p)
        problems = shard_problems(df, t)
        if problems:
            bad.append(f'{shard_name(t)}: ' + '; '.join(problems))
        else:
            frames.append(df)
    if require_complete and bad:
        raise ValueError(f'window {window}: {len(bad)} of {len(tasks)} shards missing or invalid, first: {bad[:3]}')
    if not frames:
        return pd.DataFrame(columns=list(RUN_COLUMNS))
    runs = sort_runs(pd.concat(frames, ignore_index=True))
    if require_complete:
        if len(tasks) != TASKS_PER_WINDOW:
            raise ValueError('require_complete needs the full set of 120 tasks')
        check_runs_complete(runs, window)
    return runs


def window_is_complete(window: str, out_root=None) -> bool:
    return all(shard_is_valid(shard_path(t, out_root), t) for t in sweep_tasks(window))


# -------------------------------------------------------------------------------------------- log
def _git(*args) -> str:
    return subprocess.run(['git', *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.rstrip('\n')


def git_state() -> dict:
    try:
        status = _git('status', '--porcelain')
        return {'git_commit': _git('rev-parse', 'HEAD'), 'git_describe': _git('describe', '--tags', '--always'),
                'git_tag_commit': _git('rev-list', '-n', '1', TAG), 'git_dirty': bool(status),
                'git_dirty_paths': [line[3:] for line in status.splitlines()][:50]}
    except Exception as exc:                                               # not a git checkout
        return {'git_commit': None, 'git_dirty': None, 'git_error': str(exc)}


def package_versions() -> dict:
    from importlib import metadata
    out = {}
    for name in ('numpy', 'pandas', 'torch', 'stable_baselines3', 'finrl'):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def window_timings(window: str, out_root=None) -> list[dict]:
    """Per-task timings (model load seconds, rollout seconds, wall seconds) from the sidecar files that exist."""
    rows = []
    for t in sweep_tasks(window):
        p = timing_path(t, out_root)
        if p.exists():
            d = json.loads(p.read_text())
            rows.append({'key': d['key'], 'load_s': d['load_s'], 'rollout_s': d['rollout_s'], 'wall_s': d['wall_s'],
                         'finished_at': d.get('finished_at')})
    return rows


def update_run_log(window: str, summary: dict, started: str, finished: str, out_root=None) -> Path:
    """Write/update tdf_run_log.json: global provenance (git, manifest checksum, packages) and, per window,
    the invocations and the per-task timings."""
    path = tables_root(out_root) / 'tdf_run_log.json'
    log = json.loads(path.read_text()) if path.exists() else {}
    timings = window_timings(window, out_root)
    log.update({'protocol_tag': TAG, 'manifest_sha256': file_sha256(master_manifest_path()),
                'manifest_path': str(master_manifest_path()), 'packages': package_versions(),
                'python': sys.version.split()[0], **git_state(), 'updated_at': _now()})
    w = log.setdefault('windows', {}).setdefault(window, {'invocations': []})
    w['invocations'].append({'started_at': started, 'finished_at': finished, 'wall_s': summary['wall_s'],
                             'n_tasks': summary['n_tasks'], 'n_skipped_before': summary['n_skipped_before'],
                             'n_run': len(summary['results']), 'n_errors': len(summary['errors']),
                             **{k: v for k, v in git_state().items() if k in ('git_commit', 'git_dirty')}})
    w['n_task_timings'] = len(timings)
    w['task_timings'] = timings
    if timings:
        w['task_wall_s_sum'] = float(sum(t['wall_s'] for t in timings))
        w['task_wall_s_mean'] = float(np.mean([t['wall_s'] for t in timings]))
    atomic_write_text(json.dumps(log, indent=1), path)
    return path


def write_runs_table(out_root=None) -> tuple[Path, list[str]]:
    """Write tdf_runs.csv with every window that is complete and passes C1 (sorted by the key)."""
    frames, windows = [], []
    for w in WINDOWS:
        if window_is_complete(w, out_root):
            frames.append(collect(w, out_root))                 # raises if C1 fails
            windows.append(w)
    if not frames:
        raise ValueError('no complete window')
    runs = sort_runs(pd.concat(frames, ignore_index=True))
    path = tables_root(out_root) / 'tdf_runs.csv'
    atomic_write_csv(runs, path)
    return path, windows


# --------------------------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Trading-date fraction sweep: evaluate the saved policies of one window.')
    ap.add_argument('--window', required=True, choices=WINDOWS)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out-root', default=None, help='redirect shards (OUT/runs) and tables (OUT/tables)')
    ap.add_argument('--limit-tasks', type=int, default=None)
    ap.add_argument('--families', nargs='+', default=None, choices=FAMILIES)
    ap.add_argument('--seeds', nargs='+', type=int, default=None)
    ap.add_argument('--algos', nargs='+', default=None, choices=ALGOS)
    ap.add_argument('--policies', nargs='+', default=None, choices=POLICIES)
    args = ap.parse_args(argv)

    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(var, '1')                       # inherited by the spawned workers
    out_root = Path(args.out_root) if args.out_root else None
    tasks = sweep_tasks(args.window, args.families, args.seeds, args.algos, args.policies, args.limit_tasks)
    is_subset = len(tasks) != TASKS_PER_WINDOW
    started = _now()
    print(f'window {args.window}: validating setup (full manifest check A4, N, obs, checkpoints) ...', flush=True)
    t0 = time.perf_counter()
    setup = window_setup(args.window)
    print(f'  setup ok in {time.perf_counter() - t0:.1f} s: N={setup.N}, obs={setup.obs}', flush=True)
    del setup
    summary = run_tasks(tasks, args.workers, out_root, progress=lambda m: print(m, flush=True))
    finished = _now()
    print(f"sweep done in {summary['wall_s'] / 60:.1f} min: {len(summary['results'])} run, "
          f"{summary['n_skipped_before']} skipped, {len(summary['errors'])} errors", flush=True)
    if summary['errors']:
        print('FAILED TASKS:', [e['key'] for e in summary['errors']], flush=True)

    if is_subset:
        runs = collect(args.window, out_root, tasks=tasks, require_complete=False)
        print(f'subset run ({len(tasks)} of {TASKS_PER_WINDOW} tasks): {len(runs)} rows collected from shards; '
              f'C1 and tdf_runs.csv not applicable', flush=True)
        if out_root is not None:
            print('run log:', update_run_log(args.window, summary, started, finished, out_root), flush=True)
        return 1 if summary['errors'] else 0

    try:
        runs = collect(args.window, out_root)
    except ValueError as exc:
        print('COLLECT FAILED:', exc, flush=True)
        return 1
    report = check_runs_complete(runs, args.window)
    print('C1 passed:', {k: v for k, v in report.items() if k != 'window'}, flush=True)
    path, windows = write_runs_table(out_root)
    print(f'wrote {path} (windows complete so far: {windows}); run log:',
          update_run_log(args.window, summary, started, finished, out_root), flush=True)
    return 1 if summary['errors'] else 0


if __name__ == '__main__':
    sys.exit(main())
