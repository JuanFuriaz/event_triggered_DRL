"""
Trading-date fraction experiment, addendum B: the daily benchmark on the same grid (exploratory).

Addendum (written before any benchmark rollout on this grid; authoritative):
/home/main/Dropbox/phd/ResearchFinRL/paper/docs/experiments/trading_date_fraction_addendum_benchmark.md

Policy B is the manuscript's daily benchmark: the `all` dataset of dow_4_ablations.ipynb, checkpoints
`dow_chlovtd_all_..._{algo}_s{seed}` in models/dow/experiment_1. It belongs to no indicator family, so it is
evaluated once per family on that family's schedules (daily, crossover dates, 20 nested draws of f10..f80 and
obs): one task = (family, window, algo, seed), 30 per window, 122 schedules and 244 rows (two valuations) each.

Nothing frozen is changed: the rollouts use tdf.evaluate_schedule, the schedules come from the frozen manifest
through tdf_sweep.build_schedules, the shards reuse the tdf_sweep schema and validation, and the analysis is the
frozen paired_differences / block_values / block_statistics / summarize with the addendum's own specs
(no tested statistic, so no Holm).

2025 data: the `all` test data lack the last eligible date (2025-12-31). `extend_daily_df` adds it with the
prices of the family data and the indicators carried forward. When that date is in a schedule it is the last
one (FinRL's terminal step, no trade is executed), so its indicators reach only an observation whose action is
discarded; check K5 in the addendum verifies that the results do not depend on them.

COMMAND LINE (repository root, FINRL_PATH set)
    uv run --frozen python -m utils.tdf_benchmark sweep --window w1 --workers 12 [--limit-tasks K] ...
    uv run --frozen python -m utils.tdf_benchmark analyse
Shards: $FINRL_PATH/results/dow/experiment_tdf_v1/benchmark/runs/{window}/{family}_B_{algo}_{seed}.csv.
Tables (tables_mv2boll/trading_date_fraction/v1/): tdf_runs_benchmark.csv (every complete window, after K1),
tdf_benchmark_blocks.csv and tdf_benchmark_summary.csv (analyse, all three windows required).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from utils import trading_date_fraction as tdf
from utils import tdf_sweep as sw

POLICY = 'B'
DATASET = 'all'
MODEL_DIR = 'experiment_1'
FAMILIES, WINDOWS, SEEDS, ALGOS, DRAWS = tdf.FAMILIES, tdf.WINDOWS, tdf.SEEDS, tdf.ALGOS, tdf.DRAWS
TASKS_PER_WINDOW = len(FAMILIES) * len(ALGOS) * len(SEEDS)           # 30
ROWS_PER_WINDOW = TASKS_PER_WINDOW * sw.SCHEDULES_PER_TASK              # 3,660 per valuation
RUNS_FILE = 'tdf_runs_benchmark.csv'
BLOCKS_FILE = 'tdf_benchmark_blocks.csv'
SUMMARY_FILE = 'tdf_benchmark_summary.csv'

# addendum Section 3: B1, B2, B3 (exploratory; nothing tested, so summarize applies no Holm)
SPECS = [tdf._spec('B1', 'B@f-B@daily', 'B', 'B', tdf.CURVE, ref='daily'),
         tdf._spec('B2', 'DC-B', 'DC', 'B', tdf.CURVE + ('obs', 'crossover')),
         tdf._spec('B2', 'DI-B', 'DI', 'B', tdf.CURVE + ('obs', 'crossover')),
         tdf._spec('B3', 'B@obs-B@crossover', 'B', 'B', ('obs',), ref='crossover', curve=False)]


# ------------------------------------------------------------------------------------------ locations
def out_root() -> Path:
    """Root passed to the tdf_sweep path helpers: shards go to <root>/runs/{window}/."""
    return sw.finrl_path() / 'results' / 'dow' / 'experiment_tdf_v1' / 'benchmark'


def tables_dir() -> Path:
    return sw.REPO_ROOT / tdf.DEFAULT_OUT_DIR


# ---------------------------------------------------------------------------------------------- tasks
def benchmark_tasks(window: str, families=None, seeds=None, algos=None, limit: int | None = None) -> list[dict]:
    """The 30 tasks of one window in a fixed order (family, algo, seed); filters select a subset."""
    if window not in WINDOWS:
        raise ValueError(f'unknown window {window!r}; valid: {WINDOWS}')
    families = tuple(families) if families else FAMILIES
    seeds = tuple(int(s) for s in seeds) if seeds else SEEDS
    algos = tuple(algos) if algos else ALGOS
    for name, chosen, valid in (('families', families, FAMILIES), ('seeds', seeds, SEEDS), ('algos', algos, ALGOS)):
        bad = [c for c in chosen if c not in valid]
        if bad:
            raise ValueError(f'unknown {name} {bad}; valid: {valid}')
    tasks = [{'family': f, 'window': window, 'policy': POLICY, 'algo': a, 'seed': s}
             for f in FAMILIES if f in families for a in ALGOS if a in algos for s in SEEDS if s in seeds]
    return tasks[:limit] if limit is not None else tasks


# ------------------------------------------------------------------------------------- 2025 last date
PRICE_COLUMNS = ('open', 'high', 'low', 'close', 'volume', 'day')


def extend_daily_df(bench_df: pd.DataFrame, family_df: pd.DataFrame, eligible: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Add to `bench_df` the eligible dates it lacks, which may only be trailing dates (after its last date).
    Each added row takes the price columns from `family_df` (same date and ticker) and every other column
    from the ticker's last existing row (indicators carried forward). Returns (extended frame sorted by date
    and ticker, added dates). Raises if a missing date is not trailing or `family_df` lacks it."""
    have = sorted(set(bench_df['date'].astype(str)))
    missing = [d for d in eligible if d not in set(have)]
    if not missing:
        return bench_df.sort_values(['date', 'tic'], ignore_index=True), []
    if min(missing) <= max(have):
        raise ValueError(f'benchmark data lack non-trailing dates: {[d for d in missing if d <= max(have)][:5]}')
    last = bench_df[bench_df['date'].astype(str) == max(have)].set_index('tic')
    fam = family_df.assign(_d=family_df['date'].astype(str))
    added = []
    for d in missing:
        src = fam[fam['_d'] == d].set_index('tic')
        if set(src.index) != set(last.index):
            raise ValueError(f'family data lack a full ticker panel on {d}')
        new = last.copy()
        for col in PRICE_COLUMNS:
            if col in new.columns and col in src.columns:
                new[col] = src.loc[new.index, col].to_numpy()
        new['date'] = src.loc[new.index, 'date'].to_numpy()
        added.append(new.reset_index()[bench_df.columns])
    out = pd.concat([bench_df] + added, ignore_index=True)
    out['date'] = out['date'].astype(str) if bench_df['date'].dtype == object else out['date']
    return out.sort_values(['date', 'tic'], ignore_index=True), missing


# ------------------------------------------------------------------------------------- window setup
class BenchmarkSetup:
    """What a benchmark task needs: the base window setup (eligible dates, schedules, valuation calendar),
    the extended `all` test dataframe, its input columns, run names and the checkpoint directory."""

    def __init__(self, base, daily_df, indicators, run_names, model_dir, added_dates):
        self.base, self.daily_df, self.indicators = base, daily_df, indicators
        self.run_names, self.model_dir, self.added_dates = run_names, model_dir, added_dates
        self.window, self.N = base.window, base.N

    def checkpoint_paths(self, task: dict) -> tuple[Path, Path]:
        name = self.run_names[(task['algo'], int(task['seed']))]
        return self.model_dir / f'{name}.zip', self.model_dir / f'{name}_vecnorm.pkl'


def benchmark_setup(window: str, full_checks: bool = True, check_files: bool = True) -> BenchmarkSetup:
    """Build and validate the setup of one window: the extended `all` data span exactly the eligible dates,
    and its tickers and closing prices equal both families' daily data on every date."""
    from utils.common import get_indicators, make_window_data
    base = sw.window_setup(window, full_checks=full_checks, check_files=False)
    data = make_window_data([DATASET], windows=[window], cvtd=False, splits=['train', 'test'])[window]
    bench = data[DATASET]['test']['df']
    ref = base.daily_df[(FAMILIES[0], 'DC')]
    daily_df, added = extend_daily_df(bench, ref, base.eligible)
    if tdf.eligible_dates(daily_df, n_tickers=sw.N_TICKERS) != base.eligible:
        raise AssertionError(f'{window}: extended benchmark data do not span the eligible dates')
    for family in FAMILIES:
        fam = base.daily_df[(family, 'DC')].sort_values(['date', 'tic'], ignore_index=True)
        if not (daily_df['date'].astype(str).equals(fam['date'].astype(str)) and daily_df['tic'].equals(fam['tic'])):
            raise AssertionError(f'{window}/{family}: benchmark and family data differ in dates or tickers')
        if not np.array_equal(daily_df['close'].to_numpy(), fam['close'].to_numpy()):
            raise AssertionError(f'{window}/{family}: benchmark and family closing prices differ')
    indicators = get_indicators(DATASET, df=bench)
    missing = [c for c in indicators if c not in daily_df.columns or daily_df[c].isna().any()]
    if missing:
        raise AssertionError(f'{window}: benchmark input columns missing or NaN: {missing}')
    tag = data[DATASET]['train']['tag']
    run_names = {(a, s): f'{tag}_{a}_s{s}' for a in ALGOS for s in SEEDS}
    setup = BenchmarkSetup(base, daily_df, indicators, run_names, sw.finrl_path() / 'models' / 'dow' / MODEL_DIR, added)
    if check_files:
        absent = [str(p) for a in ALGOS for s in SEEDS
                  for p in setup.checkpoint_paths({'algo': a, 'seed': s}) if not p.exists()]
        if absent:
            raise FileNotFoundError(f'{len(absent)} benchmark checkpoint files missing, first: {absent[:3]}')
    return setup


@lru_cache(maxsize=2)
def _cached_setup(window: str) -> BenchmarkSetup:
    return benchmark_setup(window, full_checks=False, check_files=False)


def load_benchmark_policy(setup: BenchmarkSetup, task: dict):
    """Load one checkpoint and check K2: observation size and VecNormalize statistics match the input columns."""
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import A2C, PPO, SAC
    model_path, vecnorm_path = setup.checkpoint_paths(task)
    policy = tdf.load_policy(model_path, vecnorm_path, {'a2c': A2C, 'ppo': PPO, 'sac': SAC}[task['algo']],
                             setup.indicators, device='cpu', name=model_path.stem)
    state_size = 1 + 2 * sw.N_TICKERS + len(setup.indicators) * sw.N_TICKERS
    vn = pickle.loads(policy.vecnorm_bytes)
    if (policy.model.observation_space.shape[0] != state_size or vn.obs_rms.mean.shape != (state_size,)
            or vn.observation_space.shape[0] != state_size):
        raise AssertionError(f'{model_path.name}: observation size does not match the input columns')
    return policy


# ------------------------------------------------------------------------------------------- worker
def benchmark_worker(task: dict) -> dict:
    """Evaluate B on the 122 schedules of the task's family and write the shard. Never raises; returns the
    same status dict as tdf_sweep.sweep_worker."""
    t_start = time.perf_counter()
    root = task.get('out_root')
    info = {'key': sw.task_key(task), 'task': {k: task[k] for k in ('family', 'window', 'policy', 'algo', 'seed')},
            'status': 'error', 'load_s': None, 'rollout_s': None, 'wall_s': None, 'n_rows': 0, 'error': None}
    try:
        if sw.shard_is_valid(sw.shard_path(task, root), task):
            info.update(status='skipped', n_rows=sw.ROWS_PER_TASK)
            return info
        setup = _cached_setup(task['window'])
        t0 = time.perf_counter()
        policy = load_benchmark_policy(setup, task)
        info['load_s'] = time.perf_counter() - t0
        family = task['family']
        schedules = setup.base.schedules(family, int(task['seed']))
        t0 = time.perf_counter()
        results = [tdf.evaluate_schedule(policy, setup.daily_df, s['dates'], setup.base.full_price_wide[family],
                                         setup.base.full_dates[family]) for s in schedules]
        info['rollout_s'] = time.perf_counter() - t0
        rows = sw.result_rows(task, setup.N, schedules, results)
        status = sw.write_shard(rows, task, root)
        info.update(status='done' if status == 'written' else 'skipped', n_rows=len(rows))
        if status == 'written':
            info['wall_s'] = time.perf_counter() - t_start
            sw.atomic_write_text(json.dumps({**info, 'finished_at': sw._now()}, indent=1), sw.timing_path(task, root))
    except Exception:
        info['error'] = traceback.format_exc()
    info['wall_s'] = time.perf_counter() - t_start
    return info


# ------------------------------------------------------------------------------------------ check K1
def check_benchmark_runs(runs: pd.DataFrame, window: str) -> dict:
    """Check K1 for one window, corrected valuation: 3,660 rows, unique and complete key, no missing value
    outside Sharpe, Sharpe NaN exactly where all-cash, schedule matches label, invested fraction in [0, 1]."""
    df = runs[(runs['window'] == window) & (runs['valuation'] == 'corrected')]
    cells = [('daily', 0), ('crossover', 0)] + [(lab, d) for lab in tdf.LABELS for d in DRAWS]
    key = ['family', 'window', 'seed', 'algo', 'policy', 'label', 'draw']
    expected = pd.MultiIndex.from_tuples([(f, window, s, a, POLICY, lab, d) for f in FAMILIES for s in SEEDS
                                          for a in ALGOS for lab, d in cells], names=key)
    got = pd.MultiIndex.from_frame(df[key])
    all_cash = tdf._as_bool(df['all_cash']).to_numpy()
    sharpe_nan = df['Sharpe'].isna().to_numpy()
    sched_ok = df['schedule'].eq(np.where(df['label'] == 'daily', 'daily',
                                          np.where(df['label'] == 'crossover', 'crossover', 'random')))
    report = dict(window=window, n_rows=len(df), n_expected=len(expected),
                  n_duplicate_keys=int(got.duplicated().sum()), n_missing_keys=len(expected.difference(got)),
                  n_unexpected_keys=len(got.difference(expected)),
                  n_missing_values=int(df[['Return%', 'MaxDD%', 'trades', 'invested_fraction']].isna().sum().sum()),
                  n_all_cash=int(all_cash.sum()), n_sharpe_mismatch=int((sharpe_nan != all_cash).sum()),
                  n_schedule_label_mismatch=int((~sched_ok).sum()),
                  n_invested_outside_01=int(((df['invested_fraction'] < -1e-9) | (df['invested_fraction'] > 1 + 1e-9)).sum()))
    failures = [f'{k}={v}' for k, v in report.items() if k.startswith('n_') and k not in ('n_rows', 'n_expected', 'n_all_cash') and v]
    if report['n_rows'] != report['n_expected']:
        failures.insert(0, f"n_rows={report['n_rows']} (expected {report['n_expected']})")
    if failures:
        raise ValueError(f'K1 failed for window {window}: ' + '; '.join(failures))
    return report


def check_daily_same_across_families(runs: pd.DataFrame) -> int:
    """Check K3: B@daily is identical in the two families (same model, same dates). Returns the rows compared."""
    d = runs[runs['label'] == 'daily'].set_index(['window', 'seed', 'algo', 'valuation'])
    a, b = (d[d['family'] == f].sort_index()[list(tdf.METRICS)] for f in FAMILIES)
    if not a.index.equals(b.index):
        raise ValueError('K3: B@daily keys differ between the families')
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    return len(a)


# ----------------------------------------------------------------------------------------- collect
def collect(window: str, require_complete: bool = True, tasks=None) -> pd.DataFrame:
    tasks = tasks if tasks is not None else benchmark_tasks(window)
    frames, bad = [], []
    for t in tasks:
        p = sw.shard_path(t, out_root())
        if not p.exists():
            bad.append(f'{sw.shard_name(t)}: missing')
            continue
        df = sw.read_shard(p)
        problems = sw.shard_problems(df, t)
        (bad.append(f'{sw.shard_name(t)}: ' + '; '.join(problems)) if problems else frames.append(df))
    if require_complete and bad:
        raise ValueError(f'window {window}: {len(bad)} of {len(tasks)} shards missing or invalid, first: {bad[:3]}')
    if not frames:
        return pd.DataFrame(columns=list(tdf.RUN_COLUMNS))
    runs = sw.sort_runs(pd.concat(frames, ignore_index=True))
    if require_complete:
        check_benchmark_runs(runs, window)
    return runs


def window_is_complete(window: str) -> bool:
    return all(sw.shard_is_valid(sw.shard_path(t, out_root()), t) for t in benchmark_tasks(window))


def write_runs_table() -> tuple[Path, list[str]]:
    frames, windows = [], []
    for w in WINDOWS:
        if window_is_complete(w):
            frames.append(collect(w))
            windows.append(w)
    if not frames:
        raise ValueError('no complete window')
    runs = sw.sort_runs(pd.concat(frames, ignore_index=True))
    check_daily_same_across_families(runs)
    path = tables_dir() / RUNS_FILE
    sw.atomic_write_csv(runs, path)
    return path, windows


# ---------------------------------------------------------------------------------------- analysis
def load_runs(main_path=None, bench_path=None) -> pd.DataFrame:
    """The main runs table and the benchmark runs, concatenated (both valuations)."""
    main = pd.read_csv(main_path or tables_dir() / 'tdf_runs.csv', float_precision='round_trip')
    bench = pd.read_csv(bench_path or tables_dir() / RUNS_FILE, float_precision='round_trip')
    return pd.concat([main, bench], ignore_index=True)


def analyse(runs: pd.DataFrame, check: bool = True) -> dict:
    """B1-B3 with the frozen pipeline. `runs` holds D·I, D·C and B (corrected rows are used)."""
    if check:
        for w in WINDOWS:
            check_benchmark_runs(runs[runs['policy'] == POLICY], w)
    pairs = tdf.paired_differences(runs, SPECS)
    bv = tdf.block_values(pairs)
    blocks = tdf.block_statistics(bv, SPECS)
    summary = tdf.summarize(blocks, SPECS)
    assert not summary['tested'].any()
    return dict(pairs=pairs, block_values=bv, blocks=blocks, summary=summary)


def write_tables(blocks: pd.DataFrame, summary: pd.DataFrame, out_dir=None) -> list[Path]:
    out_dir = Path(out_dir) if out_dir else tables_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame in ((BLOCKS_FILE, blocks), (SUMMARY_FILE, summary)):
        frame.to_csv(out_dir / name, index=False, float_format='%.12g')
        paths.append(out_dir / name)
    return paths


# --------------------------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Addendum B: the daily benchmark on the trading-date fraction grid.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sweep')
    s.add_argument('--window', required=True, choices=WINDOWS)
    s.add_argument('--workers', type=int, default=12)
    s.add_argument('--limit-tasks', type=int, default=None)
    s.add_argument('--families', nargs='+', default=None, choices=FAMILIES)
    s.add_argument('--seeds', nargs='+', type=int, default=None)
    s.add_argument('--algos', nargs='+', default=None, choices=ALGOS)
    sub.add_parser('analyse')
    args = ap.parse_args(argv)

    if args.cmd == 'analyse':
        res = analyse(load_runs())
        for p in write_tables(res['blocks'], res['summary']):
            print('wrote', p)
        return 0

    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(var, '1')
    tasks = benchmark_tasks(args.window, args.families, args.seeds, args.algos, args.limit_tasks)
    print(f'window {args.window}: validating setup ...', flush=True)
    t0 = time.perf_counter()
    setup = benchmark_setup(args.window)
    print(f'  setup ok in {time.perf_counter() - t0:.1f} s: N={setup.N}, added dates {setup.added_dates}', flush=True)
    del setup
    summary = sw.run_tasks(tasks, args.workers, out_root(), worker=benchmark_worker,
                           progress=lambda m: print(m, flush=True))
    print(f"sweep done in {summary['wall_s'] / 60:.1f} min: {len(summary['results'])} run, "
          f"{summary['n_skipped_before']} skipped, {len(summary['errors'])} errors", flush=True)
    if summary['errors']:
        print('FAILED TASKS:', [e['key'] for e in summary['errors']], flush=True)
        return 1
    if len(tasks) != TASKS_PER_WINDOW:
        print(f'subset run ({len(tasks)} of {TASKS_PER_WINDOW} tasks): K1 and the runs table not applicable', flush=True)
        return 0
    report = check_benchmark_runs(collect(args.window), args.window)
    print('K1 passed:', {k: v for k, v in report.items() if k != 'window'}, flush=True)
    path, windows = write_runs_table()
    print(f'K3 passed; wrote {path} (complete windows: {windows})', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
