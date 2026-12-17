"""Valuation reconciliation of the original selected-date cells (KBS revision, 2026-12-17).

The original exports valued every rollout on selected dates with the legacy reconstruction
(utils.common.reconstruct_daily_curve fed FinRL's aliased state_memory). That merges the first
two trading steps when counting executions; returns are unaffected (protocol Section 3a of
docs/experiments/trading_date_fraction_protocol.md in the paper repository).

This script reruns, without retraining, every original cell that used the reconstructed path,
with the frozen evaluation function utils.trading_date_fraction.evaluate_schedule, which returns
the legacy and the corrected valuation from one rollout. It never edits the frozen module, the
original exports or the saved schedules.

Rollouts per block (window x indicator family x algorithm x seed), 14 in total:
  DE, EE, DR, RD, RR    for both representations (hybrid = Indicators & crossovers,
                        binary = Crossovers only)
  BL_E, BL_R            Indicator Baseline on crossover dates / on the frozen random dates
  B_E, B_R              daily ten-indicator benchmark on crossover dates / on the frozen random dates
Each rollout reproduces the original notebook's model, evaluation rows, input columns and
valuation calendar (dow_3_backtest, dow_4_ablations, dow_5_controls). The daily cells (DD, ED,
daily baseline, daily hybrid, daily benchmark) used FinRL's own daily path and are not rerun.

Usage (from FinRLCode/event_triggered_DRL):
  uv run --frozen python -m utils.valuation_reconcile run   [--workers 8] [--windows w1 w4 w3]
  uv run --frozen python -m utils.valuation_reconcile check     # legacy rows vs the original exports
  uv run --frozen python -m utils.valuation_reconcile build     # corrected seed exports (after check)
  uv run --frozen python -m utils.valuation_reconcile figures   # corrected interval, heatmap and descriptive outputs
  uv run --frozen python -m utils.valuation_reconcile exposure  # corrected invested share, cost and DJIA beta
Corrected exports go to tables_mv2boll/valuation_reconcile/v1/ with the original folder layout, so
every analysis script that takes --data-dir can read them unchanged.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WINDOWS = ('w1', 'w4', 'w3')
SEEDS = (42, 123, 456, 789, 1234)
ALGOS = ('a2c', 'ppo', 'sac')
FAMILIES = {
    'mvx2': dict(fam5='moving_average', full='mvx2', flt='flt_mvx2', full_trg='mvx2_trg',
                 flt_trg='flt_mvx2_trg', baseline='mv2'),
    'bollx': dict(fam5='bollinger', full='bollx', flt='flt_bollx', full_trg='bollx_trg',
                  flt_trg='flt_bollx_trg', baseline='boll'),
}
# representation -> (daily role, event role, random-trained model folder, run-name infix)
REPS = {
    'hybrid': ('full', 'flt', 'experiment_smrsc_hybrid_v1', 'placebo_hybrid'),
    'binary': ('full_trg', 'flt_trg', 'experiment_smrsc_trg_v1', 'placebo'),
}
DATASETS = sorted({d for f in FAMILIES.values() for k, d in f.items() if k != 'fam5'} | {'all'})
CELLS = ('DE', 'EE', 'DR', 'RD', 'RR')
LADDER = ('BL_E', 'BL_R', 'B_E', 'B_R')
METRICS = ('Return%', 'Sharpe', 'MaxDD%', 'trades', 'invested_fraction')


def finrl_path() -> Path:
    return Path(os.environ['FINRL_PATH'])


def out_root() -> Path:
    return finrl_path() / 'results' / 'dow' / 'valuation_reconcile_v1'


def schedule_dir() -> Path:
    return finrl_path() / 'results' / 'dow' / 'experiment_smrsc_trg_v1' / 'schedules'


def _sorted_df(df: pd.DataFrame) -> pd.DataFrame:
    return df.copy().sort_values(['date', 'tic'], ignore_index=True)


@lru_cache(maxsize=1)
def window_data(window: str) -> dict:
    from utils.common import make_window_data
    return make_window_data(DATASETS, windows=[window], cvtd=False, splits=['train', 'test'])[window]


@lru_cache(maxsize=1)
def placebo_manifest() -> pd.DataFrame:
    return pd.read_csv(schedule_dir() / 'schedule_manifest.csv')


def placebo_dates(fam5: str, window: str, seed: int) -> set[str]:
    from utils.common import load_frozen_target_dates, manifest_row_lookup
    row = manifest_row_lookup(placebo_manifest(), fam5, window, 'test', seed)
    return load_frozen_target_dates('placebo', None, row)


def _calendar(df: pd.DataFrame):
    from utils.common import build_full_price_wide
    return build_full_price_wide(df)


def block_specs(window: str, fam: str, algo: str, seed: int) -> list[dict]:
    """The 14 rollouts of one block: model files, evaluation rows, input columns and calendar,
    each as in the original notebook that produced the export row."""
    from utils.common import control_model_run_name, get_indicators

    data = window_data(window)
    names = FAMILIES[fam]
    fam5 = names['fam5']
    exp1 = finrl_path() / 'models' / 'dow' / 'experiment_1'
    test = lambda ds: data[ds]['test']['df']
    tag = lambda ds: data[ds]['train']['tag']
    exp1_model = lambda ds: (exp1 / f'{tag(ds)}_{algo}_s{seed}.zip', exp1 / f'{tag(ds)}_{algo}_s{seed}_vecnorm.pkl')
    rand = placebo_dates(fam5, window, seed)
    hybrid_daily = test(names['full'])
    flt_hybrid = test(names['flt'])
    specs = []

    for rep, (daily_role, event_role, rand_dir, infix) in REPS.items():
        daily_ds, event_ds = names[daily_role], names[event_role]
        daily_df = test(daily_ds)
        rc_name = control_model_run_name(tag(event_ds), event_ds, infix, fam5, algo, seed)
        rc_dir = finrl_path() / 'models' / 'dow' / rand_dir
        rc_model = (rc_dir / f'{rc_name}.zip', rc_dir / f'{rc_name}_vecnorm.pkl')

        # DE (dow_4 cell 12): daily-trained model on the shared hybrid crossover rows,
        # hybrid daily calendar.
        specs.append(dict(cell='DE', rep=rep, model=exp1_model(daily_ds), df=flt_hybrid,
                          indicators=get_indicators(daily_ds, df=flt_hybrid), calendar=hybrid_daily))
        # EE (dow_3 cell 8): crossover-trained model on its own crossover rows, bollx calendar.
        ee_df = test(event_ds)
        specs.append(dict(cell='EE', rep=rep, model=exp1_model(event_ds), df=ee_df,
                          indicators=get_indicators(event_ds, df=ee_df), calendar=test('bollx')))
        # DR (dow_4 cell 25): daily-trained model on its daily rows at the frozen random dates.
        dr_df = daily_df[daily_df['date'].astype(str).isin(rand)]
        specs.append(dict(cell='DR', rep=rep, model=exp1_model(daily_ds), df=dr_df,
                          indicators=get_indicators(event_ds, df=dr_df), calendar=daily_df))
        # RD (dow_4 cell 25): random-trained model on every daily row, reconstructed path.
        specs.append(dict(cell='RD', rep=rep, model=rc_model, df=daily_df,
                          indicators=get_indicators(event_ds, df=daily_df), calendar=daily_df))
        # RR (dow_5 evaluate_condition_rows): hybrid uses the daily rows at the random dates
        # (materialize_hybrid_schedule); binary uses the saved schedule with shuffled crossover
        # panels. Calendar: the mvx2 daily dataframe (CALENDAR_SOURCE_DATASET).
        if rep == 'hybrid':
            rr_df = test(names['full'])
            rr_df = rr_df[rr_df['date'].astype(str).isin(rand)]
        else:
            rr_df = pd.read_csv(schedule_dir() / f'placebo_{fam5}_{window}_test_s{seed}.csv')
            rr_df['date'] = rr_df['date'].astype(str)
            if set(rr_df['date']) != rand:
                raise AssertionError(f'{window}/{fam5}/s{seed}: saved placebo schedule differs from the manifest')
        specs.append(dict(cell='RR', rep=rep, model=rc_model, df=rr_df,
                          indicators=get_indicators(event_ds, df=rr_df), calendar=test('mvx2')))

    # Ladder (dow_4 cells 30 and 33): Indicator Baseline and daily benchmark, hybrid daily calendar.
    base = names['baseline']
    bl_r = hybrid_daily[hybrid_daily['date'].astype(str).isin(rand)]
    specs.append(dict(cell='BL_E', rep='hybrid', model=exp1_model(base), df=flt_hybrid,
                      indicators=get_indicators(base, df=flt_hybrid), calendar=hybrid_daily))
    specs.append(dict(cell='BL_R', rep='hybrid', model=exp1_model(base), df=bl_r,
                      indicators=get_indicators(base, df=bl_r), calendar=hybrid_daily))
    all_df = test('all')
    trigger_dates = set(flt_hybrid['date'].astype(str))
    b_e = all_df[all_df['date'].astype(str).isin(trigger_dates)]
    b_r = all_df[all_df['date'].astype(str).isin(rand)]
    specs.append(dict(cell='B_E', rep='hybrid', model=exp1_model('all'), df=b_e,
                      indicators=get_indicators('all', df=b_e), calendar=hybrid_daily))
    specs.append(dict(cell='B_R', rep='hybrid', model=exp1_model('all'), df=b_r,
                      indicators=get_indicators('all', df=b_r), calendar=hybrid_daily))
    return specs


def run_block(key: tuple) -> pd.DataFrame:
    """All rollouts of one block; two rows (legacy, corrected) per rollout."""
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import A2C, PPO, SAC
    from utils import trading_date_fraction as tdf

    window, fam, algo, seed = key
    algo_cls = {'a2c': A2C, 'ppo': PPO, 'sac': SAC}[algo]
    rows = []
    for spec in block_specs(window, fam, algo, seed):
        zp, vp = spec['model']
        if not (zp.exists() and vp.exists()):
            raise FileNotFoundError(f'missing model files {zp}')
        policy = tdf.load_policy(zp, vp, algo_cls, spec['indicators'])
        df = _sorted_df(spec['df'])
        price_wide, full_dates = _calendar(spec['calendar'])
        dates = sorted(df['date'].astype(str).unique())
        res = tdf.evaluate_schedule(policy, df, dates, price_wide, full_dates)
        for valuation in ('legacy', 'corrected'):
            rows.append(dict(window=window, family=fam, algo=algo, seed=seed, cell=spec['cell'],
                             rep=spec['rep'], valuation=valuation, n_dates=res['n_dates'],
                             model=zp.name, **{m: res[valuation][m] for m in METRICS}))
    return pd.DataFrame(rows)


def shard_path(key: tuple) -> Path:
    window, fam, algo, seed = key
    return out_root() / 'shards' / f'{window}_{fam}_{algo}_s{seed}.csv'


def run(windows=WINDOWS, workers: int = 8) -> Path:
    keys = [(w, f, a, s) for w in windows for f in FAMILIES for a in ALGOS for s in SEEDS]
    todo = [k for k in keys if not shard_path(k).exists()]
    (out_root() / 'shards').mkdir(parents=True, exist_ok=True)
    print(f'{len(keys)} blocks, {len(keys) - len(todo)} already done, {len(todo)} to run')
    t0 = time.perf_counter()
    # Group by window so each worker process loads one window's data once.
    todo.sort(key=lambda k: k[0])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_block, k): k for k in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            k = futures[fut]
            df = fut.result()
            tmp = shard_path(k).with_suffix('.tmp')
            df.to_csv(tmp, index=False)
            tmp.replace(shard_path(k))
            print(f'[{i}/{len(todo)}] {k} {len(df)} rows  {time.perf_counter() - t0:.0f}s', flush=True)
    runs = pd.concat([pd.read_csv(shard_path(k)) for k in keys], ignore_index=True)
    path = out_root() / 'runs.csv'
    runs.to_csv(path, index=False)
    print(f'wrote {path} ({len(runs)} rows)')
    return path


# ------------------------------------------------------------------------------------ check
TABLES = REPO / 'tables_mv2boll'
EXPORT_MAP = {
    # (export, export cell or stage) -> (cell, rep)
    ('2x2', 'DE'): ('DE', None), ('2x2', 'EE'): ('EE', None),
    ('random2x2', 'DR'): ('DR', None), ('random2x2', 'RD'): ('RD', None), ('random2x2', 'RR'): ('RR', None),
    ('ladder', 'baseline restricted to selected dates'): ('BL_E', 'hybrid'),
    ('ladder', 'baseline restricted to random dates'): ('BL_R', 'hybrid'),
    ('ladder', 'daily benchmark restricted to selected dates'): ('B_E', 'hybrid'),
    ('ladder', 'daily benchmark restricted to random dates'): ('B_R', 'hybrid'),
    ('ladder', 'scheduler hybrid'): ('EE', 'hybrid'),
    ('ladder', 'scheduler binary state'): ('EE', 'binary'),
}
FAM5_TO_FAM = {v['fam5']: k for k, v in FAMILIES.items()}


def original_rows() -> pd.DataFrame:
    """Rows of the three original seed exports that came from the reconstructed path, keyed like runs.csv."""
    out = []
    for name, path in (('2x2', TABLES / '2x2' / '2x2_train_eval_sequence_seed_mean_metrics.csv'),
                       ('random2x2', TABLES / '2x2' / 'random2x2_train_eval_sequence_seed_mean_metrics.csv')):
        d = pd.read_csv(path)
        for r in d.itertuples(index=False):
            if (name, r.cell) not in EXPORT_MAP:
                continue
            fam = r.family.removesuffix('_trg')
            rep = 'binary' if r.family.endswith('_trg') else 'hybrid'
            out.append(dict(export=name, label=r.cell, window=r.window, family=fam, algo=r.algo, seed=int(r.seed),
                            cell=EXPORT_MAP[(name, r.cell)][0], rep=rep, ret=r._5, sh=r.Sharpe, dd=r._7,
                            tr=r.Trades))
    d = pd.read_csv(TABLES / 'ladder' / 'scheduler_ladder_seed_controls_placebo.csv')
    for r in d.itertuples(index=False):
        if ('ladder', r.stage) not in EXPORT_MAP:
            continue
        cell, rep = EXPORT_MAP[('ladder', r.stage)]
        out.append(dict(export='ladder', label=r.stage, window=r.window, family=FAM5_TO_FAM[r.family], algo=r.algo,
                        seed=int(r.seed), cell=cell, rep=rep, ret=r._5, sh=r.Sharpe, dd=r._7, tr=r.Trades))
    return pd.DataFrame(out)


def check(tol: float = 0.005) -> bool:
    runs = pd.read_csv(out_root() / 'runs.csv')
    leg = runs[runs.valuation == 'legacy'].set_index(['window', 'family', 'algo', 'seed', 'cell', 'rep'])
    cor = runs[runs.valuation == 'corrected'].set_index(['window', 'family', 'algo', 'seed', 'cell', 'rep'])
    orig = original_rows()
    k = ['window', 'family', 'algo', 'seed', 'cell', 'rep']
    m = orig.join(leg[['Return%', 'Sharpe', 'MaxDD%', 'trades']], on=k, how='left')
    missing = m['Return%'].isna().sum()
    m['dRet'] = (m['Return%'] - m.ret).abs()
    m['dSh'] = (m['Sharpe'] - m.sh).abs()
    m['dDD'] = (m['MaxDD%'] - m.dd).abs()
    m['dTr'] = (m['trades'] - m.tr).abs()
    summary = m.groupby(['export', 'label']).agg(n=('dRet', 'size'), maxRet=('dRet', 'max'), maxSh=('dSh', 'max'),
                                                 maxDD=('dDD', 'max'), maxTr=('dTr', 'max'))
    print('Legacy valuation vs the original exports (absolute differences):')
    print(summary.to_string())
    ret_same = np.allclose(leg['Return%'].sort_index(), cor['Return%'].sort_index(), rtol=0, atol=1e-6)
    print(f'\nRows compared: {len(m)}; missing rollouts: {missing}')
    print(f'Return identical under both valuations for all {len(leg)} rollouts: {ret_same}')
    ok = (missing == 0 and summary[['maxRet', 'maxSh', 'maxDD']].max().max() <= tol + 1e-9
          and summary.maxTr.max() == 0 and ret_same)
    print('ALL ORIGINAL CELLS REPRODUCED' if ok else 'MISMATCH')
    m.to_csv(out_root() / 'check_legacy_vs_exports.csv', index=False)
    return ok


# ------------------------------------------------------------------------------------ build
CORRECTED_DIR = TABLES / 'valuation_reconcile' / 'v1'
SEED_EXPORTS = {
    '2x2': Path('2x2') / '2x2_train_eval_sequence_seed_mean_metrics.csv',
    'random2x2': Path('2x2') / 'random2x2_train_eval_sequence_seed_mean_metrics.csv',
    'ladder': Path('ladder') / 'scheduler_ladder_seed_controls_placebo.csv',
}


def build() -> list[Path]:
    """Corrected copies of the three seed exports, same schema, rows and order. Rows from the
    reconstructed path take the corrected Sharpe, MaxDD% and Trades (rounded like the originals:
    3 and 2 decimals); Return% is kept and checked to agree. Daily rows are copied unchanged.
    Also writes valuation_runs.csv (both valuations of every rollout, with invested share)."""
    if not check():
        raise SystemExit('legacy reproduction failed: corrected exports not written')
    runs = pd.read_csv(out_root() / 'runs.csv')
    k = ['window', 'family', 'algo', 'seed', 'cell', 'rep']
    cor = runs[runs.valuation == 'corrected'].set_index(k)
    orig = original_rows()
    written = []
    for name, rel in SEED_EXPORTS.items():
        src = pd.read_csv(TABLES / rel)
        out = src.copy()
        o = orig[orig.export == name]
        for r in o.itertuples(index=False):
            c = cor.loc[(r.window, r.family, r.algo, r.seed, r.cell, r.rep)]
            if name == 'ladder':
                fam5 = FAMILIES[r.family]['fam5']
                mask = (out.family == fam5) & (out.stage == r.label)
            else:
                fam = r.family + ('_trg' if r.rep == 'binary' else '')
                mask = (out.family == fam) & (out.cell == r.label)
            mask &= (out.window == r.window) & (out.algo == r.algo) & (out.seed == r.seed)
            if mask.sum() != 1:
                raise AssertionError(f'{name}: {mask.sum()} rows for {r}')
            if abs(round(c['Return%'], 2) - float(out.loc[mask, 'Return%'].iloc[0])) > 0.005 + 1e-9:
                raise AssertionError(f'{name}: return differs for {r}')
            out.loc[mask, 'Sharpe'] = round(float(c['Sharpe']), 3)
            out.loc[mask, 'MaxDD%'] = round(float(c['MaxDD%']), 2)
            out.loc[mask, 'Trades'] = float(c['trades'])
        changed = int((out[['Sharpe', 'MaxDD%', 'Trades']] != src[['Sharpe', 'MaxDD%', 'Trades']]).any(axis=1).sum())
        path = CORRECTED_DIR / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)
        written.append(path)
        print(f'{path.relative_to(REPO)}: {len(out)} rows, {len(o)} from the reconstructed path, {changed} changed')
    written += build_configuration_summaries()
    written.append(build_metrics_table())
    runs_path = CORRECTED_DIR / 'valuation_runs.csv'
    runs.to_csv(runs_path, index=False)
    written.append(runs_path)
    print(f'{runs_path.relative_to(REPO)}: {len(runs)} rows')
    return written


def _summary_stats(values: np.ndarray) -> dict:
    """Mean, SD, n and t interval of five seed values, as utils.tables (_seed_ci_stats / trades_ci_stats)."""
    from utils.tables import _t_crit
    n = len(values)
    mean, std = values.mean(), values.std(ddof=1)
    half = _t_crit(n) * std / np.sqrt(n)
    return dict(mean=round(float(mean), 3), std=round(float(std), 3), n=n,
                ci_lo=round(float(mean - half), 3), ci_hi=round(float(mean + half), 3), bare=float(mean))


def build_configuration_summaries() -> list[Path]:
    """Corrected configuration summaries (*_mean_metrics.csv): the rows of the reconstructed cells
    are recomputed from the corrected seed table for Sharpe, MaxDD% and Trades. The unchanged
    Return% columns are recomputed the same way and must reproduce the original file (method check)."""
    written = []
    keys = ['family', 'window', 'algo', 'cell']
    for stem, cells in (('2x2_train_eval_sequence', ('DE', 'EE')),
                        ('random2x2_train_eval_sequence', ('DR', 'RD', 'RR'))):
        src = pd.read_csv(TABLES / '2x2' / f'{stem}_mean_metrics.csv')
        seeds = pd.read_csv(CORRECTED_DIR / '2x2' / f'{stem}_seed_mean_metrics.csv')
        out = src.copy()
        worst = 0.0
        for i, row in src[src.cell.isin(cells)].iterrows():
            g = seeds[(seeds.family == row.family) & (seeds.window == row.window)
                      & (seeds.algo == row.algo) & (seeds.cell == row.cell)]
            if len(g) != 5:
                raise AssertionError(f'{stem}: {len(g)} seeds for {tuple(row[keys])}')
            r = _summary_stats(g['Return%'].to_numpy(float))
            worst = max(worst, abs(r['mean'] - row['Return%_mean']), abs(r['ci_lo'] - row['Return%_ci_lo']),
                        abs(r['ci_hi'] - row['Return%_ci_hi']), abs(r['bare'] - row['Return%']))
            for m in ('Sharpe', 'MaxDD%', 'Trades'):
                s = _summary_stats(g[m].to_numpy(float))
                out.loc[i, m] = s['bare']
                for part in ('mean', 'std', 'n', 'ci_lo', 'ci_hi'):
                    out.loc[i, f'{m}_{part}'] = s[part]
        if worst > 0.0015:
            raise AssertionError(f'{stem}: summary method does not reproduce Return% (max diff {worst})')
        path = CORRECTED_DIR / '2x2' / f'{stem}_mean_metrics.csv'
        out.to_csv(path, index=False)
        written.append(path)
        print(f'{path.relative_to(REPO)}: method check on Return% max diff {worst:.4f}')
    return written


FLT_DATASETS = {'flt_mvx2': 'mvx2', 'flt_mvx2_trg': 'mvx2_trg', 'flt_bollx': 'bollx', 'flt_bollx_trg': 'bollx_trg'}


def build_metrics_table() -> Path:
    """Corrected metrics_table.csv for the descriptive comparison with the daily benchmark: in the rows
    of the four crossover-scheduled datasets (the EE cells), the per-seed statistics (<metric>_mean, _std,
    _ci_lo, _ci_hi for Return%, Sharpe, MaxDD% and Trades) are recomputed from the corrected seed table.
    Method check: the same computation on the original seed table reproduces the original file exactly.
    The curve-averaged columns (Return%, Sharpe, MaxDD%, CAGR, Sortino, ...) are left as they were; the
    reported analyses use only the per-seed statistics."""
    src = pd.read_csv(TABLES / 'metrics_table.csv')

    def rebuild(seed_path: Path):
        seeds = pd.read_csv(seed_path)
        seeds = seeds[seeds.cell == 'EE']
        out, worst = src.copy(), 0.0
        for i, row in src[src.dataset.isin(FLT_DATASETS)].iterrows():
            g = seeds[(seeds.family == FLT_DATASETS[row.dataset]) & (seeds.window == row.window)
                      & (seeds.algo == row.algo)]
            if len(g) != 5:
                raise AssertionError(f'metrics_table: {len(g)} seeds for {row.dataset}/{row.window}/{row.algo}')
            for m in ('Return%', 'Sharpe', 'MaxDD%', 'Trades'):
                s = _summary_stats(g[m].to_numpy(float))
                for part in ('mean', 'std', 'ci_lo', 'ci_hi'):
                    worst = max(worst, abs(s[part] - row[f'{m}_{part}']))
                    out.loc[i, f'{m}_{part}'] = s[part]
        return out, worst

    _, check_diff = rebuild(TABLES / SEED_EXPORTS['2x2'])
    if check_diff > 1e-9:
        raise AssertionError(f'metrics_table method check failed (max diff {check_diff})')
    out, _ = rebuild(CORRECTED_DIR / SEED_EXPORTS['2x2'])
    path = CORRECTED_DIR / 'metrics_table.csv'
    out.to_csv(path, index=False)
    print(f'{path.relative_to(REPO)}: method check exact; flt_* per-seed statistics replaced')
    return path


# --------------------------------------------------------------------------------- exposure
EXPOSURE_CELLS = ('EE', 'RR', 'DR')
EXPOSURE_EXPORT = 'exposure_dd_ee_rr_dr_seedlevel.csv'
COST_PCT = 0.001


def djia_path(window: str) -> Path:
    return out_root() / f'djia_{window}.csv'


def djia_series(window: str) -> pd.Series:
    """DJIA closes over the window's test period (dow_3_backtest get_djia_baseline), cached on first use."""
    path = djia_path(window)
    if not path.exists():
        from finrl.meta.preprocessor.yahoodownloader import YahooDownloader
        from utils.config import WINDOWS as WINDOW_DATES
        start, end = WINDOW_DATES[window]['test']
        df = YahooDownloader(start_date=start, end_date=end, ticker_list=['^DJI']).fetch_data()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.sort_values('date')[['date', 'close']].to_csv(path, index=False)
    s = pd.read_csv(path).set_index('date')['close']
    s.index = pd.to_datetime(s.index)
    return s


def beta_against(curve: pd.Series, index: pd.Series) -> float:
    """Beta of daily returns against the index, as utils.tables.compute_metrics (Beta_DJIA, 3 decimals)."""
    c = curve.copy()
    c.index = pd.to_datetime(c.index)
    both = pd.concat([c.pct_change().dropna().rename('s'), index.pct_change().dropna().rename('b')],
                     axis=1, join='inner')
    return round(float(both.cov().iloc[0, 1] / both['b'].var()), 3)


def exposure_block(key: tuple) -> pd.DataFrame:
    """Invested share, transaction cost and DJIA beta of the EE, RR and DR rollouts of one block.

    Legacy cost: compute_exposure_and_cost on the legacy holdings indexed by date_memory (the
    original export's convention, row k on d_k). Corrected cost: snapshot holdings, row k
    (after the trade on d_{k-1}) on d_{k-1}, i.e. every trade priced on its own date; it is checked
    against the environment's cash accounting (cash change = -net purchases - cost).
    """
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import A2C, PPO, SAC
    from utils import trading_date_fraction as tdf
    from utils.common import compute_exposure_and_cost

    window, fam, algo, seed = key
    algo_cls = {'a2c': A2C, 'ppo': PPO, 'sac': SAC}[algo]
    djia = djia_series(window)
    rows = []
    for spec in block_specs(window, fam, algo, seed):
        if spec['cell'] not in EXPOSURE_CELLS:
            continue
        zp, vp = spec['model']
        policy = tdf.load_policy(zp, vp, algo_cls, spec['indicators'])
        df = _sorted_df(spec['df'])
        price_wide, full_dates = _calendar(spec['calendar'])
        dates = sorted(df['date'].astype(str).unique())
        res = tdf.evaluate_schedule(policy, df, dates, price_wide, full_dates, keep_raw=True)
        raw = res['raw']
        tickers = list(price_wide.columns)
        dm = pd.DatetimeIndex(pd.to_datetime(raw['date_memory']))
        legacy_pos = pd.DataFrame(raw['legacy_holdings'], index=dm, columns=tickers)
        _, legacy_cost = compute_exposure_and_cost(legacy_pos, price_wide, full_dates, raw['legacy_curve'],
                                                   cost_pct=COST_PCT)
        corr_curve = raw['corrected_frame']['total_value']
        corr_index = [dm[0] - pd.Timedelta(days=1)] + list(dm[:-1])
        corr_pos = pd.DataFrame(raw['corrected_holdings'], index=corr_index, columns=tickers)
        _, corr_cost = compute_exposure_and_cost(corr_pos, price_wide, full_dates, corr_curve, cost_pct=COST_PCT)
        # independent check from the environment's own cash accounting
        n = price_wide.shape[1]
        snaps = [np.asarray(s, dtype=float) for s in raw['snapshots']]
        cash_prev, hold_prev, env_cost = float(raw['initial_amount']), np.zeros(n), 0.0
        for k, s in enumerate(snaps):  # snapshot k: cash and holdings right after the trade on d_k
            cash, hold = s[0], s[1 + n:1 + 2 * n]
            prices = price_wide.loc[dm[k], tickers].to_numpy(dtype=float)
            env_cost += cash_prev - cash - float(((hold - hold_prev) * prices).sum())
            cash_prev, hold_prev = cash, hold
        if not np.isclose(env_cost, corr_cost, rtol=1e-6, atol=1e-4):
            raise AssertionError(f'{key} {spec["cell"]} {spec["rep"]}: cost {corr_cost} vs cash accounting {env_cost}')
        family = FAMILIES[fam]['full'] + ('' if spec['rep'] == 'hybrid' else '_trg')
        for valuation, curve, cost in (('legacy', raw['legacy_curve'], legacy_cost),
                                       ('corrected', corr_curve, corr_cost)):
            rows.append(dict(representation='hybrid' if spec['rep'] == 'hybrid' else 'trg', family=family,
                             window=window, algo=algo, seed=seed, cell=spec['cell'], valuation=valuation,
                             invested_fraction=res[valuation]['invested_fraction'], total_cost=cost,
                             beta_djia=beta_against(curve, djia)))
    return pd.DataFrame(rows)


def exposure(workers: int = 8) -> Path:
    """Rerun EE, RR and DR with raw outputs, check the legacy values against the original exposure
    export, and write the corrected export (DD rows copied unchanged: daily path, already correct)."""
    for w in WINDOWS:
        djia_series(w)
    keys = [(w, f, a, s) for w in WINDOWS for f in FAMILIES for a in ALGOS for s in SEEDS]
    shard_dir = out_root() / 'exposure_shards'
    shard_dir.mkdir(parents=True, exist_ok=True)
    todo = [k for k in keys if not (shard_dir / f'{k[0]}_{k[1]}_{k[2]}_s{k[3]}.csv').exists()]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(exposure_block, k): k for k in sorted(todo)}
        for i, fut in enumerate(as_completed(futures), 1):
            k = futures[fut]
            fut.result().to_csv(shard_dir / f'{k[0]}_{k[1]}_{k[2]}_s{k[3]}.csv', index=False)
            print(f'[{i}/{len(todo)}] {k} {time.perf_counter() - t0:.0f}s', flush=True)
    runs = pd.concat([pd.read_csv(shard_dir / f'{k[0]}_{k[1]}_{k[2]}_s{k[3]}.csv') for k in keys],
                     ignore_index=True)
    original = pd.read_csv(TABLES / EXPOSURE_EXPORT)
    key = ['family', 'window', 'algo', 'seed', 'cell']
    legacy = runs[runs.valuation == 'legacy'].merge(original, on=key, suffixes=('', '_orig'))
    if len(legacy) != len(runs) // 2:
        raise AssertionError(f'{len(legacy)} of {len(runs) // 2} legacy rollouts matched the original export')
    diffs = {m: float((legacy[m] - legacy[m + '_orig']).abs().max())
             for m in ('invested_fraction', 'total_cost', 'beta_djia')}
    print('legacy vs original exposure export, max abs differences:', diffs)
    if diffs['invested_fraction'] > 1e-9 or diffs['total_cost'] > 1e-6 or diffs['beta_djia'] > 0:
        raise AssertionError('legacy exposure values do not reproduce the original export')
    corrected = runs[runs.valuation == 'corrected'].drop(columns='valuation')
    out = original.set_index(key)
    upd = corrected.set_index(key)[['invested_fraction', 'total_cost', 'beta_djia']]
    out.loc[upd.index, upd.columns] = upd
    out = out.reset_index()[original.columns]
    path = CORRECTED_DIR / EXPOSURE_EXPORT
    out.to_csv(path, index=False)
    runs.to_csv(CORRECTED_DIR / 'exposure_valuation_runs.csv', index=False)
    changed = (out[['invested_fraction', 'total_cost', 'beta_djia']].values
               != original[['invested_fraction', 'total_cost', 'beta_djia']].values).any(axis=1).sum()
    print(f'wrote {path}: {len(out)} rows, {changed} changed (DD rows unchanged)')
    return path


FIGURES_OUT = REPO / 'imgs' / 'mv2boll' / 'descriptive' / 'corrected_valuation'
LEGACY_GUARD = 'Crossover checkpoint mismatch'


def figures(output_dir: Path = FIGURES_OUT) -> Path:
    """Rerun the unchanged figure generators on the corrected exports (after build).

    The generators read one --data-dir. A temporary folder links the corrected 2x2, ladder and
    metrics_table.csv and the unchanged w1/w3/w4 retention inputs. descriptive_figures hard-codes the
    legacy crossover checkpoint (606.3 trades); only that guard is downgraded to a notice, every other
    guard stays enforced. Provenance paths are rewritten to repository paths and their hashes checked.
    """
    import hashlib
    import json
    import tempfile

    import utils.descriptive_benchmark_figure as dbf
    import utils.descriptive_figures as dfig
    import utils.random_vs_crossover_figure as rvc
    import utils.scheduling_effects_heatmap as heat

    repo = REPO.resolve()
    corrected = CORRECTED_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    guard = dfig.require

    def require(condition, message):
        if message == LEGACY_GUARD and not condition:
            print('notice: legacy crossover checkpoint differs (expected under the corrected valuation)')
            return
        guard(condition, message)

    with tempfile.TemporaryDirectory(prefix='valuation_figures_') as tmp:
        data = Path(tmp)
        links = {'2x2': corrected / '2x2', 'ladder': corrected / 'ladder',
                 'metrics_table.csv': corrected / 'metrics_table.csv'}
        links.update({w: TABLES / w for w in ('w1', 'w3', 'w4')})
        for name, target in links.items():
            (data / name).symlink_to(target.resolve())
        dfig.require = require
        try:
            rvc.generate(data, output_dir)
            heat.generate(data, output_dir)
            dfig.generate(data, output_dir)
            dbf.generate(data, output_dir)
        finally:
            dfig.require = guard

        def rel(path: Path) -> str:
            return str(path.resolve().relative_to(repo))

        replacements = sorted(((str(data / n), rel(t)) for n, t in links.items()), key=lambda x: -len(x[0]))
        replacements += [(str(data), rel(corrected)), (str(output_dir.resolve()), rel(output_dir)),
                         (str(repo) + '/', '')]

    def fix(obj):
        if isinstance(obj, dict):
            return {fix(k): fix(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [fix(v) for v in obj]
        if isinstance(obj, str):
            for old, new in replacements:
                obj = obj.replace(old, new)
        return obj

    note = ('Corrected-valuation rerun by utils/valuation_reconcile.py figures: inputs are the '
            'tables_mv2boll/valuation_reconcile/v1 exports (w1/w3/w4 retention inputs unchanged); only the '
            f'hard-coded legacy "{LEGACY_GUARD}" guard of descriptive_figures was downgraded to a notice.')
    bad = 0
    for path in sorted(output_dir.glob('*.json')):
        obj = fix(json.loads(path.read_text()))
        obj['valuation_note'] = note
        text = json.dumps(obj, indent=2)
        if tmp in text or '/tmp/' in text:
            raise RuntimeError(f'temporary path left in {path}')
        path.write_text(text + '\n')

        def walk(o):
            nonlocal bad
            if isinstance(o, dict):
                if isinstance(o.get('path'), str) and isinstance(o.get('sha256'), str):
                    f = repo / o['path']
                    if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != o['sha256']:
                        print(f'provenance mismatch: {path.name}: {o["path"]}')
                        bad += 1
                for k, v in o.items():
                    if isinstance(v, str) and len(v) == 64 and '/' in k and (repo / k).suffix:
                        f = repo / k
                        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != v:
                            print(f'provenance mismatch: {path.name}: {k}')
                            bad += 1
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(obj)
    if bad:
        raise RuntimeError(f'{bad} provenance hash mismatches')
    print(f'figures written to {output_dir}; provenance paths rewritten and hashes verified')
    return output_dir


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--workers', type=int, default=8)
    r.add_argument('--windows', nargs='+', default=list(WINDOWS))
    sub.add_parser('check')
    sub.add_parser('build')
    x = sub.add_parser('exposure')
    x.add_argument('--workers', type=int, default=8)
    f = sub.add_parser('figures')
    f.add_argument('--output-dir', type=Path, default=FIGURES_OUT)
    a = p.parse_args(argv)
    if a.cmd == 'run':
        run(tuple(a.windows), a.workers)
        return 0
    if a.cmd == 'exposure':
        exposure(a.workers)
        return 0
    if a.cmd == 'figures':
        figures(a.output_dir)
        return 0
    if a.cmd == 'build':
        build()
        return 0
    return 0 if check() else 1


if __name__ == '__main__':
    sys.exit(main())
