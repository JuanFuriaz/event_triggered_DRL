"""
Fast tests of the step-5 sweep driver (utils/tdf_sweep.py): task enumeration, schedule construction from the
manifest, the shard schema and validation, atomic writes, skip/resume logic with a fake worker, collection
and the sort key. No trained model and no market data are needed.

Run:  uv run --frozen --with pytest python -m pytest tests/test_tdf_sweep.py -q
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import tdf_sweep as sw  # noqa: E402
from utils import trading_date_fraction as tdf  # noqa: E402

WINDOW = 'w3'
N = sw.PROTOCOL_N[WINDOW]


@pytest.fixture(autouse=True)
def finrl_env(tmp_path, monkeypatch):
    monkeypatch.setenv('FINRL_PATH', str(tmp_path / 'finrl'))


def fake_dates(n=N):
    return [str(d.date()) for d in pd.bdate_range('2025-01-02', periods=n)]


@lru_cache(maxsize=1)
def _full_fake_manifest():
    eligible = {w: fake_dates(sw.PROTOCOL_N[w]) for w in sw.WINDOWS}
    return tdf.build_manifest(eligible, dict(sw.PROTOCOL_OBS))


def fake_manifest(window=WINDOW):
    m = _full_fake_manifest()
    return m[m['window'] == window].reset_index(drop=True), fake_dates(sw.PROTOCOL_N[window])


def fake_result(n_dates, all_cash=False, seed=0):
    rng = np.random.default_rng(seed)
    one = lambda: {'Return%': float(rng.normal()), 'Sharpe': float('nan') if all_cash else float(rng.normal()),
                   'MaxDD%': -float(abs(rng.normal())), 'trades': int(rng.integers(0, 50)),
                   'invested_fraction': float(rng.uniform())}
    return {'n_dates': n_dates, 'n_decisions': n_dates - 1, 'all_cash': all_cash, 'legacy': one(), 'corrected': one()}


def fake_shard(task, all_cash_first=False):
    manifest, eligible = fake_manifest(task['window'])
    crossover = eligible[::2][:sw.PROTOCOL_OBS[(task['family'], task['window'])]]
    scheds = sw.build_schedules(task['family'], task['window'], task['seed'], manifest, eligible, crossover)
    results = [fake_result(len(s['dates']), all_cash=(all_cash_first and i == 0), seed=i) for i, s in enumerate(scheds)]
    return sw.result_rows(task, sw.PROTOCOL_N[task['window']], scheds, results)


# ------------------------------------------------------------------------------------------ tasks
def test_task_enumeration_is_120_unique_per_window():
    for w in sw.WINDOWS:
        tasks = sw.sweep_tasks(w)
        assert len(tasks) == sw.TASKS_PER_WINDOW == 120
        assert len({sw.task_key(t) for t in tasks}) == 120
        assert len({sw.shard_name(t) for t in tasks}) == 120
        assert {t['window'] for t in tasks} == {w}
        assert {t['policy'] for t in tasks} == {'DI', 'DC', 'EC', 'RC'}
        assert {t['algo'] for t in tasks} == {'a2c', 'ppo', 'sac'}
        assert {t['seed'] for t in tasks} == {42, 123, 456, 789, 1234}


def test_filters_and_limit():
    tasks = sw.sweep_tasks('w3', families=['moving_average'], seeds=[123], algos=['ppo'])
    assert [t['policy'] for t in tasks] == ['DI', 'DC', 'EC', 'RC'] and len(tasks) == 4
    assert len(sw.sweep_tasks('w3', limit=7)) == 7
    with pytest.raises(ValueError):
        sw.sweep_tasks('w9')
    with pytest.raises(ValueError):
        sw.sweep_tasks('w3', algos=['dqn'])


def test_schedules_per_task_is_122_and_rows_244():
    assert sw.SCHEDULES_PER_TASK == 122 and sw.ROWS_PER_TASK == 244
    assert sw.SCHEDULES_PER_TASK * sw.TASKS_PER_WINDOW == 14640                      # corrected rows per window


# ----------------------------------------------------------------------------------------- schedules
def test_schedules_follow_the_manifest_and_nest():
    manifest, eligible = fake_manifest()
    crossover = eligible[3::2][:105]
    scheds = sw.build_schedules('moving_average', WINDOW, 123, manifest, eligible, crossover)
    assert len(scheds) == 122
    assert [(s['schedule'], s['label'], s['draw']) for s in scheds] == sw.CELLS_PER_TASK
    assert scheds[0]['dates'] == eligible and scheds[1]['dates'] == crossover
    counts = {'f10': 25, 'f20': 50, 'f40': 100, 'f60': 150, 'f80': 200, 'obs': 105}
    row = manifest[(manifest.family == 'moving_average') & (manifest.window == WINDOW) & (manifest.seed == 123)
                   & (manifest.draw == 7)].iloc[0]
    by = {(s['label'], s['draw']): s['dates'] for s in scheds if s['schedule'] == 'random'}
    for label, n in counts.items():
        for draw in sw.DRAWS:
            assert len(by[(label, draw)]) == n and by[(label, draw)] == sorted(by[(label, draw)])
        assert by[(label, 7)] == sorted(row['ordering'].split(';')[:n])
    for draw in sw.DRAWS:                                    # nesting
        assert set(by[('f10', draw)]) < set(by[('f20', draw)]) < set(by[('f40', draw)]) < set(by[('f60', draw)]) < set(by[('f80', draw)])
    # schedules depend on (family, window, seed, draw) only: not on policy or algo
    again = sw.build_schedules('moving_average', WINDOW, 123, manifest, eligible, crossover)
    assert [s['dates'] for s in again] == [s['dates'] for s in scheds]
    other_seed = sw.build_schedules('moving_average', WINDOW, 42, manifest, eligible, crossover)
    assert by[('f10', 1)] != next(s['dates'] for s in other_seed if (s['label'], s['draw']) == ('f10', 1))


# ------------------------------------------------------------------------------------------ shards
TASK = {'family': 'moving_average', 'window': WINDOW, 'policy': 'DC', 'algo': 'ppo', 'seed': 123}


def test_rows_match_run_columns_and_schema():
    df = fake_shard(TASK)
    assert tuple(df.columns) == tdf.RUN_COLUMNS
    assert len(df) == 244
    assert set(df['valuation']) == {'corrected', 'legacy'} and (df['valuation'].value_counts() == 122).all()
    daily = df[df['label'] == 'daily']
    assert (daily['fraction'] == 1.0).all() and (daily['draw'] == 0).all() and (daily['n_dates'] == N).all()
    cross = df[df['label'] == 'crossover']
    assert (cross['schedule'] == 'crossover').all() and np.allclose(cross['fraction'], 105 / N)
    rnd = df[df['schedule'] == 'random']
    assert set(rnd['label']) == set(sw.RANDOM_LABELS) and set(rnd['draw']) == set(range(1, 21))
    assert np.allclose(rnd['fraction'], rnd['n_dates'] / N)
    assert sw.shard_problems(df, TASK) == []


def test_shard_validation_catches_problems():
    good = fake_shard(TASK)
    assert sw.shard_problems(good.iloc[:-1], TASK)                                    # 243 rows
    assert sw.shard_problems(good.drop(columns=['draw']), TASK)                       # schema
    bad = good.copy(); bad.loc[3, 'Return%'] = np.nan
    assert any('missing' in p for p in sw.shard_problems(bad, TASK))
    bad = good.copy(); bad.loc[bad.index[0], 'Sharpe'] = np.nan                        # NaN Sharpe without all_cash
    assert any('Sharpe' in p for p in sw.shard_problems(bad, TASK))
    ok_cash = fake_shard(TASK, all_cash_first=True)                                    # NaN Sharpe where all_cash: fine
    assert sw.shard_problems(ok_cash, TASK) == [] and ok_cash['Sharpe'].isna().sum() == 2
    bad = good.copy(); bad.loc[5, 'invested_fraction'] = 1.2
    assert any('invested' in p for p in sw.shard_problems(bad, TASK))
    bad = good.copy(); bad.loc[5, 'algo'] = 'a2c'
    assert any('algo' in p for p in sw.shard_problems(bad, TASK))
    bad = pd.concat([good.iloc[:243], good.iloc[[0]]], ignore_index=True)             # duplicate cell, one missing
    assert any('duplicate' in p for p in sw.shard_problems(bad, TASK))


def test_atomic_write_leaves_no_temp_file_and_roundtrips(tmp_path):
    df = fake_shard(TASK, all_cash_first=True)
    target = tmp_path / 'sub' / 'shard.csv'
    sw.atomic_write_csv(df, target)
    assert target.exists() and [p.name for p in target.parent.iterdir()] == ['shard.csv']
    back = sw.read_shard(target)
    assert sw.shard_problems(back, TASK) == []
    pd.testing.assert_frame_equal(back, df, check_dtype=False, check_exact=True)


def test_write_shard_never_overwrites_a_valid_shard(tmp_path):
    df = fake_shard(TASK)
    assert sw.write_shard(df, TASK, tmp_path) == 'written'
    path = sw.shard_path(TASK, tmp_path)
    before = path.read_bytes()
    other = df.copy(); other['Return%'] = other['Return%'] + 1.0
    assert sw.write_shard(other, TASK, tmp_path) == 'exists'
    assert path.read_bytes() == before
    with pytest.raises(ValueError):
        sw.write_shard(df.iloc[:-2], {**TASK, 'seed': 42}, tmp_path)                  # invalid shards are refused
    path.write_text('garbage')                                                         # a corrupt shard is replaced
    assert not sw.shard_is_valid(path, TASK)
    assert sw.write_shard(df, TASK, tmp_path) == 'written' and sw.shard_is_valid(path, TASK)


# ---------------------------------------------------------------------------------- skip / resume
def fake_worker(job):
    """Stands in for sweep_worker: writes a valid shard through the real write path."""
    info = {'key': sw.task_key(job), 'status': 'error', 'load_s': 0.1, 'rollout_s': 0.2, 'wall_s': 0.3, 'n_rows': 0,
            'error': None}
    if sw.shard_is_valid(sw.shard_path(job, job['out_root']), job):
        return {**info, 'status': 'skipped', 'n_rows': 244}
    status = sw.write_shard(fake_shard(job), job, job['out_root'])
    return {**info, 'status': 'done' if status == 'written' else 'skipped', 'n_rows': 244}


def test_resume_skips_valid_shards(tmp_path):
    tasks = sw.sweep_tasks(WINDOW, families=['bollinger'], seeds=[42], algos=['a2c'])
    assert len(tasks) == 4
    log = []
    first = sw.run_tasks(tasks[:2], workers=1, out_root=tmp_path, worker=fake_worker, progress=log.append)
    assert first['n_skipped_before'] == 0 and [r['status'] for r in first['results']] == ['done', 'done']
    second = sw.run_tasks(tasks, workers=1, out_root=tmp_path, worker=fake_worker, progress=log.append)
    assert second['n_skipped_before'] == 2 and len(second['results']) == 2
    assert [r['key'] for r in second['results']] == [sw.task_key(t) for t in tasks[2:]]
    third = sw.run_tasks(tasks, workers=1, out_root=tmp_path, worker=fake_worker, progress=log.append)
    assert third['n_skipped_before'] == 4 and third['results'] == []
    todo, done = sw.pending_tasks(tasks, tmp_path)
    assert todo == [] and len(done) == 4
    sw.shard_path(tasks[1], tmp_path).write_text('x')                                  # corrupt one: it is rerun
    todo, done = sw.pending_tasks(tasks, tmp_path)
    assert [sw.task_key(t) for t in todo] == [sw.task_key(tasks[1])]


# --------------------------------------------------------------------------------------- collect
def test_collect_complete_window_passes_c1_and_sorts(tmp_path):
    tasks = sw.sweep_tasks(WINDOW)
    for t in tasks:
        sw.write_shard(fake_shard(t), t, tmp_path)
    assert sw.window_is_complete(WINDOW, tmp_path)
    runs = sw.collect(WINDOW, tmp_path)
    assert len(runs) == 120 * 244 == 29280
    assert (runs['valuation'] == 'corrected').sum() == 14640
    report = tdf.check_runs_complete(runs, WINDOW)
    assert report['n_rows'] == 14640
    again = sw.sort_runs(runs.sample(frac=1.0, random_state=1))
    pd.testing.assert_frame_equal(again, runs)
    first = runs.iloc[0]
    assert (first['family'], first['policy'], first['label'], first['valuation']) == ('moving_average', 'DI', 'daily', 'corrected')
    # label order daily, crossover, f10..f80, obs inside one task
    one = runs[(runs.family == 'bollinger') & (runs.seed == 42) & (runs.algo == 'a2c') & (runs.policy == 'RC')
               & (runs.valuation == 'corrected') & (runs.draw <= 1)]
    assert list(one['label'].drop_duplicates()) == ['daily', 'crossover', 'f10', 'f20', 'f40', 'f60', 'f80', 'obs']


def test_collect_incomplete_window_raises_but_subset_reads(tmp_path):
    tasks = sw.sweep_tasks(WINDOW)
    for t in tasks[:5]:
        sw.write_shard(fake_shard(t), t, tmp_path)
    assert not sw.window_is_complete(WINDOW, tmp_path)
    with pytest.raises(ValueError, match='missing or invalid'):
        sw.collect(WINDOW, tmp_path)
    part = sw.collect(WINDOW, tmp_path, tasks=tasks[:5], require_complete=False)
    assert len(part) == 5 * 244


def test_paths(tmp_path):
    t = TASK
    assert sw.shard_name(t) == 'moving_average_DC_ppo_123.csv'
    assert sw.shard_path(t, tmp_path) == tmp_path / 'runs' / 'w3' / 'moving_average_DC_ppo_123.csv'
    assert sw.timing_path(t, tmp_path).parent.name == '_timing'
    assert str(sw.shard_path(t)).endswith('results/dow/experiment_tdf_v1/runs/w3/moving_average_DC_ppo_123.csv')
    assert sw.tables_root(tmp_path) == tmp_path / 'tables'
