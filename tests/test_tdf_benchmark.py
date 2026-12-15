"""
Fast tests of addendum B (utils/tdf_benchmark.py): tasks, the trailing-date extension of the benchmark data,
check K1 and K3, and the B1-B3 analysis on SYNTHETIC runs with planted effects. No model or market data needed.

Run:  uv run --frozen --with pytest python -m pytest tests/test_tdf_benchmark.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import tdf_benchmark as tb  # noqa: E402
from utils import tdf_sweep as sw  # noqa: E402
from utils import trading_date_fraction as tdf  # noqa: E402


@pytest.fixture(autouse=True)
def finrl_env(tmp_path, monkeypatch):
    monkeypatch.setenv('FINRL_PATH', str(tmp_path / 'finrl'))


def test_tasks_are_30_unique_per_window_and_filters_work():
    tasks = tb.benchmark_tasks('w3')
    assert len(tasks) == tb.TASKS_PER_WINDOW == 30
    assert len({sw.task_key(t) for t in tasks}) == 30
    assert {t['policy'] for t in tasks} == {'B'}
    assert len(tb.benchmark_tasks('w1', families=['bollinger'], algos=['ppo'])) == 5
    assert len(tb.benchmark_tasks('w1', limit=3)) == 3
    with pytest.raises(ValueError):
        tb.benchmark_tasks('w9')
    with pytest.raises(ValueError):
        tb.benchmark_tasks('w1', seeds=[7])


def test_shards_go_to_the_benchmark_root():
    t = tb.benchmark_tasks('w4')[0]
    p = sw.shard_path(t, tb.out_root())
    assert p.parent == tb.out_root() / 'runs' / 'w4'
    assert p.name == 'moving_average_B_a2c_42.csv'


def _panel(dates, tics=('AAA', 'BBB'), extra=True):
    rows = []
    for i, d in enumerate(dates):
        for j, t in enumerate(tics):
            r = {'date': d, 'tic': t, 'close': 100.0 + i + 10 * j, 'open': 99.0 + i, 'high': 101.0 + i,
                 'low': 98.0 + i, 'volume': 1e6 + i, 'day': i % 5}
            if extra:
                r.update({'macd': 0.1 * i + j, 'rsi_30': 50.0 + i, 'vix': 20.0, 'turbulence': 1.0 + i})
            rows.append(r)
    return pd.DataFrame(rows)


def test_extend_adds_trailing_date_with_family_prices_and_carried_indicators():
    dates = ['2025-12-29', '2025-12-30', '2025-12-31']
    bench = _panel(dates[:2])
    fam = _panel(dates, extra=False)
    fam.loc[fam['date'] == '2025-12-31', 'close'] += 0.5            # distinct price on the added date
    ext, added = tb.extend_daily_df(bench, fam, dates)
    assert added == ['2025-12-31']
    assert list(ext.columns) == list(bench.columns) and len(ext) == 6
    last = ext[ext['date'] == '2025-12-31'].set_index('tic')
    prev = ext[ext['date'] == '2025-12-30'].set_index('tic')
    famlast = fam[fam['date'] == '2025-12-31'].set_index('tic')
    for col in ('close', 'open', 'high', 'low', 'volume', 'day'):
        np.testing.assert_array_equal(last[col], famlast.loc[last.index, col])
    for col in ('macd', 'rsi_30', 'vix', 'turbulence'):
        np.testing.assert_array_equal(last[col], prev[col])
    assert list(ext['date']) == sorted(ext['date'])


def test_extend_is_identity_when_nothing_is_missing_and_refuses_inner_gaps():
    dates = ['2025-12-29', '2025-12-30', '2025-12-31']
    bench = _panel(dates)
    ext, added = tb.extend_daily_df(bench, _panel(dates, extra=False), dates)
    assert added == [] and len(ext) == len(bench)
    gappy = bench[bench['date'] != '2025-12-30']
    with pytest.raises(ValueError, match='non-trailing'):
        tb.extend_daily_df(gappy, _panel(dates, extra=False), dates)
    short_fam = _panel(dates, extra=False)
    short_fam = short_fam[~((short_fam['date'] == '2025-12-31') & (short_fam['tic'] == 'BBB'))]
    with pytest.raises(ValueError, match='full ticker panel'):
        tb.extend_daily_df(bench[bench['date'] != '2025-12-31'], short_fam, dates)


def synthetic_with_b(effects=None, b_effects=None, rng_seed=0):
    """Synthetic main runs (frozen generator) plus B rows: B is the D·I rows shifted by `b_effects`
    {label: Return% shift}, so B1-B3 have known values. B@daily is made identical across families (K3)."""
    main = tdf.synthetic_runs(effects=effects, noise=1.0, rng_seed=rng_seed, shared_noise='key')
    b = main[main['policy'] == 'DI'].copy()
    b['policy'] = 'B'
    for lab, shift in (b_effects or {}).items():
        b.loc[b['label'] == lab, 'Return%'] -= shift                    # DI - B = shift
    daily = b['label'] == 'daily'
    first = b[daily & (b['family'] == tdf.FAMILIES[0])].set_index(['window', 'seed', 'algo', 'valuation'])
    idx = b[daily].set_index(['window', 'seed', 'algo', 'valuation']).index
    for m in tdf.METRICS:
        b.loc[daily, m] = first.loc[idx, m].to_numpy()
    return main, b


def test_k1_and_k3_pass_on_complete_runs_and_catch_problems():
    _, b = synthetic_with_b()
    for w in tdf.WINDOWS:
        assert tb.check_benchmark_runs(b, w)['n_rows'] == tb.ROWS_PER_WINDOW == 3660
    assert tb.check_daily_same_across_families(b) == 3 * 5 * 3
    with pytest.raises(ValueError, match='K1'):
        tb.check_benchmark_runs(b.drop(b.index[5]), 'w1')
    bad = b.copy()
    bad.loc[bad.index[0], 'Sharpe'] = np.nan
    with pytest.raises(ValueError, match='K1'):
        tb.check_benchmark_runs(bad, bad.loc[bad.index[0], 'window'])
    off = b.copy()
    i = off.index[(off['label'] == 'daily') & (off['family'] == 'bollinger')][0]
    off.loc[i, 'Return%'] += 1e-9
    with pytest.raises(AssertionError):
        tb.check_daily_same_across_families(off)


def test_analysis_recovers_planted_effects_without_holm():
    # D·I - B = +2 at every label; D·C - D·I = +1 at f40 (Q1-style effect); B restricted: none planted
    labels = tdf.CURVE + ('obs', 'crossover')
    main, b = synthetic_with_b(effects={('DC', 'f40'): 1.0}, b_effects={lab: 2.0 for lab in labels})
    res = tb.analyse(pd.concat([main, b], ignore_index=True))
    s = res['summary']
    pooled = s[(s['scope'] == 'pooled') & (s['metric'] == 'Return%')].set_index(['contrast', 'family', 'statistic'])
    for fam in tdf.FAMILIES:
        assert abs(pooled.loc[('DI-B', fam, 'level'), 'estimate'] - 2.0) < 0.3
        assert abs(pooled.loc[('DC-B', fam, 'at_f40'), 'estimate'] - 3.0) < 0.5
        assert abs(pooled.loc[('B@f-B@daily', fam, 'at_daily'), 'estimate']) == 0
    assert not s['tested'].any() and s['p_holm'].isna().all()
    assert set(s['question']) == {'B1', 'B2', 'B3'}
    assert set(s[s['contrast'] == 'B@obs-B@crossover']['statistic']) == {'estimate'}
    assert 'crossover_point' in set(s[s['contrast'] == 'DC-B']['statistic'])


def test_decomposition_dc_minus_b_equals_q1_plus_di_minus_b_per_block():
    main, b = synthetic_with_b(effects={('DC', 'f20'): 0.7}, b_effects={'f60': -1.0})
    runs = pd.concat([main, b], ignore_index=True)
    res = tb.analyse(runs)
    q1 = tdf.block_statistics(tdf.block_values(tdf.paired_differences(runs, [tdf.SPECS[0]])), [tdf.SPECS[0]])
    bl = res['blocks']
    key = ['family', 'window', 'seed', 'metric', 'statistic']
    dcb = bl[bl['contrast'] == 'DC-B'].set_index(key)['value']
    dib = bl[bl['contrast'] == 'DI-B'].set_index(key)['value']
    q = q1.set_index(key)['value'].reindex(dcb.index)
    common = dcb.index[dcb.index.get_level_values('statistic').isin(['level', 'trend', 'at_f10', 'at_f40', 'at_daily'])]
    np.testing.assert_allclose(dcb.loc[common], q.loc[common] + dib.loc[common], rtol=0, atol=1e-9)
