"""
Unit tests for the analysis code of the trading-date fraction experiment (step 4; protocol Sections 2, 3,
4 "Aggregation" and "Multiple testing", 5C):
/home/main/Dropbox/phd/ResearchFinRL/paper/docs/experiments/trading_date_fraction_protocol.md

Everything runs on SYNTHETIC runs (`tdf.synthetic_runs`); no rollout, no trained model, no real result.

Run:  uv run --frozen --with pytest python -m pytest tests/test_tdf_analysis.py -q
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import trading_date_fraction as tdf  # noqa: E402

Q1 = [s for s in tdf.SPECS if s['question'] == 'Q1']
Q2 = [s for s in tdf.SPECS if s['question'] == 'Q2']
Q3 = [s for s in tdf.SPECS if s['question'] == 'Q3']
Q4 = [s for s in tdf.SPECS if s['question'] == 'Q4']
BLOCK_KEY = ['family', 'window', 'seed']

# noise-free synthetic data has zero-variance blocks (p undefined): expected, tested separately
pytestmark = pytest.mark.filterwarnings('ignore:Holm family:UserWarning')


def pipeline(runs, specs):
    """pairs and block table for a subset of the contrasts (fast)."""
    pairs = tdf.paired_differences(runs, specs)
    return pairs, tdf.block_statistics(tdf.block_values(pairs), specs)


def pooled(summary, **where):
    """The single pooled summary row selected by the keyword arguments."""
    sel = summary[summary['scope'] == 'pooled']
    for k, v in where.items():
        sel = sel[sel[k] == v]
    assert len(sel) == 1, (where, len(sel))
    return sel.iloc[0]


def zero_mean_block_offsets(runs, mask, seed=7):
    """Add a block-level offset to Return% on `mask` rows; per family the 15 offsets average to exactly 0."""
    rng = np.random.default_rng(seed)
    for family in tdf.FAMILIES:
        off = rng.normal(size=15)
        off -= off.mean()
        blocks = [(w, s) for w in tdf.WINDOWS for s in tdf.SEEDS]
        for (w, s), o in zip(blocks, off):
            runs.loc[mask & (runs['family'] == family) & (runs['window'] == w) & (runs['seed'] == s),
                     'Return%'] += o


@pytest.fixture(scope='module')
def full():
    """One full analysis (3 windows, both families, legacy rows present) with planted effects and noise."""
    effects = {('DC', lab): 2.0 for lab in tdf.CURVE + ('obs',)}
    runs = tdf.synthetic_runs(effects=effects, noise=1.0, rng_seed=1, legacy=True)
    return runs, tdf.analyse(runs)


# ----------------------------------------------------------------------------------------- check C1
def test_complete_grid_passes_C1_with_14640_rows_per_window():
    runs = tdf.synthetic_runs(noise=1.0, legacy=True)
    for w in tdf.WINDOWS:
        report = tdf.check_runs_complete(runs, w)
        assert report['n_rows'] == report['n_expected'] == 14640


def test_C1_fails_on_a_missing_row():
    runs = tdf.synthetic_runs(noise=0.0, windows=('w3',))
    with pytest.raises(ValueError, match='n_rows=14639'):
        tdf.check_runs_complete(runs.drop(index=1234), 'w3')


def test_C1_fails_on_a_duplicate_row():
    runs = tdf.synthetic_runs(noise=0.0, windows=('w3',))
    bad = pd.concat([runs, runs.iloc[[10]]], ignore_index=True)
    with pytest.raises(ValueError, match='n_duplicate_keys=1'):
        tdf.check_runs_complete(bad, 'w3')


def test_C1_fails_on_nan_sharpe_without_all_cash_and_on_all_cash_with_a_sharpe():
    runs = tdf.synthetic_runs(noise=0.0, windows=('w3',))
    bad = runs.copy()
    bad.loc[5, 'Sharpe'] = np.nan
    with pytest.raises(ValueError, match='n_sharpe_nan_without_all_cash=1'):
        tdf.check_runs_complete(bad, 'w3')
    bad = runs.copy()
    bad.loc[5, 'all_cash'] = True
    with pytest.raises(ValueError, match='n_all_cash_with_sharpe=1'):
        tdf.check_runs_complete(bad, 'w3')
    ok = runs.copy()
    ok.loc[5, ['all_cash', 'Sharpe']] = [True, np.nan]            # allowed: all-cash run, Sharpe undefined
    assert tdf.check_runs_complete(ok, 'w3')['n_all_cash'] == 1


def test_C1_fails_on_a_missing_return_value():
    runs = tdf.synthetic_runs(noise=0.0, windows=('w3',))
    runs.loc[7, 'Return%'] = np.nan
    with pytest.raises(ValueError, match='n_missing_values=1'):
        tdf.check_runs_complete(runs, 'w3')


# ---------------------------------------------------------------------------- planted effects (Q1, Q3)
def test_planted_level_is_recovered_with_zero_trend_and_ci_covers_it():
    effects = {('DC', lab): 2.0 for lab in tdf.CURVE + ('obs',)}
    runs = tdf.synthetic_runs(effects=effects, noise=0.0)
    zero_mean_block_offsets(runs, runs['policy'] == 'DC')          # block-level spread, mean exactly 0
    _, blocks = pipeline(runs, Q1)
    summary = tdf.summarize(blocks, Q1)
    for family in tdf.FAMILIES:
        level = pooled(summary, family=family, metric='Return%', statistic='level')
        trend = pooled(summary, family=family, metric='Return%', statistic='trend')
        assert level['estimate'] == pytest.approx(2.0, abs=1e-10)
        assert trend['estimate'] == pytest.approx(0.0, abs=1e-10)
        assert level['ci_low'] < 2.0 < level['ci_high']
        assert level['n_blocks'] == 15
        for lab in tdf.CURVE + ('obs',):                            # the descriptive per-fraction values
            assert pooled(summary, family=family, metric='Return%', statistic=f'at_{lab}')['estimate'] \
                == pytest.approx(2.0, abs=1e-10)


def test_planted_trend_gives_b_equal_0_1_c_and_level_equal_a_plus_0_42_c():
    a, c = 1.5, -4.0
    effects = {('EC', lab): a + c * x for lab, x in tdf.CURVE_F.items()}
    runs = tdf.synthetic_runs(effects=effects, noise=0.0)
    _, blocks = pipeline(runs, Q3)
    summary = tdf.summarize(blocks, Q3)
    for family in tdf.FAMILIES:
        assert pooled(summary, family=family, metric='Return%', statistic='trend')['estimate'] \
            == pytest.approx(0.1 * c, abs=1e-10)
        assert pooled(summary, family=family, metric='Return%', statistic='level')['estimate'] \
            == pytest.approx(a + c * 0.42, abs=1e-10)
        for lab, x in tdf.CURVE_F.items():
            assert pooled(summary, family=family, metric='Return%', statistic=f'at_{lab}')['estimate'] \
                == pytest.approx(a + c * x, abs=1e-10)
        assert pooled(summary, family=family, metric='Return%', statistic='crossover_point')['estimate'] \
            == pytest.approx(0.0, abs=1e-10)                         # no effect planted at crossover trading
    # every block carries the same theta and b
    lv = blocks[(blocks['statistic'] == 'level') & (blocks['metric'] == 'Return%')]['value']
    assert np.allclose(lv, a + c * 0.42, atol=1e-10)


# ------------------------------------------------------------------------------------------ zero effect
def test_common_noise_cancels_exactly_in_same_label_contrasts():
    runs = tdf.synthetic_runs(noise=3.0, shared_noise='key', rng_seed=3)
    same_label = Q1 + Q3 + [s for s in tdf.SPECS if s['question'] == 'X']
    pairs, blocks = pipeline(runs, same_label)
    assert (pairs[list(tdf.METRICS)] == 0).all().all()               # every paired Delta is exactly 0
    assert (blocks['value'] == 0).all()                              # so are theta, b and every point
    assert len(blocks) > 0


def test_block_level_common_noise_cancels_in_every_contrast_including_q2_and_q4():
    runs = tdf.synthetic_runs(noise=3.0, shared_noise='block', rng_seed=4)
    pairs, blocks = pipeline(runs, tdf.SPECS)
    assert (pairs[list(tdf.METRICS)] == 0).all().all()
    assert (blocks['value'] == 0).all()


def test_zero_effect_with_independent_noise_does_not_give_small_p_values_systematically():
    t0 = time.perf_counter()
    p_level, p_trend = [], []
    for rep in range(60):
        runs = tdf.synthetic_runs(noise=1.0, rng_seed=1000 + rep, families=('moving_average',), draws=(1, 2))
        _, blocks = pipeline(runs, Q1)
        sel = blocks[(blocks['metric'] == 'Return%')]
        p_level.append(tdf.contrast(sel[sel['statistic'] == 'level']['value'])['p'])
        p_trend.append(tdf.contrast(sel[sel['statistic'] == 'trend']['value'])['p'])
    for p in (np.array(p_level), np.array(p_trend)):
        assert 0.005 <= (p < 0.05).mean() <= 0.12, (p < 0.05).mean()    # nominal 0.05
        assert 0.3 < p.mean() < 0.7                                        # p is roughly uniform under H0
    assert time.perf_counter() - t0 < 10


# ---------------------------------------------------------------------------------------- Q2 and Q4
def test_q2_curve_is_exactly_zero_at_daily_and_pairs_every_draw_with_the_single_daily_run():
    runs = tdf.synthetic_runs(noise=0.0)
    m = (runs['policy'] == 'DI') & (runs['label'] == 'f10')
    runs.loc[m, 'Return%'] = 10.0 + runs.loc[m, 'draw']              # draw-dependent values
    runs.loc[(runs['policy'] == 'DI') & (runs['label'] == 'daily'), 'Return%'] = 3.0
    pairs, blocks = pipeline(runs, Q2)
    di = pairs[(pairs['contrast'] == 'DI@f-DI@daily') & (pairs['label'] == 'f10')]
    assert len(di) == 2 * 3 * 5 * 3 * 20                              # one pair per draw, none lost
    assert np.allclose(di['Return%'], 7.0 + di['draw'])              # each draw minus the one daily run (=3)
    daily = pairs[pairs['label'] == 'daily']
    assert (daily[list(tdf.METRICS)] == 0).all().all()               # Delta is 0 at f = 1
    assert (daily['draw'] == 0).all()
    pts = blocks[(blocks['statistic'] == 'at_daily')]
    assert (pts['value'] == 0).all()
    # the zero point is part of the curve: trend and level of the DI curve follow from the five reduced
    # values (f10: 10 + mean draw 10.5 - 3 = 17.5; the others 5 - 3 = 2) and the zero at 1.0
    y = np.array([17.5, 2, 2, 2, 2, 0.0])
    x = np.array([tdf.CURVE_F[l] for l in tdf.CURVE])
    slope = np.polyfit(x, y, 1)[0] * 0.1
    got = blocks[(blocks['contrast'] == 'DI@f-DI@daily') & (blocks['metric'] == 'Return%')]
    assert np.allclose(got[got['statistic'] == 'trend']['value'], slope)
    assert np.allclose(got[got['statistic'] == 'level']['value'], y[:5].mean())


def test_q4_planted_obs_minus_crossover_difference_is_recovered():
    runs = tdf.synthetic_runs(effects={('DI', 'obs'): 1.5, ('DC', 'obs'): 1.5}, noise=0.0)
    _, blocks = pipeline(runs, Q4)
    summary = tdf.summarize(blocks, Q4)
    assert set(summary['contrast']) == {'DI@obs-DI@crossover', 'DC@obs-DC@crossover'}
    for row in summary[summary['scope'] == 'pooled'].itertuples():
        if row.metric == 'Return%':
            assert row.statistic == 'estimate'
            assert row.estimate == pytest.approx(1.5, abs=1e-10)
    # with noise the interval still covers the planted value
    runs = tdf.synthetic_runs(effects={('DI', 'obs'): 1.5, ('DC', 'obs'): 1.5}, noise=0.5, rng_seed=11)
    _, blocks = pipeline(runs, Q4)
    summary = tdf.summarize(blocks, Q4)
    for row in summary[(summary['scope'] == 'pooled') & (summary['metric'] == 'Return%')].itertuples():
        assert row.ci_low < 1.5 < row.ci_high


# -------------------------------------------------------------------------------- weighting, all-cash
def block_mask(runs, family='moving_average', window='w3', seed=42):
    return (runs['family'] == family) & (runs['window'] == window) & (runs['seed'] == seed)


def test_block_value_is_mean_over_algos_of_per_algo_draw_means_when_pairs_are_dropped_unevenly():
    runs = tdf.synthetic_runs(noise=0.0, windows=('w3',))
    rng = np.random.default_rng(5)
    delta = {a: rng.normal(size=20) for a in tdf.ALGOS}
    dropped = {'a2c': range(1, 11), 'ppo': [], 'sac': range(1, 4)}        # draws without a valid Sharpe
    for a in tdf.ALGOS:
        for d in tdf.DRAWS:
            m = block_mask(runs) & (runs['policy'] == 'DC') & (runs['label'] == 'f10') \
                & (runs['algo'] == a) & (runs['draw'] == d)
            runs.loc[m, 'Sharpe'] += delta[a][d - 1]
            if d in dropped[a]:
                runs.loc[m, ['all_cash', 'Sharpe']] = [True, np.nan]
    tdf.check_runs_complete(runs, 'w3')                                # the table is still complete
    _, blocks = pipeline(runs, Q1)
    row = blocks[(blocks['family'] == 'moving_average') & (blocks['seed'] == 42) & (blocks['metric'] == 'Sharpe')
                 & (blocks['statistic'] == 'at_f10')].iloc[0]
    valid = {a: [delta[a][d - 1] for d in tdf.DRAWS if d not in dropped[a]] for a in tdf.ALGOS}
    expected = np.mean([np.mean(v) for v in valid.values()])           # draws first, then algos
    pooled_mean = np.mean(sum(valid.values(), []))                     # the wrong weighting
    assert abs(expected - pooled_mean) > 1e-3                          # the test can tell them apart
    assert row['value'] == pytest.approx(expected, abs=1e-12)
    assert row['n_dropped_pairs'] == 13 and row['n_pairs'] == 60


def test_all_cash_pair_is_dropped_from_sharpe_only_and_counted():
    runs = tdf.synthetic_runs(noise=0.0, windows=('w3',))
    m = block_mask(runs) & (runs['policy'] == 'DC') & (runs['label'] == 'f10') & (runs['algo'] == 'a2c') \
        & (runs['draw'] == 3)
    assert m.sum() == 1
    runs.loc[m, ['all_cash', 'Sharpe', 'invested_fraction']] = [True, np.nan, 0.0]
    runs.loc[m, 'Return%'] += 4.0                                       # the pair's Return is still informative
    assert tdf.check_runs_complete(runs, 'w3')['n_all_cash'] == 1
    pairs, blocks = pipeline(runs, Q1)
    one = blocks[(blocks['family'] == 'moving_average') & (blocks['seed'] == 42)
                 & (blocks['statistic'] == 'at_f10')].set_index('metric')
    assert one.loc['Sharpe', 'n_dropped_pairs'] == 1
    for metric in ('Return%', 'MaxDD%', 'trades', 'invested_fraction'):
        assert one.loc[metric, 'n_dropped_pairs'] == 0
    assert one.loc['Return%', 'value'] == pytest.approx(4.0 / 20 / 3)    # a2c: 4/20, then mean of 3 algos
    assert one.loc['Sharpe', 'value'] == pytest.approx(0.0)              # remaining pairs are 0; not NaN
    other = blocks[(blocks['seed'] != 42) | (blocks['family'] != 'moving_average')]
    assert (other['n_dropped_pairs'] == 0).all()
    assert pairs['Return%'].notna().all() and pairs['Sharpe'].isna().sum() >= 1


def test_a_block_whose_pairs_are_all_dropped_has_nan_value_and_nan_curve_statistics():
    runs = tdf.synthetic_runs(noise=0.0, windows=('w3',))
    m = block_mask(runs) & (runs['policy'] == 'DC') & (runs['label'] == 'f40')
    runs.loc[m, ['all_cash', 'Sharpe']] = [True, np.nan]
    _, blocks = pipeline(runs, Q1)
    row = blocks[(blocks['family'] == 'moving_average') & (blocks['seed'] == 42) & (blocks['metric'] == 'Sharpe')
                 ].set_index('statistic')
    assert np.isnan(row.loc['at_f40', 'value']) and row.loc['at_f40', 'n_dropped_pairs'] == 60
    assert np.isnan(row.loc['level', 'value']) and np.isnan(row.loc['trend', 'value'])
    assert row.loc['at_f10', 'value'] == 0 and row.loc['at_daily', 'value'] == 0
    # a NaN at daily only spoils the trend, not the level
    runs = tdf.synthetic_runs(noise=0.0, windows=('w3',))
    m = block_mask(runs) & (runs['policy'] == 'DC') & (runs['label'] == 'daily')
    runs.loc[m, ['all_cash', 'Sharpe']] = [True, np.nan]
    _, blocks = pipeline(runs, Q1)
    row = blocks[(blocks['family'] == 'moving_average') & (blocks['seed'] == 42) & (blocks['metric'] == 'Sharpe')
                 ].set_index('statistic')
    assert row.loc['level', 'value'] == 0 and np.isnan(row.loc['trend', 'value'])
    summary = tdf.summarize(blocks, Q1)
    assert pooled(summary, family='moving_average', metric='Sharpe', statistic='trend')['n_blocks'] == 4


def test_non_sharpe_nan_in_a_paired_difference_raises():
    runs = tdf.synthetic_runs(noise=0.0, windows=('w3',))
    runs.loc[(runs['policy'] == 'DC') & (runs['label'] == 'f10') & (runs['draw'] == 2) & (runs['seed'] == 42)
             & (runs['family'] == 'bollinger') & (runs['algo'] == 'ppo'), 'MaxDD%'] = np.nan
    with pytest.raises(ValueError, match='NaN MaxDD%'):
        tdf.paired_differences(runs, Q1)


# ------------------------------------------------------------------------------ Holm, columns, units
def test_summary_has_documented_columns_and_110_pooled_tested_rows(full):
    _, out = full
    summary = out['summary']
    assert list(summary.columns) == list(tdf.SUMMARY_COLUMNS)
    assert list(out['blocks'].columns) == list(tdf.BLOCK_COLUMNS)
    tested = summary[summary['tested']]
    assert (tested['scope'] == 'pooled').all()
    assert len(tested) == 110
    assert tested.groupby('metric').size().eq(22).all()
    assert tested.groupby(['question', 'metric']).size().groupby('question').first().to_dict() == \
        {'Q1': 4, 'Q2': 8, 'Q3': 6, 'Q4': 4}


def test_holm_family_sizes_are_4_8_6_4_for_every_metric_and_p_holm_is_at_least_p(full):
    _, out = full
    tested = out['summary'][out['summary']['tested']]
    expected = {'Q1': 4, 'Q2': 8, 'Q3': 6, 'Q4': 4}
    for (q, metric), g in tested.groupby(['question', 'metric']):
        assert g['holm_m'].eq(expected[q]).all(), (q, metric)
        assert (g['holm_family'] == f'{q}|{metric}').all()
        assert (g['p_holm'] >= g['p'] - 1e-15).all() and (g['p_holm'] <= 1).all()
    assert len(tested.groupby(['question', 'metric'])) == 20


def test_per_window_and_untested_rows_have_no_holm_adjustment(full):
    _, out = full
    summary = out['summary']
    descriptive = summary[~summary['tested']]
    assert descriptive['p_holm'].isna().all() and descriptive['holm_m'].isna().all()
    assert descriptive['holm_family'].isna().all()
    windows = summary[summary['scope'].isin(tdf.WINDOWS)]
    assert len(windows) > 0 and windows['p_holm'].isna().all() and not windows['tested'].any()
    assert windows['p'].notna().any()                                    # unadjusted p is kept
    assert windows[windows['statistic'] == 'level']['n_blocks'].eq(5).all()
    assert summary[summary['scope'] == 'pooled']['n_blocks'].max() == 15
    # the descriptive extras exist: Q1 at obs, Q2 for EC and RC, EC-DC and RC-DC curves
    names = set(descriptive['contrast'])
    assert {'EC@f-EC@daily', 'RC@f-RC@daily', 'EC-DC', 'RC-DC'} <= names
    assert ((descriptive['contrast'] == 'DC-DI') & (descriptive['statistic'] == 'at_obs')).any()


def test_holm_matches_seed_paired_stats_holm_on_the_pooled_p_values(full):
    from utils.seed_paired_stats import holm
    _, out = full
    g = out['summary'].query("tested and question == 'Q2' and metric == 'Return%'")
    assert np.allclose(g['p_holm'].to_numpy(), holm(g['p'].to_numpy()))


def test_nan_p_values_are_excluded_from_the_holm_family_with_a_warning():
    runs = tdf.synthetic_runs(noise=0.0)                                 # no noise: zero-variance blocks, p NaN
    pairs, blocks = pipeline(runs, Q1)
    with pytest.warns(UserWarning, match='NaN p-value'):
        summary = tdf.summarize(blocks, Q1)
    tested = summary[summary['tested']]
    assert tested['p'].isna().all()
    assert (tested['holm_m'].fillna(0) == 0).all()


def test_invested_fraction_differences_are_reported_in_percentage_points():
    effects = {('DC', lab): {'invested_fraction': 0.01} for lab in tdf.CURVE + ('obs',)}
    runs = tdf.synthetic_runs(effects=effects, noise=0.0)
    pairs, blocks = pipeline(runs, Q1)
    assert np.allclose(pairs['invested_fraction'], 1.0)
    assert np.allclose(pairs['Return%'], 0.0)
    summary = tdf.summarize(blocks, Q1)
    row = pooled(summary, family='bollinger', metric='invested_fraction', statistic='level')
    assert row['estimate'] == pytest.approx(1.0, abs=1e-9) and row['unit'] == 'pp'
    assert pooled(summary, family='bollinger', metric='Sharpe', statistic='level')['unit'] == 'Sharpe units'
    assert pooled(summary, family='bollinger', metric='trades', statistic='level')['unit'] == 'trades'


# --------------------------------------------------------------------- other pieces of the pipeline
def test_legacy_valuation_rows_do_not_enter_the_analysis(full):
    runs, out = full
    assert (runs['valuation'] == 'legacy').any()
    clean = tdf.synthetic_runs(effects={('DC', lab): 2.0 for lab in tdf.CURVE + ('obs',)}, noise=1.0, rng_seed=1)
    other = tdf.analyse(clean)
    pd.testing.assert_frame_equal(out['summary'], other['summary'])
    pd.testing.assert_frame_equal(out['blocks'], other['blocks'])


def test_contrast_handles_few_blocks_zero_variance_and_nan_without_crashing():
    one = tdf.contrast([2.0, np.nan])
    assert one['n_blocks'] == 1 and one['estimate'] == 2.0 and np.isnan(one['p']) and np.isnan(one['ci_low'])
    zero = tdf.contrast([0.0] * 5)
    assert zero['n_blocks'] == 5 and zero['estimate'] == 0 and zero['ci_low'] == zero['ci_high'] == 0
    assert np.isnan(zero['p'])
    none = tdf.contrast([np.nan, np.nan])
    assert none['n_blocks'] == 0 and np.isnan(none['estimate'])
    v = np.array([1.0, 2.0, 4.0, np.nan])
    from scipy import stats
    ref = stats.ttest_1samp(v[:3], 0)
    got = tdf.contrast(v)
    assert got['p'] == pytest.approx(ref.pvalue) and got['ci_low'] == pytest.approx(ref.confidence_interval().low)


def test_monte_carlo_ratio_is_zero_without_noise_and_finite_with_noise(full):
    runs, out = full
    mc = out['monte_carlo']
    assert list(mc.columns) == list(tdf.MC_COLUMNS)
    assert set(mc['label']) == set(tdf.REDUCED) | {'obs'}                # only labels that have draws
    assert (mc['mc_se'] > 0).all() and mc['ratio'].notna().all()
    quiet = tdf.synthetic_runs(noise=0.0, windows=('w3',))
    pairs = tdf.paired_differences(quiet, Q1)
    assert (tdf.monte_carlo_ratio(pairs)['mc_se'] == 0).all()


def test_write_tables_round_trips_without_touching_the_default_directory(tmp_path):
    runs = tdf.synthetic_runs(noise=1.0, windows=('w3',), seeds=(42, 123), draws=(1, 2))
    out = tdf.analyse(runs, check=False)
    files = tdf.write_tables(out['blocks'], out['summary'], out['monte_carlo'], tmp_path / 'v1')
    assert [f.name for f in files] == ['tdf_blocks.csv', 'tdf_summary.csv', 'tdf_monte_carlo.csv']
    back = pd.read_csv(tmp_path / 'v1' / 'tdf_summary.csv')
    assert list(back.columns) == list(tdf.SUMMARY_COLUMNS) and len(back) == len(out['summary'])
    assert list(pd.read_csv(tmp_path / 'v1' / 'tdf_blocks.csv').columns) == list(tdf.BLOCK_COLUMNS)
    assert str(tdf.DEFAULT_OUT_DIR) == 'tables_mv2boll/trading_date_fraction/v1'


def test_synthetic_generator_is_deterministic_and_complete():
    a = tdf.synthetic_runs(rng_seed=9)
    b = tdf.synthetic_runs(rng_seed=9)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == list(tdf.RUN_COLUMNS) and len(a) == 3 * 14640
    assert a['fraction'].between(0, 1).all() and a['n_dates'].min() > 0
