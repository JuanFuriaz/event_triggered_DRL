"""
Unit tests for the random schedules of the trading-date fraction experiment
(protocol Section 4 "Random schedules", Section 5 check A4):
/home/main/Dropbox/phd/ResearchFinRL/paper/docs/experiments/trading_date_fraction_protocol.md

Run:  uv run --frozen --with pytest python -m pytest tests/test_tdf_schedules.py -q
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import trading_date_fraction as tdf  # noqa: E402

N_BY_WINDOW = {'w1': 213, 'w4': 251, 'w3': 250}
EXPECTED_NF = {'w1': [21, 43, 85, 128, 170], 'w4': [25, 50, 100, 151, 201], 'w3': [25, 50, 100, 150, 200]}
OBS = {('moving_average', 'w1'): 82, ('moving_average', 'w4'): 111, ('moving_average', 'w3'): 105,
       ('bollinger', 'w1'): 120, ('bollinger', 'w4'): 146, ('bollinger', 'w3'): 170}


def synthetic_eligible():
    out = {}
    for w, n in N_BY_WINDOW.items():
        start = {'w1': '2020-01-02', 'w4': '2022-01-03', 'w3': '2025-01-02'}[w]
        out[w] = [str(d.date()) for d in pd.bdate_range(start, periods=n)]
    return out


@pytest.fixture(scope='module')
def eligible_by_window():
    return synthetic_eligible()


@pytest.fixture(scope='module')
def manifest(eligible_by_window):
    return tdf.build_manifest(eligible_by_window, OBS)


def test_ordering_seed_matches_specification():
    key = "tdf|moving_average|w3|test|42|1"
    assert tdf.ordering_seed('moving_average', 'w3', 42, 1) == int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def test_ordering_is_deterministic_permutation(eligible_by_window):
    el = eligible_by_window['w3']
    a = tdf.ordering(el, 'moving_average', 'w3', 42, 1)
    b = tdf.ordering(el, 'moving_average', 'w3', 42, 1)
    assert (a == b).all()
    assert sorted(a) == el
    # equals the specified construction
    expected = np.random.default_rng(tdf.ordering_seed('moving_average', 'w3', 42, 1)).permutation(np.array(el))
    assert (a == expected).all()


def test_different_inputs_give_different_orderings(eligible_by_window):
    el = eligible_by_window['w3']
    base = tdf.ordering(el, 'moving_average', 'w3', 42, 1)
    variants = [tdf.ordering(el, 'moving_average', 'w3', 42, 2),      # draw
                tdf.ordering(el, 'moving_average', 'w3', 123, 1),     # seed
                tdf.ordering(el, 'bollinger', 'w3', 42, 1),           # family
                tdf.ordering(el, 'moving_average', 'w4', 42, 1)]      # window (same dates, different key)
    for v in variants:
        assert not (v == base).all()


@pytest.mark.parametrize('window', ['w1', 'w4', 'w3'])
def test_counts_table_equals_protocol(window):
    N = N_BY_WINDOW[window]
    counts = tdf.target_counts(N, 7)
    assert [counts[l] for l in ('f10', 'f20', 'f40', 'f60', 'f80')] == EXPECTED_NF[window]
    assert counts['obs'] == 7


def test_counts_in_manifest_equal_protocol(manifest):
    for (family, window), obs in OBS.items():
        g = manifest[(manifest['family'] == family) & (manifest['window'] == window)]
        assert len(g) == 100
        assert (g['N'] == N_BY_WINDOW[window]).all()
        for label, n in zip(('f10', 'f20', 'f40', 'f60', 'f80'), EXPECTED_NF[window]):
            assert (g[f'n_{label}'] == n).all()
        assert (g['n_obs'] == obs).all()


def test_manifest_shape(manifest):
    assert len(manifest) == 600
    assert list(manifest.columns) == list(tdf.MANIFEST_COLUMNS)


def test_schedules_sorted_nested_and_exact(manifest):
    for r in manifest.head(40).itertuples(index=False):
        order = r.ordering.split(';')
        previous = None
        for label in sorted(tdf.LABELS, key=lambda l: getattr(r, f'n_{l}')):
            n = getattr(r, f'n_{label}')
            s = tdf.schedule_dates(order, n)
            assert len(s) == n and s == sorted(s) and len(set(s)) == n
            if previous is not None:
                assert set(previous) <= set(s)
            previous = s


def test_schedule_dates_is_first_n_of_ordering_sorted():
    order = np.array(['2025-01-09', '2025-01-02', '2025-01-07', '2025-01-03'])
    assert tdf.schedule_dates(order, 3) == ['2025-01-02', '2025-01-07', '2025-01-09']


def test_eligible_dates_requires_all_tickers():
    rows = [{'date': d, 'tic': t} for d in ['2025-01-03', '2025-01-02', '2025-01-06'] for t in ('A', 'B')]
    rows.pop()   # 2025-01-06 loses ticker B
    df = pd.DataFrame(rows)
    assert tdf.eligible_dates(df, n_tickers=2) == ['2025-01-02', '2025-01-03']


def test_write_then_verify_and_refuse_modified(manifest, tmp_path):
    path = tmp_path / 'sub' / 'tdf_manifest.csv'
    assert tdf.write_or_verify_manifest(manifest, path) == 'written'
    bytes_before = path.read_bytes()
    assert tdf.write_or_verify_manifest(manifest, path) == 'verified'
    assert path.read_bytes() == bytes_before
    # the round trip preserves the manifest
    pd.testing.assert_frame_equal(tdf.read_manifest(path), manifest.reset_index(drop=True))

    modified = manifest.copy()
    modified.loc[3, 'ordering_seed'] += 1
    with pytest.raises(ValueError, match='NOT identical'):
        tdf.write_or_verify_manifest(modified, path)
    assert path.read_bytes() == bytes_before     # never overwritten

    with pytest.raises(ValueError, match='row count differs'):
        tdf.write_or_verify_manifest(manifest.iloc[:-1], path)
    assert path.read_bytes() == bytes_before


def test_check_schedules_passes_and_summarises(manifest, eligible_by_window):
    summary = tdf.check_schedules(manifest, eligible_by_window)
    assert len(summary) == 6 and (summary['all checks'] == 'PASS').all()
    assert (summary['orderings'] == 100).all()


def test_check_schedules_catches_corrupted_rows(manifest, eligible_by_window):
    # swap two dates in one ordering without updating the checksum
    bad = manifest.copy()
    order = bad.loc[10, 'ordering'].split(';')
    order[0], order[1] = order[1], order[0]
    bad.loc[10, 'ordering'] = ';'.join(order)
    with pytest.raises(AssertionError, match='checksum'):
        tdf.check_schedules(bad, eligible_by_window)

    # duplicate a date and fix the checksum: not a permutation
    bad = manifest.copy()
    order = bad.loc[20, 'ordering'].split(';')
    order[1] = order[0]
    bad.loc[20, 'ordering'] = ';'.join(order)
    bad.loc[20, 'checksum'] = hashlib.sha256(bad.loc[20, 'ordering'].encode()).hexdigest()
    with pytest.raises(AssertionError, match='duplicate|permutation'):
        tdf.check_schedules(bad, eligible_by_window)

    # wrong count
    bad = manifest.copy()
    bad.loc[30, 'n_f40'] += 1
    with pytest.raises(AssertionError, match='n_f40'):
        tdf.check_schedules(bad, eligible_by_window)

    # wrong ordering seed
    bad = manifest.copy()
    bad.loc[40, 'ordering_seed'] += 1
    with pytest.raises(AssertionError, match='ordering seed'):
        tdf.check_schedules(bad, eligible_by_window)

    # non-eligible date substituted (checksum fixed)
    bad = manifest.copy()
    order = bad.loc[50, 'ordering'].split(';')
    order[5] = '1999-01-01'
    bad.loc[50, 'ordering'] = ';'.join(order)
    bad.loc[50, 'checksum'] = hashlib.sha256(bad.loc[50, 'ordering'].encode()).hexdigest()
    with pytest.raises(AssertionError, match='permutation'):
        tdf.check_schedules(bad, eligible_by_window)

    # missing row
    with pytest.raises(AssertionError, match='grid'):
        tdf.check_schedules(manifest.iloc[1:], eligible_by_window)


def test_gap_stats_hand_example():
    eligible = [f'2025-01-{d:02d}' for d in range(1, 11)]       # 10 dates, index 0..9
    row = {'family': 'moving_average', 'window': 'w3', 'seed': 42, 'draw': 1, 'ordering_seed': 0, 'N': 10,
           'n_f10': 1, 'n_f20': 2, 'n_f40': 4, 'n_f60': 6, 'n_f80': 8, 'n_obs': 3,
           'ordering': ';'.join(['2025-01-04', '2025-01-08', '2025-01-02', '2025-01-10', '2025-01-01',
                                 '2025-01-05', '2025-01-03', '2025-01-06', '2025-01-07', '2025-01-09']),
           'checksum': ''}
    m = pd.DataFrame([row], columns=list(tdf.MANIFEST_COLUMNS))
    stats = tdf.schedule_gap_stats(m, {'w3': eligible}).set_index('label')
    # f20: dates 4 and 8 -> indices 3, 7: first gap 3, mean gap 4
    assert stats.loc['f20', 'first_gap'] == 3 and stats.loc['f20', 'mean_gap'] == 4
    # obs (n=3): 4, 8, 2 -> indices 1, 3, 7: first gap 1, mean gap (7-1)/2 = 3
    assert stats.loc['obs', 'first_gap'] == 1 and stats.loc['obs', 'mean_gap'] == 3
