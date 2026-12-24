"""Recompute the published numbers from the saved result tables and compare them with the saved values.

The seed-level and run-level result tables are not stored in Git (see README). Each test is skipped
when its input files are missing.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import utils.descriptive_benchmark_figure as benchmark_figure  # noqa: E402
import utils.descriptive_figures as descriptive  # noqa: E402
import utils.random_vs_crossover_figure as intervals  # noqa: E402
import utils.scheduling_effects_heatmap as heatmap  # noqa: E402
from utils import tdf_benchmark, trading_date_fraction as tdf  # noqa: E402
from utils.valuation_reconcile import LEGACY_GUARD  # noqa: E402

TABLES = REPO / 'tables_mv2boll'
CORRECTED = TABLES / 'valuation_reconcile' / 'v1'
FIGURES = REPO / 'imgs' / 'mv2boll' / 'descriptive' / 'corrected_valuation'
FRACTION = TABLES / 'trading_date_fraction' / 'v1'


def need(*paths):
    missing = [str(p.relative_to(REPO)) for p in paths if not p.exists()]
    if missing:
        pytest.skip('result files not available: ' + ', '.join(missing))


def assert_same(actual, saved_path, atol=1e-9):
    """Same rows, columns and labels; numbers equal within `atol` (the CSVs keep 12 digits)."""
    saved = pd.read_csv(saved_path)
    tmp = pd.read_csv(pd.io.common.StringIO(actual.to_csv(index=False)))
    pd.testing.assert_frame_equal(tmp, saved, check_exact=False, atol=atol, rtol=1e-9, check_dtype=False)


@pytest.fixture
def corrected_data(tmp_path, monkeypatch):
    """The folder layout the figure modules read: corrected results plus the input-retention tables."""
    links = {'2x2': CORRECTED / '2x2', 'ladder': CORRECTED / 'ladder',
             'metrics_table.csv': CORRECTED / 'metrics_table.csv',
             **{w: TABLES / w for w in ('w1', 'w3', 'w4')}}
    need(*links.values())
    for name, target in links.items():
        (tmp_path / name).symlink_to(target)
    original = descriptive.require
    # The crossover checkpoint in descriptive_figures belongs to the valuation before the correction.
    monkeypatch.setattr(descriptive, 'require',
                        lambda ok, message: None if message == LEGACY_GUARD else original(ok, message))
    return tmp_path


def test_input_retention(corrected_data):
    """Figure 1."""
    saved = FIGURES / 'descriptive_input_retention_values.csv'
    need(saved)
    assert_same(descriptive.retention_data(corrected_data), saved)


def test_schedule_intervals(corrected_data):
    """Figure 2 and the schedule comparisons in the appendix."""
    saved = [FIGURES / 'random_vs_crossover_intervals.csv', FIGURES / 'random_vs_crossover_vs_daily_intervals.csv']
    need(*saved)
    assert_same(intervals.calculate(corrected_data), saved[0])
    assert_same(intervals.calculate_comparison(corrected_data), saved[1])


def test_schedule_heatmap(corrected_data):
    """Figure 3 and the schedule-contrast table in the supplement."""
    saved = FIGURES / 'scheduling_effects_heatmap_values.csv'
    need(saved)
    assert_same(heatmap.calculate(corrected_data), saved)


def test_daily_benchmark_comparison(corrected_data, tmp_path_factory):
    """Daily-benchmark figure in the supplement."""
    saved = FIGURES / 'descriptive_vs_daily_benchmark_values.csv'
    need(saved)
    assert_same(benchmark_figure.generate(corrected_data, tmp_path_factory.mktemp('figure')), saved)


def test_trading_date_fraction():
    """Trading-date fraction: summary and block results."""
    runs = FRACTION / 'tdf_runs.csv'
    need(runs)
    result = tdf.analyse(pd.read_csv(runs))
    assert_same(result['summary'], FRACTION / 'tdf_summary.csv', atol=1e-8)
    assert_same(result['blocks'], FRACTION / 'tdf_blocks.csv', atol=1e-8)


def test_trading_date_fraction_benchmark():
    """Trading-date fraction: daily benchmark."""
    files = [FRACTION / 'tdf_runs.csv', FRACTION / 'tdf_runs_benchmark.csv']
    need(*files)
    result = tdf_benchmark.analyse(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    assert_same(result['summary'], FRACTION / 'tdf_benchmark_summary.csv', atol=1e-8)
    assert_same(result['blocks'], FRACTION / 'tdf_benchmark_blocks.csv', atol=1e-8)
