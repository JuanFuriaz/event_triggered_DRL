"""
Unit tests for the evaluation path of the trading-date fraction experiment (protocol Sections
3, 3a and 4; step 3): utils.trading_date_fraction.load_policy / evaluate_schedule.
Protocol: /home/main/Dropbox/phd/ResearchFinRL/paper/docs/experiments/trading_date_fraction_protocol.md

Run:  uv run --frozen --with pytest python -m pytest tests/test_tdf_evaluation.py -q

The tests use the real FinRL StockTradingEnv, the synthetic 8-date / 2-ticker dataset of
tests/test_valuation.py and a stub "model" whose predict returns scripted actions, so every
number can be checked by hand. Account: 1,000,000, hmax = 100, costs 0.1% per side.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_valuation import build_synthetic_env_data  # noqa: E402
from utils import trading_date_fraction as tdf  # noqa: E402
from utils.common import (  # noqa: E402
    build_full_price_wide,
    make_env_kwargs,
    run_prediction_vecnorm_reconstructed,
)
from utils.tables import compute_trade_stats  # noqa: E402

INITIAL = 1_000_000.0
COST = 0.001
A = [100, 110, 120, 130, 140, 150, 160, 170]
B = [50, 48, 46, 44, 42, 40, 38, 36]
ALL_DATES = ["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09",
             "2025-01-10", "2025-01-13", "2025-01-14", "2025-01-15"]


class ScriptedModel:
    """Stub SB3 model: predict returns the scripted action of the current step. A rollout over n
    selected dates calls predict n times (n-1 decisions plus the terminal step), so the call counter
    wraps modulo n and the same stub can be reused for several rollouts."""
    script = []

    def __init__(self, script):
        self.script = [np.asarray(a, dtype=float) for a in script]
        self.calls = 0

    @classmethod
    def load(cls, path, device="cpu"):          # mimics algo_cls.load(path, device=...)
        return cls(cls.script)

    def predict(self, obs, deterministic=True):
        n = len(self.script) + 1
        k = self.calls % n
        self.calls += 1
        action = self.script[k] if k < len(self.script) else np.zeros_like(self.script[0])
        return action.reshape(1, -1), None


def make_vecnorm_bytes(sparse_df, indicators):
    """Pickled VecNormalize (fresh statistics: mean 0, var 1) for an environment on sparse_df."""
    from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
    from stable_baselines3.common.vec_env import VecNormalize

    df = sparse_df.copy().sort_values(["date", "tic"], ignore_index=True)
    df["day"] = df["date"].factorize()[0]
    env = StockTradingEnv(df=df.set_index("day"), **make_env_kwargs(df, indicators))
    venv, _ = env.get_sb_env()
    return pickle.dumps(VecNormalize(venv, training=False, norm_reward=False))


@pytest.fixture(scope="module")
def world():
    daily_df = build_synthetic_env_data()
    fpw, fdates = build_full_price_wide(daily_df)
    sparse_for_vn = daily_df[daily_df["date"].isin(["2025-01-06", "2025-01-09"])]
    return {"daily_df": daily_df, "fpw": fpw, "fdates": fdates,
            "vn_bytes": make_vecnorm_bytes(sparse_for_vn, ["dummy"])}


def policy_with(script, world):
    return tdf.LoadedPolicy(model=ScriptedModel(script), vecnorm_bytes=world["vn_bytes"],
                            indicators=["dummy"], name="stub")


def value(cash, hold, pos):
    return cash + hold[0] * A[pos] + hold[1] * B[pos]


# ---------------------------------------------------------------------------
# sparse schedule, hand-computed
# ---------------------------------------------------------------------------
SELECTED = ["2025-01-06", "2025-01-09", "2025-01-13", "2025-01-15"]      # calendar positions 0, 3, 5, 7
SCRIPT = [[0.5, 0.25], [-0.25, 0.0], [0.0, -1.0]]                      # buy 50 A + 25 B | sell 25 A | sell all B


def hand_path():
    cash0 = INITIAL - 50 * 100 * (1 + COST) - 25 * 50 * (1 + COST)       # after Jan 6
    cash1 = cash0 + 25 * 130 * (1 - COST)                                 # after Jan 9
    cash2 = cash1 + 25 * 40 * (1 - COST)                                  # after Jan 13
    return (cash0, cash1, cash2), ((50, 25), (25, 25), (25, 0))


def test_sparse_schedule_snapshots_curves_trades_and_exposure(world):
    (cash0, cash1, cash2), (hold0, hold1, hold2) = hand_path()
    cashes, holds = (cash0, cash1, cash2), (hold0, hold1, hold2)
    res = tdf.evaluate_schedule(policy_with(SCRIPT, world), world["daily_df"], SELECTED,
                                world["fpw"], world["fdates"], keep_raw=True)
    raw = res["raw"]
    assert res["n_dates"] == 4 and res["n_decisions"] == 3 and res["all_cash"] is False
    assert raw["date_memory"] == SELECTED

    # snapshots: post-trade state of d_k (cash and holdings)
    assert len(raw["snapshots"]) == 3
    for k in range(3):
        assert raw["snapshots"][k][0] == pytest.approx(cashes[k])
        np.testing.assert_allclose(raw["snapshots"][k][3:5], holds[k])
    # FinRL's own state_memory is aliased: entry j holds the position after the trade on d_{j+1}
    aliased = raw["state_memory"]
    np.testing.assert_allclose(aliased[0][3:5], hold1)
    np.testing.assert_allclose(aliased[1][3:5], hold2)
    np.testing.assert_allclose(aliased[2], raw["snapshots"][2])

    # corrected curve: starting cash up to d_0, position after d_k on d_k < t <= d_{k+1}
    truth = [INITIAL, value(cash0, hold0, 1), value(cash0, hold0, 2), value(cash0, hold0, 3),
             value(cash1, hold1, 4), value(cash1, hold1, 5), value(cash2, hold2, 6), value(cash2, hold2, 7)]
    hv = [0.0, 50 * A[1] + 25 * B[1], 50 * A[2] + 25 * B[2], 50 * A[3] + 25 * B[3],
          25 * A[4] + 25 * B[4], 25 * A[5] + 25 * B[5], 25 * A[6], 25 * A[7]]
    corrected_curve = raw["corrected_frame"]["total_value"]
    np.testing.assert_allclose(corrected_curve.values, truth, rtol=1e-12)
    # == FinRL's asset_memory on the selected dates
    sel_ts = pd.to_datetime(SELECTED)
    np.testing.assert_allclose(corrected_curve.loc[sel_ts].values, raw["asset_memory"], rtol=1e-12)
    assert raw["asset_memory"][0] == INITIAL

    # legacy curve (existing pipeline): starting cash on [d_0, d_1), post-trade value from d_1 on
    legacy_truth = [INITIAL, INITIAL, INITIAL, value(cash1, hold1, 3), value(cash1, hold1, 4),
                    value(cash2, hold2, 5), value(cash2, hold2, 6), value(cash2, hold2, 7)]
    np.testing.assert_allclose(raw["legacy_curve"].values, legacy_truth, rtol=1e-12)

    # Return% identical under both valuations, equal to the hand value
    expected_return = round((truth[-1] / INITIAL - 1) * 100, 2)
    assert res["legacy"]["Return%"] == res["corrected"]["Return%"] == expected_return

    # trades: corrected counts every holdings change incl. the first trade (A and B | A | B = 4);
    # legacy merges the d_0 and d_1 trades (rows: 0 -> (25,25) = 2 changes, then B = 1) = 3
    assert res["corrected"]["trades"] == 4
    assert res["legacy"]["trades"] == 3

    # invested fractions (means over the 8 calendar days)
    corr_frac = np.mean([h / t for h, t in zip(hv, truth)])
    legacy_hv = [0, 0, 0, 25 * A[3] + 25 * B[3], 25 * A[4] + 25 * B[4], 25 * A[5], 25 * A[6], 25 * A[7]]
    legacy_frac = np.mean([h / t for h, t in zip(legacy_hv, legacy_truth)])
    assert res["corrected"]["invested_fraction"] == pytest.approx(corr_frac, rel=1e-12)
    assert res["legacy"]["invested_fraction"] == pytest.approx(legacy_frac, rel=1e-12)
    assert res["legacy"]["invested_fraction"] != pytest.approx(res["corrected"]["invested_fraction"], rel=1e-6)

    # Sharpe / MaxDD% are computed from the two curves and differ between valuations here
    from utils.tables import compute_metrics
    assert res["corrected"]["MaxDD%"] == compute_metrics(corrected_curve)["MaxDD%"]
    assert res["legacy"]["MaxDD%"] == compute_metrics(raw["legacy_curve"])["MaxDD%"]


# ---------------------------------------------------------------------------
# daily schedule (every calendar date selected)
# ---------------------------------------------------------------------------
DAILY_SCRIPT = [[0.5, 0.25], [0.0, 0.0], [-0.25, 0.0], [0.25, 0.0], [0.0, -0.5], [0.0, 0.0], [0.0, 0.25]]


def test_daily_schedule_corrected_equals_asset_memory_everywhere(world):
    res = tdf.evaluate_schedule(policy_with(DAILY_SCRIPT, world), world["daily_df"], ALL_DATES,
                                world["fpw"], world["fdates"], keep_raw=True)
    raw = res["raw"]
    assert res["n_dates"] == 8 and res["n_decisions"] == 7
    np.testing.assert_allclose(raw["corrected_frame"]["total_value"].values, raw["asset_memory"], rtol=1e-12)
    # Return% equal; legacy differs from corrected only by the trading costs of the day (post-trade value)
    assert res["legacy"]["Return%"] == res["corrected"]["Return%"]
    assert not np.allclose(raw["legacy_curve"].values, raw["corrected_frame"]["total_value"].values, rtol=0, atol=0.5)
    # trades: A,B | - | A | A | B | - | B = 6 ticker-level changes, same under both valuations here
    assert res["corrected"]["trades"] == 6 == res["legacy"]["trades"]
    # the executed actions of the env give the same count (the rule of the existing daily exports)
    from utils.common import actions_to_positions
    acts = pd.DataFrame(np.vstack(raw["actions_memory"]), index=ALL_DATES[:-1], columns=["A", "B"])
    assert compute_trade_stats(actions_to_positions(acts))["total_trades"] == 6


# ---------------------------------------------------------------------------
# all-cash run (protocol Section 3)
# ---------------------------------------------------------------------------
def test_all_cash_run_keeps_return_and_has_nan_sharpe(world):
    script = [[0.0, 0.0]] * 3
    res = tdf.evaluate_schedule(policy_with(script, world), world["daily_df"], SELECTED,
                                world["fpw"], world["fdates"])
    assert res["all_cash"] is True
    for v in ("legacy", "corrected"):
        assert res[v]["Return%"] == 0.0
        assert np.isnan(res[v]["Sharpe"])
        assert res[v]["MaxDD%"] == 0.0
        assert res[v]["trades"] == 0
        assert res[v]["invested_fraction"] == 0.0


# ---------------------------------------------------------------------------
# load-once helper vs a fresh run_prediction_vecnorm_reconstructed; repeatability
# ---------------------------------------------------------------------------
def test_load_once_equals_fresh_run_and_is_repeatable(world, tmp_path):
    daily_df, fpw, fdates = world["daily_df"], world["fpw"], world["fdates"]
    policy = policy_with(SCRIPT, world)
    first = tdf.evaluate_schedule(policy, daily_df, SELECTED, fpw, fdates, keep_raw=True)

    sparse_df = daily_df[daily_df["date"].isin(SELECTED)].copy()
    vn_path = tmp_path / "stub_vecnorm.pkl"
    vn_path.write_bytes(world["vn_bytes"])
    ScriptedModel.script = [np.asarray(a, dtype=float) for a in SCRIPT]
    curve, positions = run_prediction_vecnorm_reconstructed(
        tmp_path / "stub.zip", vn_path, ScriptedModel, sparse_df, ["dummy"], fpw, fdates)
    np.testing.assert_array_equal(curve.values, first["raw"]["legacy_curve"].values)
    assert compute_trade_stats(positions)["total_trades"] == first["legacy"]["trades"]

    # the same loaded policy, another schedule in between, then the first one again: identical
    other = tdf.evaluate_schedule(policy_with(DAILY_SCRIPT, world), daily_df, ALL_DATES, fpw, fdates)
    second = tdf.evaluate_schedule(policy, daily_df, SELECTED, fpw, fdates, keep_raw=True)
    assert other["n_dates"] == 8
    assert second["legacy"] == first["legacy"] and second["corrected"] == first["corrected"]
    np.testing.assert_array_equal(second["raw"]["corrected_frame"].values, first["raw"]["corrected_frame"].values)


# ---------------------------------------------------------------------------
# guards
# ---------------------------------------------------------------------------
def test_missing_schedule_date_raises(world):
    with pytest.raises(ValueError):
        tdf.evaluate_schedule(policy_with(SCRIPT, world), world["daily_df"],
                              SELECTED + ["2025-02-03"], world["fpw"], world["fdates"])


def test_single_date_schedule_raises(world):
    with pytest.raises(ValueError):
        tdf.evaluate_schedule(policy_with(SCRIPT, world), world["daily_df"], ["2025-01-06"],
                              world["fpw"], world["fdates"])


def test_asset_memory_assertion_is_active(world, monkeypatch):
    """If the corrected curve disagreed with FinRL's asset_memory the call must fail."""
    import utils.common as common
    real = common.reconstruct_daily_curve_corrected

    def shifted(*args, **kwargs):
        frame = real(*args, **kwargs)
        frame["total_value"] = frame["total_value"] * 1.001
        return frame

    monkeypatch.setattr(common, "reconstruct_daily_curve_corrected", shifted)
    with pytest.raises(AssertionError):
        tdf.evaluate_schedule(policy_with(SCRIPT, world), world["daily_df"], SELECTED,
                              world["fpw"], world["fdates"])
