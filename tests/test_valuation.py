"""
Unit tests for the corrected daily valuation (protocol Section 3a, check A0):
docs/experiments/trading_date_fraction_protocol.md in the paper repository.

Run:  uv run --frozen --with pytest python -m pytest tests/test_valuation.py -q

Timing facts under test (FinRL StockTradingEnv.step): with selected dates d_0..d_{n-1}
the env trades at the close of d_k, then moves to d_{k+1}. date_memory has n entries,
state_memory[k] (k = 0..n-2) is the state after the trade on d_k (cash and holdings
after the trade; price block already refreshed to d_{k+1}). The last selected date is
terminal: n selected dates give n-1 decisions.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.common import (  # noqa: E402
    build_full_price_wide,
    compute_exposure_and_cost,
    legacy_invested_fraction_series,
    make_env_kwargs,
    reconstruct_daily_curve,
    reconstruct_daily_curve_corrected,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def legacy_positions_frame(date_memory, state_memory, stock_dim, tickers):
    """Holdings-levels frame exactly as run_prediction_vecnorm_reconstructed builds it."""
    holdings_rows = [np.asarray(s, dtype=float)[1 + stock_dim:1 + 2 * stock_dim]
                     for s in state_memory]
    opening = pd.DataFrame([np.zeros(stock_dim)], index=[pd.Timestamp(date_memory[0])],
                           columns=tickers)
    return pd.concat([
        opening,
        pd.DataFrame(holdings_rows, index=pd.to_datetime(date_memory[1:]), columns=tickers),
    ])


def hand_example():
    """Mon 2025-01-06 .. Mon 2025-01-13, one ticker, selected dates 01-06, 01-10, 01-13."""
    dates = pd.to_datetime(["2025-01-06", "2025-01-07", "2025-01-08",
                            "2025-01-09", "2025-01-10", "2025-01-13"])
    prices = pd.DataFrame({"X": [100.0, 110.0, 120.0, 130.0, 140.0, 150.0]}, index=dates)
    # Buy 1 share at 100 on Monday (cash 100 -> 0); sell it on Friday at 140.
    # state = [cash, price, holdings]; the price block is the NEXT selected date's price.
    state_memory = [[0.0, 140.0, 1.0], [140.0, 150.0, 0.0]]
    date_memory = ["2025-01-06", "2025-01-10", "2025-01-13"]
    return dates, prices, date_memory, state_memory


# ---------------------------------------------------------------------------
# a. hand example
# ---------------------------------------------------------------------------
def test_hand_example_legacy_vs_corrected():
    dates, prices, date_memory, state_memory = hand_example()

    legacy = reconstruct_daily_curve(date_memory, state_memory, 1, 100.0, prices, dates)
    corrected = reconstruct_daily_curve_corrected(date_memory, state_memory, 1, 100.0,
                                                  prices, dates)

    np.testing.assert_allclose(legacy.values, [100, 100, 100, 100, 140, 140])
    np.testing.assert_allclose(corrected["total_value"].values, [100, 110, 120, 130, 140, 140])
    np.testing.assert_allclose(corrected["holdings_value"].values, [0, 110, 120, 130, 140, 0])
    np.testing.assert_allclose(corrected["invested_fraction"].values, [0, 1, 1, 1, 1, 0])
    assert list(corrected.columns) == ["total_value", "holdings_value", "invested_fraction"]
    assert corrected.index.equals(dates)

    legacy_frac = legacy_invested_fraction_series(date_memory, state_memory, 1, 100.0,
                                                  prices, dates)
    np.testing.assert_allclose(legacy_frac.values, [0, 0, 0, 0, 1, 0])

    # 3 selected dates -> 2 decisions; the last decision is the Friday trade.
    assert len(state_memory) == len(date_memory) - 1 == 2
    assert date_memory[-2] == "2025-01-10"

    # Return% (first and last value) does not depend on the valuation rule.
    assert legacy.iloc[0] == corrected["total_value"].iloc[0]
    assert legacy.iloc[-1] == corrected["total_value"].iloc[-1]
    # Values on the selected dates are identical.
    sel = pd.to_datetime(date_memory)
    pd.testing.assert_series_equal(legacy.loc[sel], corrected["total_value"].loc[sel],
                                   check_names=False)


def test_hand_example_position_held_after_last_decision_to_calendar_end():
    """Calendar extends past the last selected date: last post-trade position carries on."""
    dates, prices, date_memory, state_memory = hand_example()
    longer = dates.append(pd.to_datetime(["2025-01-14", "2025-01-15"]))
    prices2 = pd.DataFrame({"X": [100, 110, 120, 130, 140, 150, 160, 170.0]}, index=longer)
    # last decision (Fri sell) leaves cash 140, no holdings: flat to the end of the calendar
    corrected = reconstruct_daily_curve_corrected(date_memory, state_memory, 1, 100.0,
                                                  prices2, longer)
    np.testing.assert_allclose(corrected["total_value"].values,
                               [100, 110, 120, 130, 140, 140, 140, 140])
    # same, but the last decision leaves the share held -> marked to market to the end
    held_state = [[0.0, 140.0, 1.0], [0.0, 150.0, 1.0]]
    corrected = reconstruct_daily_curve_corrected(date_memory, held_state, 1, 100.0,
                                                  prices2, longer)
    np.testing.assert_allclose(corrected["total_value"].values,
                               [100, 110, 120, 130, 140, 150, 160, 170])
    np.testing.assert_allclose(corrected["invested_fraction"].values,
                               [0, 1, 1, 1, 1, 1, 1, 1])


# ---------------------------------------------------------------------------
# b. daily schedule: corrected == legacy exactly
# ---------------------------------------------------------------------------
def make_random_daily_rollout(n_dates=12, stock_dim=3, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-06", periods=n_dates)
    tickers = [f"T{i}" for i in range(stock_dim)]
    prices = pd.DataFrame(100 + rng.normal(0, 5, size=(n_dates, stock_dim)).cumsum(axis=0),
                          index=dates, columns=tickers)
    return dates, tickers, prices


def make_random_states(selected_positions, dates, prices, stock_dim, initial_amount, seed=1):
    """Random plausible state_memory for the selected calendar positions (post-trade)."""
    rng = np.random.default_rng(seed)
    n = len(selected_positions)
    date_memory = [str(dates[p].date()) for p in selected_positions]
    state_memory = []
    for k in range(n - 1):
        holdings = rng.integers(0, 50, size=stock_dim).astype(float)
        next_prices = prices.iloc[selected_positions[k + 1]].values
        cash = float(rng.uniform(1e4, initial_amount))
        state_memory.append([cash, *next_prices, *holdings])
    return date_memory, state_memory


def test_daily_schedule_corrected_equals_legacy():
    stock_dim, initial = 3, 100_000.0
    dates, tickers, prices = make_random_daily_rollout(stock_dim=stock_dim)
    date_memory, state_memory = make_random_states(range(len(dates)), dates, prices,
                                                   stock_dim, initial)
    legacy = reconstruct_daily_curve(date_memory, state_memory, stock_dim, initial,
                                     prices, dates)
    corrected = reconstruct_daily_curve_corrected(date_memory, state_memory, stock_dim,
                                                  initial, prices, dates)
    np.testing.assert_array_equal(legacy.values, corrected["total_value"].values)

    legacy_frac = legacy_invested_fraction_series(date_memory, state_memory, stock_dim,
                                                  initial, prices, dates)
    np.testing.assert_allclose(legacy_frac.values, corrected["invested_fraction"].values,
                               rtol=0, atol=1e-15)


def test_sparse_schedule_identical_on_selected_dates_and_differs_between():
    stock_dim, initial = 3, 100_000.0
    dates, tickers, prices = make_random_daily_rollout(stock_dim=stock_dim)
    positions = [0, 3, 4, 8, 11]   # includes the first and last calendar date
    date_memory, state_memory = make_random_states(positions, dates, prices, stock_dim,
                                                   initial)
    legacy = reconstruct_daily_curve(date_memory, state_memory, stock_dim, initial,
                                     prices, dates)
    corrected = reconstruct_daily_curve_corrected(date_memory, state_memory, stock_dim,
                                                  initial, prices, dates)
    selected = dates[positions]
    pd.testing.assert_series_equal(legacy.loc[selected], corrected["total_value"].loc[selected],
                                   check_names=False)
    others = dates.difference(selected)
    assert not np.allclose(legacy.loc[others].values, corrected["total_value"].loc[others].values)
    assert legacy.iloc[0] == corrected["total_value"].iloc[0] == initial
    assert legacy.iloc[-1] == corrected["total_value"].iloc[-1]


# ---------------------------------------------------------------------------
# c. first selected date after the calendar start
# ---------------------------------------------------------------------------
def test_first_selected_date_after_calendar_start_holds_starting_cash():
    stock_dim, initial = 2, 50_000.0
    dates, tickers, prices = make_random_daily_rollout(stock_dim=stock_dim)
    positions = [2, 5, 9]          # d_0 is the third calendar date; calendar ends at 11
    date_memory, state_memory = make_random_states(positions, dates, prices, stock_dim,
                                                   initial, seed=3)
    corrected = reconstruct_daily_curve_corrected(date_memory, state_memory, stock_dim,
                                                  initial, prices, dates)
    legacy = reconstruct_daily_curve(date_memory, state_memory, stock_dim, initial,
                                     prices, dates)
    # Starting cash up to and including d_0 under the corrected rule ...
    assert (corrected["total_value"].iloc[:3] == initial).all()
    assert (corrected["invested_fraction"].iloc[:3] == 0).all()
    # ... and legacy also holds starting cash there (and through d_1 - 1).
    assert (legacy.iloc[:3] == initial).all()
    # Day after d_0: corrected values the first post-trade position; legacy still cash.
    s0 = np.asarray(state_memory[0])
    expected = s0[0] + prices.iloc[3].values @ s0[1 + stock_dim:1 + 2 * stock_dim]
    assert corrected["total_value"].iloc[3] == pytest.approx(expected)
    assert legacy.iloc[3] == initial
    # After the last decision (d_1 = position 5) the last position runs to the calendar end.
    s_last = np.asarray(state_memory[-1])
    # (the position after the LAST decision, made on d_1 = position 5, applies to t > d_1)
    for pos in (6, 9, 10, 11):     # between d_1 and d_2, on d_2, and after d_2
        expected = s_last[0] + prices.iloc[pos].values @ s_last[1 + stock_dim:1 + 2 * stock_dim]
        assert corrected["total_value"].iloc[pos] == pytest.approx(expected)
    # legacy: [d_2, end] uses state_memory[-1] too, so they agree from d_2 on
    np.testing.assert_allclose(legacy.iloc[9:].values, corrected["total_value"].iloc[9:].values)


def test_single_selected_date_means_no_decision_and_all_cash():
    dates, prices, _, _ = hand_example()
    corrected = reconstruct_daily_curve_corrected(["2025-01-08"], [], 1, 100.0, prices, dates)
    np.testing.assert_allclose(corrected["total_value"].values, [100] * 6)
    np.testing.assert_allclose(corrected["invested_fraction"].values, [0] * 6)


# ---------------------------------------------------------------------------
# legacy invested fraction agrees with compute_exposure_and_cost
# ---------------------------------------------------------------------------
def test_legacy_invested_fraction_matches_compute_exposure_and_cost():
    # hand example
    dates, prices, date_memory, state_memory = hand_example()
    cases = [(dates, prices, date_memory, state_memory, 1, 100.0, ["X"])]
    # random sparse and daily schedules, several seeds
    stock_dim, initial = 3, 100_000.0
    d, tickers, p = make_random_daily_rollout(stock_dim=stock_dim)
    for seed, positions in enumerate([[0, 3, 4, 8, 11], [2, 5, 9], list(range(12)),
                                      [0, 11], [1, 2, 3, 10]]):
        dm, sm = make_random_states(positions, d, p, stock_dim, initial, seed=seed)
        cases.append((d, p, dm, sm, stock_dim, initial, tickers))

    for dts, px, dm, sm, sd, init, tics in cases:
        legacy_curve = reconstruct_daily_curve(dm, sm, sd, init, px, dts)
        positions_df = legacy_positions_frame(dm, sm, sd, tics)
        mean_frac, _ = compute_exposure_and_cost(positions_df, px, dts, legacy_curve)
        series = legacy_invested_fraction_series(dm, sm, sd, init, px, dts)
        assert series.index.equals(dts)
        assert series.mean() == pytest.approx(mean_frac, abs=1e-12)


# ---------------------------------------------------------------------------
# d. END-TO-END with the real FinRL StockTradingEnv (no RL model, scripted actions)
# ---------------------------------------------------------------------------
def build_synthetic_env_data():
    """8 daily dates, 2 tickers (A, B), one dummy indicator. Dates are strings, as in the real data.

    The dummy value must not equal 1: StockTradingEnv reads the slot of each ticker's first
    indicator as a trade-disable flag (`state[...] != True`), so an indicator of exactly 1.0
    would block that ticker's trades."""
    dates = pd.bdate_range("2025-01-06", periods=8)        # Jan 6,7,8,9,10,13,14,15
    close = {"A": [100, 110, 120, 130, 140, 150, 160, 170],
             "B": [50, 48, 46, 44, 42, 40, 38, 36]}
    rows = []
    for i, d in enumerate(dates):
        for tic in ("A", "B"):
            rows.append({"date": str(d.date()), "tic": tic, "close": float(close[tic][i]),
                         "dummy": 2.0})
    return pd.DataFrame(rows)


def run_env_scripted(sparse_df, scripted_actions):
    """Drive StockTradingEnv over sparse_df as run_prediction_vecnorm_reconstructed does
    (same sort / factorize / set_index('day') / make_env_kwargs), without a model.

    Returns (env, date_memory, aliased_state_memory, snapshots):
      aliased_state_memory = env.state_memory exactly as the existing pipeline captures it;
      snapshots[k] = copy of env.state right after step k, i.e. the post-trade state of d_k.
    """
    from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv

    indicators = ["dummy"]
    env_kwargs = make_env_kwargs(sparse_df, indicators)   # real hmax=100, costs 0.1%
    env_kwargs["initial_amount"] = 100_000                # smaller account for readable numbers
    assert env_kwargs["hmax"] == 100
    assert env_kwargs["buy_cost_pct"] == [0.001, 0.001]

    df_eval = sparse_df.copy().sort_values(["date", "tic"], ignore_index=True)
    df_eval["day"] = df_eval["date"].factorize()[0]
    df_indexed = df_eval.set_index("day")

    env = StockTradingEnv(df=df_indexed, **env_kwargs)
    env.reset()
    n_selected = len(df_indexed.index.unique())
    assert len(scripted_actions) == n_selected - 1, "n selected dates give n-1 decisions"
    snapshots = []
    for a in scripted_actions:
        env.step(np.asarray(a, dtype=float))
        snapshots.append(np.array(env.state, dtype=float))
    # The final selected date is terminal: it closes the episode without a trade.
    assert env.day == n_selected - 1
    return env, list(env.date_memory), list(env.state_memory), snapshots


def test_end_to_end_with_real_finrl_env():
    daily_df = build_synthetic_env_data()
    full_price_wide, full_dates = build_full_price_wide(daily_df)
    assert list(full_price_wide.columns) == ["A", "B"]
    initial = 100_000.0
    cost = 0.001

    # Sparse schedule: Jan 6, Jan 9, Jan 13, Jan 15 (calendar positions 0, 3, 5, 7)
    selected = ["2025-01-06", "2025-01-09", "2025-01-13", "2025-01-15"]
    sparse_df = daily_df[daily_df["date"].isin(selected)].copy()
    # Scripted decisions (actions are scaled by hmax=100 and truncated to integer shares):
    #   Jan 6 : buy 50 A (0.5) and 25 B (0.25)       at 100 / 50
    #   Jan 9 : sell 25 A (-0.25), hold B            at 130 / 44
    #   Jan 13: sell all B (-1.0 -> clamped to the 25 held), hold A   at 150 / 40
    #   Jan 15: terminal date, no trade
    actions = [[0.5, 0.25], [-0.25, 0.0], [0.0, -1.0]]
    env, date_memory, aliased, snaps = run_env_scripted(sparse_df, actions)

    assert date_memory == selected
    assert len(snaps) == len(aliased) == 3             # 4 selected dates -> 3 decisions

    # ---- hand-computed account path (0.1% cost per side) ----
    cash0 = initial - 50 * 100 * (1 + cost) - 25 * 50 * (1 + cost)       # after Jan 6
    cash1 = cash0 + 25 * 130 * (1 - cost)                                 # after Jan 9
    cash2 = cash1 + 25 * 40 * (1 - cost)                                  # after Jan 13
    hold0, hold1, hold2 = (50, 25), (25, 25), (25, 0)
    cashes, holds = [cash0, cash1, cash2], [hold0, hold1, hold2]

    # (1) The snapshot taken right after step k is the post-trade position of d_k.
    for k in range(3):
        assert snaps[k][0] == pytest.approx(cashes[k])
        np.testing.assert_allclose(snaps[k][3:5], holds[k])

    # (2) FINDING: FinRL's env.state_memory is aliased (step() appends a reference to
    # self.state and the next step() mutates it in place). state_memory[j] therefore holds
    # the position after the trade on d_{j+1} (j <= n-3), not on d_j; the post-trade
    # position of d_0 is not stored; only the last entry is post-trade d_{n-2}.
    np.testing.assert_allclose(aliased[0][0], cash1)
    np.testing.assert_allclose(aliased[0][3:5], hold1)            # post-trade Jan 9
    np.testing.assert_allclose(aliased[0][1:3], [130.0, 44.0])    # ... but with Jan 9 prices
    np.testing.assert_allclose(aliased[1][0], cash2)
    np.testing.assert_allclose(aliased[1][3:5], hold2)            # post-trade Jan 13
    np.testing.assert_allclose(aliased[2], snaps[2])              # last entry: not mutated
    for k in (0, 1):
        assert aliased[k][0] != pytest.approx(snaps[k][0])        # != post-trade d_k

    A = [100, 110, 120, 130, 140, 150, 160, 170]
    B = [50, 48, 46, 44, 42, 40, 38, 36]

    def value(cash, hold, pos):
        return cash + hold[0] * A[pos] + hold[1] * B[pos]

    # truth by calendar position 0..7 (Jan 6,7,8,9,10,13,14,15), protocol Section 3a rule:
    #   pos 0           : starting cash
    #   pos 1,2,3 (<=Jan 9)  : position after Jan 6
    #   pos 4,5   (<=Jan 13) : position after Jan 9
    #   pos 6,7   (> Jan 13) : position after Jan 13 (the last decision) to the end
    truth = [initial,
             value(cash0, hold0, 1), value(cash0, hold0, 2), value(cash0, hold0, 3),
             value(cash1, hold1, 4), value(cash1, hold1, 5),
             value(cash2, hold2, 6), value(cash2, hold2, 7)]
    truth_hold_value = [0.0,
                        50 * A[1] + 25 * B[1], 50 * A[2] + 25 * B[2], 50 * A[3] + 25 * B[3],
                        25 * A[4] + 25 * B[4], 25 * A[5] + 25 * B[5],
                        25 * A[6], 25 * A[7]]
    truth_frac = [h / t for h, t in zip(truth_hold_value, truth)]

    # (3) The corrected function on post-trade snapshots reproduces the hand numbers on
    # every calendar date.
    corrected = reconstruct_daily_curve_corrected(
        date_memory, snaps, 2, initial, full_price_wide, full_dates)
    np.testing.assert_allclose(corrected["total_value"].values, truth, rtol=1e-12)
    np.testing.assert_allclose(corrected["holdings_value"].values, truth_hold_value, rtol=1e-12)
    np.testing.assert_allclose(corrected["invested_fraction"].values, truth_frac, rtol=1e-12)
    # ... and the env's own account value (pre-trade, recorded when it arrives on d_{k+1})
    # equals the corrected curve on the selected dates d_1..d_{n-1}.
    sel_ts = pd.to_datetime(date_memory)
    np.testing.assert_allclose(corrected["total_value"].loc[sel_ts[1:]].values,
                               np.asarray(env.asset_memory)[1:], rtol=1e-12)
    assert env.asset_memory[0] == initial

    # (4) What the EXISTING pipeline computes: reconstruct_daily_curve on the aliased
    # env.state_memory. It holds the post-trade position of d_{j+1} on [d_{j+1}, d_{j+2}),
    # which is the right position after the close of each selected date (so the legacy curve
    # does NOT lag between selected dates), but it values [d_0, d_1) as cash because the
    # post-trade position of d_0 was overwritten.
    legacy = reconstruct_daily_curve(date_memory, aliased, 2, initial,
                                     full_price_wide, full_dates)
    legacy_truth = [initial, initial, initial,                       # Jan 6,7,8: cash (wrong)
                    value(cash1, hold1, 3), value(cash1, hold1, 4),  # Jan 9,10: post-trade Jan 9
                    value(cash2, hold2, 5), value(cash2, hold2, 6),  # Jan 13,14: post-trade Jan 13
                    value(cash2, hold2, 7)]                          # Jan 15
    np.testing.assert_allclose(legacy.values, legacy_truth, rtol=1e-12)
    # End-of-day (post-trade) equity with the true position on [d_0, d_1):
    post_trade_equity = [value(cash0, hold0, 0),                     # Jan 6 after trading
                         value(cash0, hold0, 1), value(cash0, hold0, 2)] + legacy_truth[3:]
    legacy_gap = np.asarray(post_trade_equity) - legacy.values
    np.testing.assert_allclose(legacy_gap[3:], 0.0, atol=1e-9)   # identical from d_1 on
    assert (np.abs(legacy_gap[:3]) > 1.0).all()                  # wrong only on [d_0, d_1)

    # Legacy applied to correct snapshots (the layout the protocol text assumed) WOULD lag:
    lagged = reconstruct_daily_curve(date_memory, snaps, 2, initial, full_price_wide, full_dates)
    np.testing.assert_allclose(
        lagged.values,
        [initial, initial, initial,
         value(cash0, hold0, 3), value(cash0, hold0, 4),
         value(cash1, hold1, 5), value(cash1, hold1, 6),
         value(cash2, hold2, 7)], rtol=1e-12)

    # (5) The legacy invested fraction on the aliased memory agrees with the repository's
    # compute_exposure_and_cost on the matching holdings frame.
    legacy_frac = legacy_invested_fraction_series(date_memory, aliased, 2, initial,
                                                  full_price_wide, full_dates)
    positions_df = legacy_positions_frame(date_memory, aliased, 2, ["A", "B"])
    mean_frac, _ = compute_exposure_and_cost(positions_df, full_price_wide, full_dates, legacy)
    assert legacy_frac.mean() == pytest.approx(mean_frac, abs=1e-12)
    np.testing.assert_allclose(legacy_frac.values[:3], 0.0)       # cash on [d_0, d_1)

    # return% (first/last value) is the same under both valuations; last decision = Jan 13
    assert corrected["total_value"].iloc[0] == legacy.iloc[0] == initial
    assert legacy.iloc[-1] == pytest.approx(corrected["total_value"].iloc[-1], rel=1e-12)
    assert date_memory[-2] == "2025-01-13"


def test_end_to_end_daily_schedule_corrected_equals_legacy_value_by_value():
    """Every calendar date selected, real env. Corrected and legacy, both fed post-trade
    snapshots, coincide and equal the env's own account value (pre-trade, on arrival)."""
    daily_df = build_synthetic_env_data()
    full_price_wide, full_dates = build_full_price_wide(daily_df)
    actions = [[0.5, 0.25], [0.0, 0.0], [-0.25, 0.0], [0.25, 0.0], [0.0, -0.5],
               [0.0, 0.0], [0.0, 0.25]]
    env, date_memory, aliased, snaps = run_env_scripted(daily_df.copy(), actions)
    corrected = reconstruct_daily_curve_corrected(date_memory, snaps, 2, 100_000.0,
                                                  full_price_wide, full_dates)
    np.testing.assert_allclose(corrected["total_value"].values, np.asarray(env.asset_memory),
                               rtol=1e-12)
    # corrected on snapshots, and legacy on the same snapshots, are identical on a daily schedule
    legacy_on_snaps = reconstruct_daily_curve(date_memory, snaps, 2, 100_000.0,
                                              full_price_wide, full_dates)
    np.testing.assert_array_equal(legacy_on_snaps.values, corrected["total_value"].values)
    # The existing pipeline feeds the aliased env.state_memory instead: on a daily schedule
    # that curve is the post-trade equity, i.e. the env's value minus the cost paid on that
    # date (e.g. Jan 8: the scripted sale of 25 A at 120 costs 25 * 120 * 0.001 = 3.0).
    legacy_aliased = reconstruct_daily_curve(date_memory, aliased, 2, 100_000.0,
                                             full_price_wide, full_dates)
    assert legacy_aliased.iloc[2] == pytest.approx(corrected["total_value"].iloc[2] - 25 * 120 * 0.001)
    assert legacy_aliased.iloc[-1] == pytest.approx(corrected["total_value"].iloc[-1])  # no trade on the last date
