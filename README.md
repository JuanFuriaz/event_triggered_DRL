# Evaluating Expert Knowledge in Financial Deep Reinforcement Learning: Triggers and Market Timing

This repository trains and evaluates A2C, PPO and SAC agents on 30 Dow stocks.
An expert rule can inform the agent through **encoded triggers** or determine
its **training and trading dates**. The agent chooses portfolio actions.
Valuation remains daily.

- Moving averages use upward and downward crossovers of the 30-day and 60-day averages.
- The Bollinger rule uses upward crossings of the closing price through either band.
- Each event is encoded separately as 1 or 0 per stock. Under trigger scheduling,
  an event in any stock opens a date for the whole portfolio. Random controls
  use the same number of dates.

## Reading the exports

The paper uses **Indicators (I)**, **Triggers (T)** and **Indicators & triggers (I&T)**.
Legacy labels `Crossovers` and `Indicators & crossovers` correspond to T and I&T.
In the schedule comparisons, D, E and R denote daily, trigger and random dates.
The first letter gives training dates and the second gives trading dates.

In the trading-frequency experiment, `DC`, `EC` and `RC` all use I&T.
Their first letters indicate training on daily, trigger and random dates.
`DI` uses indicators alone and `B` is the daily ten-indicator benchmark.
The trading calendar is specified separately. The key `crossover` means
trigger dates for the relevant rule. These identifiers remain unchanged.

## Installation

Requires [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/JuanFuriaz/event_triggered_DRL.git
cd event_triggered_DRL
uv sync
```

`uv sync` downloads the pinned Python 3.12.12 interpreter if it isn't
already on your machine and installs every dependency from `uv.lock` into a
local `.venv/`, including `finrl` at the exact Git commit used here.

### Set `FINRL_PATH`

The notebooks keep the datasets, trained models, training logs and saved
runs under `$FINRL_PATH`. Result tables and figures go to `tables_mv2boll/`
and `imgs/` in this repository.

**To reproduce the results from the trained models,** use the repository
itself. The prices, the models and the random dates are already in the
right folders:

```bash
export FINRL_PATH=$PWD
```

**To train new models,** use another folder and copy `data/` and `results/`
into it. Otherwise training replaces the models of the paper.

Set the variable in every session, or add it to your shell profile with the
full path.

### Run Jupyter

```bash
uv run jupyter lab
```

This launches Jupyter from inside the project's own virtual environment, so
the notebook kernel already has every dependency available — no separate
kernel registration needed.

### GPU (optional, but the training notebooks expect one)

`dow_2_train.ipynb` and `dow_5_controls.ipynb` default every algorithm to
`device="cuda"` and split a fixed GPU-memory fraction across parallel
training workers (`N_WORKERS`, `GPU_FRAC`). `uv sync` installs PyTorch's
standard build, which includes CUDA support and will use a GPU automatically
if compatible drivers are present:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Without a GPU, lower `N_WORKERS` and change `device` to `"cpu"` in the
training cells. Evaluation and figures do not need a GPU.

## Repository layout

- `dow_1_data.ipynb` … `dow_7_trading_date_fraction.ipynb`: the experiments, in order
- `utils/`: data preparation, training, evaluation, statistics and figures
- `tests/`: tests, including a check that recomputes the published numbers
- `data/dow/dow_chovtd_2009-01-01_to_2026-01-01.csv`: the daily prices used in the paper (30 stocks, January 2, 2009, to December 31, 2025, from Yahoo Finance). `dow_1_data.ipynb` builds the 11 datasets from this file
- `tables_mv2boll/`, `imgs/`: result tables by run and by seed, and the values shown in the figures (see [Result tables](#result-tables))
- `supplementary/`: Supplementary Tables S1 and S2 of the paper
- `tdf_explorer/`: browser view of the trading-date fraction results (`uv run --frozen python -m tdf_explorer.server`)

### Trained models

`models/dow/` holds the 675 models of the paper (1.3 GB), saved with Stable-Baselines3: 15 combinations of dataset and training dates, 3 windows, 3 algorithms and 5 seeds. Each model has a second file, `*_vecnorm.pkl`, with its input normalization.

| Folder | Models |
|---|---|
| `experiment_1/` | Trained daily and on trigger dates (495) |
| `experiment_smrsc_hybrid_v1/` | Indicators & triggers, trained on random dates (90) |
| `experiment_smrsc_trg_v1/` | Triggers, trained on random dates (90) |

The date in a file name is the end of the training period: `2020-02-01` for W1, `2021-12-01` for W2 and `2024-12-01` for W3.

`results/dow/experiment_smrsc_trg_v1/schedules/` holds the random dates: the test-period files and `schedule_manifest.csv`, which lists every selected date. `results/dow/experiment_tdf_v1/schedules/` holds the dates of the trading-date fraction experiment.

### Result tables

These tables hold the results in the paper. `tests/test_published_numbers.py` recomputes the published numbers from them.

| File or folder | Content |
|---|---|
| `tables_mv2boll/valuation_reconcile/v1/2x2/`, `ladder/` | Return, Sharpe ratio, drawdown and trades by seed for the training and trading schedules |
| `tables_mv2boll/valuation_reconcile/v1/metrics_table.csv` | Average results by dataset, including the daily benchmark |
| `tables_mv2boll/valuation_reconcile/v1/valuation_runs.csv` | Every rerun model with the original (`legacy`) and the `corrected` daily valuation. The paper uses `corrected` |
| `tables_mv2boll/valuation_reconcile/v1/exposure_*.csv` | Invested share, trading cost and market beta by seed. `tables_mv2boll/exposure_dd_ee_rr_dr_seedlevel.csv` is the same table before the valuation correction |
| `tables_mv2boll/trading_date_fraction/v1/` | Trading-date fraction experiment: all runs (`tdf_runs.csv`, `tdf_runs_benchmark.csv`), averages and tests |
| `tables_mv2boll/w1/`, `w3/`, `w4/` | Retained dates and state size, used for input retention |
| `imgs/mv2boll/descriptive/corrected_valuation/` | Values shown in the figures |

### Not in the repository

- **Other output.** Logs, plots and intermediate tables are not in Git. The notebooks and commands below write them to `$FINRL_PATH`, `tables_mv2boll/` and `imgs/`.
- **Training-period files of the random dates** (166 MB). You need them only to train new random-date models on `Triggers` in `dow_5`. Their dates and seeds are in `schedule_manifest.csv`, and `build_placebo_split` in `dow_5` rebuilds the files from them.

## Names in the code and in the paper

File names of models and results contain short codes, so the codes are kept in the code.

| Code | Paper |
|---|---|
| `all` | Daily benchmark |
| `mv2`, `boll` | Indicators (Indicator Baseline), moving-average and Bollinger rule |
| `mvx2`, `bollx`; `hybrid`, `full` | Indicators & triggers |
| `mvx2_trg`, `bollx_trg`; `binary` | Triggers |
| prefix `flt_`; `treatment`; `selected dates`, `trigger`, `crossover` | Trigger dates |
| `placebo`, `smrsc`; `control` | Random dates |
| `w1`, `w4`, `w3` | W1 (2020), W2 (2022), W3 (2025) |
| `DD`, `DE`, `ED`, `EE`, `DR`, `RD`, `RR` | Training schedule, then trading schedule: D daily, E trigger, R random |
| `daily hybrid`, `scheduler hybrid`, `scheduler binary state` | Indicators & triggers DD; Indicators & triggers EE; Triggers EE |
| `D·I`; `D·C`, `E·C`, `R·C` (`dow_7`) | Indicators trained daily; Indicators & triggers trained daily, on trigger dates and on random dates |

`w2`, `circshift` and the other datasets in `utils/config.py` belong to earlier experiments that are not in the paper.

## Notebooks

Run them in this order. Notebook 4 reads the results of notebooks 3 and 5. To use the trained models, skip `dow_2_train` and follow the instructions at the top of `dow_5_controls`.

| Notebook | Content | Writes |
|---|---|---|
| `dow_1_data` | Reads the prices and builds the 11 datasets | `$FINRL_PATH/data/dow/` |
| `dow_2_train` | Trains on daily and on trigger dates. Select the datasets and windows first (see the notebook) | `$FINRL_PATH/models/dow/experiment_1/` |
| `dow_3_backtest` | Evaluates DD and EE, the financial benchmarks and input retention | `metrics_seeds_table.csv`, `metrics_table.csv`, `w1/`, `w4/`, `w3/` |
| `dow_5_controls` | Trains and evaluates on random dates (RR). Run once per representation | `experiment_smrsc_*_runs/` |
| `dow_4_ablations` | Evaluates DE, ED, DR and RD, and the daily-trained baselines on trigger and random dates | `2x2/`, `ladder/` |
| Valuation correction | See below | `valuation_reconcile/v1/` |
| `dow_6_figures` | Draws the figures on input retention and schedules from the corrected results, with historical labels. The paper repository draws the submission figures with `docs/analysis/kbs_figures.py` | `imgs/mv2boll/descriptive/corrected_valuation/` |
| `dow_7_trading_date_fraction` | Shows the results for 10–80% of the trading dates. Run the two sweeps below first | |

### Valuation correction

Notebooks 3 to 5 merge the first two trading steps when they value trading on trigger or random dates, and in RD. Returns are not affected. Trades, Sharpe ratio and drawdown are. The following commands run the saved models again with the corrected valuation. The paper reports the corrected results.

```bash
uv run --frozen python -m utils.valuation_reconcile run      # run the saved models
uv run --frozen python -m utils.valuation_reconcile check    # compare the original valuation with notebooks 3 to 5
uv run --frozen python -m utils.valuation_reconcile build    # write the corrected results
uv run --frozen python -m utils.valuation_reconcile figures  # draw the figures (also done by dow_6)
uv run --frozen python -m utils.valuation_reconcile exposure # invested share, costs and market beta
```

### Trading-date fraction

`utils/tdf_sweep.py` and `utils/tdf_benchmark.py` run the saved models on 20 sets of random dates per setting and write `tdf_runs.csv` and `tdf_runs_benchmark.csv`, which `dow_7` and `tdf_explorer/` read. Both files describe their commands at the top. `utils/trading_date_fraction.py` holds the schedules, the evaluation and the statistics (functions `analyse` and `write_tables`; it has no command). It has not changed since the main analysis was fixed (Git tag `tdf-v1-freeze`).

## Tests

```bash
uv run --frozen --with pytest python -m pytest tests
```

`tests/test_published_numbers.py` recomputes the values behind the figures on input retention, schedules and the daily benchmark, and the trading-date fraction results, from the saved results. Tests whose result files are missing are skipped.
