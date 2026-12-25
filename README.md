# Event-Triggered DRL for Multi-Asset Trading

Code for the paper *Evaluating Expert Knowledge in Financial Deep Reinforcement Learning: Crossover Inputs and Market Timing*.

The study trains A2C, PPO and SAC agents on 30 Dow Jones stocks. It separates two uses of technical-indicator crossovers: as an input to the agent, and as the rule that sets the dates on which the agent may train and trade. Crossover dates are compared with daily trading and with the same number of random dates. The portfolio is valued on every market day in all cases.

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
and `imgs/` in this repository. Point `$FINRL_PATH` at wherever you want the
(potentially large) storage to live:

```bash
export FINRL_PATH=/path/to/your/storage/
```

Add this to your shell profile so it's set for every session. Running
`dow_1_data.ipynb` creates `$FINRL_PATH/data/dow/`; running
`dow_2_train.ipynb` creates `$FINRL_PATH/models/dow/` and
`$FINRL_PATH/logs/dow/`.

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
- `data/`: an earlier download of daily prices (29 stocks, until 28 November 2025). The notebooks do not read it, and its stock list differs from the paper. `dow_1_data.ipynb` downloads the prices of the 30 stocks in the paper
- `tables_mv2boll/trading_date_fraction/v1/`: results of the trading-date fraction experiment
- `supplementary/`: Supplementary Tables S1 and S2 of the paper
- `tdf_explorer/`: browser view of the trading-date fraction results (`uv run --frozen python -m tdf_explorer.server`)

Trained models, results by run and results by seed are not stored in Git. The notebooks and commands below create them in `$FINRL_PATH`, `tables_mv2boll/` and `imgs/`.

Three inputs are neither in Git nor created by this code:

| File | Needed by |
|---|---|
| Saved random and shifted dates, `$FINRL_PATH/results/dow/experiment_smrsc_trg_v1/schedules/` | `dow_5`, `dow_4`, the valuation correction |
| `tables_mv2boll/exposure_dd_ee_rr_dr_seedlevel.csv` | `valuation_reconcile exposure` |
| `tables_mv2boll/trading_date_fraction/v1/tdf_valuation_changes_w3.csv` | the last table in `dow_7` |

## Names in the code and in the paper

File names of models and results contain short codes, so the codes are kept in the code.

| Code | Paper |
|---|---|
| `all` | Daily benchmark |
| `mv2`, `boll` | Indicators (Indicator Baseline), moving-average and Bollinger rule |
| `mvx2`, `bollx`; `hybrid`, `full` | Indicators & crossovers |
| `mvx2_trg`, `bollx_trg`; `binary` | Crossovers |
| prefix `flt_`; `treatment`; `selected dates`, `trigger` | Crossover dates |
| `placebo`, `smrsc`; `control` | Random dates |
| `w1`, `w4`, `w3` | W1 (2020), W2 (2022), W3 (2025) |
| `DD`, `DE`, `ED`, `EE`, `DR`, `RD`, `RR` | Training schedule, then trading schedule: D daily, E crossover, R random |
| `daily hybrid`, `scheduler hybrid`, `scheduler binary state` | Indicators & crossovers DD; Indicators & crossovers EE; Crossovers EE |
| `D·I`; `D·C`, `E·C`, `R·C` (`dow_7`) | Indicators trained daily; Indicators & crossovers trained daily, on crossover dates and on random dates |

`w2`, `circshift` and the other datasets in `utils/config.py` belong to earlier experiments that are not in the paper.

## Notebooks

Run them in this order. Notebook 4 reads the results of notebooks 3 and 5.

| Notebook | Content | Writes |
|---|---|---|
| `dow_1_data` | Downloads the prices and builds the 11 datasets | `$FINRL_PATH/data/dow/` |
| `dow_2_train` | Trains on daily and on crossover dates. Select the datasets and windows first (see the notebook) | `$FINRL_PATH/models/dow/experiment_1/` |
| `dow_3_backtest` | Evaluates DD and EE, the financial benchmarks and input retention | `metrics_seeds_table.csv`, `metrics_table.csv`, `w1/`, `w4/`, `w3/` |
| `dow_5_controls` | Trains and evaluates on random dates (RR). Run once per representation | `experiment_smrsc_*_runs/` |
| `dow_4_ablations` | Evaluates DE, ED, DR and RD, and the daily-trained baselines on crossover and random dates | `2x2/`, `ladder/` |
| Valuation correction | See below | `valuation_reconcile/v1/` |
| `dow_6_figures` | Draws the figures on input retention and schedules from the corrected results | `imgs/mv2boll/descriptive/corrected_valuation/` |
| `dow_7_trading_date_fraction` | Shows the results for 10–80% of the trading dates. Run the two sweeps below first | |

### Valuation correction

Notebooks 3 to 5 merge the first two trading steps when they value trading on crossover or random dates, and in RD. Returns are not affected. Trades, Sharpe ratio and drawdown are. The following commands run the saved models again with the corrected valuation. The paper reports the corrected results.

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
