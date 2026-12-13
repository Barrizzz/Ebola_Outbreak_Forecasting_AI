# Staleness-Aware Outbreak Forecasting

Code for *Staleness-Aware Outbreak Forecasting: Comparing Synchronization Designs and
Implementing a Deep Q-Network Sync Scheduler*. It replays the 2018–2020 Ebola outbreak in
the Democratic Republic of the Congo over 29 health zones under seeded outages, and
measures what the central office loses: data age, forecast error, and rises seen late.

- **RQ1** compares four ways to send data: star or tree, with or without SMS.
- **RQ2** tests a forecaster that knows how old each zone's data is.
- **RQ3** compares a DQN with fixed rules when the office can process only K zones a day.

## Install

    uv venv --python 3.12
    uv pip install -r requirements.txt

## Reproduce the paper

From the repo root, with the environment active:

    python -m scripts.run_rq1       # Table II, and the lost-texts variant
    python -m scripts.run_rq2       # Table III
    python -m scripts.run_rq3       # Table IV, Fig. 2 and 3: every capacity, both text formats
    python -m scripts.make_paper    # draws the figures and writes the tables

Every script takes `--seeds`, `--workers` and `--config`; the experiment scripts also take
`--out`. Everything else lives in `config/experiments.json`, including which setups RQ3
tests at K = 4 (`rq3_scenarios`) and at the other capacities (`sweep_setups`). Only what
the paper reports is run, and only the one-week-ahead forecasts it scores are fitted.
Lower `--workers` if memory runs short.

RQ3 uses the trained agents in `models/capacity_K/` (two rewards, three runs each). These
are the agents behind the paper's numbers. `python -m scripts.train_dqn` trains new ones at
every capacity (or `--capacities 4`), and writes them and their training log there. New
training does not reproduce the stored agents exactly, so keep a copy first.

To check that the code still gives the stored numbers, run the three experiments and then
`python -m scripts.check_golden`; `pytest` runs the tests.

## Results

| File | In the paper |
|---|---|
| `results/paper_tables.md` | Tables II, III and IV, and the comparisons the text quotes |
| `results/fig2_moving_zone_age.png` | Fig. 2 |
| `results/fig3_detection_delay.png` | Fig. 3 |
| `results/rq1/`, `rq2/`, `rq3/` | the numbers behind them |
| `results/paper/` | the final report's Tables I to V, the data of Figs. 1 to 3, and every number Sections VI and VII quote (`in_text_numbers.csv`), written by `notebooks/paper_results.ipynb` |
| `results/legacy/` | four result files from before the cleanup, for the report numbers the scripts no longer compute (see the notebook) |

Each experiment folder holds the same tables:

| Table | One row per |
|---|---|
| `runs.csv` | run: scenario, setup (and method or policy), seed. The source of the others |
| `summary.csv` | option, as the mean over seeds with its 95% interval (`_ci95`) |
| `paired.csv` | option and metric, minus the reference in `vs` on the same seeds; `beyond_noise` means the 95% interval excludes zero |
| `zones.csv` (RQ1, RQ3) | health zone, as the mean over seeds; RQ3 at K = 4, for each training run and their average |

Names in the tables: setups `direct` (star), `relay` (tree), `sms` (star+SMS) and
`relay_sms` (tree+SMS). In RQ3, scenario `baseline` sends one total per text and
`baseline_sms_daily` one count per day.

## Where things are

| Folder | Contents |
|---|---|
| `config/` | `experiments.json` (seeds, scenarios, capacities, DQN settings) and the outage scenarios; a variant scenario `extends` another and lists only what changes |
| `outbreak/` | `data` (the case file), `network` (outages), `sync` (moving data), `forecast`, `policies`, `dqn`, `env` (training), `simulate` (the daily loop), `metrics` |
| `scripts/` | the experiments above |
| `notebooks/` | `preprocess.ipynb`: the raw file into daily counts (Section IV.A); `pipeline.ipynb`: the whole study, live and from `results/`; `paper_results.ipynb`: reads `results/` and writes the report's tables, figure data and quoted numbers to `results/paper/` |
| `app/` | an interactive dashboard: `streamlit run app/main.py` |
| `data/raw/` | case counts per health zone, from the Humanitarian Data Exchange |
| `tests/` | `pytest`; `tests/golden/` holds the reference tables |

## Limits

One outbreak, simulated outages. The results compare methods inside one setting; they
are not evidence of real-world performance.
