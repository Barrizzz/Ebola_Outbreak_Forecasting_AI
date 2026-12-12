# Keeping outbreak data fresh when the network fails

A simulation of how case reports travel from 29 health zones to a central office,
replayed on the 2018–2020 Ebola outbreak in the Democratic Republic of the Congo.
Random outages, a conflict blackout and a server failure cut the network, and the
code measures what the office loses: data age, forecast error and rises seen late.

- **RQ1** compares four ways to send data: direct or through a hub, with or without SMS.
- **RQ2** tests a forecaster that knows how old each zone's data is.
- **RQ3** compares a DQN with fixed rules when only a few zones can sync per day.

## Install

    uv venv --python 3.12
    uv pip install -r requirements.txt

## Run

To see the whole study in one place, open `notebooks/pipeline.ipynb`. It runs the same code
as the scripts and reads their tables. `notebooks/preprocess.ipynb` shows how the raw file
becomes daily counts.

From the repo root, with the environment active:

| Experiment | Command | Output |
|---|---|---|
| RQ1 | `python -m scripts.run_rq1` | `results/rq1/` |
| RQ2 | `python -m scripts.run_rq2` | `results/rq2/` |
| RQ3 training | `python -m scripts.train_dqn` | `models/`, `results/dqn/` |
| RQ3 | `python -m scripts.run_rq3` | `results/rq3/` |
| RQ3 at several capacities | `python -m scripts.run_capacity_sweep` | `results/capacity_sweep/` |
| RQ1 with 30% of texts lost | `python -m scripts.run_rq1 --config config/sms_loss.json --out results/sms_loss` | `results/sms_loss/` |
| RQ3 with one count per day in each text | `python -m scripts.run_rq3 --config config/sms_daily.json --out results/sms_daily` | `results/sms_daily/` |
| RQ3 with daily counts, at several capacities | `python -m scripts.run_capacity_sweep --config config/sms_daily.json --out results/sms_daily_sweep` | `results/sms_daily_sweep/` |
| Which zones each policy keeps fresh | `python -m scripts.explain_policies` | `results/rq3_focus/` |
| Figures | `python -m scripts.make_figures` | `results/figures/` |
| Dashboard | `streamlit run app/main.py` | browser |

Each experiment takes `--seeds 0 1 2`, `--out FOLDER`, `--workers N` and `--config FILE`.
RQ3 uses the trained checkpoints in `models/`, so training is optional. The office's daily
capacity is `daily_capacity` in the config; `--daily-capacity 8` trains and tests at another.

## Where things are

| Folder | Contents |
|---|---|
| `config/` | `experiments.json` (seeds, horizons, DQN settings) and the outage scenarios |
| `outbreak/` | `network` (outages), `sync` (moving data), `forecast`, `policies`, `dqn`, `env` (training), `simulate` (daily loop), `metrics` |
| `notebooks/` | The study step by step, from the raw file to the answers |
| `data/raw/` | Case counts per health zone, from the Humanitarian Data Exchange |
| `tests/` | `pytest`; `tests/golden/` holds reference results for `python -m scripts.check_golden` |

## Limits

One outbreak, simulated outages. The results compare methods inside one setting; they
are not evidence of real-world performance.
