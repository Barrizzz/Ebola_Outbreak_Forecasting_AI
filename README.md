# Staleness-aware outbreak forecasting under intermittent connectivity

Research code for: *when the internet in some health zones keeps failing, how late
and how wrong does the central office's picture of the outbreak become, and which
way of sending data copes best?*

It replays the 2018–2020 DRC Ebola outbreak day by day, breaks the network in
controlled ways, and measures what that does to the forecasts. It runs headless,
and every random draw comes from an explicit seed.

## Study scope

North Kivu and the two neighbouring provinces, Ituri and South Kivu: 29 health
zones with at least one reported case (19, 9 and 1 respectively), 3,466 cases.

## The big picture

```
 real case counts            network scenario
 (data/raw/*.csv)            (scenarios/*.json + seed)
        │                             │
        ▼                             ▼
  clinics report cases ──►  each health zone (Node) holds its reports
  a few days late                     │  today's connection: none / phone signal / internet
  (reporting delay)                   ▼
                          topology moves data toward the server
                          (direct, relay hub, SMS fallback, or ideal)
                                      │
                                      ▼
                          central server (CentralStore) holds what has arrived
                                      │
                                      ▼
                          forecaster predicts the next 1–4 weeks per zone
                                      │
                                      ▼
                          scores: data age (AoI), forecast error (MAE, WIS),
                          how fast rises are detected
```

**What happens on one simulated day:**

1. Each zone receives that day's case reports from its clinics, already a few days late.
2. The topology looks at each zone's connection today and moves data: straight to
   the server, through a province hub, or as a short SMS count.
3. The server now holds some mix of fresh, old and missing data.
4. The forecaster refits **on what the server holds**, never on the truth, and
   predicts each zone's next weeks.
5. The scores compare those forecasts against what really happened.

The same seed always produces the same network, so topologies are compared fairly.

## The four topologies

| Name | Who sends to whom | Channel |
|---|---|---|
| `ideal` | reference only, no outages at all | internet every day |
| `direct` | star: zone → central office | internet only |
| `relay` | tree: zone → province hub → central office | internet **or phone signal** (see *Known issues*) |
| `sms` | star: zone → central office | internet, falling back to a texted case count |

## Setup

Requires Python 3.12 (developed on 3.12.10).

```powershell
uv venv .venv --python 3.12.10
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m pytest
```

## Running the experiments

Each experiment is one command.

### 1. Preprocessing (optional, exploratory)

```powershell
jupyter notebook notebooks\preprocess.ipynb
```

Turns the raw CSV into `data/clean/cases_daily.csv` and `data/clean/cases_weekly.csv`,
and adds the **real** data age already present in the published data. The simulation
does not read these files; they are there to look at the data by hand.

### 2. Train and test the forecaster under each topology (RQ2)

```powershell
.venv\Scripts\python.exe -m scripts.evaluate_forecaster --seed 0 1 2
```

Splits the outbreak in time, trains the negative binomial forecaster on the data
that actually **reached** the office under each topology, and tests it on weeks it
has never seen. Writes to `results/train_test/`.

Useful flags: `--topology direct relay sms`, `--train-fraction 0.7`,
`--horizon-weeks 4`, `--scenario scenarios\ituri_phone_only.json`, `--save-forecasts`.

### 3. Compare the topologies end to end (RQ1)

```powershell
.venv\Scripts\python.exe -m scripts.compare_designs --seed 0 1 2
```

Runs the full day-by-day simulation and scores data age, forecast error, and how
fast outbreak rises are detected. Writes to `results/designs/`.

## What the outputs mean

### `results/train_test/` (from `evaluate_forecaster`)

| File | Contents |
|---|---|
| `summary.csv` | Mean over seeds with a 95% interval, per topology, split, model and week |
| `scores.csv` | One row per seed, so you can check a result by hand |
| `periods.csv` | What the training and test halves actually contain |
| `paired.csv` | Topology vs topology, lined up seed by seed (see below) |
| `forecasts.csv` | Every single forecast row. Only written with `--save-forecasts` |

**The four forecasters compared.** If the negative binomial cannot beat the two
dumb benchmarks, it is not earning its keep.

| Model | What it does |
|---|---|
| `negbin_rolling` | Refits on the recent window of arrived data before every forecast |
| `negbin_frozen` | Fitted once at the end of training, then never touched. Test split only |
| `persistence` | "Next week looks like the last week we were sent" |
| `always_zero` | "No cases at all" |

**Skill score.** Raw scores cannot be compared between the training and test
periods, because the training period holds 3,268 cases and the test period only
162: it is simply a harder thing to predict. The skill score fixes that:

```
skill = 1 - (this model's score / the always_zero score on the same days)
```

0 means no better than predicting zero, 1 would be perfect, below 0 is **worse**
than predicting zero.

**`paired.csv`.** Every topology meets the same outages on a given seed, so the
honest way to compare two topologies is to line the seeds up and take the
difference. That cancels out "seed 3 was simply a bad week", which otherwise
swamps the much smaller effect of the topology. `beyond_noise` is True when the
gap is larger than its own 95% interval.

### `results/designs/` (from `compare_designs`)

| File | Contents |
|---|---|
| `summary.csv` | One row per scenario and topology: mean over seeds and 95% CI, plus an `always_zero` row for scale |
| `per_run.csv` | One row per scenario, topology and seed |
| `by_week.csv` | MAE and WIS for 1, 2, 3 and 4 weeks ahead |
| `events.csv` | AoI, MAE and false declines during each scheduled event and the 14 days after |
| `rises.csv` | Every true rise and how many days each topology took to show it at the server |
| `zone_links.csv` | The connectivity each zone had in each run |
| `outbreak_daily.csv` | Whole-outbreak daily series for the first seed |

### The metrics

| Metric | Definition (code in `outbreak/metrics.py`) |
|---|---|
| `aoi_mean`, `mean_data_age` | Age of information: days since the newest data the server holds for a zone |
| `mae` | Average size of the miss, in cases |
| `wis` | Weighted interval score: also punishes a forecast for being over-confident or vague. 11 central intervals plus the median |
| `crps` | Same idea as WIS, worked out exactly rather than from quantiles |
| `detection_delay_mean` | A rise is a week with at least 3 cases and at least double the week before (one per zone per 28 days). It is detected on the first day the server's own data shows a rise by the same rule. Rises unseen after 28 days are missed |
| `detected_within_7_days` | Share of rises detected within 7 days, the detection target of 7-1-7 |
| `false_decline_rate` | Of zone-weeks that truly rise, the share where the forecast points down. Kept as a secondary count only |

## Seeds and the train/test split

These are two different things, and both matter.

- **The seed** drives every random draw: each zone's connectivity, the daily
  connection level, short sessions, hub links and reporting delays. Each seed is a
  different network. All topologies run with the same seed face exactly the same
  one. Results are averaged over seeds with 95% intervals.
- **The train/test split** is chronological, never random. The forecaster is fitted
  on the early part of the outbreak and scored on the later part. Shuffling days
  would let the model learn from the future, which it could never do in real life.
  Origins that straddle the boundary are dropped, so no training target contains a
  day the test period also uses.

## Scenarios

A scenario file in `scenarios/` sets the network situation an outbreak is replayed
under. Change it, or point it at another outbreak.

| Scenario | Situation |
|---|---|
| `baseline.json` | Connectivity drawn per zone; 4-day Beni conflict blackout (Sep 2018); 7-day server failure (Apr 2019) |
| `beni_region_dead.json` | The Beni region, the epicentre, has no connection for the whole outbreak |
| `ituri_phone_only.json` | Every zone in Ituri has phone signal but no internet |

```json
{
  "name": "baseline",
  "description": "Shown above the results.",
  "data": {"path": "data/raw/MOH-By-Health-Zone.csv", "provinces": ["North Kivu", "Ituri", "South Kivu"]},
  "connectivity": {
    "default": {"internet": [0.3, 0.9], "phone_signal": [0.4, 0.8]},
    "areas": {"beni_region": ["Beni", "Kalunguta", "Mabalako", "Mutwanga", "Oicha"]},
    "overrides": {"beni_region": "dead", "Ituri": "phone_only", "Goma": {"internet": 0.95}}
  },
  "events": [
    {"type": "blackout", "label": "beni_conflict", "targets": ["beni_region"], "start": "2018-09-22", "days": 4},
    {"type": "server_down", "label": "server_failure", "start": "2019-04-08", "days": 7}
  ],
  "network": {"short_session_prob": 0.3, "short_session_days": 3, "hub_link_prob": 0.9, "hub_lag_days": 1},
  "reporting_delay": {"mean": 3.0, "dispersion": 2.0}
}
```

Every field is optional. Missing `areas`, `overrides` and `events` mean none; every
other missing field takes the value shown.

- **`connectivity.default`**: each zone draws, per seed, its chance of internet on a
  day from `internet`, and its chance of phone signal on a day without internet from
  `phone_signal`. A `[low, high]` pair is a range; a single number is fixed.
- **`connectivity.overrides`**: applied in order, later entries win. The key is a
  zone, a province, or an area from `areas`. The value is a preset (`dead`: no
  connection; `phone_only`: SMS only; `full`: internet every day) or values like
  those in `default`. An override never changes the draws of other zones.
- **`events`**: `blackout` cuts its targets off completely for `days` days;
  `server_down` stops the central server accepting anything.
- **`data`**: any outbreak CSV in the HDX health-zone layout. `--data` overrides it.

Quick what-ifs without writing a file, applied on top of every `--scenario`:

```powershell
.venv\Scripts\python.exe -m scripts.compare_designs --dead Ituri
.venv\Scripts\python.exe -m scripts.compare_designs --phone-only Beni Butembo --full Goma
```

## Folder map

| Folder | Contents |
|---|---|
| `data/raw/` | The outbreak dataset (HDX health-zone CSV) |
| `data/clean/` | Output of the preprocessing notebook |
| `notebooks/` | `preprocess.ipynb`, step by step, pandas only |
| `scenarios/` | Network scenarios you can edit or add |
| `outbreak/data/` | Reading the CSV |
| `outbreak/sim/` | The network: zones, server, connection levels, outages, topologies, delays |
| `outbreak/forecast/` | The negative binomial forecaster |
| `outbreak/experiment/` | The two day-by-day simulation loops |
| `outbreak/policy/` | The DQN sync policy, still to build |
| `outbreak/metrics.py` | Every score |
| `scripts/` | The commands above |
| `tests/` | Automated checks (`pytest`) |
| `results/` | Output tables |

## Code guide

| File | What it holds |
|---|---|
| `outbreak/data/loader.py` | Reads the HDX CSV. Turns cumulative totals into daily new counts, drops zero-case zones, fixes two zone spellings |
| `outbreak/config.py` | `DesignConfig` (one `compare_designs` run) and where the data lives |
| `outbreak/scenario.py` | A scenario: connectivity ranges, named areas, overrides, scheduled events |
| `outbreak/sim/delay.py` | Clinics report late: each case is pushed forward by a negative binomial number of days |
| `outbreak/sim/outages.py` | Draws each zone's connection level for each day, then cuts the scheduled outages into it |
| `outbreak/sim/network.py` | `Node` (a zone holding unsent records) and `CentralStore` (the server, which tracks data age) |
| `outbreak/sim/designs.py` | The four topologies and how each one moves data |
| `outbreak/sim/world.py` | Builds everything one run needs, the same way for every topology. This is what makes the comparison fair |
| `outbreak/forecast/negbin.py` | The forecaster: a negative binomial fitted per zone on its recent days |
| `outbreak/experiment/train_test.py` | The train/test experiment (RQ2) |
| `outbreak/experiment/compare.py` | The end-to-end topology comparison (RQ1) |
| `outbreak/metrics.py` | MAE, WIS, CRPS, log score, rise detection, averaging over seeds |

## What is built, and what is not

**Built:** the real data, the outage simulation, three topologies plus an ideal
reference, the negative binomial forecaster, the chronological train/test split,
MAE / WIS / CRPS / AoI / detection delay, and seed-paired comparison.

**Not built yet**, in dependency order:

1. **A sync budget `K`.** Right now every zone syncs on every day it can, so there
   is nothing to choose between zones. Everything below needs this first.
2. **The three fixed sync rules** from the proposal: max age; most cases;
   age × case change. The deleted `every_k` / `threshold` rules were not these.
3. **A zone + channel action**, so a rule or the DQN can say "Zone A, by SMS".
4. **The DQN** and its two reward variants (`outbreak/policy/dqn.py`,
   `outbreak/rewards.py` are stubs that raise `NotImplementedError`).
5. **Disjoint train and test seeds** for the DQN, so it is tested on outages it
   has never seen.
6. **ROC-AUC** for rise detection. Nothing currently records false alarms, so it
   cannot be computed from what is stored.
7. **An autoregressive forecaster.** The current one is intercept-only: one flat
   rate per zone. It cannot represent growth, so weeks 1–4 all get the same
   prediction and only the targets differ.
8. **A tree + SMS topology**, the missing fourth cell of the 2×2.

## Known issues

- **`relay` is not internet-only.** In `outbreak/sim/designs.py`, a zone reaches
  its hub whenever its connection is anything other than "none", which includes
  phone-signal-only days. So the tree topology moves **full records over an
  SMS-grade link**. This is visible in the results: under `ituri_phone_only`,
  relay's AoI is 1.3 days while direct's is 102. How SMS should be routed in the
  tree setup is still an open design question, not a settled one.
- **The reporting delay sets a floor on detection.** Even `ideal`, with perfect
  connectivity, misses 8 of 112 rises, because clinics still report late and the
  truth is dated by onset while the server sees report dates. Topology differences
  sit on top of that floor and are much smaller than it.
- **The test period is 94.7% zero targets.** `always_zero` is therefore a strong
  benchmark, and small score gaps are not impressive. Use the skill score.
