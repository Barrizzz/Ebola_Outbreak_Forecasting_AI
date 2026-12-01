# Staleness-aware outbreak forecasting under intermittent connectivity

Research code for: *when the internet in some health zones keeps failing, how late
and how wrong does the central office's picture of the outbreak become, which
way of sending data copes best, and can a learned (DQN) sync policy do better
than fixed rules?*

It replays the 2018–2020 DRC Ebola outbreak day by day, breaks the network in
controlled ways, and measures what that does to the forecasts. It runs headless,
and every random draw comes from an explicit seed.

## Research questions and where each is answered

| RQ | Question | Command | Results |
|---|---|---|---|
| RQ1 | How do direct, relay hub and SMS sync change data age, forecast error and detection time? | `scripts.compare_designs` | `results/designs/` |
| RQ2 | Does a forecaster that knows each zone's data age beat existing fixes for stale data? | `scripts.evaluate_corrections` | `results/corrections/` |
| RQ3 | Can a DQN that picks which zone syncs, and how, beat fixed rules? | `scripts.train_dqn` then `scripts.evaluate_policies` | `results/dqn/`, `results/policies/` |
| — | Figures for all three | `scripts.make_figures` | `results/figures/` |
| (supporting) | Train on the early outbreak, test on the late outbreak, per topology | `scripts.evaluate_forecaster` | `results/train_test/` |

## The interactive tool

```powershell
.venv\Scripts\streamlit run app\main.py
```

It opens in your browser. Choose everything in the sidebar; the results update on the right.

| Sidebar | What it does |
|---|---|
| 1 Outbreak data | The built-in DRC Ebola data, or upload your own CSV in the same HDX health-zone layout; pick the provinces |
| 2 Network | Sync setup (star/tree, with/without SMS), seed, each zone's chance of internet and phone signal, random outage spells, clinic reporting delay |
| 3 Cut zones | Cut zones or provinces off completely, leave them phone signal only, or give them internet every day |
| 4 Scheduled outages | An editable table of blackouts (with targets) and server failures, with start date and length |
| 5 Connectivity file | Upload a CSV `date, zone, level` (none / phone / internet) to set any zone's connection on any day. "Download this run's connectivity" gives you the current run's file to edit and upload again |
| 6 Who decides syncs? | No budget, a fixed rule, or one of the trained DQNs in `results/dqn/models/`, plus the daily budget and which forecaster to show |

| Tab | What it shows |
|---|---|
| Network | The zones and their links on the day chosen with the slider: each circle is a zone, coloured and labelled by its data age; each line is its connection that day. Hover a zone for its numbers; the table below lists every zone |
| One zone | A zone's true cases vs what the office saw vs the forecast, its data age every day, and its connection every day |
| Compare | Runs the four setups, or every sync policy, on exactly the same outages and lists their headline numbers |

The code is three short files: `app/runner.py` runs the simulation and makes the
tables, `app/charts.py` draws them, and `app/main.py` is the sidebar and screen
layout. Each function says what it does and where it appears on screen. Tests:
`tests/test_app.py`. It also opens the app headless; that test is marked `slow`
and can be skipped with `-m "not slow"`.

## Study scope

North Kivu and the two neighbouring provinces, Ituri and South Kivu: 29 health
zones with at least one reported case (19, 9 and 1 respectively), 3,466 cases.

## The big picture

```
 real case counts            network scenario
 (data/raw/*.csv)            (scenarios/*.json + seed)
        │                             │
        ▼                             ▼
  clinics report cases ──►  each health zone holds its reports
  a few days late                     │  today's connection: none / phone signal / internet
  (reporting delay)                   │  (random days, random outage spells, scheduled events)
                                      ▼
                          [RQ3 only] a sync policy picks which K zones sync today
                          and by which channel (internet or SMS)
                                      │
                                      ▼
                          the setup moves data toward the central office
                          (star or tree, with or without SMS)
                                      │
                                      ▼
                          central office holds what has arrived (and how old it is)
                                      │
                                      ▼
                          negative binomial autoregressive forecaster predicts
                          the next 1–4 weeks per zone, refitted weekly
                                      │
                                      ▼
                          scores: data age (AoI), forecast error (MAE, WIS),
                          detection delay (7-1-7), false declines
```

**What happens on one simulated day** (`outbreak/experiment/pipeline.py`):

1. Each zone receives that day's case reports from its clinics, already a few days late.
2. (RQ3) The policy looks at the office's view and picks at most K zones + a channel each.
3. The setup moves data: straight to the office, through a province hub, or as a short SMS count.
4. Every 7 days each forecaster refits **on what the office holds**, never on the truth.
5. Each forecaster predicts every zone's next 1–4 weeks.
6. Open outbreak rises are checked against the office's data (detection delay).

The same seed always produces the same network, so setups, forecasters and
policies are always compared on exactly the same outages.

## The four sync setups (RQ1), plus the reference

|                | internet only | internet + SMS |
|---|---|---|
| **star** (zone → office) | `direct` | `sms` |
| **tree** (zone → province hub → office) | `relay` | `relay_sms` |

`ideal` is the reference: internet every day, no outages.

- **Internet** carries full records. A short session (a few hours of connection)
  only fits the oldest few days.
- **SMS** carries only the number of new cases since the zone's last report. The
  office spreads it over those days until the full records arrive.
- **Tree**: full records wait at the hub for `hub_lag_days`, and the hub needs its
  own link. An SMS in `relay_sms` goes **straight to the office** over the phone
  network, not through the hub (as in the DHIS2 SMS reporting of [6]).
- A central server failure blocks everything that has to reach the office that day.
  Tree zones can still hand data to their hub.

## Setup

Requires Python 3.12 (developed on 3.12.10).

```powershell
uv venv .venv --python 3.12.10
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m pytest
```

## Running the experiments

Each step is one command. Run them from the repository root.

```powershell
# RQ1: every setup under three scenarios, 10 seeds each              (~2 min)
.venv\Scripts\python.exe -m scripts.compare_designs --scenario scenarios\baseline.json scenarios\beni_region_dead.json scenarios\ituri_phone_only.json

# RQ2: the staleness-aware forecaster vs the stale-data corrections    (~5 min)
.venv\Scripts\python.exe -m scripts.evaluate_corrections

# RQ3: train the DQN (Reward A and B, 3 runs each, outage seeds 100-119) (~10 min)
.venv\Scripts\python.exe -m scripts.train_dqn
# RQ3: DQN vs the fixed rules on UNSEEN outage seeds 0-9, budget 4 zones/day (~5 min)
.venv\Scripts\python.exe -m scripts.evaluate_policies

# Figures from all of the above
.venv\Scripts\python.exe -m scripts.make_figures
```

Times are on a 16-core machine. Each script takes `--workers`, `--seed`, and its
own flags; see `--help`. Useful ones:

- `compare_designs --forecaster staleness_sms` scores RQ1 with another forecaster;
  `--dead Ituri` / `--phone-only Beni` / `--full Goma` change a scenario on the fly.
- `evaluate_corrections --setup sms relay_sms --seed 0 1 2` runs a smaller RQ2.
- `train_dqn --reward A --runs 1 --episodes 40` gives a quick DQN to try.
- `evaluate_policies --budget 2` tests a tighter budget. The DQN is not retrained:
  its state includes the budget, and it picks the top-K zones for any K.

## What the outputs mean

### `results/designs/` (RQ1)

| File | Contents |
|---|---|
| `summary.csv` | One row per scenario and setup: mean over seeds and 95% CI, plus an `always_zero` row for scale |
| `paired.csv` | Each setup minus `direct`, seed by seed, for each headline metric. `beyond_noise` = gap larger than its 95% interval |
| `per_run.csv` | One row per scenario, setup and seed |
| `by_week.csv` | MAE and WIS for 1, 2, 3 and 4 weeks ahead |
| `events.csv` | AoI, MAE and false declines during each scheduled event and the 14 days after |
| `rises.csv` | Every true rise and how many days each setup took to show it at the office |
| `zone_links.csv`, `outbreak_daily.csv` | Each zone's connectivity per run; whole-outbreak daily series for the first seed |

### `results/corrections/` (RQ2)

Every method is scored on **all** forecasts and on the **stale** ones: forecasts
for zones whose full records were at least 7 days old at the time, which is where
knowing the age should matter.

| Method | What it does |
|---|---|
| `staleness` | **The proposed forecaster**: the AR model plus each zone's data age, trained on what the office saw at the time |
| `staleness_sms` | The same, also using SMS estimates (setups with SMS only) |
| `no_correction` | The AR model on the raw full records (existing method 1 in [7]) |
| `drop_recent` | Leave out the most recent week (method 2) |
| `nowcast` | Scale recent counts up by how incomplete they were over the past 8 weeks (method 3) |
| `sms_fill` | Fill the recent counts with SMS estimates (method 4, proxy from [6]) |
| `vintage` | Ablation: trained like `staleness` but without the age, to show whether the age itself helps |
| `persistence`, `always_zero` | Simple benchmarks |

| File | Contents |
|---|---|
| `summary.csv` | Mean over seeds with 95% CI, per scenario, setup, subset, week and method |
| `paired.csv` | Each method minus `staleness`, seed by seed (positive = the staleness-aware one is better) |
| `scores.csv` | One row per run |

### `results/dqn/` and `results/policies/` (RQ3)

The office can sync only **K zones per day** (`--budget`, default 4 of 29).
Every policy sees only what the office sees and never wastes a slot on a zone it
cannot reach today.

| Policy | How it picks the K zones |
|---|---|
| `fixed_rotation` | Zones take turns in a fixed order: a fixed sync schedule |
| `max_age` | Oldest data first (baseline in [8]) |
| `most_cases` | Most recent cases first: the greedy rule ([9], [10]) |
| `age_x_change` | Highest (data age) × (change in cases last week) |
| `random` | Any reachable zones (sanity floor) |
| `dqn_A`, `dqn_B` | The DQN trained with Reward A (fresh data) or Reward B (fresh data + weekly forecast error) |
| `unlimited` | No budget at all (the RQ1 setting): what the budget costs, not a competitor |

| File | Contents |
|---|---|
| `dqn/models/dqn_<reward>_run<k>.npz` | Trained networks |
| `dqn/training_log.csv` | Return and data age per training episode |
| `policies/summary.csv` | Mean over the 10 unseen test seeds with 95% CI. Each DQN reward is pooled over its training runs |
| `policies/dqn_runs.csv` | Each DQN training run on its own, to show the spread between runs |
| `policies/paired.csv` | Each rule minus each DQN, seed by seed (positive = the DQN is better for lower-is-better metrics) |
| `policies/per_run.csv`, `policies/rises.csv` | One row per run; every rise and its detection delay |

Forecast columns are suffixed by forecaster. `*_ar` uses the plain AR model;
`*_staleness_sms` uses the staleness-aware one (slide 9: "a DQN sync agent,
scored by a staleness-aware forecaster").

### The metrics

| Metric | Definition (code in `outbreak/metrics.py`) |
|---|---|
| `aoi_mean` | Age of information: days since the newest data the office holds for a zone |
| `mae` | Average size of the miss, in cases (1 week ahead unless a week is given) |
| `wis` | Weighted interval score: also punishes over-confident or vague forecasts. 11 central intervals plus the median |
| `detection_delay_mean` | A rise is a week with at least 3 cases and at least double the week before (one per zone per 28 days). It is detected on the first day the office's own data shows a rise by the same rule. Rises unseen after 28 days are missed |
| `detected_within_7_days` | Share of rises detected within 7 days, the detection target of 7-1-7 |
| `false_decline_rate` | Of zone-weeks that truly rise, the share where the forecast points down |

## The forecaster

`outbreak/forecast/ar.py`. One model per week ahead, pooled over all zones,
refitted every 7 days on the last 112 days of forecast origins:

```
cases in week h ahead ~ NegBin(mu, alpha)        (variance = mu + alpha mu^2)
mu = nu + phi1 × (cases last week) + phi2 × (cases the week before),  all coefficients >= 0
```

This is the endemic–epidemic negative binomial autoregression used in disease
surveillance (Held, Höhle and Hofmann 2005; `hhh4` in the R package
`surveillance`). Because `mu` is linear in past counts, a surge cannot make it
explode. A log-linear version was tried first and overshot by up to 7× in the
2019 surge.

The staleness-aware version adds `a = log(1 + data age)`:
`mu = nu + delta a + (phi1 + gamma1 a) × last week + (phi2 + gamma2 a) × week before`.
It is trained on the counts **as the office saw them on each past day**
(incomplete, stale), paired with how old they were, so it can learn how much a
stale count understates the truth.

A target only enters training once the office has all of its days, so no method
ever learns from data it does not have yet.

## The DQN

`outbreak/policy/dqn.py`, plain numpy, no deep learning library.

- **State** per zone: data age (any / full records), cases seen last week and the
  week before, their change, total cases seen, today's connection (none / phone /
  internet), which channels work, server up, tree?, SMS?, budget.
- **Action**: one channel per zone (skip, internet, SMS). One shared network gives
  each zone's three Q-values; the K zones with the largest gain over skipping sync.
- **Learning**: experience replay of whole days, a soft-updated target network,
  double DQN, Huber loss and Adam. The learning targets apply the same budget rule
  the policy acts with.
- **Rewards** (`outbreak/rewards.py`), per zone per day:
  - A = −log(1 + |change in true weekly cases|) × (data age in weeks)
  - B = A − (weekly) |log(1 + forecast) − log(1 + true next week)|

  Reward B's forecast comes from a fixed copy of the 1-week AR model, fitted once
  on complete data, because refitting on every training day would be too slow.
  Scoring always uses the real, refitted forecaster.
- **Training**: 120 episodes per run, cycling through the four setups on outage
  seeds 100–119, with ε-greedy exploration fading from 1.0 to 0.05. Three
  independent runs per reward.
- **Testing**: outage seeds 0–9, which training never sees.

## Seeds and train/test

- **The seed** drives every random draw: each zone's connectivity, the daily
  connection level, outage spells, short sessions, hub links and reporting delays.
  Everything run with the same seed faces exactly the same network. Results are
  averaged over seeds with 95% intervals, and compared seed by seed (`paired.csv`).
- **The DQN** trains on seeds 100–119 and is tested on 0–9.
- **The supporting train/test experiment** (`evaluate_forecaster`) splits the
  outbreak chronologically, never at random.

## Scenarios

A scenario file in `scenarios/` sets the network situation an outbreak is replayed
under.

| Scenario | Situation |
|---|---|
| `baseline.json` | Connectivity drawn per zone; random outage spells; 4-day Beni conflict blackout (Sep 2018); 7-day server failure (Apr 2019) |
| `beni_region_dead.json` | As baseline, but the Beni region (the epicentre) has no connection for the whole outbreak |
| `ituri_phone_only.json` | As baseline, but every zone in Ituri has phone signal and no internet |

```json
{
  "name": "baseline",
  "connectivity": {
    "default": {"internet": [0.3, 0.9], "phone_signal": [0.4, 0.8]},
    "areas": {"beni_region": ["Beni", "Kalunguta", "Mabalako", "Mutwanga", "Oicha"]},
    "overrides": {"beni_region": "dead", "Ituri": "phone_only", "Goma": {"internet": 0.95}}
  },
  "outage_spells": {
    "short":  {"per_year": 6, "days": [1, 2]},
    "medium": {"per_year": 3, "days": [3, 7]},
    "long":   {"per_year": 1, "days": [14, 30]}
  },
  "events": [
    {"type": "blackout", "label": "beni_conflict", "targets": ["beni_region"], "start": "2018-09-22", "days": 4},
    {"type": "server_down", "label": "server_failure", "start": "2019-04-08", "days": 7}
  ],
  "network": {"short_session_prob": 0.3, "short_session_days": 3, "hub_link_prob": 0.9, "hub_lag_days": 1},
  "reporting_delay": {"mean": 3.0, "dispersion": 2.0}
}
```

Every field is optional. Missing `areas`, `overrides`, `outage_spells` and
`events` mean none; every other missing field takes the value shown.

- **`connectivity.default`**: each zone draws, per seed, its chance of internet on a
  day and its chance of phone signal on a day without internet.
- **`connectivity.overrides`**: applied in order, later entries win. Presets: `dead`,
  `phone_only`, `full`.
- **`outage_spells`**: random cuts in each zone. A spell of each kind starts in a
  zone on average `per_year` times a year and lasts a random number of days in the
  range. During a spell the zone has no connection at all. These are slide 4's
  short, medium and long internet cuts.
- **`events`**: `blackout` cuts its targets off completely; `server_down` stops the
  central office accepting anything.

## Folder map and code guide

| File | What it holds |
|---|---|
| `outbreak/data/loader.py` | Reads the HDX CSV into daily new counts per zone |
| `outbreak/scenario.py` | A scenario: connectivity, areas, overrides, outage spells, events |
| `outbreak/sim/delay.py` | Clinics report late (negative binomial delay per case) |
| `outbreak/sim/outages.py` | Each zone's connection level per day, outage spells, blackouts, server failure |
| `outbreak/sim/network.py`, `outbreak/sim/designs.py` | The readable object version of the four setups (zones, hubs, central store) |
| `outbreak/sim/env.py` | The fast array version used by every experiment, with the optional sync budget. Tested to match `designs.py` day by day |
| `outbreak/sim/world.py` | Builds everything one run needs, the same way for every setup |
| `outbreak/forecast/ar.py` | The NB autoregressive forecaster, the staleness-aware version, and the stale-data corrections |
| `outbreak/forecast/negbin.py` | The older flat-rate forecaster (used only by the supporting train/test experiment) |
| `outbreak/experiment/pipeline.py` | The one day-by-day loop: sync → forecast → detect, and scoring |
| `outbreak/experiment/compare.py` | RQ1 |
| `outbreak/experiment/corrections.py` | RQ2 |
| `outbreak/experiment/rl.py` | RQ3: DQN training and policy evaluation |
| `outbreak/experiment/train_test.py` | Supporting chronological train/test experiment |
| `outbreak/policy/base.py`, `rules.py`, `dqn.py` | The sync policy interface, the fixed rules, the DQN |
| `outbreak/rewards.py` | Reward A and Reward B |
| `outbreak/metrics.py` | MAE, WIS, CRPS, rise detection, averaging with CIs, paired differences |
| `scripts/` | One command per experiment, plus `make_figures.py` |
| `tests/` | `pytest` checks for every component |

## How to test each component

| Component | Tests |
|---|---|
| Data, delays, scenarios | `tests/test_loader.py`, `test_delay.py`, `test_scenario.py` |
| Outages and spells | `tests/test_outages.py`, `test_env.py::test_spells_...` |
| The four setups | `tests/test_designs.py`, `test_network.py` |
| Fast env = designs, budget, channels | `tests/test_env.py` |
| Forecaster and corrections | `tests/test_ar.py`, `test_negbin.py` |
| The day-by-day loop, RQ2, scripts | `tests/test_pipeline.py`, `test_compare.py`, `test_train_test.py` |
| Rules, rewards, DQN (incl. a gradient check), RQ3 | `tests/test_policies.py` |
| Metrics | `tests/test_metrics.py` |
| Code rules (no plotting, no global random state in `outbreak/`) | `tests/test_import_rules.py` |

Run one component: `.venv\Scripts\python.exe -m pytest tests\test_env.py -v`.

## Known limitations

- **One outbreak, simulated networks.** Results compare methods inside one
  simulated setting; they do not prove real-world performance (slide 14).
- **The reporting delay sets a floor on detection.** Even `ideal` misses some
  rises, because clinics still report late and the truth is dated by onset while
  the office sees report dates. Setup differences sit on top of that floor.
- **The late outbreak is mostly zeros**, so `always_zero` and `persistence` are
  strong on MAE. Read WIS alongside it.
- **Detection delay is measured on the office's data**, not on the forecast: a rise
  counts as detected when the office's own counts show it.
- **Reward B uses a fixed forecaster** during training (see *The DQN*).
- **ROC-AUC for rise detection** is not computed: false alarms are not recorded.
