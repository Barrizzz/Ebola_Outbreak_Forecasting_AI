# Phase 1 audit

No source, test, result or checkpoint file was changed. This phase adds only this file and `tests/golden/`.
Effects were measured with patched copies outside the repo, using the baseline scenario and the 10 test seeds unless stated otherwise.

## 1. Read this first

1. **The paper draft and this package are two different studies.** The numbers in `docs/staleness_paper.tex` come from `notebooks/pipeline.ipynb`, which imports nothing from `outbreak/`. The two reach opposite RQ3 conclusions (section 3).
2. **Detection delay is averaged only over rises that were detected.** This flips the DQN against `max_age` in the `sms` setup (M1).
3. **Most of the DQN's WIS lead in the SMS setups comes from the channel, not the choice of zone.** The fixed rules are never allowed to text a zone that has internet; the DQN is (M2).

There are few outright coding bugs, and those found barely move the results. The larger risks are in how metrics and baselines are defined.

## 2. Test and script runs

Tests: 272 passed, 0 failed, 1 min 46 s.

| Script | Settings | Exit | Match with stored `results/` |
|---|---|---|---|
| `compare_designs` | 3 scenarios, 10 seeds | 0 | byte-identical |
| `evaluate_corrections` | defaults | 0 | byte-identical |
| `evaluate_policies` | defaults, stored checkpoints | 0 | byte-identical |
| `evaluate_forecaster` | defaults | 0 | **differs: the stored tables are out of date** |
| `train_dqn` | defaults, written outside the repo | 0 | identical weights and training log |
| `make_figures` | on the fresh tables | 0 | byte-identical |

The stored `results/train_test/` tables have no `relay_sms` rows, and their shared rows differ by up to 0.15 WIS. They were written on 19 November, before the other results (29 November). The golden copy uses the fresh run.

The golden tables and the commands that made them are in `tests/golden/`.

## 3. Two implementations of the study

| | Package (`outbreak/`, `scripts/`) | Notebook (source of the paper draft) |
|---|---|---|
| Forecaster | identity link, weekly refit, daily origins | log link with a quiet indicator, refit every 4 weeks, weekly origins |
| Clinic reporting delay | mean 3 days | off |
| SMS content | exact count | 80% of cases |
| Detection | the office's counts show a rise | the forecast reaches 3 cases |
| Daily capacity | 4 | 5 |
| DQN train / test seeds | 100–119 / 0–9 | 0–4 / 100–104 |
| RQ1 mean AoI, star / star+SMS / tree / tree+SMS | 1.98 / 1.22 / 3.07 / 1.97 | 1.88 / 1.21 / 3.00 / 1.99 |
| RQ3 WIS, DQN vs `max_age` | DQN better in all four setups | DQN worse (1.14 and 1.08 vs 0.89) |

The evidence file describes the package: K=4/29, 112 rises, about 30 missed, WIS gains of 0.03–0.10. I therefore assume the package is canonical. If so, the paper's abstract, methods and results must be rewritten from package outputs.

## 4. Confirmed bugs

| # | Where | Problem | Measured effect |
|---|---|---|---|
| B1 | `outbreak/sim/env.py:190` | In `relay_sms`, an SMS can arrive while earlier days still sit at a hub. `complete_until("all")` then reports those days as held, so the forecaster trains on them as zeros. | About 63 zone-refits per run without a capacity limit, 7 with `max_age`. WIS changes by at most 0.0008 on any seed. |
| B2 | `outbreak/forecast/ar.py:236` | Before its first fit, `drop_recent` falls back to the most recent week, the one it is meant to leave out. | `direct`: WIS 0.7335 → 0.7413, MAE 1.2688 → 1.2755. |
| B3 | `scripts/make_figures.py:86` | The figure title says "mean of 10 seeds" whatever was run. | Wrong label only. |
| B4 | `outbreak/experiment/rl.py:100-101` | Exploration and replay sampling use generators created from the same seed, so their streams are not independent. | Not measured. A fix means retraining every checkpoint. |

**Recommendation:** fix B1–B3. Leave B4 unless you retrain anyway. B1 and B2 will change golden numbers slightly, and I will report old and new values.

## 5. Method problems that need your decision

These behave as written, but they affect what the paper can claim.

### M1. Detection delay ignores missed rises (`outbreak/metrics.py:112`)

A policy that misses hard rises gets a better mean. Counting a miss as 28 days, the detection limit:

| DQN (Reward A) minus `max_age`, days | direct | sms | relay | relay_sms |
|---|---|---|---|---|
| As reported now | −0.71 | **−1.14** | −0.76 | −3.60 |
| Misses counted as 28 days | −0.69 ± 0.16 | **+1.07 ± 0.43** | −0.81 ± 0.37 | −1.16 ± 0.80 |

Negative means the DQN is faster. Reward B also flips in `sms` (+0.96 ± 0.29). RQ1 has the same problem: under `beni_region_dead`, `direct` reports 4.9 days while missing 47 of 112 rises; with misses counted it is 14.6.

**Recommendation:** add a capped-delay column beside the existing one and use it for headline claims.

### M2. Fixed rules cannot choose SMS on an internet day (`outbreak/policy/base.py:40`)

The DQN can. In `relay_sms`, an SMS reaches the office the same day, while full records wait at the hub.

| `max_age` WIS (`staleness_sms`) minus DQN (Reward A) | sms | relay_sms |
|---|---|---|
| Current rule, internet first | +0.044 ± 0.007 | +0.101 ± 0.011 |
| SMS first whenever it works | +0.012 ± 0.007 | +0.014 ± 0.006 |

The DQN's lead shrinks by about 73% and 86%. Texting first has a cost: `max_age` then misses 27–29 rises instead of 11–14, close to the DQN's 22–25. With the plain `ar` forecaster the lead shrinks less, to 0.062 and 0.056.

**Recommendation:** add an SMS-first `max_age` as an extra baseline. Existing rows stay unchanged.

### M3. `drop_recent` beats the staleness-aware forecaster on stale zones

On stale forecasts, `drop_recent` has lower WIS than `staleness` in all 12 scenario and setup combinations, each beyond its 95% interval (baseline `direct`: −0.060 ± 0.036). The evidence file's "12% lower WIS on stale zones" holds only against `no_correction`. This is a finding to report, not a bug. B2 slightly flatters `drop_recent`, so I will recheck after that fix.

### M4. Two artefacts in the ground truth (`outbreak/data/loader.py:60`)

- The 43 cases reported before the calendar starts are booked as new on 2018-08-03. This creates rises in Beni, Mabalako and Mandima on day 0.
- The file has no reports for 22–29 July 2019, so 110 cases land on 30 July. Ten of the 112 scored rises start in the following week.

Removing the first and spreading the second evenly leaves 107 rises instead of 112. A fix would change every result.

**Recommendation:** keep the data as it is and state both as limitations.

### M5. Case-based rules read stale zones as quiet (`outbreak/sim/env.py:119`)

Recent cases are counted over the last 7 calendar days, so a zone with old data looks empty. After about two weeks `age_x_change` scores it zero, and its mean AoI reaches 12–20 days. Counting back from each zone's newest data lowers that AoI but makes WIS worse in all four setups.

**Recommendation:** leave the rule alone, but account for this when designing the Max-Weight baseline in Phase 4.

### M6. The DQN was trained only at capacity 4

Capacity is an input to the network but never varied in training, so the README's claim that it works "for any K" is untested. In a small check (`direct`, one model, 5 seeds), its lead over `max_age` was 0.133 WIS at capacity 2, 0.008 at 8, and gone by 15. The Phase 4 sweep must either reuse these models or retrain at each capacity.

## 6. Areas checked with no bug found

- **Outage seeding:** independent streams for links, schedule, delays and spells. An override on one zone does not change another zone's draw.
- **Queue flushing:** short sessions, hub lag, hub outages and server failure agree between the two simulators every day, in all setups.
- **AoI:** correct for full, short-session, hub and SMS arrivals. A zone never heard from ages from day 0.
- **Training windows:** no target is used before the office holds all its days, apart from B1.
- **MAE, WIS, false declines:** WIS matches the Bracher et al. formula.
- **DQN masking:** unreachable zones and channels are excluded both when acting and in the learning targets. A unit test checks the gradients.
- **Seed separation:** defaults do not overlap (100–119 vs 0–9), but nothing stops `--seed 100` at test time, and checkpoints do not record their training seeds or capacity. The epidemic itself is the same in training and testing, so only the outages are unseen.

**Test gaps:** nothing directly tests `_check_rises` (detection and missed rises), `complete_until` with data at a hub, or the WIS formula against a hand-worked value.

## 7. Dead code and unused files

| Item | Evidence |
|---|---|
| `metrics.forecast_scores` | never called |
| `metrics.rmse`, `metrics.log_scores` and helpers | used only by `forecast_scores` and tests |
| `env.CHANNELS` | never used |
| `Node.draw_link`, `link_up_prob`, `seed` | left over from a removed runner; tests only |
| `dataclasses.field` in `config.py`, `numpy` in `test_train_test.py` | unused imports |
| `results/every_k_7*`, `results/forecaster/`, `results/forecaster_50/` | written by scripts that no longer exist |
| `data/clean/` | read only by `pipeline.ipynb` |
| `preprocess.ipynb` | repeats the loader; needed only by `pipeline.ipynb` |

**Supporting experiment:** `evaluate_forecaster.py`, `train_test.py` and `negbin.py` answer none of the three RQs and are not in your target structure. They are the only users of `statsmodels`.

**Generated files in git:** 23 files under `results/`: 9 CSVs (3 from removed scripts), 4 logs, 4 figures and 6 checkpoints. `pipeline.ipynb` (800 KB) also has its outputs embedded.

**Dependencies:** `scikit-learn` is used only for MAE and RMSE and is easy to drop. `scoringrules` is used only for the CRPS column. The notebook needs `torch`, which `requirements.txt` does not list.

## 8. Logic implemented twice

| Logic | Places |
|---|---|
| Sync simulation | `sim/env.py`; `sim/designs.py` with `sim/network.py` |
| Whole study | the package; `pipeline.ipynb` |
| Top-K zone selection | `policy/base.pick_top`; `policy/dqn.select_actions` |
| Run scoring | `compare.run_scores`; `pipeline.trace_scores` |
| Seed-paired differences | `metrics.paired_differences`; `train_test.paired_vs` |
| 95% interval formula | 3 copies |
| Rise rule | `metrics.rise_flags`; `pipeline._check_rises` |
| 7-day totals | `ar.rolling7`; `env.window_sum`; pandas `rolling` |
| List of setups | 7 places |
| Policy interface | `pipeline.Policy`; `policy/base.SyncPolicy` |
| Scenario defaults | the `Scenario` class; `load_scenario`; `app/runner.py` |
| Training episodes | 80 in `TrainConfig`; 120 in `train_dqn.py` |
| Job pool and argument parsing | 4 scripts |

**Style:** 47 of the 56 files ruff checks need `ruff format`, and most modules open with long banner comments.

## 9. Proposed structure

Your target fits, with these adjustments:

    outbreak/
      config.py        # load config files
      data.py          # HDX cases, reporting delay
      scenarios.py
      network.py       # connection levels, outages, world building
      sync.py          # the array simulator (today's env.py)
      forecast.py      # AR forecaster and corrections
      simulate.py      # daily loop and run scoring
      metrics.py
      policies.py      # fixed rules and the shared top-K selection
      dqn.py
      env.py           # rewards, training loop, policy evaluation
    scripts/           # run_rq1, run_rq2, train_dqn, run_rq3, make_figures
    config/            # experiments.json, scenarios/
    models/            # the six checkpoints
    tests/             # includes the object simulator as a reference
    results/           # gitignored

- **`simulate.py` is extra:** all three RQs share the daily loop, and it fits none of your modules.
- **`train_dqn.py` stays separate:** `run_rq3` can then reuse checkpoints instead of retraining.
- **`models/` is new:** checkpoints would be lost if all of `results/` is ignored.
- **The object simulator moves to `tests/`:** it is the only independent check on the fast one.

## 10. Decisions needed before Phase 2

1. Is the package canonical, with `pipeline.ipynb` and `preprocess.ipynb` removed? *Suggested: yes.* The paper draft then needs new numbers.
2. Fix B1–B3 and leave B4? *Suggested: yes.*
3. Add capped detection delay (M1) and the SMS-first baseline (M2)? *Suggested: yes, as additions.*
4. Keep the ground truth as it is (M4)? *Suggested: yes.*
5. Delete the supporting train/test experiment and `statsmodels`? *Suggested: yes.*
6. Keep the Streamlit dashboard? It works and its tests pass, but it is 712 lines plus two dependencies. *Suggested: keep it unless the paper does not need a demo.*
7. Move the checkpoints to `models/`? *Suggested: yes.*
8. For the Phase 4 sweep, reuse the capacity-4 DQN or retrain at each capacity? *Suggested: retrain, since a reviewer will ask.*

## 11. Numbers changed by the Phase 2 fixes

Seeds 0–9, before → after. Everything not listed is identical to 1e-9.

| Fix | Table | Example | WIS | MAE |
|---|---|---|---|---|
| B1 `relay_sms` counted hub days as held | RQ1 `relay_sms` | baseline | 0.6449 → 0.6450 | 1.0039 → 1.0041 |
| B1 | RQ3 `relay_sms`, one DQN-B run and two rules | largest paired change | 0.2454 → 0.2459 (MAE) | |
| B2 `drop_recent` fell back on the dropped week | RQ2 `direct` and `sms`, all forecasts | baseline | 0.7335 → 0.7413 | 1.2688 → 1.2755 |
| B2 | RQ2 `relay` and `relay_sms`, all forecasts | baseline | 0.7347 → 0.7414 | 1.2510 → 1.2570 |
| B2 | RQ2 every setup, stale forecasts | baseline | 0.8619 → 0.8618 | unchanged to 1e-4 |

One significance flag changed: in `ituri_phone_only`, `relay_sms`, all forecasts, the MAE gap between
`drop_recent` and `staleness` is no longer larger than its 95% interval. B3 only changed a figure title.

The restructured code (Phase 3) reproduces the fixed numbers to 1e-9, and retraining the DQN gives
checkpoints that match the stored ones bit for bit.
