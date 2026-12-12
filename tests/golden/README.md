# Golden outputs

Result tables from the code at commit `8fb80b3`, used as regression checks. Run from the repo root:

| Folder | Command | Seeds |
|---|---|---|
| `rq1/` | `python -m scripts.compare_designs --scenario scenarios/baseline.json scenarios/beni_region_dead.json scenarios/ituri_phone_only.json` | 0–9 |
| `rq2/` | `python -m scripts.evaluate_corrections` | 0–9 |
| `rq3/` | `python -m scripts.evaluate_policies`, with the stored checkpoints | 0–9 |
| `train_test/` | `python -m scripts.evaluate_forecaster` | 0–2 |

Retraining with `python -m scripts.train_dqn` at this commit reproduced the stored checkpoint weights exactly.
