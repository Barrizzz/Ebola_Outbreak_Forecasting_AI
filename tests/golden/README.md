# Golden outputs

The `summary.csv` of each experiment, for test seeds 0–9 and the agents in `models/`.
These are the numbers in the paper. To check the code, run the experiments and compare:

    python -m scripts.run_rq1
    python -m scripts.run_rq2
    python -m scripts.run_rq3
    python -m scripts.check_golden

Every stored value must come back within 1e-9; extra rows and columns are allowed.
