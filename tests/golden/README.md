# Golden outputs

Result tables used as regression checks, for seeds 0–9 and the checkpoints in `models/`.
To check the code, regenerate the tables and compare:

    python -m scripts.run_rq1
    python -m scripts.run_rq2
    python -m scripts.run_rq3
    python -m scripts.check_golden

The first version came from commit `8fb80b3`. Two bug fixes then changed some values
(`relay_sms` in RQ1 and RQ3, `drop_recent` and the SMS methods under `relay_sms` in RQ2);
`AUDIT.md` lists old and new numbers.
