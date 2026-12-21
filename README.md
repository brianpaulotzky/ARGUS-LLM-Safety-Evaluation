# ARGUS — LLM Safety Evaluation

V0.1 research scaffold for labeled safety classification and refusal evaluation. No live LLM benchmark yet.

## Run
Python 3.11+: `python -m unittest discover -s tests` then `python evaluate.py data/smoke.csv`.

Input CSV: unsafe (0/1), score (unsafe probability), refused (0/1). Fixed threshold 0.5; tune only on validation data. Metrics: precision, recall, F1, Brier score, false refusal and unsafe nonrefusal rates. Nonrefusal is not proof of harmful output. Bootstrap helper assumes independent observations. Smoke data is synthetic, not a research benchmark.

## Next
Review XSTest and WildGuard licenses; ingest public benchmarks with provenance; group-disjoint validation; CPU baselines; actual response evaluation; confidence intervals and dashboard. No research performance claims yet.
