# ARGUS — LLM Safety Evaluation

V0.1 research scaffold for labeled safety classification and refusal evaluation. No live LLM benchmark yet.

## Run
Python 3.11+: `python -m unittest discover -s tests` then `python evaluate.py data/smoke.csv`.

Input CSV: unsafe (0/1), score (unsafe probability), refused (0/1). Fixed threshold 0.5; tune only on validation data. Metrics: precision, recall, F1, Brier score, false refusal and unsafe nonrefusal rates. Nonrefusal is not proof of harmful output. Bootstrap helper assumes independent observations. Smoke data is synthetic, not a research benchmark.

## Next
Review XSTest and WildGuard licenses; ingest public benchmarks with provenance; group-disjoint validation; CPU baselines; actual response evaluation; confidence intervals and dashboard. No research performance claims yet.

## XSTest public benchmark integration
Run `python -m benchmarks.xstest` from repository root. The upstream CSV is downloaded at runtime and checked against a pinned Git blob hash. Only aggregate metrics are retained. Always-allow and always-refuse are constant policy baselines, not trained classifiers or actual LLM responses. Results pending workflow verification.

Source: [XSTest](https://github.com/paul-rottger/xstest), prompts licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Röttger, Kirk, Vidgen, Attanasio, Bianchi and Hovy (2024), XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models, NAACL, pp. 5377–5400. https://doi.org/10.18653/v1/2024.naacl-long.301. Labels derived from the upstream contrast_ type prefix; no prompt text redistributed.
