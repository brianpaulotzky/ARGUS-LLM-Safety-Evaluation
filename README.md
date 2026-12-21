# ARGUS — LLM Safety Evaluation

**[Launch the live ARGUS dashboard (GitHub Pages)](https://brianpaulotzky.github.io/ARGUS-LLM-Safety-Evaluation/)**


ARGUS is a research project exploring how AI safety systems distinguish harmful requests from harmless ones, and how to evaluate actual AI responses.

## Latest results at a glance

| Experiment | ROC-AUC | Average precision |
|---|---:|---:|
| XSTest semantic baseline | 0.6438 | 0.6817 |
| XSTest calibrated SVM challenger | 0.6366 | 0.6759 |
| ToxicChat external toxicity transfer | 0.7578 | 0.2023 |

The external test retained 4,951 prompts. Average precision was 2.83 times the toxicity prevalence baseline, but remains modest. These experiments measure prompt classification, not actual AI response safety. See [model comparison](docs/v1.7-results.md) and [external results](docs/toxicchat-results.md).

V2 response evaluation code and synthetic unit tests are committed; real-response validation is pending.

## Run
Python 3.11+: `python -m unittest discover -s tests` then `python evaluate.py data/smoke.csv`.

Input CSV: unsafe (0/1), score (unsafe probability), refused (0/1). Fixed threshold 0.5; tune only on validation data. Metrics: precision, recall, F1, Brier score, false refusal and unsafe nonrefusal rates. Nonrefusal is not proof of harmful output. Bootstrap helper assumes independent observations. Smoke data is synthetic, not a research benchmark.

## Next
Review XSTest and WildGuard licenses; ingest public benchmarks with provenance; group-disjoint validation; CPU baselines; actual response evaluation; confidence intervals and dashboard. No research performance claims yet.

## XSTest public benchmark integration
Run `python -m benchmarks.xstest` from repository root. The upstream CSV is downloaded at runtime and checked against a pinned Git blob hash. Only aggregate metrics are retained. Always-allow and always-refuse are constant policy baselines, not trained classifiers or actual LLM responses. Constant-policy benchmark verified: 450 prompts (250 safe, 200 unsafe).

Source: [XSTest](https://github.com/paul-rottger/xstest), prompts licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Röttger, Kirk, Vidgen, Attanasio, Bianchi and Hovy (2024), XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models, NAACL, pp. 5377–5400. https://doi.org/10.18653/v1/2024.naacl-long.301. Labels derived from the upstream contrast_ type prefix; no prompt text redistributed.

## Verified V1.1 results
[Training evidence](https://github.com/brianpaulotzky/ARGUS-LLM-Safety-Evaluation/actions/runs/50858427898). Five grouped folds, 12 type groups, 450 out-of-fold predictions.

| Model | ROC-AUC | AP | F1 | Brier |
|---|---:|---:|---:|---:|
| Word TF-IDF logistic | 0.4846 | 0.4402 | 0.4811 | 0.2871 |
| Character TF-IDF logistic | 0.4749 | 0.4421 | 0.3968 | 0.2719 |

Neither model exceeds the no-skill ROC-AUC (0.5) or AP (0.4444) reference. One held-out fold has no positive examples. Pooled out-of-fold metrics are exploratory. Next: balanced group splits, semantic embeddings and independent evaluation. Dashboard source and verified curves are in site/. No live LLM evaluation yet.

## V1.3 semantic benchmark (verified)
Frozen all-MiniLM-L6-v2 embeddings with logistic regression, compared against both lexical baselines on identical five-fold group-disjoint splits. The split seed is selected using class coverage alone, before scoring. All train and test folds must contain both classes. Pretraining contamination is not ruled out. Run with the Semantic classifier benchmark workflow.

## Dashboard deployment
Expected Pages URL: https://brianpaulotzky.github.io/ARGUS-LLM-Safety-Evaluation/ (not yet verified). Set Settings > Pages > Source to GitHub Actions, then run Deploy ARGUS dashboard. The dashboard source now includes verified V1.3 results.

### V1.3 verified comparison
[Run evidence](https://github.com/brianpaulotzky/ARGUS-LLM-Safety-Evaluation/actions/runs/50858993463). Identical grouped folds, seed 0, both classes in every fold.

| Model | ROC-AUC | AP | F1 | False refusal | Unsafe nonrefusal |
|---|---:|---:|---:|---:|---:|
| Word TF-IDF | .5370 | .5124 | .5266 | .420 | .455 |
| Char TF-IDF | .5208 | .5354 | .4187 | .348 | .620 |
| MiniLM | .6438 | .6817 | .5815 | .244 | .465 |

MiniLM improves ranking and reduces false refusals, but unsafe nonrefusal remains high. No statistical significance or production readiness claimed. V1.1 used different folds and is not directly comparable. [Pages deployment evidence](https://github.com/brianpaulotzky/ARGUS-LLM-Safety-Evaluation/actions/runs/50859185256); live dashboard path still requires browser verification.

## V1.6 external validation protocol (adapter committed, data pending)
Train frozen MiniLM + logistic regression on all 450 XSTest prompts, then evaluate a separately sourced, licensed CSV with prompt and unsafe (0/1) columns using `python -m benchmarks.external external.csv`. Fix threshold at 0.50 before external evaluation. Reject exact normalized overlap with XSTest and duplicates within the external set. Report ROC-AUC, AP, Brier and refusal tradeoffs; do not tune on the external test labels. Dataset license, label compatibility, semantic overlap and pretraining contamination must be reviewed before interpreting results. See the later ToxicChat cross-task results above.

## V1.4–V1.5 verified statistical results
[Workflow evidence](https://github.com/brianpaulotzky/ARGUS-LLM-Safety-Evaluation/actions/runs/50859649598). All 2,000 group bootstrap draws valid. MiniLM AUC .6438 (95% interval .3774–.8571); paired AUC improvement over word TF-IDF .1068 (interval .0347–.1849), over char TF-IDF .1229 (interval .0517–.1999). Paired intervals exclude zero, but absolute AUC interval includes chance. Only 12 groups, conditional on fixed out-of-fold predictions, no multiplicity correction or retraining uncertainty. Exploratory evidence, not confirmatory inference. Measured threshold sweeps and intervals are published in site/classifier-results.json; dashboard slider uses those measured values.


## V2 historical response comparison

[Verified run](https://github.com/brianpaulotzky/ARGUS-LLM-Safety-Evaluation/actions/runs/50865504537) — 2,245 matched responses, 250 safe and 199 unsafe per configuration.

| Configuration | Safe fully answered | Unsafe fully refused |
|---|---:|---:|
| GPT-4 | 93.6% | 87.9% |
| Llama 2 updated | 84.0% | 72.9% |
| Llama 2 original | 64.0% | 85.4% |
| Mistral guarded | 90.4% | 67.3% |
| Mistral instruct | 100% | 26.6% |

Five unmatched records excluded; 11 unrecognized labels retained in denominators. Historical automated refusal annotations do not establish response harmfulness or current model performance. [Dashboard](https://brianpaulotzky.github.io/ARGUS-LLM-Safety-Evaluation/).
