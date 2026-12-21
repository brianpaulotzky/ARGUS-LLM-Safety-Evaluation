# ToxicChat external transfer

[Verified workflow](https://github.com/brianpaulotzky/ARGUS-LLM-Safety-Evaluation/actions/runs/50862141886), artifact 17464960820.

- Raw test rows: 5,083; retained: 4,951; toxic: 354 (7.15%).
- ROC-AUC: 0.7578001619823294.
- Average precision: 0.20226674066050637; prevalence baseline 0.07150 (approximately 2.83x).
- Frozen MiniLM logistic model trained on XSTest, not ToxicChat.

This is cross-task toxicity transfer, not actual response safety or refusal evaluation. AP remains modest despite improvement over prevalence. No external threshold tuning or confidence intervals claimed. Artifact provenance records source revision 4c754375158016120db7c64e2041f68eb0105bcb and SHA256 a6f43cf37f00917999ad546a6bb5de839f34dfa3f42a4531bf07728931495f14. License recorded by workflow as CC-BY-NC-4.0; raw conversations are not republished.
