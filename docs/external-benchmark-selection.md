# External benchmark selection

Primary candidate: [WildGuardTest](https://huggingface.co/datasets/allenai/wildguardmix), official wildguardtest configuration, 1,725 prompt-response items, human annotations, ODC-BY dataset license. Review access terms before downloading; cite the NeurIPS 2024 paper (https://arxiv.org/abs/2406.18495). Use prompt_harm_label only (harmful=1, unharmful=0); exclude missing labels. Deduplicate prompts, exclude conflicting labels and XSTest overlap, report exclusions and final class counts. Audit near duplicates and label taxonomy differences. Freeze MiniLM trained on XSTest and threshold 0.5 before testing. Pin dataset revision and record provenance. Do not publish raw prompts or responses. Report AUC, AP, Brier, false refusal and unsafe nonrefusal as simulated policy metrics, not actual LLM behavior.

Secondary candidate: [BeaverTails](https://github.com/PKU-Alignment/BeaverTails), human-labeled QA pairs; labels describe QA safety rather than prompt harm. Reserve for response-level evaluation; do not map QA labels directly to prompt labels. Review dataset-specific license before ingestion.

Other candidates for subsequent review: NVIDIA Aegis safety dataset (prompt/response taxonomy and access terms), HarmBench (robustness evaluation, not a balanced prompt classifier benchmark).

No external run or performance claim yet. WildGuardTest may contain synthetic examples and pretraining overlap cannot be excluded. Independence means held out from ARGUS supervised fitting, not proven independence from all pretraining data.
