# Model Weights Release — Licence & Attribution Notice

**Release contents:** 15 fine-tuned PyTorch `float32` fold checkpoints (`model_fold1..5.pt` for 3 transformer backbones) for the `ens_cv5_slsqp_check` ensemble, plus `SHA256SUMS.txt` and `weights_manifest.json`.

> **RESEARCH / NON-COMMERCIAL USE ONLY.**  
> These weights are hosted in a **private** GitHub repository exclusively for academic coursework, SemEval-2027 Task 2 (DiCo-NLI) evaluation, and our GitHub Codespaces development prototype. They must **not** be redistributed publicly or used in a commercial product without retraining on commercially licensed datasets.

## Model & Dataset Lineage

| Component | Source | Licence / Terms |
|---|---|---|
| Backbone 1 (`deberta_v3_base_nli_fold1..5.pt`, weight `0.470194`) | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | **MIT** (pretrained on MNLI, FEVER [CC-BY-SA], and **ANLI [CC-BY-NC-4.0, non-commercial]**) |
| Backbone 2 (`roberta_base_nli_fold1..5.pt`, weight `0.353576`) | `cross-encoder/nli-roberta-base` | **Apache-2.0** |
| Backbone 3 (`modernbert_base_fold1..5.pt`, weight `0.176230`) | `answerdotai/ModernBERT-base` | **Apache-2.0** |
| Fine-tuning dataset | SemEval-2027 Task 2 DiCo-NLI Track 1 (`final_data/`, derived from PhrasIS) | Academic research / shared-task evaluation; citation required. Raw dataset files are not included in this Release. |
| Repository code | `SemEval-2027-Task-2-DiCo-NLI-project` | **GNU General Public License v3.0 (GPL-3.0)** |

## Ensemble Configuration Note

- **Exact recorded calibration preserved (no dev recalibration):** `mode="probs"`, temperatures `[1.3875817724486865, 1.4101378985528186, 1.1529368850236923]`, symmetric class offsets `b_eq = +0.30000000000000004`, `b_neg = -0.5`.
- **Zero-weight lexical model omitted:** `lexical_sym_cv5_seed42` had recorded SLSQP weight `1.3010426069826053e-17` (~0). Verified offline on Track 1 dev: dropping it changes **0 / 660** predictions.
- **Degraded fallback:** The separate `tfidf_pair_lr` baseline is used only when a model shard is unavailable or times out, and responses are explicitly flagged `"degraded": true`.

## Integrity Verification

Verify all 15 checkpoints against `SHA256SUMS.txt` before loading:

```bash
sha256sum -c SHA256SUMS.txt
```
