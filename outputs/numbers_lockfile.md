# numbers_lockfile — every number in the revised text → its source file
Generated Phase 1, 2026-06-30. All values recomputed from data (`scratchpad/phase1.py` → `outputs/phase1_numbers.json`). Trust THIS file over any prior prose.

## 1.1 — HighChol F1 + numeric-r reconciliation (temperature is the cause, NOT a transcription error)
| Quantity | temp 0.2 (Table 5 benchmark) | temp 0 (stability, 3 seeds) | Source |
|---|---|---|---|
| GPT-4o HighChol **F1** | **0.67** (recall 0.54) | **0.73** (SD 0, 100% agreement) | `two_model_extraction_benchmark.csv`; `outputs/gpt4o_stability.json` |
| GPT-4o CholCheck F1 | 0.73 | 0.76 | same |
| GPT-4o MentHlth r | 0.28 | 0.26 (SD 0.075) | same |
| GPT-4o PhysHlth r | 0.18 | 0.235 (SD 0.004) | same |

**FLAG:** the prompt's premise "0.73 is CholCheck's value" is FALSE. At temp 0, HighChol F1 *is* 0.73 (CholCheck is 0.76). So 0.67→0.73 is a genuine temperature-0.2→0 difference. Resolution: label both temperatures explicitly; Table 5 (headline) stays temp 0.2 = 0.67; §6.1.1 stability paragraph stays temp 0 = 0.73 but must say "at temperature 0" so it cannot read as contradicting the 0.67 headline.

## 1.2 — Pearson r, analytic p-value, n=75 (REPORT p-VALUES in Table 5, not bootstrap CIs — see note)
| Model · feature | r | p (analytic) | sig@0.05 | Source |
|---|---|---|---|---|
| GPT-4o MentHlth | **0.28** | **0.015** | **YES** | `gpt-4o_survey_comparison_results.csv` |
| GPT-4o PhysHlth | **0.18** | **0.120** | **NO** | same |
| GPT-4o Education | 0.05 | 0.652 | no | same |
| GPT-4o Income | 0.03 | 0.810 | no | same |
| Llama-3 MentHlth | 0.00 | — (degenerate, constant output) | no | `survey_comparison_results.csv` |
| Llama-3 PhysHlth | 0.00 | — (degenerate) | no | same |
| Llama-3 Education | −0.15 | 0.193 | no | same |
| Llama-3 Income | 0.14 | 0.228 | no | same |
> **Note:** bootstrap percentile CIs disagree with the analytic p at the boundary for PhysHlth (CI barely excludes 0 while p=0.12); to avoid an internal contradiction I report the **analytic Pearson p-value** (standard significance test for r) in Table 5. Only GPT-4o MentHlth is significant.

## 1.3 — Win-rate (closer-to-GT-than-median) binomial test vs chance, n=75 (POWERED)
| Model | closer/75 | % | binomial p (two-sided) | Source |
|---|---|---|---|---|
| GPT-4o | **52/75** | 69.3 | **0.0011 (significant)** | recomputed, normalization `benchmark_two_model.py:73-80` |
| Llama-3 | **38/75** | 50.7 | **1.0 (chance)** | same |
> This is the paper's well-powered aggregate extraction result (75 cases), and must NOT carry the "5-positive underpowered" caveat (that applies only to the prediction task).

## 1.4 — Trivial keyword/regex baseline for binary features (LLM clearly wins)
| Feature | keyword P / R / F1 | LLM F1 (Llama→GPT) | Source |
|---|---|---|---|
| HighChol | 1.00 / 0.08 / **0.14** | 0.33 → 0.67 | `phase1.py`, free text `cleaned_diabetes_survey.csv` |
| CholCheck | 1.00 / 0.09 / **0.16** | 0.58 → 0.73 | same |
| AnyHealthcare | 1.00 / 0.04 / **0.09** | 0.76 → 0.76 | same |
| Stroke / HeartDis / NoDocbcCost / DiffWalk | 0 / 0 / 0 | mostly 0 (both) | same |
> **FLAG (narrative-relevant, but FAVORABLE):** the keyword baseline has high precision but near-zero recall (it almost never fires — the literal keywords are rarely present), so the LLM substantially beats trivial extraction on the verbalization-friendly features. *Nuance to state honestly:* the LLM's recall advantage comes substantially from **inference off the Tier-1 profile** (it was instructed to infer when unstated), not from superior reading of the free text — which ties to the verbalization confound (Phase 5.1).

## 1.5 — Free-text coverage of the "failing" features (how many of 75 even mention it)
| Feature | mentions/75 | % | reading |
|---|---|---|---|
| Income | 2 | 2.7 | nothing to extract |
| Education | 2 | 2.7 | nothing to extract |
| Stroke | 0 | 0.0 | nothing to extract |
| HeartDiseaseorAttack | 2 | 2.7 | nothing to extract |
| NoDocbcCost (cost) | 2 | 2.7 | nothing to extract |
| DiffWalk | 25 | 33.3 | content present, extraction still fails → genuine extraction/elicitation gap |
> Separates "LLM failed to extract" from "participant never mentioned it." For income/education/rare-events/cost the failure is overwhelmingly **non-verbalization** (Phase 5.1 reframing).

## 1.6 — Platt-scaling protocol (from `analysis_supplement.py:82-111`)
- Calibrators = `CalibratedClassifierCV(model, method="sigmoid", cv="prefit")`, **fit on a 5,000-row sample of the BRFSS *training* split** (seed 42), **not** the 75 survey points.
- **FLAG:** the prompt assumed possible in-sample-on-75 fitting; the file shows otherwise. So the real caveat is **prevalence mismatch** (calibrated at 15.8% BRFSS-train prevalence, applied at 6.7% survey prevalence) — NOT overfitting 5 positives. §6.5 wording must reflect the actual protocol.

## Unchanged anchors (already verified earlier, carried forward)
- Ablation +0.073 combined (0.7188→0.7919); median +0.0504; oracle−median +0.0227 — `verified_paper_numbers.csv`.
- Covariate-shift: 0.719→0.595 (Age≤39,BMI<27,n=3793) — `fix1_demographic_matched_brfss.csv`.
- Survey AUCs: Base 0.524 / Median 0.696 / Pers-Llama 0.801 / Pers-GPT 0.839 / Oracle 0.781 — `median_arm_comparison.csv`, `two_model_downstream.json`.
- AUPRC unified CIs (seed42,n2000): Base 0.264[0.027,0.680] / Median 0.326[0.030,0.738] / Pers-Llama 0.250[0.056,0.673] / Pers-GPT 0.389[0.068,0.781] / Oracle 0.189[0.057,0.530] — `outputs/auprc_ci_unified.json`.
- Median-vs-Pers permutation p=0.278 (Llama), 0.073 (GPT); pers−baseline label-perm p=0.041 — `median_arm_permutation.json`, `verified_permutation_tests.json`.
- McNemar χ²=0, p=1.0 both — `outputs/mcnemar_personalized_vs_baseline.txt`.
- BMI LOO: Pers-GPT 0.839→0.827, Pers-Llama 0.801→0.789 — `phase345_results.json`.
