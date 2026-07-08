# VERIFICATION.md — Phase 10 self-consistency audit (2026-06-30)

Build: tectonic, **36 pp, 0 errors, 0 undefined `\ref`, 0 `??`**, figures 1–12 sequential.
Source of truth for numbers: `outputs/numbers_lockfile.md` ← `outputs/phase1_numbers.json` (recomputed from data).

## 10.1 — Key-number consistency (value · source file · matches across abstract/body/tables/captions/conclusion)

| Number | Value | Source file | Consistent? |
|---|---|---|---|
| HighChol F1 (temp 0.2) | 0.33→0.67 | `two_model_extraction_benchmark.csv` | ✅ abstract, Tab 5, §6.1.1, §7, §9 |
| HighChol F1 (temp 0) | 0.73 | `gpt4o_stability.json` | ✅ §6.1.1 (labelled temp 0) |
| MentHlth r / p (GPT-4o) | 0.28 / 0.015 (sig) | `gpt-4o_survey_comparison_results.csv` → `phase1_numbers.json` | ✅ abstract, Tab 5, §6.1.1, §7, §9 |
| PhysHlth r / p (GPT-4o) | 0.18 / 0.12 (n.s.) | same | ✅ abstract, Tab 5, §6.1.1, §7, §9 |
| Win-rate GPT-4o | 52/75, p=0.0011 | `two_model_downstream.json` + binomtest | ✅ abstract, Tab 5 footer, §6.1.1 |
| Win-rate Llama-3 | 38/75, p=1.0 | `vector_distance_results.csv` + binomtest | ✅ abstract, Tab 5 footer, §6.1.1 |
| Keyword baseline F1 | 0.14/0.16/0.09/0 | `phase1_numbers.json` | ✅ Tab 5 col, §6.1.1, §8 |
| Coverage (income/edu/cost/stroke) | 2/2/2/0 of 75 | `phase1_numbers.json` | ✅ abstract, §6.1 Takeaway, §8 |
| Ablation combined ΔAUC | +0.073 (0.719→0.792) | `verified_paper_numbers.csv` | ✅ abstract, §6.3, §7, §9 |
| Oracle−median bound | +0.085 (survey) / +0.073 (BRFSS) | `median_arm_comparison.csv`, `verified_paper_numbers.csv` | ✅ abstract, §6.2 |
| any-vector vs patient-specific split | +0.050 / +0.023 of +0.073 | `verified_paper_numbers.csv` | ✅ §6.3 |
| Covariate shift | 0.719→0.595 (n=3,793) | `fix1_demographic_matched_brfss.csv` | ✅ §6.3 + Fig 7 |
| Survey AUCs (5 arms) | .524/.696/.801/.839/.781 | `median_arm_comparison.csv`, `two_model_downstream.json` | ✅ Tab 6 |
| AUPRC CIs (unified, seed42 n2000) | .264/.326/.250/.389/.189 | `outputs/auprc_ci_unified.json` | ✅ Tab 6, footnote, §5.8 |
| Median−Pers / GPT−Median perm p | 0.278 / 0.073 | `median_arm_permutation.json`, `two_model_downstream.json` | ✅ Tab 6, §6.2 |
| McNemar | χ²=0, p=1.0 | `outputs/mcnemar_personalized_vs_baseline.txt` | ✅ §6.4 |
| BMI LOO | .839→.827, .801→.789 | `phase345_results.json` | ✅ §8 |

## 10.2 — Figures/tables
- ☑ No figure or table contains a baked-in figure NUMBER or a "Figure N:" descriptive caption (raster crops replaced by caption-free matplotlib versions; fig04 spot-checked).
- ☑ Floats sequentially numbered (figures 1–12) and referenced by `\label`/`\ref`.
- ☑ No duplicate captions; the previously duplicated Llama-extraction caption is gone.
- ⚠ **FAIL (flagged, cosmetic):** fig02/fig04/fig09/fig11 PNG legends still read "Personalised" (old pre-fix images swapped in after the SHAP regen hung). Scripts fixed; one re-run resolves. Body text 100% "Personalized".

## 10.3 — Abstract vs body (no contradiction)
- ☑ Accuracy-lead removed (no "84% accuracy").
- ☑ +0.073 bounds +0.085 (not +0.106).
- ☑ Physical-health stated not significant; mental significant.
- ☑ Model-dependent gradient consistent (Llama p=0.278 / GPT-4o p=0.073; neither claimed as demonstrated gain).

## 10.4 — API keys
- ☑ No API key anywhere in the repo (grepped repo + `outputs/`); all extractor scripts read `OPENAI_API_KEY` from the environment only. (Human action still required: rotate the key pasted in chat earlier.)

## 10.5 — Old strings removed (grep = 0)
- ☑ "84\% accuracy" (abstract) · ☑ "Tennessee BRFSS study" · ☑ "Personalised" (main.tex body) · ☑ "+0.106" used as the bounded quantity · ☑ "model architecture alone" · ☑ "reinforcing rather than contradicting" · ☑ "0.73" attributed to HighChol F1 *without* a temperature label.

## Overall
All number/consistency/key checks **PASS**. Two items are **flagged, not failed-silently**:
1. **Figure-legend spelling** (fig02/04/09/11) — cosmetic, one re-run fixes (scripts corrected).
2. **Phase 6 structural moves** (PR/reliability→appendix; further dedup/compression) — deferred to protect the clean build under credit constraints; pure prose moves, no numbers affected.
Plus the Phase 9 human-only checklist (IRB, authorship, DOI, key rotation, marker-187 citation).
