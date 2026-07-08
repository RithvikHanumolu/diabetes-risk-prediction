# CHANGES.md — 4 pre-submission fixes (2026-07-01)

Source: `manuscript_build/main.tex`. Build: tectonic, **clean, 37 pp, 0 errors, 0 undefined `\ref`, 0 `??`**, figures auto-number 1–12. All numbers recomputed from data (no hand-edits); new artifacts in `outputs/`. No API key read from source (Fix 1/4 are sklearn-only; no GPT-4o re-invocation).

**None of the six settled-framing constraints were reversed** (verified by grep): extraction benchmark is still the primary contribution; "personalized beats oracle" stays withdrawn (4×); permutation p=0.041 stays "directionally suggestive only"; Platt AUC-invariance stays automatic/uninformative; synthetic attempt stays a negative-result lesson with no positive numbers; the +0.073 ablation and the covariate-shift drop stay distinct.

---

## FIX 1 — Profile-only extraction baseline (NEW computation; highest priority)
**Script:** `profile_only_baseline.py` → `outputs/profile_only_baseline.{json,csv}`. Per-feature Tier-1→Tier-2 predictor (StandardScaler + LogisticRegression[balanced] for binary, Ridge for numeric), trained on the BRFSS 80/20 train split (seed 42), applied to the 75 survey Tier-1 profiles with **no free text / no SHAP / no baseline-risk input**, scored against the same ground truth with the same metrics (hard `predict()` for binary → apples-to-apples with the LLM's hard integer outputs).

**Verdict — the data deflated one headline claim; reported at face value:**
| Feature | Profile-only | GPT-4o | Δ(LLM−profile) | Verdict |
|---|---|---|---|---|
| CholCheck | F1 0.36 | 0.73 | **+0.38** | text reads |
| AnyHealthcare | F1 0.16 | 0.76 | **+0.60** | text reads |
| DiffWalk | F1 0.18 | 0.50 | **+0.32** | text reads |
| HighChol | F1 0.53 | 0.67 | **+0.14** | text reads (but >½ profile-recoverable) |
| **MentHlth** | r 0.25 | 0.28 | **+0.03** | **~profile (not reading)** |
| **PhysHlth** | r **0.44** | 0.18 | **−0.26** | **profile BEATS LLM** |
| Income / Education | r ~0 | ~0 | ~0 | unrecoverable by all |

**Consequence (the numeric-count "recovery" does not survive):** GPT-4o's apparent recovery of numeric symptom counts is **profile-based inference, not text reading**. Claim **withdrawn** everywhere it appeared:
- **Table 5:** added a **Profile-only** column (between Keyword and Llama-3) for all 11 features + footnote defining it; PhysHlth profile-only (0.44) bolded.
- **§6.1.1:** new paragraph "Does the extraction read the text, or infer from the intake profile?" with the per-feature verdict and explicit withdrawal.
- **Figure 3 caption** (`fig:twomodel`): softened ("apparent numeric-count recovery does not exceed a profile-only baseline").
- **Abstract:** rewrote the Results numeric sentence → profile-only deflation; genuine reading confined to verbalized binaries.
- **§7:** "usable finding" numeric sentence rewritten (profile matches/beats LLM); "central tension" + routing note updated.
- **Table 13 (routing):** re-sorted by *beats-profile-only* criterion — **MentHlth & PhysHlth moved out of "reads from free text"**; **DiffWalk moved in**; caption redefines "extractable" and notes the importance axis is by ΔAUC point-estimate, not significance.
- **§8 Limitation:** upgraded from "future work" to **addressed**, with the verdict.
- **Conclusion:** numeric-count claim removed; genuine-reading list stated.

## FIX 2 — Survey↔BRFSS "consistency" corrected (crossed contrasts)
The abstract and §6.2 paired survey **oracle-over-median (+0.085)** with BRFSS **oracle-over-baseline (+0.073)** — different contrasts. Corrected to **matched** contrasts (BRFSS oracle-over-median = **+0.023**, Table 9):
| Contrast | Survey | BRFSS | Ratio |
|---|---|---|---|
| any-vector (median−baseline) | +0.172 | +0.050 | 3.4× |
| oracle−median | +0.085 | +0.023 | 3.7× |
| combined (oracle−baseline) | +0.257 | +0.073 | 3.5× |
- **Abstract** + **§6.2** rewritten: the survey **uniformly inflates every contrast ≈3.5×** — a cleaner statement of the paper's own broken-baseline thesis. Old "+0.085 consistent with +0.073" sentence removed (grep = 0).

## FIX 3 — Figure 4 CIs now match Table 6 (single source of truth)
- **Script:** `regen_fig4_canonical.py` regenerates `manuscript_build/fig_median_arm_comparison.{png,pdf}` **reading the canonical CIs from `reviewer_response_outputs/two_model_downstream.json`** (the same artifact behind Table 6), instead of an independent bootstrap. Four canonical arms; ROC from `per_participant_probabilities_ALL75.csv`.
- Old→new CIs: Median [0.342,0.962]→**[0.341,0.958]**, Personalized [0.580,0.956]→**[0.561,0.959]**, Oracle [0.594,0.945]→**[0.590,0.944]**, Baseline unchanged. Figure and Table 6 now identical to printed precision. The figure **reads** the artifact, so the drift cannot recur.

## FIX 4 — Structured data-quality at true scale
- **Script:** `data_quality_audit.py` → `outputs/data_quality_audit.{json,csv}`. Audited all 21 encoded fields for out-of-range values.
- **Result (reported at face value):** implausible values appear in **exactly one field — BMI (5/75 = 6.7%: 10, 10, 10, 11, 12)**; **every other field, including free-numeric MentHlth/PhysHlth, is in-range.** *(Deviates from the brief's assumption that numeric targets were corrupted — they are not; reported honestly.)*
- **§4:** surfaced the 6.7% implausible-BMI rate prominently as a systemic intake-validation failure; noted ground truth cannot be assumed error-free.
- **§8:** expanded the self-report limitation; **sensitivity analysis** — excluding the 5 flagged participants *raises* GPT-4o numeric r (MentHlth 0.28→0.36, PhysHlth 0.18→0.24), i.e. they attenuate rather than inflate; the BMI=10 leave-one-out is retained.

## Additional consistency fixes
- **Table 13 caption:** importance split stated as ΔAUC point-estimate magnitude, not significance (Education/PhysHlth n.s.). ✓
- **Covariate-shift over-claim (§6.3):** "confirming baseline reflects cohort composition" → "accounts for **most** of the gap (0.124 of 0.195), ~0.071 residual to small-sample noise/unmodeled shift." ✓
- **McNemar (§6.4):** "non-significant" → "**uninformative** at 5 positives (cannot detect a difference of any size)." ✓
- **30.3% BMI+Age:** re-sourced — it is **impurity importance in the Tier-1 baseline $f_B$** (BMI 0.174 + Age 0.129; `phase345_results.json`), not fA SHAP; text corrected. ✓
- **Abstract power claim:** "58–75 cases per feature" qualified (rare conditions with 1–3 positives untestable). ✓
- **Keyword recall 0.08:** dropped from abstract (Table 5 reports F1); abstract now cites keyword F1 ≤ 0.16. ✓
- **§3 "welfare or optimization claims" → "optimality claims."** ✓

## Deferred / flagged (unchanged from prior pass)
- **Figure legends** fig02/04/09/11 still read "Personalised" (old caption-free PNGs; baked-caption defect already fixed). Scripts corrected; one full re-run of `generate_figures.py`+`remaining_fixes.py` (SHAP step is slow, ~15 min) fixes spelling. Body text 100% "Personalized".
- Optional length trims (abstract −30%, single-source the "underpowered" repeats, merge Table 4 into 5) not done to protect the clean build.
- **Human gates:** rotate the OpenAI key (compromised in chat); IRB/exemption; ICMJE authorship; DOI/OSF/Zenodo deposit; marker-187 adaptive-interview citation.

## Deliverables
`manuscript_build/main.{tex,pdf}` · `diabetes_pilot_REVISED_20260701.{zip,pdf}` (Downloads + repo) · `outputs/profile_only_baseline.*`, `outputs/data_quality_audit.*` · scripts `profile_only_baseline.py`, `data_quality_audit.py`, `regen_fig4_canonical.py`.

---

# ADDENDUM — 2026-07-01 (b): stale-figure regeneration + AnyHealthcare reclassification

Recompiles clean: **39 pp, 0 errors, 0 undefined `\ref`, 0 `??`**, figures 1–12. **No computed number, no withdrawn claim, no settled framing altered** — Item 1 is cosmetic (spelling), Item 2 is reclassification/wording consistent with numbers already in Table 5.

## Item 1 — Stale figures regenerated (root cause: SHAP hang)
- **Root cause confirmed:** the figure code already said "Personalized"; the PNGs were stale pre-fix renders. `generate_figures.py` computed SHAP *up front* (before fig8/fig10), so the ~15-min SHAP hang blocked every figure after it — that's why the last render never wrote.
- **Fix applied to `generate_figures.py`:** (a) `SKIP_SHAP` env flag to render all non-SHAP figures without touching SHAP; (b) **SHAP cache** (`outputs/shap_cache.pkl`) so the ~15-min compute happens at most once; (c) `check_additivity=False` on the SHAP call — this removed the slow per-row verification pass that caused the hang, **without changing any SHAP value** (fig04 values identical: BMI 0.082, HighChol 0.052, …, verified visually).
- **Regenerated (fresh Jul 1 timestamps, verified):** fig02 (extraction), fig03 (impurity), fig04 (SHAP), fig05 (ROC), fig06 (PR), fig09 (confusion), fig11 (calibration) via `generate_figures.py`; fig_median_arm_recall (detection) via new `regen_recall_fig.py` (its x-axis still read "Personalised" — script line 279 was already fixed, PNG was stale; regenerated from `median_arm_comparison.csv`, values 1/3/4/4 unchanged); fig_median_arm_comparison already fresh from `regen_fig4_canonical.py`.
- **Every figure scanned** (not just the reported four). **Visually confirmed "Personalized":** fig04 (SHAP legend), fig09 (confusion panel titles), fig_median_arm_recall (x-axis). **Confirmed no arm labels / already-American:** fig15 (two-model — feature/model names only), fig01 (pipeline — "Personalized"), fig16 (covariate — Baseline/Oracle only). Scripts grep clean (`generate_figures.py`, `remaining_fixes.py`, `benchmark_two_model.py` = 0 British spellings; `median_arm_comparison.py` British forms are variable names/console prints, not figure text).
- **✔ ZERO "Personalised" remaining anywhere:** 0 in `main.tex`, 0 in any figure (all 12 verified). Fresh PNG timestamps confirm the render happened this time (9 figures Jul 1; the 3 unchanged — fig01/fig15/fig16 — never carried the British form).

## Item 2 — AnyHealthcare reclassified out of "genuine reading" (text only)
Beating the profile-only control is necessary but **not sufficient**: the feature must also not be a base-rate default. AnyHealthcare fails that check (the LLM predicts "coverage" for 74/75 → recall 1.00, precision 0.61; the balanced profile-only predictor defaults the opposite way, recall 0.09 on a ~95%-positive base rate), so the +0.60 gap contrasts two opposite degenerate defaults, not reading. Reclassified everywhere:
- **Abstract:** genuine-reading list → **high cholesterol + cholesterol-check only**; AnyHealthcare named as majority-class artifact.
- **§6.1.1:** rewrote the verdict — added the necessary-but-not-sufficient rule and the note that the profile-only column itself can post degenerate base-rate F1 (AnyHealthcare, NoDocbcCost); CholCheck retained (TP 21/FP 6, discriminates); DiffWalk flagged fragile (1 of 3 positives).
- **Table 13 (routing):** AnyHealthcare moved to "not genuinely read (majority-class default)"; DiffWalk moved out with "(fragile, n_pos=3)".
- **§8 Limitation + Conclusion:** updated to the two clean reads; "coverage extraction" explicitly withdrawn.
- **Consistency check:** §6.1 already framed AnyHealthcare F1=0.76 as a majority-positive artifact (recall 1.00, 29 FP) — §6.1.1 now agrees; no contradiction.

**Confirmations:** (1) zero "Personalised" anywhere; (2) AnyHealthcare no longer listed as genuine reading; (3) **HighChol and CholCheck are the only clean free-text-read binary features**; (4) no computed value or settled-framing decision altered (SHAP values identical; recall/F1 values unchanged).

## Deliverables (this round)
`diabetes_pilot_REVISED_20260701b.{zip,pdf}` (Downloads + repo, 39 pp) · scripts `regen_recall_fig.py` + `generate_figures.py` (SHAP cache/skip) · `outputs/shap_cache.pkl`.
