# PAPER_CHANGES.md — paste-ready manuscript fixes

All numbers below trace to a script in this repo that was actually run, or an output file
that was actually read. Seed 42 throughout. Bootstrap n=2,000 (paired); permutations 10,000.
Sources cited per item. **The LaTeX lives elsewhere; apply these edits there.**

---

## 1. EXECUTIVE SUMMARY

- Added a second, stronger extractor (**GPT-4o**) on the **identical** 75 records, identical
  prompt, identical `JSON_START/JSON_END` regex parsing, identical training-median fallback —
  only the model changed (`gpt4_extraction.py`).
- **Decisive answer to the Phase-1 question:** the extraction failure profile is **partly a
  weak-model artifact, not fundamental.** GPT-4o recovers signal Llama-3-8B could not:
  MentHlth Pearson r **0.00→0.28**, PhysHlth **0.00→0.18**, DiffWalk recall **0.00→0.33**,
  HighChol F1 **0.33→0.67**, CholCheck F1 **0.58→0.73**. Parse success **73/75→75/75**.
- What stays broken in **both** models: truly rare conditions (Stroke base-rate 2, Heart
  Disease 1 — statistically untestable at N=75) and **socioeconomic** items (Income r≈0.03,
  Education r≈0.05) — predictive but not verbalized → plausibly fundamental.
- GPT-4o downstream: Personalized AUC **0.839** [0.617, 0.977], AUPRC **0.389** — highest on
  **both** AUC and AUPRC (Llama-3's AUPRC had reversed). Still N=5 positives → underpowered.
- SHAP-guidance: arm labels **unrecoverable**; the "deterministic SHAP→question map" **does
  not exist** (questions are LLM free-generated). Retitle + demote required.
- All n-values verified (202,944 / 50,736 / 253,680 / 7,995 pos). BMI=10 leave-one-out:
  conclusions **robust**. Live "closed loop" was **not** run — it is **simulated single-pass**.

**One-line answer:** *The negative extraction result is largely model-dependent — a frontier
model materially closes it for numeric and common-binary features; only rare-event and
socioeconomic features remain unrecovered, and the rare ones are untestable at this N.*

---

## 2. TWO-MODEL EXTRACTION BENCHMARK
Source: `gpt4_extraction.py`, `benchmark_two_model.py` →
`reviewer_response_outputs/two_model_extraction_benchmark.csv`, `two_model_downstream.json`

**Parse success:** Llama-3-8B 73/75 (97.3%) · GPT-4o **75/75 (100%)**.

### Per-feature (paired ground truth, N=75)
| Feature | base rate | Llama-3 | GPT-4o | verdict |
|---|---|---|---|---|
| HighChol | 13 | F1 0.33 (rec 0.23) | **F1 0.67 (rec 0.54)** | model-dependent ↑ |
| CholCheck | 45 | F1 0.58 (rec 0.47) | **F1 0.73 (rec 0.67)** | model-dependent ↑ |
| AnyHealthcare | 45 | F1 0.76 (rec 1.00) | F1 0.76 (rec 1.00) | both majority-positive |
| Stroke | 2 | F1 0.00 | F1 0.00 | untestable (base<5) |
| HeartDiseaseorAttack | 1 | F1 0.00 | F1 0.00 | untestable (base<5) |
| DiffWalk | 3 | F1 0.00 (rec 0.00) | **F1 0.50 (rec 0.33)** | model-dependent ↑ (small n) |
| NoDocbcCost | 16 | rec 0.00 | rec 0.06 | both fail (sensitive) |
| MentHlth | 61 | r +0.00, MAE 8.23 | **r +0.28, MAE 7.99** | model-dependent ↑ |
| PhysHlth | 58 | r +0.00, MAE 6.61 | **r +0.18, MAE 6.48** | model-dependent ↑ |
| Education | 75 | r −0.15, MAE 0.87 | r +0.05, MAE 0.71 | both weak (SES) |
| Income | 75 | r +0.14, MAE 2.91 | r +0.03, MAE 2.79 | both weak (SES) |

### Aggregate diagnostics (vector distance, normalized Tier-2 space)
| | LLM→median | LLM→GT | GT→median | % closer to GT than median |
|---|---|---|---|---|
| Llama-3 | 0.825 | 1.256 | 1.272 | **50.7%** (coin-flip) |
| GPT-4o | 0.748 | 1.155 | 1.272 | **69.3%** (real signal) |

→ Llama-3 extraction is, in aggregate, no closer to truth than the population median; **GPT-4o
is closer for ~69% of participants** — a qualitative change in the aggregate finding.

### Four/five-condition downstream (survey N=75, seed 42, paired bootstrap)
| Condition | AUC [95% CI] | AUPRC | Recall (Youden) |
|---|---|---|---|
| Baseline (Tier-1) | 0.524 [0.253, 0.871] | 0.264 | 1/5 |
| Median-imputed | 0.696 [0.341, 0.958] | 0.326 | 3/5 |
| Personalized — Llama-3 | 0.801 [0.561, 0.959] | 0.250 | 4/5 |
| **Personalized — GPT-4o** | **0.839 [0.617, 0.977]** | **0.389** | 4/5 |
| Oracle (ground truth) | 0.781 [0.590, 0.944] | 0.189 | 4/5 |

Exchangeability permutation (two-tailed): GPT-4o−median ΔAUC=+0.143, **p=0.073**;
GPT-4o−baseline ΔAUC=+0.314, p=0.130; Llama-3−median p=0.278.
**Interpretation:** GPT-4o is the only condition that leads on **both** AUC and AUPRC (Llama-3's
AUPRC reversed below baseline). The median-control gap nearly reaches significance (p=0.073 vs
Llama-3's 0.278). Still underpowered (5 positives); Personalized>Oracle remains a small-sample
artifact (extraction cannot exceed ground truth).

---

## 3. SHAP-GUIDANCE RESOLUTION
Source: Phase-0/2 search; `real.py` lines 171–236; `reviewer_response_outputs/task1_arm_comparison_audit.json`

- **Arm labels (LLM vs RANDOM): UNRECOVERABLE.** Not a git repo (no history/stashes); checked
  every CSV, `Clean Diabetes Survey.xlsx` (91×29 — columns: participant_id, label, timestamp,
  21 BRFSS features, Q1–Q5; **no arm column**), and the raw xlsx strings (only "arm" substrings
  in free text). The deployed Streamlit app is **not in the repo**.
- **The "deterministic SHAP→Tier-2 question map" does not exist.** In `real.py` the questions
  are **LLM free-generated**: *"Generate 5–10 personalized follow-up questions … focus on the
  features with the biggest SHAP impact."* There is no fixed rule mapping ranked drivers to
  specific Tier-2 topics. SHAP enters only as ranked context in the generation prompt.
- **Survey results pool all participants** (the analysis CSV has no arm split; 75 records used).
- **Action:** retitle to remove the validated-mechanism claim, e.g.
  **"LLM Extraction of Clinical Features from Free Text: A Paired-Ground-Truth Benchmark for
  Diabetes Risk Screening."** Demote "SHAP-guided" to a described, untested design element
  everywhere (Title, Abstract, §1.3–1.4, §3.3, §5.2). Keep the §3 `[TO VERIFY]` arm note → replace
  with an explicit statement that arm assignment was not preserved and the contrast is untestable.

---

## 4. VERIFIED-NUMBERS LEDGER
Source: `verify_phase345.py`, `verify_paper_numbers.py`, `benchmark_two_model.py`,
`reviewer_response_outputs/verified_paper_numbers.csv`

| Claim | Status | Value (source) |
|---|---|---|
| Train n = 202,944 | **PASS** | verify_phase345.py |
| Holdout N = 50,736 (7,995 pos) | **PASS** | verify_phase345.py |
| Total = 253,680 | **PASS** | verify_phase345.py |
| BRFSS Baseline AUC 0.719 [0.713,0.725] | **PASS** | verified_paper_numbers.csv |
| BRFSS Median 0.7692 [0.7641,0.7745] | **CORRECTION** of CI | paper had [0.7640,0.7740] → use [0.7641,0.7745] |
| BRFSS Oracle 0.792 [0.787,0.797] | **PASS** | verified_paper_numbers.csv |
| Combined ΔAUC +0.073; median +0.050; oracle−median +0.023 | **PASS** (+0.0504/+0.0227) | verify_paper_numbers.py |
| Survey AUCs 0.524/0.696/0.801/0.781 | **PASS** | benchmark_two_model.py |
| Survey CIs (paired) | **CORRECTION** | Median [0.341,0.958], Pers [0.561,0.959], Oracle [0.590,0.944] (paper's unpaired set differs) |
| Vector dist 0.825/1.256/1.272/50.7% | **PASS** | benchmark_two_model.py (Llama recomputed) |
| Permutation pers−median p=0.278 | **PASS but MISLABELED** | it is an exchangeability/swap test, NOT "label-permutation" |
| Permutation pers−baseline p=0.041 | **PASS** (label-perm); swap-perm = 0.183 | analysis_supplement.py |
| Cohort pos-vs-neg BMI p=0.87 / Age p=0.18 | **PASS** (0.873 / 0.179) | verify_phase345.py |
| Per-positive risk P1–P5 | **PASS** (see §re-run; note BMI values 26/22/10/24/30) | benchmark_two_model.py |

**Markers resolved** (from the earlier reconciliation, still valid): BRFSS dataset = Kaggle
Teboul *Diabetes Health Indicators* (`diabetes_012_health_indicators_BRFSS2015.csv`); Llama 3
variant = `llama3:8b-instruct` (8.03B, Q4_0); Xie 2019 = PCD 16:E130, DOI 10.5888/pcd16.190109;
Tennessee study = Muhammad, Sani & Ahmed **2025**, *J Prim Care Community Health* 16:21501319251400546.
**Unresolvable from repo:** affiliations, IRB, authorship (human actions).

---

## 5. BMI = 10 LEAVE-ONE-OUT SENSITIVITY
Source: `verify_phase345.py` → `phase345_results.json`. Dropped participant: `49439a20…` (BMI 10, positive).

| Condition | Full N=75 | Drop BMI=10 (N=74) | Δ |
|---|---|---|---|
| Baseline | 0.524 | 0.459 | −0.065 |
| Median | 0.696 | 0.652 | −0.044 |
| Pers-Llama3 | 0.801 | 0.789 | −0.012 |
| Pers-GPT4o | 0.839 | 0.827 | −0.012 |
| Oracle | 0.781 | 0.743 | −0.038 |

**Conclusion:** rank ordering preserved; extraction conditions move <0.013; the personalized-vs-
baseline gap **widens** when the bad point is removed. Recommend **primary analysis = full N=75**
with this LOO reported as a robustness check (conclusions do not depend on the anomaly).

---

## 6. COHORT–TASK MISMATCH (supporting stats)
Source: `verify_phase345.py`

- Oracle model leans on **BMI (0.174) + Age (0.129) = 30.3%** of total importance (next: GenHlth 0.101, Income 0.086).
- Positives vs negatives **do not differ**: BMI 22.3 vs 23.5 (Mann–Whitney **p=0.873**); Age band 5.6 vs 3.0 (**p=0.179**).
- Cohort vs BRFSS training: BMI **23.4 vs 28.4**; Age band **3.2 vs 8.0** (≈25–29 vs ≈50–54).
→ The two features the model relies on most are the two on which the cohort is both atypical
(younger/leaner) and non-discriminative — a near-adversarial test set. State as a first-order
validity threat, deeper than "convenience sample."

---

## 7. REPRODUCIBILITY STATUS
Source: `requirements.txt`, `reviewer_response_outputs/` exports

| Checklist box | New status |
|---|---|
| Code released | ✅ (all scripts in repo) |
| Exact LLM prompt | ✅ (Appendix C; identical across both models) |
| Extracted-feature outputs (BOTH models) | ✅ `survey_comparison_results.csv` (Llama), `gpt-4o_survey_comparison_results.csv`, `*_extracted_raw.json` |
| Per-participant probabilities (all 75, all conditions) | ✅ `reviewer_response_outputs/per_participant_probabilities_ALL75.csv` |
| Environment pinned | ✅ `requirements.txt` (Python 3.13.4; sklearn 1.7.0, etc.) |
| Seeds | ✅ (42 everywhere) |
| Data access | ✅ (BRFSS Kaggle; release bundle below) |
| Ethics/consent | ⚠ app source not in repo — see §8 |

**Data release bundle:** `reviewer_response_outputs/release_bundle_structured_extracted.csv`
(structured + GT + both extractors' outputs) with `release_bundle_SCHEMA.json`. **Raw free text
(q1–q5) WITHHELD by default** due to re-identification risk in health narratives; release on
request after a re-id review.

---

## 8. CONSISTENCY CORRECTIONS
- **Driver scripts:** not a single script. Numbers come from: `fair_comparison.py` (Llama
  pipeline), `gpt4_extraction.py` (GPT-4o), `verify_paper_numbers.py` (Tables 7/8/12 CIs),
  `analysis_supplement.py` (ablation, calibration, label-perm), `benchmark_two_model.py`,
  `verify_phase345.py`. Replace "single driver script `fair_comparison.py`" with this list.
- **n consistency:** 202,944 / 50,736 / 253,680 confirmed. **Check Figure 1's embedded label** —
  it should read the 80% training split (202,944), not the 253,680 total, for the "Training Phase."
- **"Closed loop" wording:** the analyzed pipeline reads pre-collected q1–q5 from the survey CSV
  and extracts in one pass (`fair_comparison.py`); `real.py` generates questions but there is **no
  live ask→answer→re-rank loop** in the executed code. Use **"simulated single-pass"**, not "live
  closed loop."
- **Consent/anonymization:** the Streamlit app (consent screen + Sheets write logic) is **not in
  this repo**, so §4.4 text **cannot be verified from code here.** Either add the app source or mark
  §4.4 as author-attested. (`Clean Diabetes Survey.xlsx` confirms stored fields = participant_id
  UUID, label, timestamp, 21 features, Q1–Q5 — no name/email/IP/Prolific-ID present.)

---

## 9. FIGURES CHANGED / ADDED
- **Fig 5 (ROC):** removed the `ΔAUC = +0.277` annotation in `generate_figures.py` (line 159) —
  the paper's own argument is that this number is inflated noise. Re-run `generate_figures.py` to
  regenerate `fig1_roc_curves.{png,pdf}`; ensure the legend carries AUC + 95% CI (Table 8). Also
  fix the caption text (lines 600–602) that still says "a gain of 0.277."
- **NEW Fig 15:** `figures/fig15_two_model_extraction.{png,pdf}` — Llama-3 vs GPT-4o per-feature
  (binary F1; numeric Pearson r).
- **NEW 2×2 table:** `reviewer_response_outputs/table_2x2_predictive_extractable.csv`:
  - **Predictive & extractable (route via free text):** HighChol, CholCheck, MentHlth (GPT-4o).
  - **Predictive & NOT extractable (collect structurally):** Income (largest ΔAUC +0.008, yet r≈0.03), Education, PhysHlth.
  - Rare/untestable (base<5): Stroke, HeartDisease, DiffWalk.
- Regenerate any figure that quoted Llama-only extraction numbers to add the GPT-4o column.

---

## 10. EXACT MANUSCRIPT EDITS

**Abstract (rewrite, structured; lead with contribution + powered +0.073; +0.106/+0.143 only as inflated upper bound):**
> We benchmark LLM extraction of BRFSS-encoded Tier-2 clinical features from free-text answers
> against the same participants' structured self-report (N=75; paired ground truth), using **two
> extractors under an identical prompt and parser** (Llama-3-8B and GPT-4o). Extraction quality is
> strongly **model-dependent**: GPT-4o lifts numeric symptom-day correlation from r≈0 to r=0.28
> (mental) / 0.18 (physical), doubles high-cholesterol F1 (0.33→0.67), and is closer to ground
> truth than the population median for 69% of participants (vs 51% for Llama-3). Residual failures
> concentrate in rare conditions (untestable at this N) and socioeconomic items that participants
> do not verbalize (income: the single most predictive Tier-2 feature, yet r≈0.03). A powered
> BRFSS ablation (N=50,736) bounds the true combined Tier-2 benefit at **ΔAUC=+0.073**; the
> survey-side personalized gains (Llama-3 +0.277, GPT-4o +0.314 over a near-chance baseline) are
> **inflated, underpowered** estimates (5 positives). We make no claim that extracted features beat
> ground truth. Contribution: the paired-ground-truth, **two-model** extraction benchmark and the
> design map of which features to elicit from text vs collect structurally.

**§1.4 Contribution:** change "one local model" framing; state the contribution is now a
**cross-model** benchmark showing the negative is model-dependent, not intrinsic.

**§6.1 Extraction benchmark:** replace single-model claims. Specifically the sentence
"degenerate for numeric symptom counts (Pearson r ≈ 0)" → "**degenerate for Llama-3-8B but
partially recovered by GPT-4o (MentHlth r=0.28, PhysHlth r=0.18), i.e., a model-capability
effect rather than a fundamental limit of free-text extraction.**" Add the §2 two-model table.

**§6.2 (patient-specific info):** add GPT-4o row — 69.3% closer-than-median (vs 51%), median-
control p=0.073. Keep the "exchangeability permutation" label fix (NOT "label-permutation").

**§6.3 (powered ablation):** unchanged numbers (PASS); keep +0.073 as the headline effect size.

**§6.4 (survey case study):** add GPT-4o (AUC 0.839, AUPRC 0.389 — leads on both metrics, unlike
Llama-3 whose AUPRC reversed). Keep "underpowered, illustrative" framing; report exchangeability
p-values for both extractors.

**§6.5 / Table 8 / Table 7 CIs:** apply the CI corrections in §4 (paired bootstrap).

**§7 Discussion:** rewrite the "single local model" limitation into a **finding**: the
negative result is largely a weak-model artifact; the durable negatives are (a) untestable rare
events and (b) non-verbalized socioeconomic variables. Add the 2×2 design guidance.

**§8 Limitations:** keep N=5 underpowering, cohort–task mismatch (§6 stats), no live loop
(simulated single-pass), no IRB. Remove "single model" as a limitation (now addressed).

**§9 Conclusion + Title:** retitle (remove validated "SHAP-guided"); state two-model benchmark.

**Figure captions:** Fig 5 remove "+0.277"; add Fig 15 + 2×2 table captions.

---

## 11. REMAINING HUMAN ACTIONS / NOT COMPLETED
- **Rotate the OpenAI API key now** — it was pasted into chat and is compromised. (Phase-1 ran with it.)
- **IRB / ethics:** retrospective exemption or venue choice — human decision, not code.
- **Authorship (Gruev):** ICMJE-criteria decision — human.
- **Consent §4.4 verification:** Streamlit app source not in repo — add it or mark author-attested.
- **Citations needing support** (web pass): AFA/active-feature-acquisition prior work; PROMIS/CAT
  comparison; clinical-LLM-extraction baselines. Do NOT invent — flag for a web-enabled pass.
- **Anthropic / llama3:70b** extractor paths are built into `gpt4_extraction.py` but not run
  (no `ANTHROPIC_API_KEY`; 70B not pulled). To add a third model:
  `EXTRACTOR=anthropic MODEL=claude-... python3 gpt4_extraction.py` then re-run `benchmark_two_model.py`.
- **Figure regeneration:** `generate_figures.py` edited (Fig 5 annotation removed) but not re-run
  here (it re-runs the full Llama pipeline / needs Ollama). Re-run it to refresh the PDF.
