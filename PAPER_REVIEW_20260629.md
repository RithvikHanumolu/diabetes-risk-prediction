# PAPER REVIEW & RESEARCH-INTEGRITY AUDIT — 2026-06-29
**Manuscript:** `manuscript_build/main.tex` (91,416 bytes, mtime 2026-06-26 12:46 — newest, most complete; compiled `main.pdf` 2026-06-26 13:19, ~34 pp.)
**Title:** *LLM Extraction of Clinical Features from Free Text: A Paired-Ground-Truth Feasibility Pilot for Diabetes Risk Screening*
**Calibration venue band:** JMIR Formative Research / PLOS ONE / JEI–JSR–NHSJS / ISEF. **Mode:** READ-ONLY. No manuscript or code/data file was modified.

> **Headline:** This is a *substantially revised* draft and most prior-audit defects are genuinely fixed (not just attempted). The manuscript now (a) auto-numbers all figures/tables in reading order via `\refstepcounter`/`\ref` with **zero dangling references**, (b) reports the aggregate-null with **both** models in §§7–9, (c) applies **uniform skepticism** to the Personalized>Oracle gap for both extractors, and (d) ships a **regenerated** Fig 1. The bulk of the residual work is human gates (IRB, authorship, DOI deposit, key rotation), three unfilled citations, one **on-disk-but-omitted analysis** (the covariate-shift diagnostic), and one **factual misstatement** (median-arm AUPRC is reported as "not computed" but exists on disk and is in fact the highest). Almost every number in the paper reconciles exactly to a saved output.

---

## §A. FINDINGS COVERAGE MAP

Legend: ✅ correctly reported · 🟡 partial/mis-framed · ❌ missing from paper · ⛔ invalid/should-not-be-present · ⚠️ in paper but unverified on disk

| Result / finding | On disk? (path) | In manuscript? (§/Tab/Fig) | Status |
|---|---|---|---|
| **BRFSS Tier-1→Tier-1+2 combined ablation, +0.073 AUC** (0.7188→0.7919) | `verified_paper_numbers.csv`; `synthetic_vs_real_master.csv` (BRFSS rows) | §6.3, Tab 9 (`tab:combined`), App E | ✅ exact (Δ +0.0504 / +0.0227 / +0.0731) |
| **Per-feature Tier-2 ablation** (Income +0.0083 … DiffWalk −0.0066) | `tier2_ablation_results.csv` | §6.3, Tab 8 (`tab:ablation`) | ✅ all 11 rows match to 4 dp |
| **Covariate-shift diagnostic, 0.719→0.595** (BRFSS restricted to Age≤39/BMI<27, n=3,793; also 0.650 at Age≤44/BMI<30) | `reviewer_response_outputs/fix1_demographic_matched_brfss.csv`; `figures/fig14_covariate_shift_sanity.{png,pdf}`; `remaining_fixes.py` | **Not present** — only the qualitative "near-adversarial test set" claim in §8 | ❌ **in repo, missing from paper** (strongest single ADD; see §B-1) |
| **Per-feature LLM extraction benchmark — one row per feature** (Llama-3) | `task3_extraction_breakdown.csv`; `two_model_extraction_benchmark.csv`; `survey_comparison_results.csv` | §6.1, Tab 4 (`tab:extraction`) | ✅ HighChol Acc .84/Prec .60/Rec .23 (TP3/TN60/FP2/FN10); Stroke/HeartDis/DiffWalk/NoDocbcCost degenerate (rec 0); AnyHealthcare rec 1.00/prec .61; MentHlth/PhysHlth r=0.00; Education r=−0.15; Income r=0.14 — all match |
| **GPT-4o cross-model benchmark** (HighChol F1 0.33→0.67; MentHlth r 0→0.28; PhysHlth 0→0.18; DiffWalk rec 0→0.33; parse 73/75→75/75) | `two_model_extraction_benchmark.csv`; `two_model_downstream.json` | §6.1.1, Tab 5 (`tab:twomodel`), Fig 3 (`fig:twomodel`) | ✅ every cell matches |
| **GPT-4o 69.3% closer-to-truth-than-median** (vs 50.7% Llama) | `two_model_downstream.json` (vector_distance) | §6.1.1, §6.2, Tab 7 (`tab:vecdist`) | ✅ 0.748/1.155/1.272/69.3% exact |
| **GPT-4o downstream / median-control p≈0.073** (+0.143) | `two_model_downstream.json`; `median_arm_*` | §6.1.1, Tab 6 footnote, Abstract | ✅ +0.143, p=0.073 exact |
| **Llama-3 aggregate ≈ chance, 50.7%; Pers-vs-Median p=0.278** | `vector_distance_results.csv`; `median_arm_permutation.json` | §6.2 (`tab:vecdist`, `tab:survey4arm`) | ✅ 0.825/1.256/1.272/50.7%, 2 parse-fail at dist 0; p=0.2781 exact |
| **Median-imputation control: Pers−Median +0.106** | `median_arm_comparison.csv`; `verified_permutation_tests.json` | §6.2, Tab 6 (`tab:survey4arm`) | ✅ +0.106, p=0.278 |
| **Median-arm AUPRC = 0.3262** (the highest of all five arms) | `median_arm_comparison.csv`; `two_model_downstream.json`; `synthetic_vs_real_master.csv` (4 files) | Tab 6 prints "**---**"; text says "its AUPRC was not computed" (§6.2 footnote) | 🟡 **factual misstatement** — it *was* computed; omitting it hides that median beats Personalized & Oracle on the metric the paper calls "primary under imbalance" |
| **Personalized vs Oracle — Llama-3 +0.020** | `median_arm_comparison.csv` (0.8014 vs 0.7814) | §6.2, §6.4, Tab 6 footnote | ✅ flagged as inflated upper bound |
| **Personalized vs Oracle — GPT-4o +0.058** | `two_model_downstream.json` (0.8386 vs 0.7814) | §6.1.1, Tab 6 footnote | ✅ **same skepticism applied** (prior-audit issue resolved) |
| **Permutation p=0.041 (pers−baseline) vs McNemar p=1.0 vs AUPRC reversal** | `power_analysis_results.csv` (0.0407); McNemar in `fair_comparison.py` (no saved dump); AUPRC in `brier_calibration_results.csv` | §6.4, App F | ✅ permutation/AUPRC verified; reported as "directionally suggestive only"; **McNemar χ²=0/p=1.0** ⚠️ script-computed, no saved artifact |
| **Mixed-permutation-method reconciliation** (swap: baseline 0.183, median 0.278; label: 0.041/0.390) | `verified_permutation_tests.json` | App F (`§Power`) | ✅ both methods now disclosed; paper states baseline significance is method-dependent and "we do not rely on it" |
| **Recall 1/5 → 3/5 → 4/5 → 4/5** | `median_arm_comparison.csv` (TP 1/3/4/4) | §6.2, Tab 6 footnote, Fig 5 (`fig:detection`) | ✅ |
| **Brier scores & Platt** (Base .069→.055; Pers .058→.066; Oracle .062→.068; AUC invariant) | `brier_calibration_results.csv` | §6.5, Tab 12 (`tab:brier`) | ✅ exact |
| **BMI=10 leave-one-out** (GPT-4o .839→.827; Llama .801→.789) | `phase345_results.json`; `task2_bmi_sensitivity.csv` | §8 item 3 | ✅ exact |
| **Cohort stats** (BMI/Age share 30.3%; pos-neg BMI p=.87 / Age p=.18; cohort 23.4 vs BRFSS 28.4; age 3.2 vs 8.0) | `phase345_results.json` | §4.2, Tab 1, §8 item 3 | ✅ all match (Age band 5.6 vs 3.0, p=0.179) |
| **Per-positive risk P1–P5** ([0/.09/.09], [0/.05/.075], [.145/.065/.18], [0/.01/.03], [.821/.305/.20]) | `two_model_downstream.json` (per_positive) | Fig 11 (`fig:positives`) caption | ✅ exact (Base/Pers-Llama/Oracle) |
| **Operating points (Youden J)** Base thr .82 rec .20; Pers thr .05 rec .80; Oracle thr .075 rec .80 | `two_model_downstream.json`; `median_arm_comparison.csv` | §6.4, Tab 10 (`tab:operating`) | ✅ |
| **Abandoned open-ended / synthetic LLM feature-generation** (999×14,372; only 3 cols survive 20% completeness; no separation, ~0.01 AUC band; ≤ median-control) | `augmented_diabetes_data.csv` (999×14,391); `synthetic_vs_real_master.csv` ("Augmented Synthetic"); `synthetic_vs_real_comparison.py`; `fig_synthetic_vs_real_*` | §7 ("An earlier, more open-ended extraction strategy was tried and abandoned") — **qualitative only, no metrics reported** | ✅ **valid framing** as a negative-result lesson (see §A note + ⛔ caution below) |
| Synthetic positive AUC/accuracy numbers (Augmented Synthetic AUC 0.767–0.779) | `synthetic_vs_real_master.csv`; `fig_synthetic_vs_real_auc.{png,pdf}` | Not in paper | ⛔ **must stay out** — improper/weak holdout, LLM features built from structured data not free text (the script itself says so). Do **not** add. |

### Two prose questions

**1. What is in the repo but missing from the paper?**
- **The covariate-shift demographic-matched diagnostic (0.719 → 0.595).** This is the single most valuable omission. `fix1_demographic_matched_brfss.csv` shows that when the *same* Tier-1 model is evaluated on the BRFSS holdout **restricted to the survey's young/lean demographic** (Age≤39, BMI<27, n=3,793), baseline AUC collapses from **0.719 to 0.595**, and to 0.650 at Age≤44/BMI<30 (n=7,309). A figure (`fig14_covariate_shift_sanity.{png,pdf}`) and a ready-made paragraph (`remaining_fixes.py:331`) already exist. The paper currently defends its anomalous 0.524 survey baseline only *qualitatively* ("near-adversarial test set," §8). This diagnostic converts that hand-wave into a **powered, within-BRFSS proof** — it is the cleanest available answer to the obvious reviewer objection ("your baseline is broken"). Per the §A instruction: it is **not conflated** with the +0.073 ablation — because it is simply absent. Add it, kept distinct.
- **Median-arm AUPRC (0.3262)** — computed and saved (4 files) but printed as "---".
- **Median-imputed AUPRC = highest of all arms** — relevant to the AUPRC-reversal/noise argument in §6.4 but never surfaced.
- BMI-sensitivity figure (`task2_bmi_sensitivity.png`) and a third sensitivity row ("Drop all BMI≤12, N=70") exist; only the single-point LOO is in §8 (acceptable).

**2. What is in the paper but unsupported by the repo?**
- **McNemar χ²=0, p=1.0** (§6.4) — computed inside `fair_comparison.py` but no saved artifact exists; re-run and dump it (trivial; almost certainly correct at 5 positives, but currently ⚠️ UNVERIFIED).
- **§7 claim that the abandoned prototype's "outputs were not preserved in a form suitable for the comparisons in Section 6"** — *contradicted by disk*: `synthetic_vs_real_master.csv` and `fig_synthetic_vs_real_*` preserve them. The honest reason (also given in the same sentence) is that the evaluation protocol is weaker/improper, not that outputs are gone. Trim the "not preserved" clause (it's the one false statement in an otherwise scrupulous paragraph).
- Everything else (every AUC, CI, F1, r, p-value, recall count, per-positive risk, Brier, cohort stat) reconciles **exactly** to a saved output. This is unusually clean.

---

## §B. RANKED ADD LIST (sorted by impact ÷ effort)

| # | What to add | Why it matters | Impact | Effort | Needs repo work? |
|---|---|---|---|---|---|
| 1 | **Covariate-shift diagnostic (0.719→0.595)** as a short §6.3 paragraph + cite `fig14_covariate_shift_sanity`. Keep distinct from the +0.073 ablation. | Turns the paper's central defense of the anomalous baseline from assertion into a powered within-BRFSS demonstration. Data, figure, and paragraph **already generated**. | 9 | 2 | N (already on disk; just integrate) |
| 2 | **Report median-arm AUPRC (0.326)** in Tab 6 instead of "---"; add one clause to §6.4 noting median has the *highest* AUPRC — it strengthens, not weakens, the noise thesis. | Removes a factual misstatement and a selective omission a sharp reviewer will catch. | 7 | 1 | N |
| 3 | **Fill the 3 `%TODO-CITATION` in §2** with real 2023–2025 LLM clinical-IE / cross-model-IE / LLM-adaptive-interview papers. | The headline is now a two-model IE benchmark, yet Related Work cites only Agrawal 2022. This is the most visible scholarship gap. | 8 | 3 | N (web/literature pass) |
| 4 | **Dump & cite McNemar output** (re-run `fair_comparison.py`, save the contingency + χ²/p). | Converts a ⚠️ UNVERIFIED inferential claim into a backed one. | 5 | 2 | Y (one re-run) |
| 5 | **Extraction stability re-run** (GPT-4o at temp 0, 2–3 seeds) and report run-to-run variance of HighChol F1 / MentHlth r / %-closer. | The two-model contrast rests on a single GPT-4o run at temp 0.2; reviewers will ask whether 0.33→0.67 is stable. Flagged but not done (`CODE_FIXES_APPLIED.md §3`, skipped: no API key). | 7 | 5 | Y (needs `OPENAI_API_KEY`) |
| 6 | **DOI-deposit artifacts** (OSF/Zenodo) + tick the "code released" box in App B; add a Data/Code Availability statement. | Required by JMIR/PLOS; currently the only unchecked reproducibility box. | 6 | 3 | Y (deposit) |
| 7 | One-sentence **third-model note** (Anthropic/Claude or Llama-3-70B paths exist in `gpt4_extraction.py` but were not run) → frame as future work, *or* run it. | Pre-empts "why only two models"; cheap as a sentence, higher-impact if actually run. | 4 | 2 (sentence) / 7 (run) | optional |

> **Run-before-write items:** #4, #5, #6, and the run-variant of #7 require executing code first. #1–#3 are pure writing against existing artifacts.

---

## §C. RANKED REMOVE / TRIM LIST

| # | Cut/compress | Location | Space saved | Cut risk | Rationale |
|---|---|---|---|---|---|
| 1 | The "outputs were not preserved" clause | §7 abandoned-attempt para (≈line 1058–1060) | 1 line | low | False per disk; weakens an otherwise honest negative-result paragraph. Replace with "evaluation protocol differs / improper holdout." |
| 2 | **Tab 11 (`tab:accuracy`) + its two explanatory paragraphs** | §6.4 (lines 905–948) | ~0.7 pp | med | The "accuracy moves opposite to recall under `class_weight=balanced`" point is correct but over-explained across a table + two paragraphs. Compress to 3–4 sentences; the BRFSS-vs-survey accuracy table duplicates rows already in Tabs 6/10. |
| 3 | **App A (Metric definitions)** largely duplicates §5.4–5.5 | App A | ~0.3 pp | low | Keep only Youden/Brier one-liners or delete; equations already defined in Methods. |
| 4 | **App D (Extraction-evaluation details)** restates Tab 4 prose | App D | ~0.2 pp | low | Pure restatement of `tab:extraction` readings; fold the one useful sentence (degenerate-feature list) into the table caption. |
| 5 | **App E (ablation protocol)** repeats Tab 8/9 numbers | App E | ~0.2 pp | low | Collapse to the 2-line procedure; numbers live in the tables. |
| 6 | Vector-distance narrative partially duplicates the median-control narrative | §6.2 (`tab:vecdist` para + joint-reading) | ~0.3 pp | med | Both diagnostics make the same point twice; tighten the "joint reading" paragraph (lines 739–758) which currently re-derives the gradient already stated in §6.1.1. |
| 7 | Stale `%TODO-HUMAN` comment instructing a human to redraw Fig 1 | lines 200–203 | 0 (comment) | low | The PNG is **already regenerated** correctly (verified: title "Simulated Single-Pass…", "N=202,944", Llama-3/GPT-4o, 4-arm). Comment is obsolete and misleading. |
| 8 | Repetition of "5 positives → underpowered" | §§1.4, 4.2, 6.2, 6.4, 8 (≈8×) | minor | low | The caveat is essential but stated ~8 times; 4–5 suffices. |

> Net: the paper is long (~34 pp) for its evidential weight. Items 2–6 reclaim ~2 pages without touching any finding. The contribution is a feasibility/benchmark pilot — appendix bloat actively dilutes it.

---

## §D. REPO / CODE ACTION LIST (ranked)

| # | Action | Why | Backs which claim |
|---|---|---|---|
| 1 | **Integrate the covariate-shift diagnostic** (no compute needed — `fix1_demographic_matched_brfss.csv` + `fig14` exist). | Powered proof the 0.524 baseline is cohort-driven. | §6.3 / §8 "near-adversarial," Related-Work "baseline reflects cohort composition." |
| 2 | **Re-run `fair_comparison.py` and save McNemar** (contingency table + χ²/p to a CSV/JSON). | Only inferential claim with no saved artifact. | §6.4 "McNemar χ²=0, p=1.0." |
| 3 | **GPT-4o extraction-stability re-run** (temp 0, 2–3 seeds) → re-run `benchmark_two_model.py`; report variance. | Two-model headline rests on one stochastic run. Needs `OPENAI_API_KEY`. | §6.1.1, Tab 5, Abstract "0.33→0.67." |
| 4 | **Regenerate `fig05` (survey ROC) via `generate_figures.py`** and confirm the "ΔAUC=+0.277" annotation is gone and CI legend is present. | `generate_figures.py` was edited but **not re-run** (`PAPER_CHANGES.md §9`, `MANUSCRIPT_CHANGES_APPLIED.md §6`). The shipped `fig05.png` (mtime Jun 24 21:53) should be visually re-verified to match the corrected caption. | Fig 7 (`fig:roc`). |
| 5 | **Compute & report median-arm AUPRC = 0.326** in Tab 6 (already in `median_arm_comparison.csv`). | Fixes the "not computed" misstatement. | Tab 6, §6.4 AUPRC ordering. |
| 6 | **Deposit code + structured/extracted release bundle to OSF/Zenodo**, mint DOI, tick App B box. | Submission gate (JMIR/PLOS). Bundle (`release_bundle_structured_extracted.csv` + schema, raw free-text withheld) is prepared. | App B checklist; Data Availability. |
| 7 | **Reconcile the two model `.pkl` zoo** before deposit (10+ pickles: `personalized_model.pkl` 1.3 GB, `diabetes_model*.pkl`, `initial_diabetes_model.pkl`, etc.). Document which `.pkl` = which arm, or regenerate deterministically from seed 42 and drop the binaries. | Reproducibility + repo hygiene; ambiguous which pickle backs which reported number. | App B reproducibility. |

> Candidates from the prompt explicitly checked: **GPT-4o median-imputation + vector-distance** → already done and reconciled (`two_model_downstream.json`); **extraction-stability re-runs** → #3 (not done); **Fig 1 regen** → done (verified); **missing table source** → none (all 13 tables backed); **DOI artifacts** → #6 (pending).

---

## §E. STRENGTHS (ranked, cited)

1. **The paired-ground-truth, two-model extraction benchmark is a genuine, uncommon asset.** Same participants supply structured self-report *and* free text, so extraction is validated against the patient's own ground truth rather than clinician notes (§1.4, §6.1). Running the *identical* prompt/parser/records and swapping only the extractor (Llama-3-8B→GPT-4o) cleanly separates model capability from feature extractability (§6.1.1) — every cell backed by `two_model_extraction_benchmark.csv`. This is the defensible core.
2. **The powered BRFSS ablation (+0.073, n=50,736) correctly bounds and disciplines the headline.** §6.3 uses it to label the +0.277 survey swing as inflated noise rather than a finding — and the numbers match `verified_paper_numbers.csv` exactly. Using a powered analysis to *deflate your own result* is exactly the integrity move reviewers reward.
3. **Negative results are foregrounded, not buried.** Per-feature degeneracy (recall=0 for stroke/heart-disease/DiffWalk/cost-barrier), numeric-count failure, and the 50.7%-near-chance aggregate are stated plainly (§6.1, Tab 4) and made the contribution.
4. **Uniform skepticism is now actually applied.** Both Llama-3's +0.020 and GPT-4o's *larger* +0.058 Personalized>Oracle gaps are flagged as physically-impossible inflated upper bounds (§6.1.1, Tab 6 footnote) — the prior-audit asymmetry is gone.
5. **Architecture-vs-information decomposition** via the median-imputation control, run at both N=75 (illustrative) and N=50,736 (resolvable: ⅔ of the +0.073 is architecture, ⅓ individualized) — §6.2, §6.3, `tab:combined`. Conceptually clean and well-powered where it counts.
6. **Reproducibility discipline:** seed 42 throughout, shared bootstrap resample indices across rows (Tab 9 footnote), exact verbatim prompt (App C), per-participant probabilities released. Number-to-disk traceability is near-total.
7. **Honest anonymization & ethics disclosure** (§4.4): no-IRB stated plainly; UUID-only, no PII; consent screen documented.

> **Do not weaken in revision:** the two-model benchmark framing, the +0.073-bounds-the-survey logic, and the uniform-skepticism caveats. These are what make the paper publishable in the target band.

---

## §F. OVERALL SCORECARD

| Dimension | /10 | One-line justification |
|---|---|---|
| Novelty | 6 | Paired self-report ground truth + two-model IE contrast is a fresh combination, but components (SHAP-guided selection, LLM IE, BRFSS RF) are individually well-trodden. |
| Originality | 6.5 | The "which features to route through free text vs collect structurally" design map (Tab 13) and the patient-self-report validation target are the original angles. |
| Technical quality | 7.5 | Numbers reconcile to disk almost perfectly; bootstrap/permutation protocols are sound and shared-index; one ⚠️ McNemar artifact missing. |
| Experimental design | 6.5 | Clever multi-arm + powered-ablation design; capped by N=5 positives, simulated (not live) loop, and unrecoverable SHAP-vs-random arm labels. |
| Writing quality | 7 | Precise and self-aware, but long and repetitive (appendix duplication, ~8× "underpowered"). |
| Scientific rigor | 8 | Exceptional self-skepticism: deflates its own headline, applies symmetric caution, discloses mixed-method permutation. Held back only by the median-AUPRC misstatement and the omitted covariate-shift proof. |
| Internal coherence | 7.5 | Prior "argues-against-itself" defect fixed (both models in §§7–9); auto-numbering resolves cross-refs; minor residual = median-AUPRC "---". |
| Impact | 6 | A well-scoped feasibility/negative-results pilot; actionable for builders, but no positive clinical claim. |
| Publication readiness | 6.5 | Compiles clean, scientifically nearly done; gated by IRB determination, authorship/ICMJE, DOI deposit, 3 citations, and key rotation. |
| **Overall** | **7.5** | A rigorous, honest pilot whose evidence is real and whose claims are correctly bounded. |

**Movement from prior 7/10:** **Up to 7.5.** Evidence: the four prior-audit defects that most damaged credibility are resolved — (i) §§7–9 now report the aggregate-null with *both* models (was Llama-only, "argued against itself"); (ii) Personalized>Oracle skepticism is now symmetric across models; (iii) all figure/table cross-references auto-number in reading order with zero dangling refs (the renumber the change-logs deferred has since been done via `\ref`); (iv) Fig 1 is regenerated with the corrected title/Ns. The gain is held to +0.5 (not more) by the remaining omission of the already-computed covariate-shift diagnostic, the median-AUPRC misstatement, the unfilled citations, and the open human gates.

---

## §G. VERIFICATION CHECKLIST

### (i) Code/data-verifiable
- ☐ Reconcile **median-arm AUPRC**: Tab 6 prints "---" but `median_arm_comparison.csv`=0.3262, `two_model_downstream.json`=0.3262, `synthetic_vs_real_master.csv`=0.3262. Fix the table and the "not computed" footnote.
- ☐ Confirm **McNemar χ²=0/p=1.0** by re-running `fair_comparison.py` and saving the output (currently no artifact).
- ☐ Re-verify **`fig05.png`** visually matches its corrected caption (annotation removed, CI legend present) — `generate_figures.py` was edited but not confirmed re-run.
- ☐ Confirm **`fig01.png` is final** (verified here: correct title/N/models) and delete the obsolete `%TODO-HUMAN` redraw comment (lines 200–203).
- ☐ Cross-check **Age band 5.6 vs 3.0 / p=0.18** appears identically in §4.2, Tab 1, and §8 (now consistent; backed by `phase345_results.json`=0.179) — prior 4.8/3.3 contradiction gone.
- ☐ Cross-check **national/training BMI = 28.4** everywhere (no stray "≈27"; verified — only "27" is the `BMI<27` matching cutoff, not a mean).
- ☐ Confirm the **+0.073 ablation** and the **covariate-shift 0.595** remain *separate* analyses if #1 is added (do not merge into one Δ).
- ☐ Verify **per-positive risk values** in Fig 11 caption against `two_model_downstream.json` (done: exact).
- ☐ Confirm **synthetic / open-ended results stay qualitative** (no AUC/accuracy from `synthetic_vs_real_master.csv` enters the paper).

### (ii) Human-only gates
- ☐ **IRB / ethics exemption determination** for the target venue (§4.4, App G `%TODO-HUMAN`).
- ☐ **Authorship vs ICMJE** — especially senior collaborator V. Gruev's contribution (title footnote `%TODO-HUMAN`); CRediT roles.
- ☐ **Author-1 affiliation** placeholder (line 33–34).
- ☐ **Confirm Prolific age-screening** (no minors enrolled) — §4.4 `%TODO-HUMAN`.
- ☐ **Public code + data deposit with DOI** (OSF/Zenodo); decide raw-free-text release (default: withhold; scrubbed variant `release_freetext_SCRUBBED.csv` flagged 56/91 records).
- ☐ **Source & insert 3 recent (2023–2025) LLM clinical-IE citations** (§2 `%TODO-CITATION` ×3) — no fabricated cites.
- ☐ **Standard submission statements**: Data/Code Availability, COI, funding, ORCID, venue/date (draft still says "June 8, 2026 — Working draft").
- ☐ **Canonical-extractor framing decision**: both Llama-3 and GPT-4o full analyses are present; author picks which is "primary" (currently dual-reported throughout).
- ☐ **Rotate the OpenAI API key** used for the GPT-4o run (flagged in both change-logs as pasted into chat).

---

## APPENDIX — PRIOR-AUDIT ITEMS, VERIFIED AGAINST CURRENT DRAFT

| Prior-audit item | Verdict | Evidence |
|---|---|---|
| §7/§8/§9 assert aggregate-null using **Llama-3 numbers only** while abstract/§6.1.1 use GPT-4o (paper argues against itself) | **RESOLVED** | §7 (l.998–1002), §8 item 2 (l.1078–1083), §9 (l.1101–1103) all now report *both* Llama-3 (50.7%/p=0.278) and GPT-4o (69.3%/p=0.073), claiming a demonstrated gain for neither. |
| Selective skepticism: Pers>Oracle "impossible→noise" for Llama (+0.020) but GPT-4o's larger gap (+0.058) presented approvingly | **RESOLVED** | §6.1.1 (l.561) "we apply to GPT-4o the same skepticism…"; Tab 6 footnote flags **both** +0.020 and +0.058 as inflated upper bounds. |
| Figure/table numbering out of reading order; renumber not done | **RESOLVED** | Current draft uses `\refstepcounter`+`\ref` → numbers auto-compute in reading order; **0 undefined refs**, **0 duplicate labels** (27 labels checked). NB: change-logs (Jun 25) reported this NOT done with hardcoded numbers; the Jun 26 draft supersedes them by converting to `\ref`. |
| Duplicate Figure caption, one half citing a deleted table | **RESOLVED** | No duplicate "Figure N:" captions; every `\ref{tab:…}`/`\ref{fig:…}` resolves; removed Table 10/Fig 10 leave no dangling reference (`tab:operating` is the live "Table 10"). |
| Pipeline Fig 1 not regenerated (caption/title contradict revised text) | **RESOLVED** (1 cosmetic leftover) | `fig01.png` (regenerated 2026-06-25 17:56) reads "Simulated Single-Pass Feature-Extraction Pipeline," "N=202,944 train," "Llama-3 / GPT-4o," "Baseline\|Median\|Personalized\|Oracle (4-arm)." Only leftover: the now-false `%TODO-HUMAN` redraw comment (lines 200–203) — remove it. |
| National-BMI value inconsistent (≈27 vs 28.4) | **RESOLVED** | 28.4 throughout (§4.2, §8); no "≈27" remains. |
| §8 age-band stats (5.6 vs 3.0) contradicting Table 1 (4.8 vs 3.3) | **RESOLVED** | Both §8 and §4.2/Tab 1 now use 5.6 vs 3.0 (p=0.18); backed by `phase345_results.json` (5.6/3.0, p=0.179). Table 1 no longer prints the contradictory 4.8/3.3. |
| Related Work cites zero post-2022 LLM-extraction papers despite a two-model IE headline | **STILL PRESENT** | §2 cites only Agrawal 2022 for LLM IE; 3 `%TODO-CITATION` markers (l.180–181, 187) remain unfilled. The Muhammad 2025 cite is explainable-ML on BRFSS, not LLM extraction. → §B-3. |

**Synthetic-data constraint check:** Exactly **one** synthetic/open-ended mention exists in the manuscript (§7 abandoned-attempt paragraph; the word "synthetic" appears 0 times — it is described as "open-ended" augmentation). It is framed **validly** as an abandoned negative-result lesson with **no positive accuracy/AUC claim**. The on-disk positive AUCs (`synthetic_vs_real_master.csv`, `fig_synthetic_vs_real_*`) are correctly **excluded**. The only fix: drop the inaccurate "outputs were not preserved" clause (they were). **Do not add synthetic metrics.**

---

## §H. TOP 5 PRIORITIES

1. **Integrate the covariate-shift diagnostic (0.719→0.595).** It is already computed (`fix1_demographic_matched_brfss.csv` + `fig14`) and is the powered, within-BRFSS proof of the paper's central defense of its anomalous baseline — the strongest cheap upgrade available. *(in repo, missing from paper)*
2. **Fix the median-arm AUPRC misstatement.** Tab 6 says "not computed (---)" but 0.326 is on disk in 4 files and is actually the *highest* AUPRC — a selective omission a careful reviewer will flag as integrity-relevant. *(factual error)*
3. **Fill the three `%TODO-CITATION` with real 2023–2025 LLM clinical-IE references.** The headline is now an IE benchmark; citing only Agrawal 2022 is the most visible scholarship gap. *(scholarship)*
4. **Clear the human submission gates:** IRB/exemption determination, ICMJE authorship (esp. Gruev), DOI deposit + Data/Code Availability, and **rotate the leaked OpenAI key**. These, not the science, are what currently block submission. *(submission-blocking)*
5. **Back the remaining inferential claim and stochastic result:** save the McNemar output, and run the GPT-4o extraction-stability check (temp 0, multiple seeds) so the 0.33→0.67 headline is shown to be reproducible, not a single-draw artifact. *(verification)*

---
**Review file written to:** `/Users/rithvikhanumolu/Desktop/Research copy/PAPER_REVIEW_20260629.md`
