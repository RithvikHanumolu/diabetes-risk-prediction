# CODE_FIXES_APPLIED.md — Audit-Fix Pass

Source edited: `manuscript_build/main.tex` (≡ shipped `diabetes_pilot_REVISED_*`). Compiles clean
(tectonic/pdfLaTeX, **34 pages**, only cosmetic overfull-hbox + harmless ICC warnings). Seed 42.

## 1. Number-reconciliation ledger
| Item | Old | New (authoritative) | Source |
|---|---|---|---|
| **Age band (pos vs neg)** — Table 1 | 4.8 vs 3.3; p=0.18 | **5.6 vs 3.0; p=0.18** | `survey_comparison_results.csv` recompute (Mann–Whitney p=0.179) |
| Age band — §8 | 5.6 vs 3.0; p=0.179 | unchanged (was already correct) | same |
| **National/training BMI** — §4.2 | "national mean BMI ≈ 27" | **"training-set mean BMI 28.4"** | BRFSS train split mean BMI = 28.39 |
| BMI 28.4 — §8 | 28.4 | unchanged (already correct) | same |
| BMI pos vs neg (Table 1 / §8) | 22.3 vs 23.5, p=0.87 / 0.873 | confirmed identical value | recompute p=0.873 |
| n train/holdout/total | 202,944 / 50,736 / 253,680 | **PASS** (all) | `verify_phase345.py` |
| Parse rates | 73/75, 75/75 | **PASS** | extraction CSVs |
| Per-positive risk (Fig 8 caption) | P1–P5 values | **PASS** | `benchmark_two_model.py` |
| Tables 4/4b/5/6/7/8/9/11/12/13 | — | spot-verified, consistent | prior verified outputs |

**Resolution of the two flagged conflicts:** age-band means were genuinely contradictory (4.8/3.3 vs
5.6/3.0); the data give **5.6 vs 3.0** (Table 1 corrected to match §8). BMI: "national ≈27" (external
literature) vs "28.4" (training-set) were two different quantities; standardized on the **computed
training-set value 28.4** everywhere so the cohort comparison is internally consistent.

## 2. New GPT-4o aggregate analyses (Phase 2)
All from saved GPT-4o vectors (`gpt-4o_survey_comparison_results.csv`) — no re-extraction.

**Vector-distance (new Table 5 two-model block):**
| Distance | Mean | Median | SD | Range |
|---|---|---|---|---|
| GPT-4o → median | 0.748 | 1.010 | 0.433 | 0.143–1.457 |
| GPT-4o → ground truth | 1.155 | 1.140 | 0.516 | 0.094–2.270 |
| GT → median (shared) | 1.272 | 1.263 | 0.483 | — |

Closer-to-truth-than-median: **69.3%** (GPT-4o) vs 50.7% (Llama-3). ✔ confirms 69.3%.

**Four-arm downstream (GPT-4o row added to Table 8):** Personalized-GPT-4o AUC **0.839 [0.617, 0.977]**,
AUPRC **0.389 [0.068, 0.781]**, recall 4/5 (Youden thr 0.055). Permutation (exchangeability):
GPT-4o−Median ΔAUC **+0.143, p=0.073** ✔; GPT-4o−Baseline +0.314, p=0.130.

**Uniform-skepticism facts (verified):** GPT-4o Personalized AUC 0.839 − Oracle 0.781 = **+0.058**;
AUPRC 0.389 > Oracle 0.189. Both exceed ground truth → inflated upper bounds, same logic as Llama-3's
+0.020. Stated in §6.1.1 and the Table 8 footnote.

Saved: `reviewer_response_outputs/two_model_downstream.json`, `two_model_extraction_benchmark.csv`.

## 3. Stability check (Phase 3)
**SKIPPED — `OPENAI_API_KEY` not set in the environment.**
ACTION REQUIRED to run: `export OPENAI_API_KEY=<key>` then
`EXTRACTOR=openai MODEL=gpt-4o python3 gpt4_extraction.py` at temperature 0 / 2–3 seeds, then re-run
`benchmark_two_model.py`, and report run-to-run variance of HighChol F1, MentHlth r, %-closer-than-median.

## 4. Text harmonization (Phase 5) — the prime-directive fix
The paper no longer asserts the Llama-3 null as a general conclusion. Edits:
- **§6.2 "Joint reading"** → rewritten as a two-extractor *gradient* (Llama-3 50.7%/p=0.278;
  GPT-4o 69.3%/p=0.073); claims a demonstrated gain for neither.
- **§6.1.1** → added uniform-skepticism caveat (+0.058, AUPRC>Oracle = inflated upper bounds) and the
  non-uniform-gain clause (GPT-4o worse on income r=0.03 vs 0.14; ~equal on education). *[mandatory]*
- **§7 "usable finding"** → scoped numeric-count failure to Llama-3; added GPT-4o recovery; aggregate
  caveat now reports both models. *[mandatory]*
- **§8 Limitation 2** → "model-dependent"; both models' aggregate results. *[mandatory]*
- **§9 Conclusion** → numeric-count claim now "model-dependent"; both p-values. *[mandatory]*
- **Abstract** → already two-model in prior pass; numbers consistent. Headline still leads with the
  durable residual (rare events + socioeconomic). *[Phase 5.5 headline reframe = APPROVAL-OPTIONAL]*
- **Table 4b caption** → defined "base rate" (positive GT for binary; non-zero GT for numeric). *[mandatory]*
- **Table 8 footnote** → GPT-4o contrasts added; "Personalized" disambiguated by model.

## 5. Figure/table changes (Phase 6)
- **Fig 1 caption** → rewritten to "simulated single-pass," SHAP-demoted, training split 202,944;
  baked-in PNG title flagged `%TODO-HUMAN` to redraw (static asset). *(6.3 done)*
- **Table 5** → now two-model (Llama-3 + GPT-4o blocks). **Table 8** → GPT-4o Personalized row added.
- **Duplicate Fig 8 caption / dangling Table 10** → already resolved in the prior pass; re-verified
  (one "Figure 8:" caption, zero "Table 10" references). *(6.2 done)*
- **Full first-citation RENUMBER (6.1), move Fig 3 to appendix (6.5), violin→strip Fig 7 (6.6): NOT
  APPLIED — see Scope note.** The current scrambled order (figs 1,2,14,12,13,3,4,5,6,9,8,7,11; tables
  4,4b,8,5,6,7,12,9,11,13) is real, but this document numbers figures/tables as **hardcoded literal
  text, not `\ref`** — there are no `\ref`/`\eqref` to update. A global renumber means hand-rewriting
  ~28 captions + ~40 in-text literals; a partial pass would leave the document inconsistent and risks
  breaking the clean compile, which is the stated production gate. Deferred and flagged rather than
  done half-way.

## 6. Free-text release artifacts (Phase 4) — decision stays human
- **Withhold variant:** `reviewer_response_outputs/release_bundle_structured_extracted.csv`
  (+ `release_bundle_SCHEMA.json`) — structured + both extractors' features + labels, no raw text.
- **Scrubbed variant:** `scrub_free_text.py` → `release_freetext_SCRUBBED.csv` (redacted) +
  `freetext_flag_report.csv` (per-record flags). Scan flagged **56/91** participants (mostly
  place-name / proper-noun heuristics).
- **Per-participant probabilities (all 75, all conditions, both extractors):**
  `reviewer_response_outputs/per_participant_probabilities_ALL75.csv`.
- **Recommended default:** withhold raw free text; release structured+extracted only.

## 7. Compile status
**CLEAN.** 34 pages. 0 errors. 0 `[TO VERIFY]/[NEEDED]/[PLACEHOLDER]` and 0 stray brackets in the
compiled PDF (verified via pdftotext). Remaining human items are `%TODO-HUMAN`/`%TODO-CITATION`
comments only. Warnings: cosmetic `Overfull \hbox`; "ICC profile not embedded" (PNG color profiles).

## 8. Remaining human items (out of scope — flagged, not attempted)
1. IRB / ethics exemption determination.
2. Final authorship decision + sign-off (footnote retained).
3. ORCID, emails, funding, CRediT, COI, venue/date, Data/Code DOI.
4. New citations — 3 `%TODO-CITATION` markers in §2 left for a web-enabled pass (no fake cites added).
5. Fig 1 static-PNG redraw (baked title) — `%TODO-HUMAN` at its `\figblock`.
6. Author 1 affiliation; Prolific age-screening confirmation.
7. Canonical-extractor *framing* choice (both full analyses now provided; author picks primary).
8. **Rotate the OpenAI API key** used earlier (it was pasted into chat).

## 9. Zip + PDF
- `/Users/rithvikhanumolu/Downloads/diabetes_pilot_REVISED_20260625.zip` (main.tex + 13 figures + README; flat, Overleaf-ready, compiles on upload)
- `/Users/rithvikhanumolu/Downloads/diabetes_pilot_REVISED_20260625.pdf` (compiled, 34 pp)
