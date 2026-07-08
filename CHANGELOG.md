# CHANGELOG — full revision pass (2026-06-30)

Source edited: `manuscript_build/main.tex`. Compiler: **tectonic** (pdfLaTeX-equivalent; `pdflatex` not installed). Build: **clean, 36 pp, 0 errors, 0 undefined `\ref`, 0 `??`**, figures auto-number **1–12** in reading order. Every number traces to `outputs/numbers_lockfile.md` → `outputs/phase1_numbers.json` (recomputed from data, `scratchpad/phase1.py`). No number was fabricated.

## PHASE 1 — Numbers locked (`outputs/numbers_lockfile.md`, `outputs/phase1_numbers.json`)
- **1.1 F1/r reconciliation.** HighChol F1 0.67 (temp 0.2, Table 5) vs 0.73 (temp 0, stability) is a **real temperature difference**, not a transcription error. **FLAG:** the brief's premise "0.73 is CholCheck's value" is *false* — at temp 0, HighChol F1 = 0.727 (CholCheck = 0.759). Both temperatures now labelled in text. Numeric r likewise: temp 0.2 = 0.28/0.18, temp 0 = 0.26/0.24.
- **1.2 Correlation significance (n=75, analytic Pearson p).** GPT-4o MentHlth r=0.28 **p=0.015 (sig)**; PhysHlth r=0.18 **p=0.12 (n.s.)**; Education/Income n.s.; Llama MentHlth/PhysHlth degenerate (constant output). Added to Table 5. *(Reported analytic p, not bootstrap CI: the bootstrap percentile CI for PhysHlth disagrees with the p at the boundary; the p is the correct significance test and avoids an internal contradiction — recorded in lockfile.)*
- **1.3 Win-rate binomial.** GPT-4o **52/75 p=0.0011 (sig)**; Llama **38/75 p=1.0 (chance)**. Powered (75 cases).
- **1.4 Keyword baseline (DONE).** Trivial regex extractor: HighChol F1 0.14, CholCheck 0.16, AnyHealthcare 0.09, rest 0 — far below the LLM. **FLAG (favorable):** the LLM clearly beats trivial matching, so this *strengthens* the premise; but the LLM's recall edge comes substantially from **inferring off the Tier-1 profile**, not from reading free text (now stated). Added as a "Keyword" column in Table 5 + Limitations.
- **1.5 Coverage (DONE).** Income 2/75, education 2/75, cost 2/75, stroke 0/75 mentioned in free text; DiffWalk 25/75. Used to reframe non-verbalized "failures" as elicitation gaps.
- **1.6 Platt protocol.** Calibrators fit on a **5,000-row BRFSS *training* sample** (not the 75 survey points). **FLAG:** brief assumed possible in-sample-on-75; file shows otherwise. Real caveat = prevalence mismatch (15.8%→6.7%), not 5-positive overfitting. §6.5 reworded accordingly.

## PHASE 2 — Figures (baked captions removed; one residual flagged)
- **Root cause:** `manuscript_build/figNN.png` were raster *screenshots of an old PDF* (figure **+ LaTeX caption** together) — that is why fig03/04/06/09/11 carried baked "Figure N" captions and a "Table 8" cross-ref. The original matplotlib figures in `figures/` have **no baked caption** (only a panel title).
- **Done:** fixed `Personalised→Personalized` and stripped long descriptive `suptitle`s in `generate_figures.py`, `remaining_fixes.py`, `median_arm_comparison.py`, `reviewer_response_analysis.py`. Regenerated ROC, PR, impurity cleanly and swapped all 7 manuscript figures to the caption-free matplotlib versions (fig1→fig05, fig2→fig06, fig3→fig03, fig4→fig04, fig8→fig09, fig10→fig11, fig5→fig02). Verified (e.g. fig04): **no "Figure N" caption remains** — the audit-flagged defect is fixed.
- **⚠ RESIDUAL (flagged):** the SHAP step (`explainer(500×200-tree)`) hung >15 min, so fig04/fig09/fig11/fig02 were swapped from the **pre-spelling-fix** PNGs and still show **"Personalised"** in their internal legends. The scripts are already corrected; a single re-run `python3 generate_figures.py && python3 remaining_fixes.py` (to completion, SHAP not hung) regenerates them with correct spelling. Body text is 100% "Personalized".

## PHASE 3 — Critical text fixes
- **3.1** Abstract no longer leads with "84% accuracy"; uses F1/recall both models (HighChol F1 0.33→0.67, recall 0.23→0.54).
- **3.2** Abstract now bounds the **correct** quantity: +0.073 matched against **oracle-over-median +0.085** (ground-truth-based); +0.106 and +0.277 presented only as inflated, underpowered upper bounds.
- **3.3** All "(Tennessee BRFSS study, 2025)" → "(Muhammad et al., 2025)" (4×); reference list re-sorted alphabetically (Grattafiori, Muhammad relocated).
- **3.4** HighChol F1 reconciled (Phase 1.1) and consistent across abstract/Table 5/§6.1.1/§9, with temperatures labelled.
- **3.5** Figure caption-number mismatches resolved via Phase 2 + auto-numbering (Phase 8).

## PHASE 4 — Statistical / framing
- **4.1** Physical-health recovery now stated as borderline / not significant (r=0.18, p=0.12) everywhere (abstract, §6.1.1, §7, §9); Table 5 bolds only the significant MentHlth.
- **4.2** §6.1.1 states seed-SD measures determinism, not significance (a correlation can be seed-stable yet indistinguishable from zero).
- **4.3** Win-rate added as a **powered** result (binomial p; §6.1.1, Table 5 footer); explicitly noted the extraction findings do **not** share the prediction task's 5-positive power problem.
- **4.4** AUPRC "double standard" fixed: "reinforcing"→"consistent with"; AUPRC at 5 positives stated uninterpretable in either direction; clarified the reversal is **Llama-3-specific** (GPT-4o leads both AUC and AUPRC; distrust reason = sample size + impossible Personalized>Oracle).
- **4.5** §6.5 now states the Platt protocol (5,000 BRFSS-train rows; prevalence mismatch) and that calibrated Brier supports only the threshold-collapse point, no comparative claim.
- **4.6** §6.3 notes per-feature ablation significance is uncorrected/exploratory; only combined +0.073 is confirmatory; the two marginal negatives would not survive correction.
- **4.7** "model architecture alone" → "supplying any Tier-2 vector at all (even a constant one)"; added that baseline-vs-median is model+input confounded, the clean tests being median-vs-personalized and median-vs-oracle.
- **4.8** Synthetic self-contradiction resolved: reframed as "an in-sample evaluation that would, if anything, inflate performance still showed no separation — which is why we abandoned it"; no longer both cites numbers and claims to withhold them.

## PHASE 5 — Caveats added
- **5.1** Coverage–verbalization–extraction confound (with the 0–3% coverage counts) in §6.1 Takeaway + a new Limitations item.
- **5.2** New Limitations item: structured "ground truth" and free text are from the same participant/session → "ground truth" = structured self-report, not clinical truth.
- **5.3** Keyword baseline added to Table 5 (column) + §6.1.1 sentence + Limitations nuance (LLM edge partly from profile inference).
- **5.4** §4.2 notes the BMI=10 value implies no range-validation at intake (5 participants BMI ≤ 12 per the sensitivity analysis).
- **5.5** "genuine systems contribution" → "feasibility demonstration at the prototype level".

## PHASE 6 — Length / structure (safe cuts done; rest flagged)
- **Done:** cut the predicted-risk **strip plot** (`fig:riskdist`) and the **5-positive bar chart** (`fig:positives`) — both unreferenced; kept the referenced confusion-matrix figure (6.2). Promoted the **design-routing table** to the Introduction contribution list (6.7). Figure count 14→12.
- **⚠ DEFERRED (flagged, not done — to avoid build risk under credit limits):** moving the survey PR + reliability figures into an appendix (6.2); single-sourcing the "don't-trust-survey" message (6.1); compressing §6.4 accuracy discussion + moving Table 11 to appendix (6.3); compressing §6.5 (6.4 — note §6.5 instead *grew* slightly to state the Platt protocol, per 4.5); trimming Appendices D/G (6.6). These are pure prose/structure moves with no number changes.

## PHASE 7 — Copyedits
- "Personalised"→"Personalized": 0 in body (already clean); fixed in figure scripts (figure-image residual per Phase 2).
- Title date updated to **June 30, 2026**.

## PHASE 8 — Renumbering
- Manuscript already uses `\label`/`\ref` + `\refstepcounter`; all floats auto-number. Verified: figures 1–12 sequential, **0 undefined refs**, no hardcoded "Figure N"/"Table N" in prose.

## PHASE 9 — Human-only items (NOT done — flagged)
Pre-submission checklist for the authors:
1. **Rotate the OpenAI key** (was pasted in chat earlier; compromised).
2. IRB / exemption determination + which target-venue requirement applies.
3. ICMJE authorship sign-off for the corresponding author (V. Gruev).
4. DOI / OSF / Zenodo deposit + public code+data release + data-availability statement (Appendix B box still unchecked).
5. Canonical-extractor framing (which model is "primary" downstream) if still open.
6. Author-1 affiliation; Prolific age-screening confirmation.
7. Marker-187 (`%TODO-CITATION`) — an LLM-driven adaptive/conversational-interview reference; none of the three supplied citations fit, so it was left in place.
- **No API key remains in the repo** (scanned); all extractor scripts read keys from environment variables only.

## Deliverables
- `manuscript_build/main.tex`, `manuscript_build/main.pdf` (36 pp)
- `diabetes_pilot_REVISED_20260630.zip` (flat, Overleaf-ready), `diabetes_pilot_REVISED_20260630.pdf`
- `outputs/numbers_lockfile.md`, `outputs/phase1_numbers.json`, `outputs/gpt4o_stability.{csv,json}`, `outputs/auprc_ci_unified.{json,csv}`, `outputs/mcnemar_personalized_vs_baseline.txt`
- `VERIFICATION.md`
