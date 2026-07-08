# CODE-FIX PASS — 2026-06-29

**Source edited:** `manuscript_build/main.tex` (the file the 2026-06-29 review ran against; newest manuscript).
**Compiler:** `tectonic` (pdfLaTeX-equivalent; `pdflatex` is not installed on this machine — noted per Phase 3).
**Result:** clean compile, **34 pages**, **0 errors, 0 undefined `\ref`, 0 `??`** in the PDF; only cosmetic `Overfull \hbox` + harmless "ICC profile not embedded" warnings (identical profile to the prior clean build). Figures auto-number 1–14 in reading order (the manuscript uses `\refstepcounter`/`\ref`, so the inserted figure renumbered everything after it automatically).

Every change below is grounded in a disk path. No number was fabricated.

---

## PHASE 1 — Computations (persisted)

### 1.1 McNemar (Personalized-vs-Baseline) — SAVED ✅
- **Output:** `outputs/mcnemar_personalized_vs_baseline.txt`
- **How:** reproduced the exact convention from `fair_comparison.py:179` (`mcnemar_test`: `.predict()` default 0.5 threshold; correctness-based discordance; `chi2=(|b-c|-1)^2/(b+c)`), applied to the saved per-participant probabilities in `reviewer_response_outputs/per_participant_probabilities_ALL75.csv` (no Ollama/GPT needed).
- **Result (matches the paper, value unchanged):**
  - Baseline vs Personalised: b=1, c=2 → **χ²=0.0000, p=1.0000**
  - Oracle vs Personalised: b=0, c=0 → **χ²=0.0000, p=1.0000**
- The paper's §6.4 claim ("McNemar χ²=0, p=1.0 for both comparisons") is now disk-backed. **No discrepancy** — value not changed.

### 1.2 GPT-4o extraction-stability (temp 0, 3 seeds) — SKIPPED (key unset) ⚠️
- `OPENAI_API_KEY` was **unset** at fix time. Per the strict key-handling rule: **did not run, did not hardcode any key, did not invent numbers.**
- Left a `%TODO-HUMAN` marker in §6.1.1 (immediately after the cross-model paragraph, before Table 5) describing the exact command (`benchmark_two_model.py` after a temp-0/3-seed GPT-4o re-extraction) and the expected outputs `outputs/gpt4o_stability.csv` / `.json`.

---

## PHASE 2 — Manuscript edits (all evidence-grounded)

### 2.3 Covariate-shift diagnostic integrated (0.719 → 0.595) ✅ — §6.3 (new paragraph + new Figure 7)
- **Source:** `reviewer_response_outputs/fix1_demographic_matched_brfss.csv`; figure `figures/fig14_covariate_shift_sanity.png` (copied into the build as `manuscript_build/fig16_covariate_shift.png`/`.pdf`).
- **Added** a bold paragraph "**Covariate-shift check: why the survey baseline is anomalous**" + `\figblock{fig16_covariate_shift.png}` (`\label{fig:covshift}`) at the end of §6.3.
- **Numbers inserted (verbatim from the CSV):**
  - Full holdout baseline 0.719 [0.713, 0.725]
  - Matched Age≤39, BMI<27 (n=3,793): baseline **0.595 [0.536, 0.657]**
  - Matched Age≤44, BMI<30 (n=7,309): baseline **0.650 [0.611, 0.687]**
- **Kept explicitly distinct from the +0.073 ablation:** both the paragraph and the figure caption state the diagnostic "is logically distinct from the Tier-2 ablation … The two quantities are not combined or compared." The +0.073 / 0.595 numbers are never merged.

### 2.4 Median-arm AUPRC fixed (0.326, the highest arm) ✅ — Table 6 + footnote + §6.4
- **Source (4 files):** `reviewer_response_outputs/median_arm_comparison.csv`, `two_model_downstream.json`, `synthetic_vs_real_master.csv`, and recomputed in `outputs/auprc_with_ci_allarms.json` (point=0.3262).
- **Table 6 (`tab:survey4arm`) row:** AUPRC cell `---` → **`0.326`**. (AUPRC-CI cell left `---`: see note.)
- **Table 6 footnote:** replaced "its AUPRC was not computed (`---`)" with a statement that 0.326 is **the highest of all four arms**, that a constant population vector is therefore no worse than extracted/ground-truth vectors on the imbalance-appropriate metric, and that this **reinforces** the no-patient-specific-gain reading.
- **§6.4 AUPRC-ordering paragraph:** added that the median arm attains the highest AUPRC (0.326 vs Personalized 0.250, Oracle 0.189), strengthening the noise/null framing.
- **Note on the AUPRC CI (honesty):** my paired bootstrap (seed 42, n=2,000) **exactly reproduces** the four existing AUPRC point estimates and two of the four existing CIs (Baseline, GPT-4o) to the last digit, but the Llama-3/Oracle CIs differ by ~0.01–0.02 (the original run used a different RNG ordering). To avoid inserting a CI computed under a subtly different protocol than the other rows, only the **point estimate** (which matches exactly across 4 files) was inserted; the AUPRC-CI cell stays `---`. This was a deliberate no-fabrication choice, not an oversight.

### 2.5 Synthetic-attempt claim corrected ✅ — §7
- **Why:** the old text ("the relevant outputs were not preserved") is contradicted by disk — `reviewer_response_outputs/synthetic_vs_real_master.csv` and `fig_synthetic_vs_real_*` preserve them.
- **New text:** the prototype "scored the model on the same sampled rows used to fit it — an in-sample evaluation with no held-out test set — so the resulting accuracy and AUC figures are methodologically invalid," retained "only as a qualitative negative-result lesson," and **its numeric metrics are deliberately excluded.**
- The void synthetic AUCs (0.767–0.779) remain **out** of the paper.

---

## PHASE 3 — Left alone, recompiled, packaged

- **3.6 `%TODO-CITATION` markers:** left in place untouched (§2) — verified being sourced separately.
- **3.7 Recompile:** clean (see header). Verified post-insertion: figures number 1→14 sequentially (covariate-shift = **Figure 7**; roc/pr/confusion/… auto-shifted +1); no dangling `\ref`; no `??`.
- **3.8 Deliverables (repo root):**
  - **Zip (flat, Overleaf-ready):** `diabetes_pilot_REVISED_20260629.zip` — 16 files: `main.tex` + 14 referenced figures (incl. new `fig16_covariate_shift.png`) + `README_for_overleaf.txt`. Verified to compile standalone from the extracted contents (34 pp, no errors).
  - **PDF:** `diabetes_pilot_REVISED_20260629.pdf` (compiled, 34 pp).
  - **New computation outputs:** `outputs/mcnemar_personalized_vs_baseline.txt`, `outputs/auprc_with_ci_allarms.json`.

---

## EXPLICITLY SKIPPED / FLAGGED (status at end of first pass — items 1–3 now CLOSED, see ADDENDUM)
1. ~~GPT-4o stability run~~ → **DONE** (Addendum A1).
2. ~~Median-arm AUPRC CI left `---`~~ → **DONE**, full column unified (Addendum A2).
3. ~~`%TODO-CITATION` ×3~~ → **2 of 3 filled with verified refs; marker-187 deliberately retained** (Addendum A3).
4. Pre-existing human `%TODO-HUMAN` items (IRB, ICMJE authorship, affiliation, OSF/Zenodo DOI, Prolific age-screening, OpenAI key rotation) are unchanged — out of scope for a code-fix pass.

---

# ADDENDUM — 2026-06-30 (user-supplied OpenAI key + AUPRC-CI directive + 3 verified citations)

Recompiles clean: **36 pages**, 0 errors, 0 undefined `\ref`, 0 `??`, figures auto-number **1–14** in reading order. Deliverables (`diabetes_pilot_REVISED_20260629.zip` / `.pdf`) rebuilt.

> **SECURITY:** the OpenAI key was pasted into chat (plaintext) → **compromised**. It was used only as an in-process env var (staged in session scratchpad at mode 600, **never** written to the repo, any script, or any output), the GPT-4o run completed, and the local copy was wiped. **Rotate this key now.**

### A1 — GPT-4o extraction-stability run ✅ (was skipped; key now provided)
- **Ran** `gpt-4o` at **temperature 0 across 3 seeds** (1,2,3), identical prompt/parser, same 75 paired records; free text from `/Users/.../Downloads/cleaned_diabetes_survey.csv`. 225 calls, 75/75 parse every run.
- **Outputs:** `outputs/gpt4o_stability.csv` (per-seed metrics), `outputs/gpt4o_stability.json` (mean/SD/min/max + per-feature exact-agreement).
- **Result (confirms the headline is reproducible, not a single-draw artifact):** HighChol $F_1$ = **0.727 in all three seeds (SD 0, 100% per-participant agreement)**; PhysHlth $r$ = 0.235 (SD 0.004); MentHlth $r$ = 0.261 (SD 0.075, range 0.18–0.36, always positive). Only low-base-rate/SES items wobble (DiffWalk $F_1$ SD 0.24 on 3 positives; Education $r$ ≈ 0 with sign flips). Written up as a new "**Extraction stability**" paragraph in §6.1.1 (replaced the A1 `%TODO-HUMAN`).
- *Note:* this is a temp-0 robustness check; it does **not** overwrite the paper's temp-0.2 headline numbers (0.67 / 0.28) — it corroborates their direction and shows the binary result is deterministic.

### A2 — AUPRC-CI column unified ✅ (directive: identify protocol, explain split, recompute)
- **Provenance found:** no single protocol/seed produced the four published AUPRC CIs. The repo's bootstrap is percentile (2.5/97.5), seed 42, simple resample with degenerate-resample skip, but **n differs** — `fair_comparison.py` uses **n=1000**; `verify_paper_numbers.py`/`benchmark_two_model.py` use **n=2000** (and `benchmark_two_model.py` emits AUPRC **point-only, no CI**, line 108). Diagnostic (`scratchpad/auprc_diag.py`):
  - Baseline `[0.027,0.680]` & GPT-4o `[0.068,0.781]` → reproduce **exactly** at n=2000 paired.
  - Llama `[0.048,0.653]` & Oracle `[0.047,0.520]` → reproduce under **neither**; their *upper* bounds match the old n=1000 run, *lower* bounds (0.048/0.047) match nothing current → **stale remnants of an earlier bootstrap.** The column was hand-assembled from ≥2 protocols. (This is exactly the split you predicted.)
- **Action (Step 4):** recomputed **all five** AUPRC CIs under **one documented protocol** — paired bootstrap, shared resample indices across arms, **seed 42, n=2000, 2.5/97.5 percentile, <2-class resamples discarded (1,987/2,000 valid)** — the same protocol the AUC column uses. Saved to **`outputs/auprc_ci_unified.{json,csv}`**. Verified: it reproduces all five **point** estimates exactly and the Baseline/GPT-4o CIs exactly.
- **Table 6 updated (all 5 rows, together):** Baseline 0.264 [0.027,0.680] *(unchanged)* · Median **0.326 [0.030,0.738]** *(was `---`)* · Llama 0.250 **[0.056,0.673]** *(was [0.048,0.653])* · GPT-4o 0.389 [0.068,0.781] *(unchanged)* · Oracle 0.189 **[0.057,0.530]** *(was [0.047,0.520])*.
- **Documented** the protocol in the Table 6 footnote **and** Methods §5.8 (replaced the inaccurate "stratified" wording, which the code never did). **Prose check:** the only occurrences of the old bounds were the two table cells — no body text cited them, so nothing else needed updating.

### A3 — Citations ✅ (addendum overrides "leave `%TODO-CITATION`")
- Manuscript uses a **manual References list (no `.bib`/`\cite`)**, so I adapted: added the 3 entries as `\item`s (alphabetical, after Cella) and wove **inline author-year** cites into §2 — `\cite{}` would not compile here.
- **Marker 180** (GPT-4-class clinical IE) → **Guevara et al. 2024** (npj Digit Med). **Marker 181** (cross-model / open-source) → **Le Guellec et al. 2024** (Radiology: AI) **+ Gu et al. 2025** (BMC Med Res Methodol). All three cited; §2 now frames the contribution as "prior work shows off-the-shelf open-source LLMs extract clinical features from free text [Le Guellec, Gu]; we extend with a paired-ground-truth local-vs-hosted benchmark."
- **Marker 187 deliberately retained.** It asks for *LLM-driven adaptive/conversational interview* work — none of the three supplied refs are about adaptive interviewing (they are extraction papers). Per "do NOT invent or add any citation beyond these three," I did **not** force-fit one; the `%TODO-CITATION` stays so you can supply an adaptive-questionnaire ref. **← only open citation item.**
- No unresolved-citation warnings; DOIs render for all three.

### Deliverables refreshed
`diabetes_pilot_REVISED_20260629.zip` (16 files, flat), `diabetes_pilot_REVISED_20260629.pdf` (36 pp), `CODE_FIX_PASS_20260629.md` (this file). New outputs: `outputs/gpt4o_stability.{csv,json}`, `outputs/auprc_ci_unified.{json,csv}`.

### Still open after this addendum
- **Marker-187** adaptive-interview citation (need a ref from you).
- Human gates unchanged: **rotate the OpenAI key (now)**, IRB/exemption, ICMJE authorship, OSF/Zenodo DOI, author-1 affiliation, Prolific age-screening confirmation.
