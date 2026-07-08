# MANUSCRIPT_CHANGES_APPLIED.md

Final manuscript pass. Source: `manuscript_build/main.tex` (started from
`diabetes_pilot_preprint_overleaf_CORRECTED.zip`, which already carried the earlier
numeric/CI/bibliography reconciliation). Compiles clean (tectonic/pdfLaTeX, 33 pages, only
cosmetic overfull-hbox warnings).

## 1. PAPER_CHANGES.md — applied / not applied / partial
| Item | Status | Note |
|---|---|---|
| Verified-numbers ledger (n, CIs, ablation, vector-dist, perms, cohort) | APPLIED | CI/number corrections were already in the corrected base; re-verified |
| Markers resolved (`\tv`/`\nd`/PLACEHOLDER) | APPLIED | 0 markers in compiled PDF; macros neutralized; human items → `%TODO-HUMAN` |
| Script-name correction (§5.7, Appendix B) | APPLIED | single-driver claim replaced with 6-script list |
| n standardization (202,944 / 50,736 / 253,680) | APPLIED | verified by `verify_phase345.py`; consistent in §4.1/§5.7/Tables |
| "closed loop" → "simulated single-pass" | APPLIED | §1.3, §1.4, §7, §9, abstract (0 "closed-loop" remain) |
| Consent + anonymization (§4.4, App G) | APPLIED | verified field list retained; venue text added; human confirms flagged |
| BMI=10 leave-one-out (§8) | APPLIED | with/without deltas added; primary = full N=75 |
| Cohort–task mismatch (§8) | APPLIED | elevated to first-order threat with 30.3% / p=0.873 / p=0.179 |
| Two-model benchmark (Phase 1 / §6.1.1) | APPLIED | new subsubsection + Table 4b + Fig 14 |
| SHAP-guidance resolution | APPLIED (Branch C) | see §2 below |
| AUPRC-primary fix | APPLIED | §6.4 reframed; §7 discussion |
| §6.4 condensation | APPLIED | 4 reasons tightened to one paragraph |
| Multiplicity prespecification (§5.6) | APPLIED | primary test named; (secondary)/(primary) labels |
| 2×2 predictive/extractable table (§7) | APPLIED | Table 13 |
| Fig 5 annotation removal | APPLIED | regenerated fig05.png (no +0.277), CI legend, caption added |
| Related-work gaps (§2) | APPLIED | 1 contextual sentence + 3 `%TODO-CITATION` (no fake cites) |
| Reproducibility checklist (App B) | APPLIED | boxes updated for two-model + per-participant + env-pinned |
| Figure renumber (8g) | NOT APPLIED | doc uses HARDCODED figure/table numbers (no `\ref`); a partial renumber would break more than it fixes and risk a non-compiling doc. Deliberately deferred — see "Scope decisions". |
| Move Fig 3 to appendix (8c) | NOT APPLIED | same hardcoded-numbering risk; low scientific value; deferred |
| Violin → strip plot (8e) | NOT APPLIED | requires regenerating fig07 from raw; deferred (caption not relied on for distributional claims) |
| §6.2 GPT-4o p-value (7b) | APPLIED (in §6.1.1) | GPT-4o p=0.073 reported in cross-model section rather than duplicated |

## 2. Title change — BRANCH C (arm labels genuinely unrecoverable)
PAPER_CHANGES.md confirmed LLM-vs-RANDOM arm labels are not preserved in any data file, the app
source is absent, and there is no git history. Took **Branch C**:
- New title: **"LLM Extraction of Clinical Features from Free Text: A Paired-Ground-Truth Feasibility Pilot for Diabetes Risk Screening."**
- SHAP-guidance demoted to a described, untested design element (§3.3, §5.2) with the exact
  reproducibility statement (LLM free-generation conditioned on ranked SHAP drivers; not a
  deterministic lookup table). §8 limitation states SHAP-vs-random was untestable.

## 3. Abstract
Structured rewrite complete (Background / Objective / Methods / Results / Conclusions). ~330 words.
Leads with the two-model benchmark + powered +0.073; presents +0.106 only as the inflated upper bound.

## 4. New content
- **§6.1.1 "Cross-model validation of the extraction benchmark"** — YES.
- Model used: **GPT-4o** (75/75 parse vs Llama-3 73/75), identical prompt/parser.
- One-line finding: **the extraction failure is largely model-dependent, not fundamental** — GPT-4o
  recovers numeric counts (MentHlth r 0→0.28, PhysHlth 0→0.18), DiffWalk (0→0.33 rec), HighChol F1
  (0.33→0.67); residual failures = rare events (untestable) + non-verbalized socioeconomic items.

## 5. Sections shortened
- §6.4 survey case study: ~430 words (4-bullet itemize + 2 paragraphs) → ~210 words (one paragraph),
  AUPRC-primary framing retained, withdrawal-of-oracle-claim retained, pointers to Table 8/Figs 5–6.

## 6. Figures
| Figure | Action |
|---|---|
| fig05 (survey ROC) | UPDATED — regenerated without "ΔAUC=+0.277" annotation; AUC + 95% CI in legend; caption added (AUPRC reversal note) |
| fig15_two_model_extraction (Fig 14) | ADDED — Llama-3 vs GPT-4o per-feature (binary F1 / numeric r) |
| fig10 (all-metrics bar chart) | REMOVED — redundant with Tables 8–9; no in-text reference |
| fig01–04, 06–09, 11, median-arm ×2 | unchanged |
| Full renumbering (8g) | NOT done — hardcoded numbering; see Scope decisions |

## 7. Tables
| Table | Action |
|---|---|
| Table 4b (two-model benchmark) | ADDED (§6.1.1) |
| Table 13 (2×2 predictive/extractable routing) | ADDED (§7) |
| Table 10 (per-positive risk) | REMOVED — folded into Fig 8 caption (8f); no in-text reference |
| Tables 1–9, 11, 12 | unchanged (numbers already verified) |

## 8. Compile status
**CLEAN.** tectonic (pdfLaTeX-equivalent), 33 pages. Only cosmetic `Overfull \hbox` warnings and
harmless "ICC profile not embedded" notices on PNGs. 0 errors. 0 `[TO VERIFY]`/`[NEEDED]`/
`[PLACEHOLDER]` in the compiled PDF. Standalone compile from the zip contents verified.

## 9. %TODO-HUMAN items (only things between this draft and submission)
1. Author-1 affiliation (line ~33) — placeholder inserted.
2. Authorship per ICMJE / Gruev role (footnote, line ~42).
3. IRB exemption determination or venue policy confirmation (§4.4 line ~333; App G line ~1244).
4. Confirm Prolific age-screening / no minors (§4.4 line ~343).
5–7. Three `%TODO-CITATION` in §2 (GPT-4-class clinical IE; cross-model IE; LLM adaptive interviews) — no fake citations inserted.
8. Deposit code to OSF/Zenodo and tick the "code released" box (App B).
**Also: rotate the OpenAI API key used for the GPT-4o run — it was pasted into chat.**

## 10. Zip location
`/Users/rithvikhanumolu/Downloads/diabetes_pilot_REVISED_20260624.zip`
(flat Overleaf project: main.tex + 13 referenced figures + README_for_overleaf.txt; compiles on upload.)

## Scope decisions (full transparency)
The document hardcodes every figure/table number as literal text ("Figure 12", "Table 8") rather than
`\label`/`\ref`. A global renumber (Phase 8g) would require rewriting ~40 literal references by hand
with high risk of an inconsistent, non-compiling result — directly against the prime requirement that
the document compile cleanly. I therefore prioritized: (a) a clean-compiling doc, (b) all
content-critical scientific changes, (c) the safe, reference-free figure/table cuts (Fig 10, Table 10).
The remaining figure cosmetics (renumber 8g, move Fig 3 to appendix 8c, violin→strip 8e) are deferred
and flagged here rather than applied half-way.
