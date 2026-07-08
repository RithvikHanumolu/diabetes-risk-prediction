# Six-fix consistency pass — 2026-07-01

Surgical editorial pass on `manuscript_build/main.tex`. Compiler: **tectonic** (`pdflatex` not
installed). Build: **clean, 39 pp, 0 errors, 0 `??` in PDF text layer**, figures 1–12 sequential.
No figures regenerated (editorial only). No stochastic/expensive analysis re-run except the
permitted read-only impurity lookup for Fix #3.

## Changelog table

| # | File | Old → New | Source of truth | Twins also fixed |
|---|------|-----------|-----------------|------------------|
| 1 | `main.tex` §Table 6 footnote + §6.4 | "highest of **all five arms**" / "highest AUPRC of **any arm**" → "highest **among the Baseline, Median-imputed, Llama-3-Personalized, and Oracle arms** (GPT-4o's Personalized reaches 0.389)" / "highest AUPRC **among the four Llama-side arms**" | Table 6: GPT-4o Personalized AUPRC 0.389 > Median 0.326 | Both hits fixed (footnote L778, §6.4 L1003). Abstract has no echo (grep 0.326/0.389 clean). |
| 2 | `main.tex` §4.1 | "widely circulated **balanced-binary** derived release" → "widely circulated **CDC-derived release (`diabetes_012_health_indicators_BRFSS2015.csv`, 253,680 rows), which we binarize ourselves from its three-class label**" | Reference entry (Teboul 2021, 253,680 rows) + §5.1 (84/16 imbalance) | Only §4.1 descriptor was wrong. §5.1 `class_weight="balanced"`, 84.2/15.8, and reference entry left unchanged (all correct). |
| 3 | `main.tex` Limitation 6 | "**30.3%** … ($f_B$: BMI **0.174**, Age **0.129**; `phase345_results.json`)" → "**54.0%** … ($f_B$: BMI **0.329**, Age **0.211**; `outputs/fB_impurity_importances.json`)" | Deterministic read of `base_m.feature_importances_` (fB, Tier-1, seed 42, n_estimators=200, class_weight="balanced") — see `save_fB_impurity.py` | Single location. Fig 12 caption left as "Oracle model" (it correctly shows fA). Citation redirected from the Oracle artifact to the new fB artifact. |
| 4 | `main.tex` §6.1 + Appendix "Extraction-evaluation details" | §6.1: CholCheck was lumped with AnyHealthcare as majority-positive "defaults to yes → high recall" → CholCheck split out (recall **moderate 0.47**, precision 0.78, TP 21/FP 6, **not** an all-positive default, discriminates, foreshadows §6.1.1); AnyHealthcare keeps "defaults to yes → recall 1.00, 29 FP". Appendix: "majority-positive rather than genuine skill: AnyHealthcare, **CholCheck**" → CholCheck removed from that list, noted as a genuine discriminator. | Table 4 (CholCheck recall 0.47, TP 21, FP 6, precision 0.78) + §6.1.1 (+0.38 over profile-only) | Appendix twin (L1443–44) fixed. §6.1.1 left unchanged (verified). |
| 5 | `main.tex` §6.3 (×2) + Fig 7 caption | "**Age band** ≤ 39" / "**Age band** ≤ 44" → "**age ≤ 39 years**" / "**age ≤ 44 years**" | `remaining_fixes.py` L98/L105: filter `Age <= 4` (band 4 = 35–39 yr) and `Age <= 5` (band 5 = 40–44 yr), labeled "Age≤39"/"Age≤44"; matches Fig 7 axis | All 3 hits fixed (L968, L970, L986). Other "age band N" uses (band means 5.6/3.0/3.2/8.0, modal 18–24) are correct ordinal values, left untouched. |
| 6 | `main.tex` Discussion ("central tension") | "barely recoverable from text, $r = 0.14$" → "barely recoverable from text, $r = 0.03$ **for GPT-4o**" | Routing table rests on GPT-4o (the stronger extractor); GPT-4o income r = 0.03 | Routing-table caption, abstract, §6.1.1 (all 0.03) left unchanged. Llama-3's 0.141/0.14 in the extraction table + §6.1.1 dual-label ("0.03 vs. 0.14") left untouched. |

## Fix #3 — impurity values read (deterministic lookup)

Reproduced `verify_phase345.py` training config exactly (seed 42, n_estimators=200,
class_weight="balanced", Diabetes.csv 80/20 stratified split). Saved to
`outputs/fB_impurity_importances.json` (provenance: `save_fB_impurity.py`).

- **fB (Tier-1 baseline, 10 features):** BMI = **0.329**, Age = **0.211**, BMI+Age share = **54.0%**.
- **fA (Oracle, 21 features) sanity check:** BMI = **0.1742**, Age = **0.1289**, share = **30.3%** →
  **reproduces Fig 12's 0.174 / 0.129: TRUE.** This confirms Fig 12 is the Oracle and that
  Limitation 6 had grabbed the Oracle's numbers while labeling them $f_B$.

**Fix #3 flag for author (per contract):** fB's BMI+Age concentration is **54.0%, not ~30%**. The
premise of Limitation 6 ("the baseline over-relies on BMI/Age") therefore holds *even more strongly*
for the real $f_B$ than the number originally (mis)cited — the argument is strengthened, not broken,
so no interpretive rewrite was needed. Flagging only because the number moved 30.3% → 54.0%; the
surrounding interpretive sentence is left for Rithvik if he wants to reflect the larger figure.

## Stopped / needs author

- **Fix #3 flag** (above): fB concentration is 54.0%, not ~30%; argument preserved/strengthened, no rewrite made.
- No search anchor failed to match; every fix landed. No value could not be obtained.

## Out of scope — confirmed untouched (scope audit: `diff` vs prior delivered main.tex)

Exactly the six fixes changed (10 diff hunks: Fix #5 ×3, Fix #4 ×2, Fix #1 ×2, Fixes #2/#3/#6 ×1).
Untouched: analytical caveat #7 (profile-only equal-inference assumption), §6.1.1, the reference
entry, §5.1 `class_weight` text, the 84.2/15.8 numbers, Fig 12 "Oracle" caption, polish items
#8–12, all settled-framing decisions (per-feature benchmark as primary contribution; risk prediction
illustrative/underpowered; "personalized beats oracle" withdrawn; permutation test suggestive only;
Platt-scaling AUC invariance).

## Verification results

- **Build:** tectonic, clean, **39 pp**, no new errors.
- **`??`:** **0** in the PDF text layer.
- **Spelling:** 0 British spellings introduced; 0 "Personalised" in source.
- **Claim re-checks (PDF text layer):** no unqualified "highest AUPRC of all five/any arm"; no
  "balanced-binary" describing the dataset; Limitation 6 shows 54.0% / 0.329 / 0.211 for $f_B$ and
  Fig 12 still labeled Oracle; §6.1 no longer calls CholCheck a majority-positive default and §6.1.1
  is unchanged; no "age band ≤ [year]" strings remain; income r is consistent (0.03 for GPT-4o
  throughout the Discussion, with the one explicit dual-label preserved).
- **Scope audit:** clean (only the six-fix spans changed).

## Deliverables

- `manuscript_build/main.tex`, `manuscript_build/main.pdf` (39 pp)
- `diabetes_pilot_REVISED_20260701c.zip` (flat, Overleaf-ready) + `diabetes_pilot_REVISED_20260701c.pdf`
  (also in `~/Downloads/`; Desktop simple-name copies `~/Desktop/PAPER.pdf` and `~/Desktop/PAPER_overleaf.zip`)
- `outputs/fB_impurity_importances.json` (Fix #3 artifact) + `save_fB_impurity.py` (provenance)
