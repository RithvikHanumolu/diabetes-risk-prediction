# Final cleanup pass (six small fixes) — 2026-07-01 (second pass of the day)

Surgical pass on `manuscript_build/main.tex` (+ one legend line in `generate_figures.py`, Fig 11 only).
Compiler: **tectonic**. Build: **clean, 39 pp, 0 errors, 0 `??` in PDF text layer**, figures 1–12 sequential.
No analysis re-run; the only figure regenerated is Fig 11 (legend relocation).

## Changelog table

| # | File | Old → New | Notes |
|---|------|-----------|-------|
| 1 | `main.tex` Table 4 (§6.1), CholCheck row | Reading label `majority-positive ($n_{pos}$=45)` → `discriminates ($n_{pos}$=45)` | Only the CholCheck row. **AnyHealthcare's `majority-positive ($n_{pos}$=45)` left unchanged** (it genuinely is a majority-class default). HighChol untouched. Now consistent with §6.1 / §6.1.1 / Appendix D. |
| 2 | `main.tex` Limitation 6 | "age band 3.2 vs. 8.0**, i.e. ≈25–29 vs. ≈50–54**)" → "age band 3.2 vs. 8.0)" | Deleted the off-by-one year-range parenthetical (safe option). "BMI 23.4 vs. 28.4" and the fB values (54.0% / BMI 0.329 / Age 0.211) untouched. |
| 3 | `main.tex` §5.3 (in-text) | "(Meta AI, 2024)" → "(Grattafiori et al., 2024)" | Single in-text occurrence. Reference entry ("Grattafiori, A., et al. (Meta AI) (2024). The Llama 3 Herd of Models.") left unchanged. No other citation touched. |
| 4 | `main.tex` §1.4 | "The scarce **and, to our knowledge, uncommon** asset" → "The scarce asset" | Removed the near-synonym redundancy (default simpler cut). Rest of sentence intact. |
| 5 | `main.tex` abstract (Methods) + Fig 1 caption | "$n = 202{,}944$" → "$N = 202{,}944$" (both spots) | Matches §6.3 / Fig 12 (`N`) and `N = 75` / `N = 50,736`. Only these two spots; other 202,944 mentions (plain number in §4.1; `N` in SHAP text / Fig 12; "training rows = 202,944" in appendix) left as-is. **Fig 1 diagram image already shows "N=202,944 train"** — image not regenerated (only the caption differed). |
| 6 | `generate_figures.py` (calibration block, ~L546) + `manuscript_build/fig11.png` | `ax.legend(loc="upper left", …)` → `ax.legend(loc="lower right", …)` | Fig 11 legend was sitting on top of the "above/below diagonal = under/over-confident" annotation. Moved legend to the empty lower-right; annotation now fully readable top-left. **Only legend placement changed** — data, axes, colors, seed, DPI, size, and annotation position all identical. Regenerated Fig 11 only (standalone `regen_fig11_calibration.py`, exact mirror of the block). |

## Trap confirmation (Fix #1)
**AnyHealthcare's Table 4 Reading label was left unchanged** — it still reads `majority-positive ($n_{pos}$=45)` (source L564; text layer L762). Only the CholCheck row (L561; text layer L759) changed to `discriminates ($n_{pos}$=45)`. Verified before and after the edit.

## Stopped / needs author
- **None.** Every anchor matched; all six fixes landed. Fig 11 (the code-touching one) was cleanly isolable and regenerated without disturbing anything else, so the escape hatch was not needed.
- (No new issues noticed elsewhere. All previously-verified fixes and settled framing remain intact.)

## Out of scope — confirmed untouched
Profile-only-control caveat (author is writing it); abstract/length trimming; all previously-verified fixes
(qualified "highest AUPRC among the four named arms"; "CDC-derived release … binarized ourselves";
fB impurity 0.329/0.211/54.0%; "age ≤ 39/44 years"; income r = 0.03 for GPT-4o); and all settled framing
(benchmark = primary contribution; risk prediction illustrative/underpowered; "personalized-beats-oracle"
withdrawn; permutation test directional-only; Platt AUC-invariance automatic/uninformative).

## Verification results
- **Build:** tectonic, clean, **39 pp**, no new errors.
- **`??`:** **0** in the PDF text layer.
- **Spelling:** 0 British spellings (grepped -isation/colour/behaviour/normalis/labelled/centre/…); none introduced.
- **Per-fix (PDF text layer):** CholCheck = "discriminates", AnyHealthcare = "majority-positive" (unchanged);
  "≈25–29 vs. ≈50–54" gone, fB values intact; §5.3 = "(Grattafiori et al., 2024)", no in-text "(Meta AI, 2024)",
  reference entry intact; §1.4 = "The scarce asset"; abstract + Fig 1 caption = "N = 202,944"; Fig 11 legend/annotation
  no longer overlap.
- **Scope audit:** `diff` vs the last delivered `main.tex` (20260701c) = exactly 6 hunks, all six fixes, nothing else.
  Codebase: `generate_figures.py` = 1 line (calibration legend); new `regen_fig11_calibration.py`; regenerated only
  `figures/fig10_calibration.{png,pdf}` + `manuscript_build/fig11.png`.

## Deliverables
- `manuscript_build/main.tex`, `manuscript_build/main.pdf` (39 pp)
- `diabetes_pilot_REVISED_20260701d.zip` (flat, Overleaf-ready) + `diabetes_pilot_REVISED_20260701d.pdf`
  (also in `~/Downloads/`; Desktop simple-name copies `~/Desktop/PAPER.pdf`, `~/Desktop/PAPER_overleaf.zip`)
- `regen_fig11_calibration.py` (Fig 11 regeneration provenance)
