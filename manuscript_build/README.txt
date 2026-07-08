Diabetes screening pilot — preprint (median-imputed control + BRFSS decomposition
+ accuracy-vs-recall note + synthetic-attempt aside, all integrated)
====================================================================

HOW TO USE IN OVERLEAF
  1. New Project -> Upload Project -> select this .zip.
  2. Overleaf auto-detects main.tex as the main document.
  3. Compiler: pdfLaTeX (default). Compile twice if page refs look off.

FILES
  main.tex                         The full paper source (31 pages compiled).
  fig01.png ... fig11.png          Original Figures 1-11 (raster crops of the
                                   vector figures from your compiled PDF).
  fig_median_arm_comparison.png    Figure 12 (four-arm ROC + AUC, survey).
  fig_median_arm_recall.png        Figure 13 (positive-case detection, survey).

WHAT'S INTEGRATED IN THIS VERSION
  1. Table 7 (BRFSS holdout) extended with a median-imputed row (AUC 0.769),
     plus a new "Decomposing the combined effect" paragraph in Section 6.3
     showing that ~2/3 of the +0.073 combined Tier-2 gain comes from supplying
     ANY Tier-2 vector, and only ~1/3 from genuine patient-specific information
     (the oracle-vs-median gap IS resolvable at this sample size, unlike on
     the 75-person survey).
  2. A forward cross-reference added to the end of Section 6.2's "Joint
     reading" paragraph, tying the survey's null result to the powered BRFSS
     decomposition.
  3. A new "Why accuracy is not the metric to trust here" paragraph + Table 12
     in Section 6.4, showing the accuracy-vs-recall tradeoff recurs on both
     the BRFSS holdout and the survey (driven by class_weight="balanced"
     under imbalance, not by the higher-recall models being worse).
  4. A new Discussion paragraph describing an earlier, abandoned attempt at
     open-ended LLM feature generation (the "synthetic" augmentation), framed
     as a negative-result lesson that motivated the fixed Tier-2 schema —
     NOT as a positive finding, and without citing precise accuracy/AUC
     numbers for that abandoned dataset (see caveat below).

IMPORTANT CAVEAT — READ BEFORE SUBMITTING
  Three new numbers in this version (the BRFSS-holdout median-imputed AUC of
  0.769; the BRFSS-holdout accuracy/recall/precision figures in Table 12; and
  the qualitative claim about the abandoned synthetic-augmentation attempt)
  were supplied in chat and could not be independently verified against a
  saved script output. They are flagged with [TO VERIFY] markers in the text,
  consistent with the rest of the draft's convention. Before submission:
    - Confirm the median-imputed BRFSS row used the same bootstrap protocol
      (seed, n=2,000) as the existing Tier-1/Oracle rows in Table 6/7.
    - Confirm the Table 12 BRFSS accuracy/recall/precision figures and their
      threshold convention.
    - If you want to cite specific numbers for the abandoned synthetic
      augmentation attempt, first reconcile them against the existing
      repository audit, which states that dataset (augmented_diabetes_data.csv)
      was never formally evaluated and is 99.7%+ empty (only 3 of 14,372
      columns survive a completeness filter). A later chat message contained
      a polished four-arm metrics table for that same dataset that directly
      contradicts this audit; that table was deliberately NOT included here
      until the discrepancy is resolved.

OTHER NOTES
  * Figures 1-11 are raster images, not vector. If you still have the
    original fig*.pdf files, swap them in and point \includegraphics at the
    .pdf filenames for crisp vector output.
  * Orange [TO VERIFY] markers throughout are working-draft reminders; resolve
    and delete before submission.
