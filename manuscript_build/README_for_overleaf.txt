================================================================
 Diabetes Pilot — REVISED manuscript (final pass)
 How to compile in Overleaf + remaining human actions
================================================================

COMPILE
-------
1. Upload this entire zip to Overleaf ("New Project" -> "Upload Project").
2. Set the compiler to pdfLaTeX (Menu -> Compiler -> pdfLaTeX).
3. Click "Recompile". main.tex is the only source file; the bibliography is a
   manual list inside main.tex (no .bib needed). All figures are PNGs in the
   project root and referenced by exact filename.
   Compiles clean (33 pages) with pdfLaTeX / tectonic; only cosmetic
   "Overfull \hbox" warnings remain.

FILES
-----
main.tex  ............... full revised manuscript
fig01.png .. fig11.png .. result figures (fig10 removed; was redundant all-metrics chart)
fig15_two_model_extraction.png ... NEW: Llama-3 vs GPT-4o per-feature benchmark (Fig 14)
fig_median_arm_comparison.png, fig_median_arm_recall.png ... four-arm survey figures

REMAINING HUMAN ACTIONS (the only things between this draft and submission)
---------------------------------------------------------------------------
These appear as %TODO-HUMAN / %TODO-CITATION comments in main.tex (invisible in
the compiled PDF). Numbered checklist:

 1. [AFFILIATION] Insert author-1 affiliation (main.tex line ~33). Currently
    "Independent research program" placeholder.
 2. [AUTHORSHIP] Resolve authorship per ICMJE criteria; confirm V. Gruev's role
    is authorship vs. acknowledgment (footnote, line ~42).
 3. [IRB/ETHICS] Obtain a retrospective ethics exemption determination, or
    confirm the target venue accepts a no-IRB disclosure (Section 4.4, line ~333;
    Appendix G, line ~1244).
 4. [PROLIFIC AGE] Confirm Prolific age-screening was applied and no participant
    under 18 was enrolled (Section 4.4, line ~343).
 5. [CITATION] Add recent (2022-2025) GPT-4-class clinical-IE-from-patient-text
    references (Section 2, line ~180).
 6. [CITATION] Add cross-model / quantized-local-vs-hosted clinical-IE references
    (Section 2, line ~181).
 7. [CITATION] Add recent LLM-driven adaptive/conversational health-interview
    references (Section 2, line ~187).
 8. [FIG 1 REDRAW] Fig 1 is a static PNG with a baked-in title; redraw it to read
    "Simulated single-pass pipeline" and label the training split (202,944), per the
    %TODO-HUMAN note above its \figblock in main.tex. (LaTeX caption already corrected.)
 9. [CODE DEPOSIT] Deposit code to OSF/Zenodo and update the "code released" box
    in Appendix B before submission.

NOTE ON SHAP-GUIDANCE: the per-participant LLM-vs-RANDOM arm labels were not
preserved in the archived dataset, so SHAP-vs-random could not be tested. The
title and text were revised to present SHAP-guidance as a described (not
validated) design element; this is documented in Sections 3.3 and 8.
================================================================
