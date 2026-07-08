# Diabetes Risk Prediction — LLM Extraction of Clinical Features from Free Text

**LLM Extraction of Clinical Features from Free Text: A Paired-Ground-Truth Feasibility Pilot for Diabetes Risk Screening**
Rithvik Hanumolu, Jinghang Tan, and Viktor Gruev.

A feasibility pilot that benchmarks how well large language models (Llama-3 and GPT-4o) recover
structured clinical variables from participants' free-text answers, validated against the *same
participants'* self-reported ground truth, and then tests whether those extracted features improve
a downstream diabetes-risk model. The headline contribution is the **per-feature extraction
benchmark (including negative results)**; the risk-prediction results are framed as illustrative and
underpowered (cohort N = 75, 5 positives).

## Repository layout

| Path | Contents |
|------|----------|
| `manuscript_build/` | The paper: `main.tex` (source) + `main.pdf` (compiled) and all figures (`fig*.png`). |
| `diabetes_pilot_REVISED_*.{pdf,zip}` | Compiled PDFs and Overleaf-ready project zips (dated build snapshots; the `…d` suffix is the latest). |
| `*.py` | Analysis and figure-generation code (extraction, model training/ablation, calibration, bootstrap CIs, etc.). Key entry points: `generate_figures.py`, `fair_comparison.py`, `median_arm_comparison.py`, `verify_phase345.py`, `regen_fig11_calibration.py`. |
| `figures/` | Generated matplotlib figures (PNG + PDF). |
| `outputs/`, `reviewer_response_outputs/` | Saved numeric artifacts (JSON/CSV) that the manuscript's numbers trace back to. |
| `Diabetes.csv` | Public CDC BRFSS 2015 dataset (`diabetes_012_health_indicators_BRFSS2015.csv`, 253,680 rows) used for training. |
| `survey_comparison_results.csv`, `gpt-4o_survey_comparison_results.csv`, `Clean Diabetes Survey.xlsx`, `gpt-4o_extracted_raw.json` | Prospective survey data (participant-level, keyed by anonymous UUID) and the LLM extraction outputs. |

## Data

- **Training data** is the public CDC BRFSS 2015 release (see `Diabetes.csv`), binarized from the
  three-class `Diabetes_012` target.
- **Survey data** is a prospectively collected cohort (N = 75) that supplied paired structured
  answers and free text. Records are keyed by anonymous participant UUIDs. "Ground truth" here means
  structured self-report, not clinical confirmation.

## Reproducing

Python with `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `shap`, and (for local extraction)
`openai` pointed at a local [Ollama](https://ollama.com) server. LLM extraction scripts read any API
key from the `OPENAI_API_KEY` **environment variable** — no keys are stored in this repo. The paper
compiles with [Tectonic](https://tectonic-typesetting.github.io/) (`tectonic manuscript_build/main.tex`).

## Notes

- **Trained model binaries (`*.pkl`) are not tracked** — each exceeds GitHub's 100 MB file limit and
  is fully regenerable from the code (RandomForest, seed 42, `n_estimators=200`, `class_weight="balanced"`).
- This is a preprint/working repository; the manuscript and IRB/data-availability determinations are
  the authors' responsibility.
