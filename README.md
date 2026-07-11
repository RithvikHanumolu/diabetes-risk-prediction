# Diabetes Risk Prediction — LLM Extraction of Clinical Features from Free Text

**LLM Extraction of Clinical Features from Free Text: A Paired-Ground-Truth Feasibility Pilot for Diabetes Risk Screening**
Rithvik Hanumolu, Jinghang Tan, and Viktor Gruev.

A feasibility pilot that benchmarks how well large language models (Llama-3 and GPT-4o) recover
structured clinical variables from participants' free-text answers, validated against the *same
participants'* self-reported ground truth, and then tests whether those extracted features improve
a downstream diabetes-risk model. The headline contribution is the **per-feature extraction
benchmark (including negative results)**; the risk-prediction results are framed as illustrative and
underpowered (cohort N = 75, 5 positives).

## Get the data first

The raw training data is **not** committed here (it's large and public). Download it and place it in
the repo root as `Diabetes.csv`:

- **Kaggle** (used in the paper): Teboul, A. (2021), *Diabetes Health Indicators Dataset (BRFSS 2015)* —
  <https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset>.
  Use the file **`diabetes_012_health_indicators_BRFSS2015.csv`** (253,680 rows) and save/rename it to
  `Diabetes.csv` in this directory.
- **Original source**: CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015 —
  <https://www.cdc.gov/brfss/annual_data/annual_2015.html>.

The scripts binarize the three-class `Diabetes_012` target to {0} vs {prediabetes, diabetes} and use
a stratified 80/20 split (`random_state=42`).

**What *is* committed:** all analysis/figure code, the manuscript, generated figures, the small
derived numeric outputs (`outputs/`, `reviewer_response_outputs/`, `*_results.csv`,
`augmented_diabetes_data_cleaned.csv`, …), and the prospective survey data. The large BRFSS-derived
`augmented_diabetes_data.csv` is also not committed — regenerate it from the code (see below).

## Environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy pandas scikit-learn scipy matplotlib seaborn shap openpyxl openai
```

LLM extraction runs against a local [Ollama](https://ollama.com) server (`llama3`) and/or the OpenAI
API. **No API keys are stored in this repo** — the OpenAI scripts read the key from the
`OPENAI_API_KEY` environment variable:

```bash
export OPENAI_API_KEY=...   # only needed to re-run GPT-4o extraction
ollama serve &              # only needed to re-run Llama-3 extraction (http://localhost:11434)
```

## Reproducing the results

All scripts read `Diabetes.csv` from the repo root and are seeded (`random_state=42`). Typical order:

**1 — Feature extraction from free text** (optional; extraction outputs are already committed)
- `llama.py`, `gpt4_extraction.py`, `extraction.py`, `testextraction.py`, `question&answer.py`,
  `real.py`, `agent.py`, `answer.py` — run an LLM over the survey free-text answers and write the
  extracted Tier-2 values (e.g. `gpt-4o_extracted_raw.json`, `survey_comparison_results.csv`,
  `gpt-4o_survey_comparison_results.csv`).
- `scrub_free_text.py` — strips raw free text from derived outputs; `data_quality_audit.py` — range-checks structured fields.

**2 — Core benchmark & downstream analysis**
- `fair_comparison.py` — trains the Baseline (Tier-1) and Oracle (Tier-1+2) random forests and runs the
  matched downstream comparison (McNemar, etc.).
- `benchmark_two_model.py` — the two-model (Llama-3 vs GPT-4o) per-feature extraction benchmark.
- `median_arm_comparison.py` — the four/five-arm survey comparison (Baseline / Median-imputed /
  Personalized / Oracle) with bootstrap AUC/AUPRC CIs.
- `profile_only_baseline.py` — the profile-only control (predict Tier-2 from the intake profile with no
  free text) used to separate reading from profile inference.
- `analysis_supplement.py` — Platt scaling / Brier calibration; `synthetic_vs_real_comparison.py` — the
  synthetic-vs-real check.

**3 — Figures**
- `generate_figures.py` — regenerates the figure set (ROC, PR, calibration, SHAP, confusion, pipeline…).
  Writes to `figures/`; the manuscript copies are in `manuscript_build/`.
- `regen_fig11_calibration.py`, `regen_fig4_canonical.py`, `regen_recall_fig.py`, `regen_phase6_figs.py`
  — regenerate individual figures without re-running the whole set.

**4 — Verification (recompute the paper's numbers)**
- `verify_phase345.py` — n reconciliation, BMI=10 leave-one-out, cohort/impurity stats.
- `save_fB_impurity.py` — Tier-1 baseline (fB) impurity importances used in Limitation 6.
- `verify_paper_numbers.py`, `quick_check.py`, `reviewer_response_analysis.py`, `remaining_fixes.py`,
  `phase6_exports.py` — spot-checks, reviewer-response analyses, and table/figure exports.

Saved artifacts every manuscript number traces to live in `outputs/` and `reviewer_response_outputs/`.

## Build the paper

Compiles with [Tectonic](https://tectonic-typesetting.github.io/):

```bash
tectonic manuscript_build/main.tex   # -> manuscript_build/main.pdf
```

## Repository layout

| Path | Contents |
|------|----------|
| `manuscript_build/` | The paper: `main.tex` + compiled `main.pdf` and all figures. |
| `diabetes_pilot_REVISED_*.{pdf,zip}` | Compiled PDFs / Overleaf project snapshots (the `…d` suffix is the latest). |
| `*.py` | Analysis, extraction, and figure-generation code. |
| `figures/` | Generated matplotlib figures (PNG + PDF). |
| `outputs/`, `reviewer_response_outputs/` | Small derived numeric artifacts (JSON/CSV). |
| survey CSVs, `Clean Diabetes Survey.xlsx`, `gpt-4o_extracted_raw.json` | Prospective survey data (participant-level, anonymous UUID) + LLM extraction outputs. |

## Notes on data & reproducibility

- **`Diabetes.csv` (raw BRFSS) and `augmented_diabetes_data.csv` are not tracked** — large and
  public/derivable. Download BRFSS as above; regenerate the augmented set from the code.
- **Trained model binaries (`*.pkl`) are not tracked** — each exceeds GitHub's 100 MB limit and is
  fully regenerable (RandomForest, seed 42, `n_estimators=200`, `class_weight="balanced"`).
- **Survey data** is a prospectively collected cohort (N = 75) keyed by anonymous participant UUIDs;
  "ground truth" means structured self-report, not clinical confirmation.
- This is a preprint/working repository; the manuscript and IRB/data-availability determinations are
  the authors' responsibility.
