"""
Fair Personalized vs. Baseline Diabetes Risk Prediction Comparison
===================================================================
Design for peer-reviewed publication.

Research Question:
    Can a SHAP-driven, LLM-facilitated personalized questionnaire pipeline
    elicit clinically informative features that improve diabetes risk
    stratification beyond a standard screening model?

Datasets:
    Training  — CDC BRFSS 2015 public dataset (Diabetes.csv, ~253,000 respondents).
                Provides large-scale statistical power for model training.
    Test      — Prospectively collected survey (cleaned_diabetes_survey.csv, N=75).
                Real participants who completed the personalized questionnaire;
                both structured BRFSS-encoded features AND free-text answers to
                personalized follow-up questions are available, enabling direct
                comparison of baseline vs. personalized predictions on real data.

Feature Tiers (BRFSS 2015):
    Tier 1 — Basic Screening (10 features, Baseline model inputs):
        Immediately available from a standard health form or EHR.
        HighBP, BMI, Smoker, PhysActivity, Fruits, Veggies,
        HvyAlcoholConsump, GenHlth, Sex, Age

    Tier 2 — Extended Clinical History (11 features, Personalized model):
        Require targeted follow-up questions; collected via personalized Q&A.
        HighChol, CholCheck, Stroke, HeartDiseaseorAttack,
        AnyHealthcare, NoDocbcCost, MentHlth, PhysHlth,
        DiffWalk, Education, Income

Experimental Protocol (train/test discipline never violated):
    1.  Stratified 80/20 split of BRFSS (random_state=42).
    2.  Baseline model:     RF trained on Tier 1 BRFSS → evaluated on survey.
    3.  Oracle model:       RF trained on Tier 1+2 BRFSS ground truth →
                            evaluated on survey using ground-truth Tier 2.
                            (Upper bound — as if Tier 2 were always known.)
    4.  Personalized model (the contribution):
          - Same RF as oracle (trained on BRFSS Tier 1+2).
          - On survey test set: LLM parses each participant's free-text answers
            to personalized follow-up questions (q1–q5) and infers Tier 2
            feature values in BRFSS encoding.
          - Evaluated using those LLM-inferred Tier 2 values.
    5.  All three models compared on the SAME 75 survey participants.
    6.  Bootstrap 95% CIs (n=1000). McNemar's test. AUC-ROC + AUPRC reported.
    7.  LLM inference accuracy per Tier 2 feature reported vs. ground truth.

Note on prospective collection:
    Survey participants answered 5 personalized follow-up questions generated
    by the SHAP-driven pipeline. Their free-text responses are parsed here by
    the LLM to extract structured Tier 2 feature values. Ground-truth Tier 2
    values (also collected in the survey) serve as the validation reference.
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import json
import re
import gc
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, classification_report,
)
import shap
import openai
import joblib

# ── Configuration ─────────────────────────────────────────────────────────────
BRFSS_PATH        = "Diabetes.csv"
SURVEY_PATH       = "/Users/rithvikhanumolu/Downloads/cleaned_diabetes_survey.csv"
OLLAMA_BASE_URL   = "http://localhost:11434/v1/"
OLLAMA_MODEL_NAME = "llama3"
RANDOM_STATE      = 42
TEST_SIZE         = 0.20
N_BOOTSTRAP       = 1000

# ── Feature Tier Definitions ──────────────────────────────────────────────────
TIER1 = [
    "HighBP", "BMI", "Smoker", "PhysActivity",
    "Fruits", "Veggies", "HvyAlcoholConsump",
    "GenHlth", "Sex", "Age",
]
TIER2 = [
    "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack",
    "AnyHealthcare", "NoDocbcCost", "MentHlth", "PhysHlth",
    "DiffWalk", "Education", "Income",
]

# Survey → BRFSS column name mapping (same features, different casing)
SURVEY_COL_MAP = {
    "highbp": "HighBP", "highchol": "HighChol", "cholcheck": "CholCheck",
    "bmi": "BMI", "smoker": "Smoker", "stroke": "Stroke",
    "heartdiseaseorattack": "HeartDiseaseorAttack", "physactivity": "PhysActivity",
    "fruits": "Fruits", "veggies": "Veggies", "hvyalcoholconsump": "HvyAlcoholConsump",
    "anyhealthcare": "AnyHealthcare", "nodocbccost": "NoDocbcCost",
    "genhlth": "GenHlth", "menthlth": "MentHlth", "physhlth": "PhysHlth",
    "diffwalk": "DiffWalk", "sex": "Sex", "age": "Age",
    "education": "Education", "income": "Income",
}

# BRFSS encoding guide passed to the LLM for structured extraction
TIER2_ENCODING = {
    "HighChol":             "binary  0 = no high cholesterol, 1 = high cholesterol",
    "CholCheck":            "binary  0 = no cholesterol check in past 5 years, 1 = had check",
    "Stroke":               "binary  0 = never had stroke, 1 = have had stroke",
    "HeartDiseaseorAttack": "binary  0 = no coronary heart disease / heart attack, 1 = yes",
    "AnyHealthcare":        "binary  0 = no health insurance / coverage, 1 = has coverage",
    "NoDocbcCost":          "binary  0 = could see doctor when needed, 1 = could not due to cost",
    "MentHlth":             "integer 0–30: days in past 30 days mental health was not good",
    "PhysHlth":             "integer 0–30: days in past 30 days physical health was not good",
    "DiffWalk":             "binary  0 = no serious difficulty walking / climbing stairs, 1 = yes",
    "Education":            "integer 1–6 (1=no school, 2=grades 1–8, 3=grades 9–11, "
                            "4=grade 12/GED, 5=some college, 6=college graduate)",
    "Income":               "integer 1–8 (1=<$10k, 2=$10–15k, 3=$15–20k, 4=$20–25k, "
                            "5=$25–35k, 6=$35–50k, 7=$50–75k, 8=>$75k)",
}

BINARY_TIER2 = {"HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack",
                "AnyHealthcare", "NoDocbcCost", "DiffWalk"}

# ── Helpers ───────────────────────────────────────────────────────────────────
def clip_tier2(feat, val):
    try:
        val = float(val)
    except (TypeError, ValueError):
        val = 0.0
    if feat in BINARY_TIER2:
        return int(np.clip(round(val), 0, 1))
    if feat in ("MentHlth", "PhysHlth"):
        return int(np.clip(round(val), 0, 30))
    if feat == "Education":
        return int(np.clip(round(val), 1, 6))
    if feat == "Income":
        return int(np.clip(round(val), 1, 8))
    return int(round(val))


def evaluate_metrics(y_true, y_pred, y_prob, label=""):
    acc   = accuracy_score(y_true, y_pred)
    prec  = precision_score(y_true, y_pred, zero_division=0)
    rec   = recall_score(y_true, y_pred, zero_division=0)
    f1    = f1_score(y_true, y_pred, zero_division=0)
    auc   = roc_auc_score(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    print(f"\n{'='*64}")
    print(f"  {label}")
    print(f"{'='*64}")
    print(f"  Accuracy       : {acc:.4f}")
    print(f"  Precision      : {prec:.4f}")
    print(f"  Recall (Sens.) : {rec:.4f}")
    print(f"  F1             : {f1:.4f}")
    print(f"  AUC-ROC        : {auc:.4f}")
    print(f"  AUPRC          : {auprc:.4f}")
    print(classification_report(y_true, y_pred,
                                target_names=["No Diabetes", "Diabetes"],
                                zero_division=0))
    return {"accuracy": acc, "precision": prec, "recall": rec,
            "f1": f1, "auc": auc, "auprc": auprc}


def bootstrap_metric(y_true, y_pred, y_prob, fn, n=1000, rs=42):
    rng = np.random.RandomState(rs)
    yt, yp, ypr = np.array(y_true), np.array(y_pred), np.array(y_prob)
    scores = []
    for _ in range(n):
        idx = rng.randint(0, len(yt), len(yt))
        try:
            scores.append(fn(yt[idx], yp[idx], ypr[idx]))
        except Exception:
            pass
    s = np.array(scores)
    return float(np.mean(s)), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def mcnemar_test(y_true, pred_a, pred_b):
    yt = np.array(y_true)
    b = int(np.sum((np.array(pred_a) == yt) & (np.array(pred_b) != yt)))
    c = int(np.sum((np.array(pred_a) != yt) & (np.array(pred_b) == yt)))
    if b + c == 0:
        return 0.0, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p    = 1 - stats.chi2.cdf(chi2, df=1)
    return float(chi2), float(p)


# ── Load and train on BRFSS ───────────────────────────────────────────────────
print("=" * 64)
print("  STEP 1 — Load BRFSS and train models")
print("=" * 64)
brfss = pd.read_csv(BRFSS_PATH)
print(f"  BRFSS shape: {brfss.shape}")

X_brfss = brfss.drop("Diabetes_012", axis=1)
y_brfss = brfss["Diabetes_012"].apply(lambda v: 0 if v == 0 else 1)
print(f"  BRFSS class distribution: {y_brfss.value_counts(normalize=True).round(3).to_dict()}")

X_train, _, y_train, _ = train_test_split(
    X_brfss, y_brfss, test_size=TEST_SIZE,
    random_state=RANDOM_STATE, stratify=y_brfss,
)
print(f"  Training on {len(X_train):,} BRFSS rows (80% stratified split)")

# Baseline model — Tier 1 features only
print("\n  Training BASELINE model (Tier 1)...")
baseline_model = RandomForestClassifier(
    n_estimators=200, random_state=RANDOM_STATE,
    class_weight="balanced", n_jobs=-1,
)
baseline_model.fit(X_train[TIER1], y_train)

# Oracle / Personalized model — Tier 1 + Tier 2
print("  Training ORACLE/PERSONALIZED model (Tier 1+2)...")
oracle_model = RandomForestClassifier(
    n_estimators=200, random_state=RANDOM_STATE,
    class_weight="balanced", n_jobs=-1,
)
oracle_model.fit(X_train[TIER1 + TIER2], y_train)
print("  Models trained.")

# Training-set medians for Tier 2 — fallback when LLM fails to extract a value
tier2_medians = X_train[TIER2].median().to_dict()

# ── Load survey data ──────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("  STEP 2 — Load prospectively collected survey (N=75)")
print("=" * 64)
survey_raw = pd.read_csv(SURVEY_PATH)
print(f"  Survey shape: {survey_raw.shape}")
print(f"  Label distribution: {survey_raw['label'].value_counts().to_dict()}")

# Rename columns to BRFSS CamelCase
survey = survey_raw.rename(columns=SURVEY_COL_MAP)
survey["target"] = survey["label"].map({"No": 0, "Yes": 1})
print(f"  Positive (diabetes) cases: {survey['target'].sum()}")

# Check for any missing feature values
feature_nulls = survey[TIER1 + TIER2].isnull().sum().sum()
if feature_nulls > 0:
    print(f"  Warning: {feature_nulls} null feature values — filling with training medians")
    for feat in TIER1:
        survey[feat] = survey[feat].fillna(X_train[feat].median())
    for feat in TIER2:
        survey[feat] = survey[feat].fillna(tier2_medians[feat])

# Collect text answers for each participant
answer_cols = ["q1", "q2", "q3", "q4", "q5"]
survey_answers = survey_raw[answer_cols].copy()

# ── Batch SHAP on survey Tier 1 features (for LLM context) ───────────────────
print("\n  Computing SHAP values on survey Tier 1 features...")
shap_explainer = shap.TreeExplainer(baseline_model)
shap_vals_survey = shap_explainer(survey[TIER1])
print("  SHAP done.")

# ── Ollama client ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("  STEP 3 — LLM extracts Tier 2 features from survey text answers")
print("=" * 64)
try:
    client = openai.OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    print(f"  Ollama client initialised at {OLLAMA_BASE_URL}")
except Exception as e:
    raise RuntimeError(f"Cannot connect to Ollama: {e}")

encoding_guide_str = "\n".join(
    f"  {k}: {v}" for k, v in TIER2_ENCODING.items()
)

# ── Per-participant LLM extraction ────────────────────────────────────────────
records = []

for i in range(len(survey)):
    print(f"  [{i+1:>3}/{len(survey)}]", end="  ", flush=True)

    row        = survey.iloc[i]
    row_t1     = {f: float(row[f]) for f in TIER1}
    row_gt     = {f: float(row[f]) for f in TIER2}   # ground truth — NOT given to LLM
    true_lbl   = int(row["target"])
    base_prob  = float(baseline_model.predict_proba(
        pd.DataFrame([row_t1])
    )[0, 1])

    # SHAP context for this participant
    sv = shap_vals_survey[i].values
    if sv.ndim == 2:
        sv = sv[:, 1]
    shap_impact = dict(zip(TIER1, sv.astype(float)))
    top5 = sorted(shap_impact.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
    top5_str = ";  ".join(
        f"{k} {'↑' if v > 0 else '↓'}{abs(v):.3f}" for k, v in top5
    )

    # Collect non-null text answers from q1–q5
    raw_answers = survey_answers.iloc[i]
    answers_parts = []
    for j, col in enumerate(answer_cols, start=1):
        val = raw_answers[col]
        if pd.notna(val) and str(val).strip():
            answers_parts.append(f"  Answer {j}: {str(val).strip()}")
    answers_text = "\n".join(answers_parts) if answers_parts else "  (no text answers provided)"

    prompt = f"""You are a clinical NLP system that extracts structured health features from
patient-provided free-text survey responses.

A diabetes risk screening participant completed a basic intake form (Tier 1 data below)
and provided free-text answers to personalized follow-up questions. Your task is to
extract structured BRFSS-encoded Tier 2 feature values from those answers.

──────────────────────────────────────────────────────────────────
PARTICIPANT TIER 1 PROFILE (structured intake):
{json.dumps(row_t1, indent=2)}

BASELINE DIABETES RISK PROBABILITY: {base_prob:.3f}
TOP SHAP DRIVERS (features most influencing the baseline risk score):
{top5_str}

──────────────────────────────────────────────────────────────────
PARTICIPANT FREE-TEXT ANSWERS TO PERSONALIZED FOLLOW-UP QUESTIONS:
{answers_text}

──────────────────────────────────────────────────────────────────
TIER 2 FEATURES TO EXTRACT (output integer values matching BRFSS encoding):
{encoding_guide_str}

──────────────────────────────────────────────────────────────────
INSTRUCTIONS:
1. Read the free-text answers carefully for any direct or implied information about each Tier 2 feature.
2. If a feature is explicitly mentioned (e.g. "I have high cholesterol", "my cholesterol was 200"),
   use that information directly.
3. If a feature is not mentioned, infer the most clinically plausible value from the participant's
   overall Tier 1 profile and any contextual clues in their answers.
4. All output values must be integers matching the BRFSS encoding above.

Output ONLY the JSON object between the delimiters, with no additional text:

JSON_START
{{
  "HighChol": <integer>,
  "CholCheck": <integer>,
  "Stroke": <integer>,
  "HeartDiseaseorAttack": <integer>,
  "AnyHealthcare": <integer>,
  "NoDocbcCost": <integer>,
  "MentHlth": <integer 0-30>,
  "PhysHlth": <integer 0-30>,
  "DiffWalk": <integer>,
  "Education": <integer 1-6>,
  "Income": <integer 1-8>
}}
JSON_END
"""

    inferred = None
    try:
        resp = client.chat.completions.create(
            model=OLLAMA_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        raw = resp.choices[0].message.content.strip()

        # Extract the JSON block
        m = re.search(r"JSON_START\s*(\{.*?\})\s*JSON_END", raw, re.DOTALL)
        if not m:
            m = re.search(r"\{[^{}]+\}", raw, re.DOTALL)

        if m:
            raw_json = json.loads(m.group(1))
            inferred = {}
            for feat in TIER2:
                val = raw_json.get(feat)
                if val is None:
                    val = tier2_medians[feat]   # fallback to training median (not ground truth)
                inferred[feat] = clip_tier2(feat, val)
            print("✓")
        else:
            print("✗ (no JSON found — using training medians)")

    except json.JSONDecodeError as e:
        print(f"✗ (JSON error: {e})")
    except openai.APIConnectionError as e:
        print(f"✗ (connection error — is Ollama running?)")
        raise
    except Exception as e:
        print(f"✗ ({e})")

    if inferred is None:
        inferred = {f: clip_tier2(f, tier2_medians[f]) for f in TIER2}

    record = (
        row_t1
        | inferred
        | {f"gt_{k}": v for k, v in row_gt.items()}
        | {"true_label": true_lbl, "participant_id": survey_raw.iloc[i]["participant_id"]}
    )
    records.append(record)
    gc.collect()

print(f"\n  Processed {len(records)} participants.")

# ── Build prediction dataframes ───────────────────────────────────────────────
results_df = pd.DataFrame(records)
y_true = results_df["true_label"].values

# Tier 1 only (for baseline)
X_t1 = results_df[TIER1].copy()

# Tier 1 + LLM-inferred Tier 2 (for personalized model)
X_pers = results_df[TIER1 + TIER2].copy()

# Tier 1 + ground-truth Tier 2 (for oracle)
X_oracle = results_df[TIER1].copy()
for feat in TIER2:
    X_oracle[feat] = results_df[f"gt_{feat}"].values

# ── Evaluate all three on the same 75 survey participants ─────────────────────
print("\n" + "=" * 64)
print("  STEP 4 — Comparison on prospectively collected survey (N=75)")
print("=" * 64)

y_pred_base   = baseline_model.predict(X_t1)
y_prob_base   = baseline_model.predict_proba(X_t1)[:, 1]

y_pred_pers   = oracle_model.predict(X_pers)
y_prob_pers   = oracle_model.predict_proba(X_pers)[:, 1]

y_pred_oracle = oracle_model.predict(X_oracle)
y_prob_oracle = oracle_model.predict_proba(X_oracle)[:, 1]

m_base   = evaluate_metrics(y_true, y_pred_base,   y_prob_base,
                             "BASELINE  (Tier 1 only)")
m_pers   = evaluate_metrics(y_true, y_pred_pers,   y_prob_pers,
                             "PERSONALISED  (Tier 1+2, LLM-extracted from survey answers)")
m_oracle = evaluate_metrics(y_true, y_pred_oracle, y_prob_oracle,
                             "ORACLE  (Tier 1+2, Ground-Truth Tier 2)")

# ── Risk stratification: mean predicted probability for positives vs. negatives
print("\n" + "=" * 64)
print("  Risk Stratification — Mean Predicted Probability")
print("=" * 64)
pos_idx = np.where(y_true == 1)[0]
neg_idx = np.where(y_true == 0)[0]
for lbl, probs in [("Baseline", y_prob_base),
                    ("Personalised", y_prob_pers),
                    ("Oracle", y_prob_oracle)]:
    print(f"  {lbl:15s}  Positive cases: {probs[pos_idx].mean():.3f}  |  "
          f"Negative cases: {probs[neg_idx].mean():.3f}  |  "
          f"Gap: {probs[pos_idx].mean() - probs[neg_idx].mean():+.3f}")

# ── Bootstrap 95% CIs ────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print(f"  Bootstrap 95% CIs  (n_boot={N_BOOTSTRAP}, survey N={len(y_true)})")
print("  Note: CIs are wide at N=75; interpret directionally.")
print("=" * 64)
auc_fn  = lambda yt, yp, ypr: roc_auc_score(yt, ypr)
aprc_fn = lambda yt, yp, ypr: average_precision_score(yt, ypr)
f1_fn   = lambda yt, yp, ypr: f1_score(yt, yp, zero_division=0)

for lbl, yt, yp, ypr in [
    ("Baseline",      y_true, y_pred_base,   y_prob_base),
    ("Personalised",  y_true, y_pred_pers,   y_prob_pers),
    ("Oracle",        y_true, y_pred_oracle, y_prob_oracle),
]:
    for fn_name, fn in [("AUC-ROC", auc_fn), ("AUPRC", aprc_fn), ("F1", f1_fn)]:
        mean, lo, hi = bootstrap_metric(yt, yp, ypr, fn, n=N_BOOTSTRAP)
        print(f"  {lbl:15s} {fn_name:10s}: {mean:.4f}  [95% CI {lo:.4f}–{hi:.4f}]")

# ── McNemar's test ────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("  Statistical Tests (McNemar's)")
print("  Note: small N limits power; directional trends are meaningful.")
print("=" * 64)
chi2, p = mcnemar_test(y_true, y_pred_base, y_pred_pers)
sig = "SIGNIFICANT" if p < 0.05 else "not significant"
print(f"\n  Baseline vs. Personalised: χ²={chi2:.4f}, p={p:.4f}  [{sig} at α=0.05]")
chi2, p = mcnemar_test(y_true, y_pred_oracle, y_pred_pers)
sig = "SIGNIFICANT" if p < 0.05 else "not significant"
print(f"  Oracle vs. Personalised:   χ²={chi2:.4f}, p={p:.4f}  [{sig} at α=0.05]")

# ── LLM inference accuracy vs. ground truth ───────────────────────────────────
print("\n" + "=" * 64)
print("  LLM Extraction Quality — Inferred vs. Ground-Truth Tier 2")
print("=" * 64)
for feat in TIER2:
    gt  = results_df[f"gt_{feat}"].values.astype(float)
    llm = results_df[feat].values.astype(float)
    if feat in BINARY_TIER2:
        acc = np.mean(gt == llm)
        tp  = int(np.sum((gt == 1) & (llm == 1)))
        fn  = int(np.sum((gt == 1) & (llm == 0)))
        print(f"  {feat:25s}  Accuracy={acc:.3f}  (TP={tp}, FN={fn} for positive class)")
    else:
        mae  = np.mean(np.abs(gt - llm))
        corr = np.corrcoef(gt, llm)[0, 1] if np.std(llm) > 0 else 0.0
        print(f"  {feat:25s}  MAE={mae:.2f}   Pearson r={corr:.3f}")

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print(f"  FINAL SUMMARY — Survey Test Set (N={len(y_true)}, "
      f"{int(y_true.sum())} diabetes-positive)")
print("=" * 64)
print(f"\n  {'Model':35s} {'Accuracy':>10s} {'F1':>8s} {'AUC':>8s} {'AUPRC':>8s}")
print("  " + "-" * 70)
for lbl, m in [
    ("Baseline (Tier 1 only)", m_base),
    ("Personalised (LLM-extracted Tier 2)", m_pers),
    ("Oracle (Ground-Truth Tier 2)", m_oracle),
]:
    print(f"  {lbl:35s} {m['accuracy']:>10.4f} "
          f"{m['f1']:>8.4f} {m['auc']:>8.4f} {m['auprc']:>8.4f}")

delta_auc  = m_pers["auc"]  - m_base["auc"]
delta_f1   = m_pers["f1"]   - m_base["f1"]
delta_aprc = m_pers["auprc"]- m_base["auprc"]
print(f"\n  Personalised vs. Baseline:  ΔAUC={delta_auc:+.4f}  "
      f"ΔF1={delta_f1:+.4f}  ΔAUPRC={delta_aprc:+.4f}")

oracle_gap_auc = m_oracle["auc"] - m_pers["auc"]
print(f"  Oracle vs. Personalised:    ΔAUC={oracle_gap_auc:+.4f}  "
      f"(residual gap if LLM extraction were perfect)")

# ── Save artefacts ────────────────────────────────────────────────────────────
results_df.to_csv("survey_comparison_results.csv", index=False)
joblib.dump(baseline_model, "baseline_model.pkl")
joblib.dump(oracle_model,   "personalized_model.pkl")
print("\n\nSaved:")
print("  survey_comparison_results.csv  — per-participant predictions + inferred vs. GT Tier 2")
print("  baseline_model.pkl             — trained on BRFSS Tier 1")
print("  personalized_model.pkl         — trained on BRFSS Tier 1+2")
