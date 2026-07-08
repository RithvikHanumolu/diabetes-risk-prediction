"""
Median-Imputed Arm Comparison
==============================
Adds a fourth experimental arm to the three-way comparison:

    Baseline      — Tier-1 features only
    Median-imputed — Tier-1 + training-set median Tier-2 (same vector for all 75)
    Personalized  — Tier-1 + LLM-inferred Tier-2 (already in survey_results_with_probs.csv)
    Oracle        — Tier-1 + ground-truth Tier-2 (already in survey_results_with_probs.csv)

Scientific question answered:
    Does the LLM extract patient-specific information, or merely recover
    population statistics that could be obtained by imputing the training median?

    Personalized > Median  → LLM extracts genuine patient-specific signal
    Personalized ≈ Median  → LLM recovers only population-level averages
    Personalized < Median  → LLM introduces noise relative to the naive imputer
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, recall_score, f1_score,
    precision_score, accuracy_score,
)

# ── Constants (match fair_comparison.py exactly) ─────────────────────────────
BRFSS_PATH   = "/Users/rithvikhanumolu/Desktop/Research copy/Diabetes.csv"
SURVEY_PATH  = "/Users/rithvikhanumolu/Desktop/Research copy/survey_results_with_probs.csv"
OUT_DIR      = "/Users/rithvikhanumolu/Desktop/Research copy/reviewer_response_outputs"
RANDOM_STATE = 42
N_BOOTSTRAP  = 2000

TIER1 = ["HighBP", "BMI", "Smoker", "PhysActivity", "Fruits", "Veggies",
         "HvyAlcoholConsump", "GenHlth", "Sex", "Age"]

TIER2 = ["HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack",
         "AnyHealthcare", "NoDocbcCost", "MentHlth", "PhysHlth",
         "DiffWalk", "Education", "Income"]

ALL_FEATURES = TIER1 + TIER2

COLORS = {
    "Baseline":        "#E63946",
    "Median-imputed":  "#FF9800",
    "Personalized":    "#2196F3",
    "Oracle":          "#4CAF50",
}

os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Load and split BRFSS ───────────────────────────────────────────────────
print("Loading BRFSS …")
brfss = pd.read_csv(BRFSS_PATH)

label_col = "Diabetes_binary" if "Diabetes_binary" in brfss.columns else "Diabetes_012"
if label_col == "Diabetes_012":
    brfss["label"] = (brfss["Diabetes_012"] > 0).astype(int)
else:
    brfss["label"] = brfss["Diabetes_binary"].astype(int)

brfss = brfss.dropna(subset=ALL_FEATURES + ["label"])

X_all = brfss[ALL_FEATURES].values
y_all = brfss["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.20, stratify=y_all, random_state=RANDOM_STATE
)

# Training-set Tier-2 medians (indices 10–20 in ALL_FEATURES)
tier2_idx = list(range(len(TIER1), len(ALL_FEATURES)))
tier2_medians = np.median(X_train[:, tier2_idx], axis=0)
tier2_median_dict = dict(zip(TIER2, tier2_medians))

print("Training-set Tier-2 medians:")
for feat, med in tier2_median_dict.items():
    print(f"  {feat:25s}: {med:.2f}")

# ── 2. Train Oracle model (Tier-1 + Tier-2) ──────────────────────────────────
print("\nTraining Oracle RF (Tier-1 + Tier-2) …")
oracle_rf = RandomForestClassifier(
    n_estimators=200, class_weight="balanced",
    random_state=RANDOM_STATE, n_jobs=-1
)
oracle_rf.fit(X_train, y_train)

brfss_auc = roc_auc_score(y_test, oracle_rf.predict_proba(X_test)[:, 1])
print(f"Oracle RF on BRFSS holdout  AUC = {brfss_auc:.4f}")

# ── 3. Load survey data ───────────────────────────────────────────────────────
print("\nLoading survey results …")
survey = pd.read_csv(SURVEY_PATH)

y_true = survey["true_label"].values
prob_baseline     = survey["prob_baseline"].values
prob_personalised = survey["prob_personalised"].values
prob_oracle       = survey["prob_oracle"].values

# ── 4. Build median-imputed feature matrix ────────────────────────────────────
# Tier-1 from survey ground truth; Tier-2 = training-set median for every row
X_median = np.zeros((len(survey), len(ALL_FEATURES)))
for i, feat in enumerate(TIER1):
    X_median[:, i] = survey[feat].values
for j, feat in enumerate(TIER2):
    X_median[:, len(TIER1) + j] = tier2_medians[j]

prob_median = oracle_rf.predict_proba(X_median)[:, 1]

# ── 5. Youden's J thresholds for all four arms ───────────────────────────────
def youden_threshold(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    return float(thresholds[np.argmax(j)])

thr_baseline     = youden_threshold(y_true, prob_baseline)
thr_median       = youden_threshold(y_true, prob_median)
thr_personalised = youden_threshold(y_true, prob_personalised)
thr_oracle       = youden_threshold(y_true, prob_oracle)

# ── 6. Point estimates ───────────────────────────────────────────────────────
def metrics(y_true, prob, thr, label):
    pred = (prob >= thr).astype(int)
    return {
        "arm":       label,
        "AUC":       round(roc_auc_score(y_true, prob), 4),
        "AUPRC":     round(average_precision_score(y_true, prob), 4),
        "Recall":    round(recall_score(y_true, pred, zero_division=0), 4),
        "Precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "F1":        round(f1_score(y_true, pred, zero_division=0), 4),
        "Accuracy":  round(accuracy_score(y_true, pred), 4),
        "Threshold": round(thr, 4),
        "TP": int(np.sum((pred == 1) & (y_true == 1))),
        "FP": int(np.sum((pred == 1) & (y_true == 0))),
        "TN": int(np.sum((pred == 0) & (y_true == 0))),
        "FN": int(np.sum((pred == 0) & (y_true == 1))),
    }

rows = [
    metrics(y_true, prob_baseline,     thr_baseline,     "Baseline"),
    metrics(y_true, prob_median,        thr_median,        "Median-imputed"),
    metrics(y_true, prob_personalised,  thr_personalised,  "Personalized"),
    metrics(y_true, prob_oracle,        thr_oracle,        "Oracle"),
]
results_df = pd.DataFrame(rows)
print("\n── Point estimates ─────────────────────────────────────────────────")
print(results_df[["arm","AUC","AUPRC","Recall","Precision","F1","Threshold",
                   "TP","FP","TN","FN"]].to_string(index=False))

# ── 7. Bootstrap 95% CIs (AUC) ───────────────────────────────────────────────
print(f"\nBootstrapping CIs (n={N_BOOTSTRAP}) …")
rng = np.random.RandomState(RANDOM_STATE)

def bootstrap_auc(y_true, y_prob, n=N_BOOTSTRAP):
    scores = []
    for _ in range(n):
        idx = rng.randint(0, len(y_true), len(y_true))
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        scores.append(roc_auc_score(yt, yp))
    return np.mean(scores), np.percentile(scores, 2.5), np.percentile(scores, 97.5)

ci = {}
for arm, prob in [("Baseline", prob_baseline), ("Median-imputed", prob_median),
                  ("Personalized", prob_personalised), ("Oracle", prob_oracle)]:
    m, lo, hi = bootstrap_auc(y_true, prob)
    ci[arm] = (m, lo, hi)
    print(f"  {arm:18s}  AUC = {roc_auc_score(y_true, prob):.4f}  "
          f"95% CI [{lo:.4f}, {hi:.4f}]")

# ── 8. Permutation test: Personalized vs Median-imputed ──────────────────────
print("\nPermutation test: Personalized vs Median-imputed (n=10,000) …")
obs_delta = roc_auc_score(y_true, prob_personalised) - roc_auc_score(y_true, prob_median)
perm_rng  = np.random.RandomState(RANDOM_STATE)
null_deltas = []
for _ in range(10_000):
    mask = perm_rng.randint(0, 2, len(y_true)).astype(bool)
    swapped_p = np.where(mask, prob_personalised, prob_median)
    swapped_m = np.where(mask, prob_median, prob_personalised)
    null_deltas.append(
        roc_auc_score(y_true, swapped_p) - roc_auc_score(y_true, swapped_m)
    )
null_deltas = np.array(null_deltas)
p_val = float(np.mean(np.abs(null_deltas) >= np.abs(obs_delta)))
print(f"  Observed ΔAUC (Pers − Median) = {obs_delta:+.4f}")
print(f"  Null SD                        = {null_deltas.std():.4f}")
print(f"  p-value (two-tailed)           = {p_val:.4f}")

# ── 9. Vector distance analysis ──────────────────────────────────────────────
# Compare how far LLM vectors are from median vs from ground truth
print("\nVector distance analysis (normalised feature space) …")

# Feature ranges from BRFSS training set for normalisation
feat_min = X_train[:, tier2_idx].min(axis=0)
feat_max = X_train[:, tier2_idx].max(axis=0)
feat_range = np.where((feat_max - feat_min) > 0, feat_max - feat_min, 1.0)

# LLM Tier-2 matrix (from survey CSV, columns are the raw LLM values)
X_llm_t2 = survey[TIER2].values.astype(float)
# Ground-truth Tier-2 matrix
X_gt_t2  = survey[["gt_" + f for f in TIER2]].values.astype(float)
# Median Tier-2 matrix (same row for all)
X_med_t2 = np.tile(tier2_medians, (len(survey), 1))

def mean_l2(a, b, scale):
    return float(np.mean(np.sqrt(np.sum(((a - b) / scale) ** 2, axis=1))))

d_llm_gt  = mean_l2(X_llm_t2, X_gt_t2,  feat_range)
d_llm_med = mean_l2(X_llm_t2, X_med_t2, feat_range)
d_gt_med  = mean_l2(X_gt_t2,  X_med_t2, feat_range)

print(f"  LLM → Ground-truth  distance : {d_llm_gt:.4f}")
print(f"  LLM → Median        distance : {d_llm_med:.4f}")
print(f"  Ground-truth → Median distance: {d_gt_med:.4f}")
print()
if d_llm_gt < d_gt_med:
    print("  Interpretation: LLM vectors are CLOSER to GT than the median is → "
          "LLM adds patient-specific information.")
else:
    print("  Interpretation: LLM vectors are NO CLOSER to GT than the median → "
          "LLM does not improve on naive imputation in feature space.")

# ── 10. Save results ─────────────────────────────────────────────────────────
ci_rows = []
for arm, (m, lo, hi) in ci.items():
    ci_rows.append({"arm": arm, "AUC_mean_bootstrap": round(m, 4),
                    "AUC_CI_lo": round(lo, 4), "AUC_CI_hi": round(hi, 4)})
ci_df = pd.DataFrame(ci_rows)
full_df = results_df.merge(ci_df, on="arm")
full_df.to_csv(f"{OUT_DIR}/median_arm_comparison.csv", index=False)

perm_summary = {
    "obs_delta_pers_vs_median": round(float(obs_delta), 4),
    "null_sd": round(float(null_deltas.std()), 4),
    "p_value_two_tailed": round(p_val, 4),
    "n_permutations": 10000,
    "vector_distance_llm_to_gt": round(d_llm_gt, 4),
    "vector_distance_llm_to_median": round(d_llm_med, 4),
    "vector_distance_gt_to_median": round(d_gt_med, 4),
    "tier2_medians": {k: round(float(v), 3) for k, v in tier2_median_dict.items()},
}
with open(f"{OUT_DIR}/median_arm_permutation.json", "w") as f:
    json.dump(perm_summary, f, indent=2)

print(f"\nResults saved to {OUT_DIR}/median_arm_comparison.csv")

# ── 11. Figure A: 4-arm ROC curves ───────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
ax = axes[0]
ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5, label="Random (AUC=0.500)")

for arm, prob in [("Baseline", prob_baseline), ("Median-imputed", prob_median),
                  ("Personalized", prob_personalised), ("Oracle", prob_oracle)]:
    fpr, tpr, _ = roc_curve(y_true, prob)
    auc_val = roc_auc_score(y_true, prob)
    lo, hi  = ci[arm][1], ci[arm][2]
    ax.plot(fpr, tpr, color=COLORS[arm], lw=2.2,
            label=f"{arm}  AUC={auc_val:.3f} [{lo:.3f}–{hi:.3f}]")

ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate",  fontsize=12)
ax.set_title("ROC Curves — Four-Arm Comparison\n(N=75 survey, 5 positives)", fontsize=13)
ax.legend(loc="lower right", fontsize=9.5)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.05)

# ── Figure B: AUC bar chart with CIs ─────────────────────────────────────────
ax2 = axes[1]
arms  = ["Baseline", "Median-imputed", "Personalized", "Oracle"]
aucs  = [roc_auc_score(y_true, p)
         for p in [prob_baseline, prob_median, prob_personalised, prob_oracle]]
errs_lo = [aucs[i] - ci[arm][1] for i, arm in enumerate(arms)]
errs_hi = [ci[arm][2] - aucs[i] for i, arm in enumerate(arms)]

bars = ax2.bar(arms, aucs,
               color=[COLORS[a] for a in arms],
               edgecolor="white", linewidth=1.2, alpha=0.88,
               yerr=[errs_lo, errs_hi], capsize=6, error_kw={"lw": 1.8})

ax2.axhline(0.5, color="grey", ls="--", lw=1, alpha=0.7)
for bar, val in zip(bars, aucs):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025,
             f"{val:.3f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")

# Annotate key delta
delta_pm = aucs[2] - aucs[1]
sign = "+" if delta_pm >= 0 else ""
ax2.annotate(
    f"Pers vs Median\nΔAUC={sign}{delta_pm:.3f}\np={p_val:.3f}",
    xy=(2, aucs[2]), xytext=(1.5, max(aucs) + 0.10),
    arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
    fontsize=9.5, ha="center",
    bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="grey", lw=0.8),
)

ax2.set_ylabel("AUC-ROC (95% bootstrap CI)", fontsize=12)
ax2.set_title("AUC Comparison Across All Arms\n(Personalized vs Median is the key test)", fontsize=13)
ax2.set_ylim(0.0, 1.05)
ax2.set_xticklabels(arms, rotation=12, ha="right", fontsize=10.5)

plt.suptitle("LLM Extraction vs Median Imputation: Does the LLM Add Patient-Specific Signal?",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(f"{OUT_DIR}/fig_median_arm_comparison.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig_median_arm_comparison.pdf", bbox_inches="tight")
plt.close()

# ── Figure C: Recall / positive-case detection bar chart ────────────────────
fig2, ax3 = plt.subplots(figsize=(9, 5))
recall_vals = [
    recall_score(y_true, (prob_baseline     >= thr_baseline).astype(int),     zero_division=0),
    recall_score(y_true, (prob_median        >= thr_median).astype(int),        zero_division=0),
    recall_score(y_true, (prob_personalised  >= thr_personalised).astype(int),  zero_division=0),
    recall_score(y_true, (prob_oracle        >= thr_oracle).astype(int),        zero_division=0),
]
tp_vals = [
    int(np.sum((prob_baseline     >= thr_baseline)     & (y_true == 1))),
    int(np.sum((prob_median        >= thr_median)        & (y_true == 1))),
    int(np.sum((prob_personalised  >= thr_personalised)  & (y_true == 1))),
    int(np.sum((prob_oracle        >= thr_oracle)        & (y_true == 1))),
]

bars2 = ax3.bar(arms, recall_vals, color=[COLORS[a] for a in arms],
                edgecolor="white", linewidth=1.2, alpha=0.88)
for bar, tp, rec in zip(bars2, tp_vals, recall_vals):
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{tp}/5\n({rec:.0%})", ha="center", va="bottom",
             fontsize=10.5, fontweight="bold")

ax3.set_ylabel("Recall (Sensitivity) at Youden's J Threshold", fontsize=12)
ax3.set_title("Positive-Case Detection: How Many of the 5 Diabetes Cases Were Found?",
              fontsize=12)
ax3.set_ylim(0, 1.25)
ax3.set_xticklabels(arms, rotation=12, ha="right", fontsize=10.5)
ax3.axhline(0.5, color="grey", ls="--", lw=1, alpha=0.5)
plt.tight_layout()
fig2.savefig(f"{OUT_DIR}/fig_median_arm_recall.png", dpi=300, bbox_inches="tight")
fig2.savefig(f"{OUT_DIR}/fig_median_arm_recall.pdf", bbox_inches="tight")
plt.close()

# ── 12. Print final summary ───────────────────────────────────────────────────
print("\n" + "="*70)
print("  FINAL VERDICT")
print("="*70)
delta_pers_base = aucs[2] - aucs[0]
delta_pers_med  = aucs[2] - aucs[1]
delta_ora_med   = aucs[3] - aucs[1]

print(f"\n  Personalized vs Baseline    ΔAUC = {delta_pers_base:+.4f}")
print(f"  Personalized vs Median      ΔAUC = {delta_pers_med:+.4f}  (p={p_val:.4f})")
print(f"  Oracle vs Median            ΔAUC = {delta_ora_med:+.4f}")

print(f"\n  Vector distances (normalised Tier-2 space):")
print(f"    LLM → Ground-truth   : {d_llm_gt:.4f}")
print(f"    LLM → Median         : {d_llm_med:.4f}")
print(f"    Ground-truth → Median: {d_gt_med:.4f}")

if delta_pers_med > 0 and p_val < 0.05:
    verdict = ("POSITIVE — Personalized significantly outperforms Median-imputed. "
               "The LLM adds patient-specific discriminative signal beyond naive imputation.")
elif delta_pers_med > 0 and p_val < 0.10:
    verdict = ("MARGINAL — Personalized outperforms Median-imputed (p<0.10 but not <0.05). "
               "Directionally positive; underpowered to reach significance at this N.")
elif delta_pers_med > 0:
    verdict = (f"DIRECTIONAL (UNDERPOWERED) — Personalized outperforms Median-imputed by "
               f"ΔAUC=+{delta_pers_med:.3f} but p={p_val:.3f} is not significant. "
               f"This is consistent with N=5 positives being insufficient to detect "
               f"an effect of this size (similar in magnitude to the powered BRFSS gain of +0.073).")
elif abs(delta_pers_med) < 0.02:
    verdict = ("NULL — Personalized ≈ Median-imputed within noise. "
               "The LLM does not add patient-specific signal beyond population averages.")
else:
    verdict = ("NEGATIVE — Personalized underperforms Median-imputed. "
               "LLM extraction introduces noise relative to naive imputation.")

print(f"\n  KEY FINDING: {verdict}")
print("="*70)
print(f"\nFigures saved: fig_median_arm_comparison.png/.pdf")
print(f"               fig_median_arm_recall.png/.pdf")
print(f"Data saved:    median_arm_comparison.csv")
print(f"               median_arm_permutation.json")
