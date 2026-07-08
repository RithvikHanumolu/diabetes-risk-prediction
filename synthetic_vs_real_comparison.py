"""
Synthetic vs Real Data Comparison
===================================
Produces a complete cross-dataset comparison table covering every experiment
that generated valid, reportable metrics in this repository.

Datasets compared
-----------------
1. BRFSS Holdout (N=50,736)         — in-distribution, high-power benchmark
2. Augmented Synthetic (N=999)      — BRFSS-sampled rows with LLM-generated
                                       follow-up features; proper 80/20 split
3. Prospective Survey (N=75)        — real Prolific participants, out-of-distribution

Arms compared (where available per dataset)
--------------------------------------------
  Baseline      — Tier-1 features only (10 features)
  Oracle        — Tier-1 + Tier-2 ground-truth (21 features)
  LLM-augmented — Tier-1 + LLM-extracted/generated Tier-2 features
  Median-imputed — Tier-1 + training-set median Tier-2 (same vector for all rows)

NOTE on the synthetic dataset:
  The augmented_diabetes_data.csv (999 rows, 14,372 cols) was created by an
  earlier prototype pipeline that ran LLaMA 3 against each BRFSS-sampled row
  and generated free-form follow-up feature columns. Of the 14,349 LLM-generated
  columns, 14,346 are > 99% sparse (only 3 usable features survive a 20%-
  completeness filter). The 21 original BRFSS features are present in full.
  The LLM-generated features here were produced from known structured data
  (not real patient free-text), making this a different — and weaker — test
  of LLM augmentation than the fair_comparison.py pipeline.
"""

import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve,
    accuracy_score, recall_score, precision_score, f1_score,
)

BRFSS_PATH  = "/Users/rithvikhanumolu/Desktop/Research copy/Diabetes.csv"
AUGM_PATH   = "/Users/rithvikhanumolu/Desktop/Research copy/augmented_diabetes_data.csv"
SURV_PATH   = "/Users/rithvikhanumolu/Desktop/Research copy/survey_results_with_probs.csv"
OUT_DIR     = "/Users/rithvikhanumolu/Desktop/Research copy/reviewer_response_outputs"
RANDOM_STATE = 42
N_BOOTSTRAP  = 2000
os.makedirs(OUT_DIR, exist_ok=True)

TIER1 = ["HighBP","BMI","Smoker","PhysActivity","Fruits","Veggies",
         "HvyAlcoholConsump","GenHlth","Sex","Age"]
TIER2 = ["HighChol","CholCheck","Stroke","HeartDiseaseorAttack",
         "AnyHealthcare","NoDocbcCost","MentHlth","PhysHlth",
         "DiffWalk","Education","Income"]
ALL21 = TIER1 + TIER2

# Sparse LLM cols that survived a 20% completeness filter in augmented data
LLM_SPARSE_COLS = [
    "Exercise_FrequencyPerWeek",
    "MentalHealth_BadDaysPerMonth",
    "Diet_FruitServingsPerDay",
]

COLORS = {
    "Baseline":        "#E63946",
    "Median-imputed":  "#FF9800",
    "LLM-augmented":   "#9C27B0",
    "Personalised":    "#2196F3",
    "Oracle":          "#4CAF50",
}

# ─── helpers ─────────────────────────────────────────────────────────────────

def youden_threshold(y_true, y_prob):
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    j = tpr - fpr
    return float(thr[np.argmax(j)])

def point_metrics(y_true, y_prob, label, dataset, n_pos, n_total):
    thr  = youden_threshold(y_true, y_prob)
    pred = (y_prob >= thr).astype(int)
    return {
        "Dataset":   dataset,
        "Arm":       label,
        "N_total":   n_total,
        "N_pos":     n_pos,
        "Prevalence":f"{100*n_pos/n_total:.1f}%",
        "AUC":       round(roc_auc_score(y_true, y_prob), 4),
        "AUPRC":     round(average_precision_score(y_true, y_prob), 4),
        "Recall":    round(recall_score(y_true, pred, zero_division=0), 4),
        "Precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "F1":        round(f1_score(y_true, pred, zero_division=0), 4),
        "Accuracy":  round(accuracy_score(y_true, pred), 4),
        "Threshold": round(thr, 4),
        "TP": int(np.sum((pred==1)&(y_true==1))),
        "FP": int(np.sum((pred==1)&(y_true==0))),
        "TN": int(np.sum((pred==0)&(y_true==0))),
        "FN": int(np.sum((pred==0)&(y_true==1))),
    }

def bootstrap_auc(y_true, y_prob, n=N_BOOTSTRAP, rs=RANDOM_STATE):
    rng = np.random.RandomState(rs)
    scores = []
    for _ in range(n):
        idx = rng.randint(0, len(y_true), len(y_true))
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        scores.append(roc_auc_score(yt, yp))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))

# ─── SECTION 1: BRFSS Holdout ────────────────────────────────────────────────
print("=" * 65)
print("SECTION 1: BRFSS Holdout (in-distribution, N=50,736)")
print("=" * 65)

brfss = pd.read_csv(BRFSS_PATH)
label_col = "Diabetes_binary" if "Diabetes_binary" in brfss.columns else "Diabetes_012"
brfss["label"] = (brfss[label_col] > 0).astype(int) if label_col == "Diabetes_012" \
                  else brfss[label_col].astype(int)
brfss = brfss.dropna(subset=ALL21 + ["label"])

X_b  = brfss[ALL21].values
y_b  = brfss["label"].values
X_tr, X_te, y_tr, y_te = train_test_split(
    X_b, y_b, test_size=0.20, stratify=y_b, random_state=RANDOM_STATE)

# Training medians (Tier-2 only, indices 10–20)
tier2_idx    = list(range(10, 21))
t2_medians_b = np.median(X_tr[:, tier2_idx], axis=0)

rf_base   = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                   random_state=RANDOM_STATE, n_jobs=-1)
rf_oracle = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                   random_state=RANDOM_STATE, n_jobs=-1)

rf_base.fit(X_tr[:, :10], y_tr)
rf_oracle.fit(X_tr, y_tr)

prob_base_b   = rf_base.predict_proba(X_te[:, :10])[:, 1]
prob_oracle_b = rf_oracle.predict_proba(X_te)[:, 1]

# Median-imputed on BRFSS holdout
X_med_b = X_te[:, :10].copy()
X_med_full = np.hstack([X_med_b, np.tile(t2_medians_b, (len(X_te), 1))])
prob_median_b = rf_oracle.predict_proba(X_med_full)[:, 1]

rows = []
for arm, prob in [("Baseline", prob_base_b),
                  ("Median-imputed", prob_median_b),
                  ("Oracle", prob_oracle_b)]:
    r = point_metrics(y_te, prob, arm, "BRFSS Holdout", y_te.sum(), len(y_te))
    lo, hi = bootstrap_auc(y_te, prob)
    r["AUC_CI_lo"], r["AUC_CI_hi"] = round(lo,4), round(hi,4)
    rows.append(r)
    print(f"  {arm:20s} AUC={r['AUC']:.4f}  [{lo:.4f},{hi:.4f}]  "
          f"Rec={r['Recall']:.2f}  F1={r['F1']:.4f}")

# ─── SECTION 2: Augmented Synthetic Dataset ──────────────────────────────────
print("\n" + "=" * 65)
print("SECTION 2: Augmented Synthetic Dataset (BRFSS-sampled, N=999)")
print("=" * 65)

aug = pd.read_csv(AUGM_PATH, low_memory=False)
aug = aug.dropna(subset=TIER1 + TIER2 + ["true_diabetes_label"])
y_a  = aug["true_diabetes_label"].astype(int).values

# Fill LLM sparse cols with 0 (median for binary features)
for col in LLM_SPARSE_COLS:
    if col in aug.columns:
        aug[col] = aug[col].fillna(aug[col].median() if aug[col].notna().sum() > 0 else 0)
    else:
        aug[col] = 0

X_a_t1   = aug[TIER1].values.astype(float)
X_a_t12  = aug[ALL21].values.astype(float)
X_a_llm  = aug[TIER1 + LLM_SPARSE_COLS].values.astype(float)  # Tier1 + 3 sparse LLM cols

Xa_tr1, Xa_te1, Xa_tr12, Xa_te12, Xa_trL, Xa_teL, ya_tr, ya_te = train_test_split(
    X_a_t1, X_a_t12, X_a_llm, y_a,
    test_size=0.20, stratify=y_a, random_state=RANDOM_STATE)

t2_med_aug = np.median(Xa_tr12[:, tier2_idx], axis=0)

rf_a_base   = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                     random_state=RANDOM_STATE, n_jobs=-1)
rf_a_oracle = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                     random_state=RANDOM_STATE, n_jobs=-1)
rf_a_llm    = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                     random_state=RANDOM_STATE, n_jobs=-1)

rf_a_base.fit(Xa_tr1, ya_tr)
rf_a_oracle.fit(Xa_tr12, ya_tr)
rf_a_llm.fit(Xa_trL, ya_tr)

prob_base_a   = rf_a_base.predict_proba(Xa_te1)[:, 1]
prob_oracle_a = rf_a_oracle.predict_proba(Xa_te12)[:, 1]
prob_llm_a    = rf_a_llm.predict_proba(Xa_teL)[:, 1]

X_med_a = np.hstack([Xa_te1, np.tile(t2_med_aug, (len(Xa_te1), 1))])
prob_median_a = rf_a_oracle.predict_proba(X_med_a)[:, 1]

for arm, prob in [("Baseline", prob_base_a), ("Median-imputed", prob_median_a),
                  ("LLM-augmented", prob_llm_a), ("Oracle", prob_oracle_a)]:
    r = point_metrics(ya_te, prob, arm, "Augmented Synthetic", ya_te.sum(), len(ya_te))
    lo, hi = bootstrap_auc(ya_te, prob)
    r["AUC_CI_lo"], r["AUC_CI_hi"] = round(lo,4), round(hi,4)
    rows.append(r)
    print(f"  {arm:20s} AUC={r['AUC']:.4f}  [{lo:.4f},{hi:.4f}]  "
          f"Rec={r['Recall']:.2f}  F1={r['F1']:.4f}")

# ─── SECTION 3: Prospective Real Survey ──────────────────────────────────────
print("\n" + "=" * 65)
print("SECTION 3: Prospective Real Survey (out-of-distribution, N=75)")
print("=" * 65)

surv = pd.read_csv(SURV_PATH)
y_s   = surv["true_label"].values
prob_base_s   = surv["prob_baseline"].values
prob_pers_s   = surv["prob_personalised"].values
prob_oracle_s = surv["prob_oracle"].values

# Median-imputed arm (from previously computed median_arm_comparison.csv)
med_arm_path = f"{OUT_DIR}/median_arm_comparison.csv"
if os.path.exists(med_arm_path):
    med_df = pd.read_csv(med_arm_path)
    prob_median_s = None  # will re-compute below
    print("  (Re-computing median-imputed probabilities from Oracle RF)")

# Re-compute median-imputed probs using same RF as Section 1
X_s_t1 = surv[TIER1].values.astype(float)
X_s_med = np.hstack([X_s_t1, np.tile(t2_medians_b, (len(surv), 1))])
prob_median_s = rf_oracle.predict_proba(X_s_med)[:, 1]

for arm, prob in [("Baseline", prob_base_s), ("Median-imputed", prob_median_s),
                  ("Personalised", prob_pers_s), ("Oracle", prob_oracle_s)]:
    r = point_metrics(y_s, prob, arm, "Prospective Survey", y_s.sum(), len(y_s))
    lo, hi = bootstrap_auc(y_s, prob)
    r["AUC_CI_lo"], r["AUC_CI_hi"] = round(lo,4), round(hi,4)
    rows.append(r)
    print(f"  {arm:20s} AUC={r['AUC']:.4f}  [{lo:.4f},{hi:.4f}]  "
          f"Rec={r['Recall']:.2f}  F1={r['F1']:.4f}")

# ─── Master table ─────────────────────────────────────────────────────────────
master = pd.DataFrame(rows)
col_order = ["Dataset","Arm","N_total","N_pos","Prevalence",
             "AUC","AUC_CI_lo","AUC_CI_hi","AUPRC",
             "Accuracy","Recall","Precision","F1","Threshold",
             "TP","FP","TN","FN"]
master = master[col_order]
master.to_csv(f"{OUT_DIR}/synthetic_vs_real_master.csv", index=False)

print("\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  MASTER COMPARISON TABLE")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
for ds in ["BRFSS Holdout", "Augmented Synthetic", "Prospective Survey"]:
    sub = master[master["Dataset"]==ds]
    print(f"\n  {ds}  (N={sub['N_total'].iloc[0]}, pos={sub['N_pos'].iloc[0]}, "
          f"prev={sub['Prevalence'].iloc[0]})")
    print(f"  {'Arm':<20} {'AUC':>6} {'95%CI':>14} {'AUPRC':>7} {'Recall':>7} "
          f"{'Prec':>7} {'F1':>7} {'Acc':>7}")
    print(f"  {'-'*78}")
    for _, row in sub.iterrows():
        ci = f"[{row['AUC_CI_lo']:.3f},{row['AUC_CI_hi']:.3f}]"
        print(f"  {row['Arm']:<20} {row['AUC']:>6.4f} {ci:>14} {row['AUPRC']:>7.4f} "
              f"{row['Recall']:>7.4f} {row['Precision']:>7.4f} {row['F1']:>7.4f} "
              f"{row['Accuracy']:>7.4f}")

# ─── Key ΔAUC table ──────────────────────────────────────────────────────────
print("\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  ΔAUC vs BASELINE (within each dataset)")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print(f"\n  {'Dataset':<22} {'Arm':<20} {'AUC':>6} {'ΔAUC vs Base':>14}")
print(f"  {'-'*66}")
for ds in ["BRFSS Holdout", "Augmented Synthetic", "Prospective Survey"]:
    sub   = master[master["Dataset"]==ds].reset_index(drop=True)
    base_auc = sub[sub["Arm"]=="Baseline"]["AUC"].values[0]
    for _, row in sub.iterrows():
        delta = row["AUC"] - base_auc
        sign  = "+" if delta >= 0 else ""
        print(f"  {ds:<22} {row['Arm']:<20} {row['AUC']:>6.4f} {sign}{delta:>+13.4f}")

# ─── Figure: 3-panel AUC comparison ─────────────────────────────────────────
print("\nGenerating figure …")

datasets  = ["BRFSS Holdout", "Augmented Synthetic", "Prospective Survey"]
subtitles = [
    "BRFSS Holdout\n(in-distribution, N=50,736, 15.8% positive)",
    "Augmented Synthetic\n(BRFSS-sampled, N=999, 14.8% positive, 80/20 split)",
    "Prospective Survey\n(out-of-distribution, N=75, 6.7% positive)",
]

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False)

for ax, ds, subtitle in zip(axes, datasets, subtitles):
    sub = master[master["Dataset"]==ds].reset_index(drop=True)
    arms = sub["Arm"].tolist()
    aucs = sub["AUC"].tolist()
    errs_lo = (sub["AUC"] - sub["AUC_CI_lo"]).tolist()
    errs_hi = (sub["AUC_CI_hi"] - sub["AUC"]).tolist()
    colors_  = [COLORS.get(a, "#999999") for a in arms]

    bars = ax.bar(arms, aucs, color=colors_, alpha=0.87,
                  edgecolor="white", linewidth=1.3,
                  yerr=[errs_lo, errs_hi], capsize=6,
                  error_kw={"lw":1.8, "ecolor":"#333"})

    for bar, val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.025,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold")

    ax.axhline(0.5, color="grey", ls="--", lw=1, alpha=0.6, label="Random")
    ax.set_ylim(0, 1.08)
    ax.set_title(subtitle, fontsize=10.5, pad=8)
    ax.set_ylabel("AUC-ROC (95% bootstrap CI)", fontsize=10)
    ax.tick_params(axis="x", labelsize=9)
    for tick in ax.get_xticklabels():
        tick.set_rotation(15)
        tick.set_ha("right")

    # Annotate baseline vs best non-oracle arm
    non_oracle = sub[sub["Arm"] != "Oracle"]
    if len(non_oracle) > 1:
        best = non_oracle.loc[non_oracle["AUC"].idxmax()]
        base = sub[sub["Arm"]=="Baseline"]["AUC"].values[0]
        delta = best["AUC"] - base
        if abs(delta) > 0.01:
            sign = "+" if delta > 0 else ""
            ax.annotate(
                f"Best vs Base\nΔ={sign}{delta:.3f}",
                xy=(list(arms).index(best["Arm"]), best["AUC"]),
                xytext=(len(arms)-1, min(aucs)+0.08),
                arrowprops=dict(arrowstyle="->", color="#333", lw=1.1),
                fontsize=8.5, ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="grey", lw=0.8),
            )

plt.suptitle("Synthetic vs Real: AUC-ROC Across All Datasets and Arms",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(f"{OUT_DIR}/fig_synthetic_vs_real_auc.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig_synthetic_vs_real_auc.pdf", bbox_inches="tight")
plt.close()

# ─── Figure: Recall (positive case detection) ────────────────────────────────
fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5), sharey=False)
for ax, ds, subtitle in zip(axes2, datasets, subtitles):
    sub   = master[master["Dataset"]==ds].reset_index(drop=True)
    arms  = sub["Arm"].tolist()
    recs  = sub["Recall"].tolist()
    tps   = sub["TP"].tolist()
    n_pos = sub["N_pos"].iloc[0]
    colors_ = [COLORS.get(a, "#999999") for a in arms]

    bars = ax.bar(arms, recs, color=colors_, alpha=0.87,
                  edgecolor="white", linewidth=1.3)
    for bar, tp, rec in zip(bars, tps, recs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{tp}/{n_pos}\n({rec:.0%})", ha="center", va="bottom",
                fontsize=9, fontweight="bold")

    ax.set_ylim(0, 1.25)
    ax.axhline(0.5, color="grey", ls="--", lw=1, alpha=0.5)
    ax.set_title(subtitle, fontsize=10.5, pad=8)
    ax.set_ylabel("Recall at Youden's J Threshold", fontsize=10)
    ax.tick_params(axis="x", labelsize=9)
    for tick in ax.get_xticklabels():
        tick.set_rotation(15)
        tick.set_ha("right")

plt.suptitle("Positive-Case Detection Rate Across All Datasets and Arms",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
fig2.savefig(f"{OUT_DIR}/fig_synthetic_vs_real_recall.png", dpi=300, bbox_inches="tight")
fig2.savefig(f"{OUT_DIR}/fig_synthetic_vs_real_recall.pdf", bbox_inches="tight")
plt.close()

print(f"\nFiles saved:")
print(f"  {OUT_DIR}/synthetic_vs_real_master.csv")
print(f"  {OUT_DIR}/fig_synthetic_vs_real_auc.png/.pdf")
print(f"  {OUT_DIR}/fig_synthetic_vs_real_recall.png/.pdf")
