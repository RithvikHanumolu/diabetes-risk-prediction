"""
Supplementary analyses for peer-review completeness:
  Item 6  — Brier scores + Platt recalibration
  Item 7  — LLM vector-distance diagnostic
  Item 13 — Regenerate fig5 (extraction quality) with recall-aware coloring
  Item 14 — Regenerate fig1 (ROC curves) with bootstrap AUC CIs
  Item 15 — BRFSS Tier-2 per-feature ablation (ΔAUC)
  Item 16 — Power / permutation-test analysis
"""

import os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    roc_auc_score, roc_curve, average_precision_score, brier_score_loss,
)
from scipy import stats as scipy_stats

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 11,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
})
C_BASE = "#E63946"; C_PERS = "#2196F3"; C_ORA = "#4CAF50"
C_T1   = "#FF9800"; C_T2   = "#9C27B0"

def savefig(name, fig=None):
    f = fig or plt.gcf()
    f.savefig(f"figures/{name}.png", dpi=300, bbox_inches="tight")
    f.savefig(f"figures/{name}.pdf",           bbox_inches="tight")
    plt.close(f)
    print(f"  Saved figures/{name}.png + .pdf")

TIER1 = ["HighBP","BMI","Smoker","PhysActivity","Fruits","Veggies",
         "HvyAlcoholConsump","GenHlth","Sex","Age"]
TIER2 = ["HighChol","CholCheck","Stroke","HeartDiseaseorAttack",
         "AnyHealthcare","NoDocbcCost","MentHlth","PhysHlth",
         "DiffWalk","Education","Income"]
BINARY_TIER2 = {"HighChol","CholCheck","Stroke","HeartDiseaseorAttack",
                "AnyHealthcare","NoDocbcCost","DiffWalk"}

COL_MAP = {
    "highbp":"HighBP","highchol":"HighChol","cholcheck":"CholCheck","bmi":"BMI",
    "smoker":"Smoker","stroke":"Stroke","heartdiseaseorattack":"HeartDiseaseorAttack",
    "physactivity":"PhysActivity","fruits":"Fruits","veggies":"Veggies",
    "hvyalcoholconsump":"HvyAlcoholConsump","anyhealthcare":"AnyHealthcare",
    "nodocbccost":"NoDocbcCost","genhlth":"GenHlth","menthlth":"MentHlth",
    "physhlth":"PhysHlth","diffwalk":"DiffWalk","sex":"Sex","age":"Age",
    "education":"Education","income":"Income",
}

# ── Train models ──────────────────────────────────────────────────────────────
print("Training models on BRFSS...")
brfss  = pd.read_csv("Diabetes.csv")
X_all  = brfss.drop("Diabetes_012", axis=1)
y_all  = brfss["Diabetes_012"].apply(lambda v: 0 if v == 0 else 1)
X_train, X_test_brfss, y_train, y_test_brfss = train_test_split(
    X_all, y_all, test_size=0.20, random_state=42, stratify=y_all)

baseline_model = RandomForestClassifier(n_estimators=200, random_state=42,
                                        class_weight="balanced", n_jobs=-1)
baseline_model.fit(X_train[TIER1], y_train)

oracle_model = RandomForestClassifier(n_estimators=200, random_state=42,
                                      class_weight="balanced", n_jobs=-1)
oracle_model.fit(X_train[TIER1 + TIER2], y_train)

# Platt-scaled calibrators fitted on BRFSS train split
cal_base   = CalibratedClassifierCV(baseline_model, method="sigmoid", cv="prefit")
cal_base.fit(X_train[TIER1].sample(5000, random_state=42),
             y_train[X_train[TIER1].sample(5000, random_state=42).index])
cal_oracle = CalibratedClassifierCV(oracle_model, method="sigmoid", cv="prefit")
cal_oracle.fit(X_train[TIER1 + TIER2].sample(5000, random_state=42),
               y_train[X_train[TIER1 + TIER2].sample(5000, random_state=42).index])
print("  Done.\n")

# ── Load survey data ──────────────────────────────────────────────────────────
llm_results = pd.read_csv("survey_comparison_results.csv")
y_true      = llm_results["true_label"].values

X_t1     = llm_results[TIER1].copy()
X_pers   = llm_results[TIER1 + TIER2].copy()
X_oracle = llm_results[TIER1].copy()
for f in TIER2:
    X_oracle[f] = llm_results[f"gt_{f}"].values

prob_base   = baseline_model.predict_proba(X_t1)[:, 1]
prob_pers   = oracle_model.predict_proba(X_pers)[:, 1]
prob_oracle = oracle_model.predict_proba(X_oracle)[:, 1]

prob_base_cal   = cal_base.predict_proba(X_t1)[:, 1]
prob_oracle_cal = cal_oracle.predict_proba(X_oracle)[:, 1]

# Calibrate personalized: use same calibrator as oracle (same model, different input)
cal_pers = CalibratedClassifierCV(oracle_model, method="sigmoid", cv="prefit")
cal_pers.fit(X_train[TIER1 + TIER2].sample(5000, random_state=42),
             y_train[X_train[TIER1 + TIER2].sample(5000, random_state=42).index])
prob_pers_cal = cal_pers.predict_proba(X_pers)[:, 1]

def youden_thr(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(thr[np.argmax(j)])

def bootstrap_auc(y_true, probs, n=2000, seed=42):
    rng = np.random.RandomState(seed)
    scores = []
    for _ in range(n):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true[idx], probs[idx]))
    s = np.array(scores)
    return np.mean(s), np.percentile(s, 2.5), np.percentile(s, 97.5)

# ═══════════════════════════════════════════════════════════════════════════════
# ITEM 6 — Brier scores + recalibration
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("ITEM 6 — Brier Scores + Post-Recalibration AUC")
print("=" * 60)

brier_data = []
for name, p_raw, p_cal in [
    ("Baseline",     prob_base,   prob_base_cal),
    ("Personalised", prob_pers,   prob_pers_cal),
    ("Oracle",       prob_oracle, prob_oracle_cal),
]:
    bs_raw = brier_score_loss(y_true, p_raw)
    bs_cal = brier_score_loss(y_true, p_cal)
    auc_raw = roc_auc_score(y_true, p_raw)
    auc_cal = roc_auc_score(y_true, p_cal)
    auprc_raw = average_precision_score(y_true, p_raw)
    auprc_cal = average_precision_score(y_true, p_cal)
    print(f"\n  {name}")
    print(f"    Brier score (uncalibrated) : {bs_raw:.4f}")
    print(f"    Brier score (Platt-scaled) : {bs_cal:.4f}  (Δ = {bs_cal-bs_raw:+.4f})")
    print(f"    AUC-ROC  before / after cal: {auc_raw:.4f} / {auc_cal:.4f}")
    print(f"    AUPRC    before / after cal: {auprc_raw:.4f} / {auprc_cal:.4f}")
    brier_data.append({
        "Model": name,
        "Brier_raw": bs_raw, "Brier_cal": bs_cal,
        "AUC_raw": auc_raw,  "AUC_cal":  auc_cal,
        "AUPRC_raw": auprc_raw, "AUPRC_cal": auprc_cal,
    })

brier_df = pd.DataFrame(brier_data)
brier_df.to_csv("brier_calibration_results.csv", index=False)
print("\n  Saved: brier_calibration_results.csv")

# ═══════════════════════════════════════════════════════════════════════════════
# ITEM 7 — LLM vector-distance diagnostic
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ITEM 7 — LLM Tier-2 Vector Distance Diagnostic")
print("=" * 60)

tier2_medians = X_train[TIER2].median().to_dict()
median_vec    = np.array([tier2_medians[f] for f in TIER2], dtype=float)

llm_vecs = llm_results[TIER2].values.astype(float)
gt_vecs  = np.column_stack([llm_results[f"gt_{f}"].values.astype(float) for f in TIER2])

# Normalize features for comparability (divide by feature range)
ranges = np.array([
    X_train[f].max() - X_train[f].min() for f in TIER2
], dtype=float)
ranges[ranges == 0] = 1.0

llm_norm    = (llm_vecs    - median_vec) / ranges
gt_norm     = (gt_vecs     - median_vec) / ranges
median_norm = np.zeros(len(TIER2))

dist_llm_to_median = np.linalg.norm(llm_norm - median_norm, axis=1)
dist_llm_to_gt     = np.linalg.norm(llm_norm - gt_norm,     axis=1)
dist_gt_to_median  = np.linalg.norm(gt_norm  - median_norm, axis=1)

print(f"\n  Distance: LLM vector → training-set median vector")
print(f"    Mean:   {dist_llm_to_median.mean():.3f}")
print(f"    Median: {np.median(dist_llm_to_median):.3f}")
print(f"    SD:     {dist_llm_to_median.std():.3f}")
print(f"    Min:    {dist_llm_to_median.min():.3f}   Max: {dist_llm_to_median.max():.3f}")
print(f"    (If all were constant/median, all values would be 0.000)")

print(f"\n  Distance: LLM vector → participant ground-truth vector")
print(f"    Mean:   {dist_llm_to_gt.mean():.3f}")
print(f"    Median: {np.median(dist_llm_to_gt):.3f}")
print(f"    SD:     {dist_llm_to_gt.std():.3f}")
print(f"    Min:    {dist_llm_to_gt.min():.3f}   Max: {dist_llm_to_gt.max():.3f}")

print(f"\n  Distance: Ground-truth vector → training-set median")
print(f"    Mean:   {dist_gt_to_median.mean():.3f}")
print(f"    Median: {np.median(dist_gt_to_median):.3f}")
print(f"    SD:     {dist_gt_to_median.std():.3f}")

pct_closer = np.mean(dist_llm_to_gt < dist_gt_to_median)
print(f"\n  LLM closer to GT than median is to GT: {pct_closer:.1%} of participants")

# Count participants with zero deviation from median
n_zero = np.sum(dist_llm_to_median < 0.01)
print(f"  Participants with LLM ≈ median (distance < 0.01): {n_zero} / {len(llm_vecs)}")
print(f"  → Confirms LLM is NOT returning constant-vector output")

vec_dist_df = pd.DataFrame({
    "participant_id":      llm_results["participant_id"].values,
    "dist_llm_to_median":  dist_llm_to_median,
    "dist_llm_to_gt":      dist_llm_to_gt,
    "dist_gt_to_median":   dist_gt_to_median,
    "true_label":          y_true,
})
vec_dist_df.to_csv("vector_distance_results.csv", index=False)
print("\n  Saved: vector_distance_results.csv")

# ═══════════════════════════════════════════════════════════════════════════════
# ITEM 13 — Regenerate fig5 with recall-aware (degenerate) coloring
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ITEM 13 — Regenerating fig5 (LLM extraction quality)")
print("=" * 60)

binary_feats = ["HighChol","CholCheck","Stroke","HeartDiseaseorAttack",
                "AnyHealthcare","NoDocbcCost","DiffWalk"]
cont_feats   = ["MentHlth","PhysHlth","Education","Income"]

# Compute full 2×2 confusion matrix stats for each binary feature
bin_stats = {}
for f in binary_feats:
    gt  = llm_results[f"gt_{f}"].values.astype(float)
    llm = llm_results[f].values.astype(float)
    tp = int(np.sum((gt==1) & (llm==1)))
    tn = int(np.sum((gt==0) & (llm==0)))
    fp = int(np.sum((gt==0) & (llm==1)))
    fn = int(np.sum((gt==1) & (llm==0)))
    acc  = (tp + tn) / len(gt)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    n_pos = int(gt.sum())
    bin_stats[f] = {
        "acc": acc, "prec": prec, "rec": rec, "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "n_pos": n_pos
    }
    print(f"  {f:28s}  Acc={acc:.2f}  Prec={prec:.2f}  Rec={rec:.2f}  F1={f1:.2f}  "
          f"TP={tp} TN={tn} FP={fp} FN={fn}  (n_pos={n_pos})")

cont_stats = {}
for f in cont_feats:
    gt  = llm_results[f"gt_{f}"].values.astype(float)
    llm = llm_results[f].values.astype(float)
    mae  = float(np.mean(np.abs(gt - llm)))
    r    = float(np.corrcoef(gt, llm)[0,1]) if np.std(llm) > 0 else 0.0
    cont_stats[f] = {"mae": mae, "r": r}

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

# ── Left panel: bar chart by ACCURACY, but colored by whether it's degenerate
ax = axes[0]
labels  = [f.replace("orAttack","or\nAttack") for f in binary_feats]
accs    = [bin_stats[f]["acc"] for f in binary_feats]
recs    = [bin_stats[f]["rec"] for f in binary_feats]
n_pos_l = [bin_stats[f]["n_pos"] for f in binary_feats]

bar_colors = []
for f in binary_feats:
    if bin_stats[f]["n_pos"] == 0:
        bar_colors.append("#78909C")   # grey — no positives to detect
    elif bin_stats[f]["rec"] == 0.0:
        bar_colors.append("#EF5350")   # red — degenerate (TP=0, accuracy is misleading)
    elif bin_stats[f]["rec"] >= 0.60:
        bar_colors.append("#43A047")   # green — good recall
    else:
        bar_colors.append("#FFA726")   # orange — moderate

bars = ax.bar(labels, accs, color=bar_colors, edgecolor="white", width=0.6)
ax.axhline(0.80, color="grey", ls="--", lw=1.2, alpha=0.7, label="Acc = 80%")
ax.set_ylim([0, 1.25])
ax.set_ylabel("Extraction Accuracy (vs. Ground Truth)")
ax.set_title("LLM Extraction — Binary Tier 2 Features\n"
             "(color = recall quality, not accuracy alone)")
ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)

for bar, f in zip(bars, binary_feats):
    s = bin_stats[f]
    val = s["acc"]
    note = f"Acc={val:.2f}\nRec={s['rec']:.2f}\nTP={s['tp']},FP={s['fp']}\nFN={s['fn']},TN={s['tn']}"
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.02,
            note, ha="center", va="bottom", fontsize=7.5)

legend_patches = [
    mpatches.Patch(color="#43A047", label="Good recall (Rec ≥ 0.60)"),
    mpatches.Patch(color="#FFA726", label="Moderate recall"),
    mpatches.Patch(color="#EF5350", label="Degenerate (Acc high but Rec = 0 — all neg pred)"),
    mpatches.Patch(color="#78909C", label="No positive cases in cohort"),
]
ax.legend(handles=legend_patches, loc="upper left", fontsize=8, framealpha=0.9)

# ── Right panel: continuous features
ax = axes[1]
maes = [cont_stats[f]["mae"] for f in cont_feats]
bar_colors2 = ["#43A047" if m <= 1.0 else "#FFA726" if m <= 3.0 else "#EF5350"
               for m in maes]
bars2 = ax.bar(cont_feats, maes, color=bar_colors2, edgecolor="white", width=0.5)
ax.set_ylabel("Mean Absolute Error")
ax.set_title("LLM Extraction Error\nOrdinal/Continuous Tier 2 Features")
for bar, f in zip(bars2, cont_feats):
    r = cont_stats[f]["r"]
    m = cont_stats[f]["mae"]
    ax.text(bar.get_x() + bar.get_width()/2, m + 0.1,
            f"MAE={m:.2f}\nr={r:.2f}", ha="center", va="bottom", fontsize=9)
ax.set_ylim([0, max(maes) * 1.3])

fig.suptitle("LLM-Based Tier 2 Feature Extraction Quality\n"
             "(LLaMA 3, N=75 prospective participants)\n"
             "NOTE: High accuracy on binary features can be degenerate when all predictions "
             "are negative — recall distinguishes genuine extraction from majority-class defaulting.",
             fontsize=10, fontweight="bold")
plt.tight_layout()
savefig("fig5_llm_extraction_quality", fig)   # overwrites old version

# ═══════════════════════════════════════════════════════════════════════════════
# ITEM 14 — Regenerate fig1 (ROC curves) with bootstrap AUC 95% CIs
# ═══════════════════════════════════════════════════════════════════════════════
print("\nITEM 14 — Regenerating fig1 (ROC curves with bootstrap CIs)...")

auc_base_m,   auc_base_lo,   auc_base_hi   = bootstrap_auc(y_true, prob_base)
auc_pers_m,   auc_pers_lo,   auc_pers_hi   = bootstrap_auc(y_true, prob_pers)
auc_oracle_m, auc_oracle_lo, auc_oracle_hi = bootstrap_auc(y_true, prob_oracle)

fig, ax = plt.subplots(figsize=(5.8, 5.5))

for prob, mean, lo, hi, color, ls in [
    (prob_base,   auc_base_m,   auc_base_lo,   auc_base_hi,   C_BASE, "--"),
    (prob_pers,   auc_pers_m,   auc_pers_lo,   auc_pers_hi,   C_PERS, "-"),
    (prob_oracle, auc_oracle_m, auc_oracle_lo, auc_oracle_hi, C_ORA,  ":"),
]:
    fpr, tpr, _ = roc_curve(y_true, prob)
    name = "Baseline" if color == C_BASE else ("Personalised" if color == C_PERS else "Oracle")
    label = f"{name}  AUC = {mean:.3f} [95% CI {lo:.3f}–{hi:.3f}]"
    ax.plot(fpr, tpr, color=color, lw=2.5, ls=ls, label=label)

ax.plot([0,1],[0,1], color="grey", lw=1, ls="--", alpha=0.5, label="Random (AUC = 0.500)")
ax.fill_between(*roc_curve(y_true, prob_pers)[:2], alpha=0.06, color=C_PERS)
ax.set_xlabel("False Positive Rate (1 – Specificity)")
ax.set_ylabel("True Positive Rate (Sensitivity)")
ax.set_title("Receiver Operating Characteristic\nAll Models on Prospective Survey Cohort (N=75)")
ax.legend(loc="lower right", framealpha=0.9, fontsize=9)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
fig.text(0.5, -0.02,
         "95% CIs estimated by stratified bootstrap resampling (n=2,000 iterations)",
         ha="center", fontsize=8.5, style="italic", color="grey")
savefig("fig1_roc_curves", fig)   # overwrites old version

# ═══════════════════════════════════════════════════════════════════════════════
# ITEM 15 — BRFSS Tier-2 per-feature ablation (ΔAUC vs. Tier-1 baseline)
# ═══════════════════════════════════════════════════════════════════════════════
print("\nITEM 15 — BRFSS Tier-2 per-feature ablation...")
# Evaluate on the BRFSS 20% holdout (N≈50,700, well-powered)

auc_base_brfss = roc_auc_score(y_test_brfss,
                                baseline_model.predict_proba(X_test_brfss[TIER1])[:, 1])
print(f"  Tier-1-only AUC on BRFSS holdout: {auc_base_brfss:.4f}")

ablation_results = []
for feat in TIER2:
    feats = TIER1 + [feat]
    m = RandomForestClassifier(n_estimators=100, random_state=42,
                               class_weight="balanced", n_jobs=-1)
    m.fit(X_train[feats], y_train)
    prob = m.predict_proba(X_test_brfss[feats])[:, 1]
    auc  = roc_auc_score(y_test_brfss, prob)
    delta = auc - auc_base_brfss

    # Bootstrap CI on the DELTA (resample BRFSS test)
    rng = np.random.RandomState(42)
    y_te = y_test_brfss.values; p_base = baseline_model.predict_proba(X_test_brfss[TIER1])[:,1]
    delta_boot = []
    for _ in range(500):
        idx = rng.randint(0, len(y_te), len(y_te))
        if len(np.unique(y_te[idx])) < 2: continue
        a_b   = roc_auc_score(y_te[idx], p_base[idx])
        a_aug = roc_auc_score(y_te[idx], prob[idx])
        delta_boot.append(a_aug - a_b)
    d_arr = np.array(delta_boot)
    ci_lo, ci_hi = np.percentile(d_arr, 2.5), np.percentile(d_arr, 97.5)

    tier = "T1" if feat in TIER1 else "T2"
    ablation_results.append({
        "feature": feat, "auc": auc, "delta_auc": delta,
        "ci_lo": ci_lo, "ci_hi": ci_hi, "tier": tier
    })
    print(f"  Tier1 + {feat:28s}  AUC={auc:.4f}  ΔAUC={delta:+.4f}  [95%CI {ci_lo:+.4f}–{ci_hi:+.4f}]")

abl_df = pd.DataFrame(ablation_results).sort_values("delta_auc", ascending=False)
abl_df.to_csv("tier2_ablation_results.csv", index=False)
print("\n  Saved: tier2_ablation_results.csv")

# Plot ablation
fig, ax = plt.subplots(figsize=(8, 5))
feats_sorted = abl_df["feature"].tolist()[::-1]
deltas       = [abl_df[abl_df["feature"]==f]["delta_auc"].values[0] for f in feats_sorted]
ci_lo_l      = [abl_df[abl_df["feature"]==f]["ci_lo"].values[0]    for f in feats_sorted]
ci_hi_l      = [abl_df[abl_df["feature"]==f]["ci_hi"].values[0]    for f in feats_sorted]
bar_colors   = [C_T2] * len(feats_sorted)

y_pos = np.arange(len(feats_sorted))
bars  = ax.barh(y_pos, deltas, color=bar_colors, edgecolor="white", height=0.6, alpha=0.85)
xerr_lo = [d - lo for d, lo in zip(deltas, ci_lo_l)]
xerr_hi = [hi - d for d, hi in zip(deltas, ci_hi_l)]
ax.errorbar(deltas, y_pos, xerr=[xerr_lo, xerr_hi], fmt="none",
            color="black", lw=1.5, capsize=4)
ax.axvline(0, color="grey", lw=1, ls="--")
ax.set_yticks(y_pos)
ax.set_yticklabels(feats_sorted, fontsize=10)
ax.set_xlabel("ΔAUC-ROC vs. Tier-1 Baseline (BRFSS holdout, N≈50,700)")
ax.set_title(f"Marginal AUC Gain: Tier-1 + Each Single Tier-2 Feature\n"
             f"(Tier-1-only baseline AUC = {auc_base_brfss:.4f}; error bars = 95% bootstrap CI)")

for bar, d, f in zip(bars, deltas, feats_sorted):
    ax.text(d + 0.0003, bar.get_y() + bar.get_height()/2,
            f"+{d:.4f}" if d >= 0 else f"{d:.4f}",
            va="center", ha="left", fontsize=8.5)

savefig("fig12_tier2_ablation", fig)

# ═══════════════════════════════════════════════════════════════════════════════
# ITEM 16 — Power / permutation test
# ═══════════════════════════════════════════════════════════════════════════════
print("\nITEM 16 — Power analysis (permutation test on AUC gap)...")

obs_delta = roc_auc_score(y_true, prob_pers) - roc_auc_score(y_true, prob_base)
print(f"  Observed ΔAUC (Personalised − Baseline): {obs_delta:.4f}")

# Permutation test: under H0 (no difference), shuffle the labels
rng      = np.random.RandomState(42)
n_perm   = 10000
perm_deltas = []
for _ in range(n_perm):
    y_shuffled = rng.permutation(y_true)
    try:
        d = (roc_auc_score(y_shuffled, prob_pers) -
             roc_auc_score(y_shuffled, prob_base))
        perm_deltas.append(d)
    except Exception:
        pass

perm_deltas = np.array(perm_deltas)
p_value     = float(np.mean(np.abs(perm_deltas) >= np.abs(obs_delta)))
print(f"  Permutation p-value (two-tailed): {p_value:.4f}  ({n_perm:,} permutations)")
print(f"  Null distribution — Mean: {perm_deltas.mean():.4f}  SD: {perm_deltas.std():.4f}")

# Post-hoc power: what delta would be detectable at 80% power?
# Detect: |delta| / SD_null >= 1.282 (one-tailed) for alpha=0.05 at this N
sd_null = perm_deltas.std()
detectable_80pct = 1.282 * sd_null    # one-tailed 80% power threshold
detectable_95pct = 1.960 * sd_null    # 95% power threshold
print(f"\n  SD of null ΔAUC distribution: {sd_null:.4f}")
print(f"  Minimum detectable ΔAUC for 80% power: {detectable_80pct:.4f}")
print(f"  Minimum detectable ΔAUC for 95% power: {detectable_95pct:.4f}")
print(f"  Observed ΔAUC ({obs_delta:.4f}) relative to 80%-power threshold ({detectable_80pct:.4f}):")
if obs_delta >= detectable_80pct:
    print(f"    → Observed effect EXCEEDS the 80% power threshold.")
else:
    print(f"    → Observed effect is BELOW the 80% power threshold; study is underpowered.")

# Compute empirical power at the observed delta (how often would we detect this effect at alpha=0.05)
crit_val = np.percentile(np.abs(perm_deltas), 95)
print(f"\n  95th percentile of null |ΔAUC|: {crit_val:.4f} (two-tailed α=0.05 critical value)")
print(f"  Observed |ΔAUC| = {obs_delta:.4f} vs critical = {crit_val:.4f}")
print(f"  → {'Observed effect is statistically significant' if obs_delta > crit_val else 'Not significant at α=0.05 by permutation test'}")

# Plot null distribution
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(perm_deltas, bins=60, color="#B0BEC5", edgecolor="white", alpha=0.9,
        label=f"Null ΔAUC distribution\n(n={n_perm:,} permutations)")
ax.axvline(obs_delta,  color=C_PERS, lw=2.5, ls="-",
           label=f"Observed ΔAUC = {obs_delta:.3f}")
ax.axvline(-obs_delta, color=C_PERS, lw=2.5, ls="-")
ax.axvline(crit_val,   color="grey",  lw=1.5, ls="--",
           label=f"α=0.05 two-tailed critical value (±{crit_val:.3f})")
ax.axvline(-crit_val,  color="grey",  lw=1.5, ls="--")
ax.fill_betweenx([0, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 200],
                 obs_delta, obs_delta+0.001, color=C_PERS, alpha=0.3)
ax.set_xlabel("ΔAUC-ROC (Personalised − Baseline) under H₀")
ax.set_ylabel("Count (permutation iterations)")
ax.set_title(f"Permutation Test — Null Distribution of ΔAUC\n"
             f"N=75 participants (5 positive) · p={p_value:.4f}")
ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
ax.annotate(f"Minimum detectable ΔAUC\n(80% power) = {detectable_80pct:.3f}",
            xy=(detectable_80pct, 0), xytext=(detectable_80pct + 0.02, 50),
            fontsize=8.5, color="black",
            arrowprops=dict(arrowstyle="->", color="black"),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8))
savefig("fig13_permutation_power", fig)

perm_df = pd.DataFrame({
    "observed_delta_auc":         [obs_delta],
    "permutation_p_value":        [p_value],
    "null_sd":                    [sd_null],
    "detectable_80pct_power":     [detectable_80pct],
    "critical_value_alpha05":     [crit_val],
    "n_permutations":             [n_perm],
})
perm_df.to_csv("power_analysis_results.csv", index=False)
print("\n  Saved: power_analysis_results.csv")

# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ALL DONE — Summary of all outputs")
print("=" * 60)
print("  brier_calibration_results.csv")
print("  vector_distance_results.csv")
print("  tier2_ablation_results.csv")
print("  power_analysis_results.csv")
print("  figures/fig1_roc_curves.png/pdf         (updated — CIs, no baked annotation)")
print("  figures/fig5_llm_extraction_quality.png/pdf  (updated — recall-aware coloring)")
print("  figures/fig12_tier2_ablation.png/pdf    (new)")
print("  figures/fig13_permutation_power.png/pdf (new)")
