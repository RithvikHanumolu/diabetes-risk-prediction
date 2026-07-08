"""Fix #6: regenerate ONLY the reliability/calibration figure (manuscript fig11.png,
internally 'fig10_calibration') with the legend moved out from behind the annotation.
Mirrors the calibration block of generate_figures.py EXACTLY (same rcParams, colors,
seeded models, data, DPI, size, annotation); the ONLY change is legend loc
'upper left' -> 'lower right'. No other figure or analysis is touched."""
import shutil
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve
from sklearn.calibration import calibration_curve

# ── Publication style (identical to generate_figures.py) ─────────────────────
plt.rcParams.update({
    "font.family":        "DejaVu Serif",
    "font.size":          11,
    "axes.titlesize":     12,
    "axes.titleweight":   "bold",
    "axes.labelsize":     11,
    "xtick.labelsize":    10,
    "ytick.labelsize":    10,
    "legend.fontsize":    10,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.facecolor":  "white",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "grid.linestyle":     "--",
})
C_BASE  = "#E63946"; C_PERS  = "#2196F3"; C_ORA   = "#4CAF50"

TIER1 = ["HighBP","BMI","Smoker","PhysActivity","Fruits","Veggies",
         "HvyAlcoholConsump","GenHlth","Sex","Age"]
TIER2 = ["HighChol","CholCheck","Stroke","HeartDiseaseorAttack",
         "AnyHealthcare","NoDocbcCost","MentHlth","PhysHlth",
         "DiffWalk","Education","Income"]
ALL_F = TIER1 + TIER2

# ── Data & models (identical config: seed 42, 200 trees, class_weight balanced) ──
brfss  = pd.read_csv("Diabetes.csv")
X_all  = brfss.drop("Diabetes_012", axis=1)
y_all  = brfss["Diabetes_012"].apply(lambda v: 0 if v == 0 else 1)
X_train, _, y_train, _ = train_test_split(
    X_all, y_all, test_size=0.20, random_state=42, stratify=y_all)
baseline_model = RandomForestClassifier(n_estimators=200, random_state=42,
                                        class_weight="balanced", n_jobs=-1).fit(X_train[TIER1], y_train)
oracle_model   = RandomForestClassifier(n_estimators=200, random_state=42,
                                        class_weight="balanced", n_jobs=-1).fit(X_train[ALL_F], y_train)

llm_results = pd.read_csv("survey_comparison_results.csv")
y_true   = llm_results["true_label"].values
X_t1     = llm_results[TIER1].copy()
X_pers   = llm_results[ALL_F].copy()
X_oracle = llm_results[TIER1].copy()
for f in TIER2:
    X_oracle[f] = llm_results[f"gt_{f}"].values
prob_base   = baseline_model.predict_proba(X_t1)[:, 1]
prob_pers   = oracle_model.predict_proba(X_pers)[:, 1]
prob_oracle = oracle_model.predict_proba(X_oracle)[:, 1]

# ── Calibration plot (verbatim from generate_figures.py; ONLY legend loc changed) ──
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration", alpha=0.6)
for prob, label, color, ls in [
    (prob_base,   "Baseline",     C_BASE, "--"),
    (prob_pers,   "Personalized", C_PERS, "-"),
    (prob_oracle, "Oracle",       C_ORA,  ":"),
]:
    try:
        frac_pos, mean_pred = calibration_curve(y_true, prob, n_bins=5, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", color=color, lw=2, ls=ls,
                markersize=7, label=label)
    except Exception:
        pass
ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Fraction of Positives (Actual)")
ax.set_title("Probability Calibration Plot\n(Reliability Diagram, N=75)")
ax.legend(loc="lower right", framealpha=0.9)   # <-- was "upper left" (overlapped annotation)
ax.set_xlim([-0.02, 1.02]); ax.set_ylim([-0.02, 1.02])
ax.annotate("Points above diagonal = under-confident\n"
            "Points below diagonal = over-confident",
            xy=(0.02, 0.88), xycoords="axes fraction",
            fontsize=8.5, color="grey",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.7))

fig.savefig("figures/fig10_calibration.png", dpi=300, bbox_inches="tight")
fig.savefig("figures/fig10_calibration.pdf", bbox_inches="tight")
plt.close(fig)
shutil.copyfile("figures/fig10_calibration.png", "manuscript_build/fig11.png")
print("Regenerated figures/fig10_calibration.png(.pdf) and manuscript_build/fig11.png (legend -> lower right)")
