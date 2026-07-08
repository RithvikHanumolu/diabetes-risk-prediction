"""
Canonical reconciliation of every Priority-1 number flagged [TO VERIFY] in the paper.
ONE fixed seed (42), ONE bootstrap protocol (n=2000, PAIRED across arms), ONE pass.

Produces a single authoritative set of numbers for:
  - Table 7  : BRFSS holdout 3-arm (Baseline / Median-imputed / Oracle) AUC + CI
  - Table 12 : BRFSS holdout + survey Accuracy/Recall/Precision (Youden J convention)
  - Table 8  : Survey 4-arm AUC + CI (Baseline / Median / Personalised / Oracle)
  - App. F   : permutation tests  Pers-vs-Baseline  and  Pers-vs-Median

Paired bootstrap = on each resample, the SAME row indices are used for every arm,
so the CIs are directly comparable (the property the paper needs).
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             accuracy_score, recall_score, precision_score, f1_score)

BRFSS_PATH = "/Users/rithvikhanumolu/Desktop/Research copy/Diabetes.csv"
SURV_PATH  = "/Users/rithvikhanumolu/Desktop/Research copy/survey_results_with_probs.csv"
OUT_DIR    = "/Users/rithvikhanumolu/Desktop/Research copy/reviewer_response_outputs"
SEED, NBOOT, NPERM = 42, 2000, 10000

TIER1 = ["HighBP","BMI","Smoker","PhysActivity","Fruits","Veggies",
         "HvyAlcoholConsump","GenHlth","Sex","Age"]
TIER2 = ["HighChol","CholCheck","Stroke","HeartDiseaseorAttack","AnyHealthcare",
         "NoDocbcCost","MentHlth","PhysHlth","DiffWalk","Education","Income"]
ALL21 = TIER1 + TIER2

def youden_thr(y, p):
    fpr, tpr, thr = roc_curve(y, p); return float(thr[np.argmax(tpr - fpr)])

def op_metrics(y, p):
    t = youden_thr(y, p); pred = (p >= t).astype(int)
    return dict(thr=round(t,4), acc=round(accuracy_score(y,pred),4),
                rec=round(recall_score(y,pred,zero_division=0),4),
                prec=round(precision_score(y,pred,zero_division=0),4),
                f1=round(f1_score(y,pred,zero_division=0),4))

def paired_bootstrap(y, prob_dict, n=NBOOT, seed=SEED):
    """One RNG, same indices applied to every arm on each resample -> comparable CIs."""
    rng = np.random.RandomState(seed)
    arms = list(prob_dict)
    samples = {a: [] for a in arms}
    for _ in range(n):
        idx = rng.randint(0, len(y), len(y))
        yt = y[idx]
        if len(np.unique(yt)) < 2:
            continue
        for a in arms:
            samples[a].append(roc_auc_score(yt, prob_dict[a][idx]))
    out = {}
    for a in arms:
        s = np.array(samples[a])
        out[a] = (round(roc_auc_score(y, prob_dict[a]),4),
                  round(float(np.percentile(s,2.5)),4),
                  round(float(np.percentile(s,97.5)),4))
    return out

def perm_test(y, pa, pb, n=NPERM, seed=SEED):
    obs = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    rng = np.random.RandomState(seed); null = []
    for _ in range(n):
        m = rng.randint(0,2,len(y)).astype(bool)
        null.append(roc_auc_score(y, np.where(m,pa,pb)) - roc_auc_score(y, np.where(m,pb,pa)))
    null = np.array(null)
    return round(float(obs),4), round(float(null.std()),4), round(float(np.mean(np.abs(null)>=abs(obs))),4)

# ========================= BRFSS =========================
print("Loading + training on BRFSS (seed 42, 80/20 stratified)…")
b = pd.read_csv(BRFSS_PATH)
lc = "Diabetes_binary" if "Diabetes_binary" in b.columns else "Diabetes_012"
b["label"] = (b[lc] > 0).astype(int) if lc == "Diabetes_012" else b[lc].astype(int)
b = b.dropna(subset=ALL21 + ["label"])
Xtr,Xte,ytr,yte = train_test_split(b[ALL21].values, b["label"].values,
                                   test_size=0.20, stratify=b["label"].values, random_state=SEED)
t2med = np.median(Xtr[:, 10:21], axis=0)

rf_base = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                 random_state=SEED, n_jobs=-1).fit(Xtr[:, :10], ytr)
rf_orac = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                 random_state=SEED, n_jobs=-1).fit(Xtr, ytr)

p_base_b = rf_base.predict_proba(Xte[:, :10])[:,1]
p_orac_b = rf_orac.predict_proba(Xte)[:,1]
Xmed_b = np.hstack([Xte[:, :10], np.tile(t2med, (len(Xte),1))])
p_med_b = rf_orac.predict_proba(Xmed_b)[:,1]

print(f"Bootstrapping BRFSS 3-arm (n={NBOOT}, paired)…")
brfss_ci = paired_bootstrap(yte, {"Baseline":p_base_b, "Median-imputed":p_med_b, "Oracle":p_orac_b})
brfss_op = {a: op_metrics(yte, p) for a,p in
            [("Baseline",p_base_b),("Median-imputed",p_med_b),("Oracle",p_orac_b)]}

# ========================= SURVEY =========================
print("Loading survey probabilities…")
s = pd.read_csv(SURV_PATH)
ys = s["true_label"].values
p_base_s = s["prob_baseline"].values
p_pers_s = s["prob_personalised"].values
p_orac_s = s["prob_oracle"].values
Xmed_s = np.hstack([s[TIER1].values.astype(float), np.tile(t2med, (len(s),1))])
p_med_s = rf_orac.predict_proba(Xmed_s)[:,1]

print(f"Bootstrapping survey 4-arm (n={NBOOT}, paired)…")
surv_ci = paired_bootstrap(ys, {"Baseline":p_base_s, "Median-imputed":p_med_s,
                                "Personalised":p_pers_s, "Oracle":p_orac_s})
surv_op = {a: op_metrics(ys, p) for a,p in
           [("Baseline",p_base_s),("Median-imputed",p_med_s),
            ("Personalised",p_pers_s),("Oracle",p_orac_s)]}

print(f"Permutation tests (n={NPERM})…")
pb_obs, pb_sd, pb_p = perm_test(ys, p_pers_s, p_base_s)
pm_obs, pm_sd, pm_p = perm_test(ys, p_pers_s, p_med_s)

# ========================= REPORT =========================
def line(a, ci, op): return (f"  {a:16s} AUC={ci[0]:.4f}  CI[{ci[1]:.4f}, {ci[2]:.4f}]   "
                             f"Acc={op['acc']:.3f}  Rec={op['rec']:.3f}  Prec={op['prec']:.3f}  thr={op['thr']}")

print("\n" + "="*78)
print("TABLE 7  — BRFSS HOLDOUT (N=50,736)  [seed 42, n=2000 paired bootstrap, Youden J]")
print("="*78)
for a in ["Baseline","Median-imputed","Oracle"]:
    print(line(a, brfss_ci[a], brfss_op[a]))
print(f"\n  dAUC median-baseline = {brfss_ci['Median-imputed'][0]-brfss_ci['Baseline'][0]:+.4f}")
print(f"  dAUC oracle-median   = {brfss_ci['Oracle'][0]-brfss_ci['Median-imputed'][0]:+.4f}")
print(f"  dAUC oracle-baseline = {brfss_ci['Oracle'][0]-brfss_ci['Baseline'][0]:+.4f}  (combined)")

print("\n" + "="*78)
print("TABLE 8  — SURVEY (N=75, 5 pos)  [seed 42, n=2000 paired bootstrap, Youden J]")
print("="*78)
for a in ["Baseline","Median-imputed","Personalised","Oracle"]:
    print(line(a, surv_ci[a], surv_op[a]))

print("\n" + "="*78)
print("APPENDIX F — PERMUTATION TESTS (n=10,000, seed 42)")
print("="*78)
print(f"  Personalised - Baseline : dAUC={pb_obs:+.4f}  nullSD={pb_sd:.4f}  p={pb_p:.4f}")
print(f"  Personalised - Median   : dAUC={pm_obs:+.4f}  nullSD={pm_sd:.4f}  p={pm_p:.4f}")

# save
rows = []
for a in ["Baseline","Median-imputed","Oracle"]:
    c,o = brfss_ci[a], brfss_op[a]
    rows.append(dict(dataset="BRFSS_holdout",arm=a,AUC=c[0],CI_lo=c[1],CI_hi=c[2],**o))
for a in ["Baseline","Median-imputed","Personalised","Oracle"]:
    c,o = surv_ci[a], surv_op[a]
    rows.append(dict(dataset="Survey",arm=a,AUC=c[0],CI_lo=c[1],CI_hi=c[2],**o))
pd.DataFrame(rows).to_csv(f"{OUT_DIR}/verified_paper_numbers.csv", index=False)
with open(f"{OUT_DIR}/verified_permutation_tests.json","w") as f:
    json.dump({"seed":SEED,"n_boot":NBOOT,"n_perm":NPERM,
               "pers_vs_baseline":{"delta":pb_obs,"null_sd":pb_sd,"p":pb_p},
               "pers_vs_median":{"delta":pm_obs,"null_sd":pm_sd,"p":pm_p}}, f, indent=2)
print(f"\nSaved: {OUT_DIR}/verified_paper_numbers.csv")
print(f"Saved: {OUT_DIR}/verified_permutation_tests.json")
