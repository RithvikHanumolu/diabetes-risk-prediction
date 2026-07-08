import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report,
    accuracy_score, precision_score, recall_score, f1_score, roc_curve,
)

TIER1 = ["HighBP","BMI","Smoker","PhysActivity","Fruits","Veggies","HvyAlcoholConsump","GenHlth","Sex","Age"]
TIER2 = ["HighChol","CholCheck","Stroke","HeartDiseaseorAttack","AnyHealthcare","NoDocbcCost","MentHlth","PhysHlth","DiffWalk","Education","Income"]

COL_MAP = {
    "highbp":"HighBP","highchol":"HighChol","cholcheck":"CholCheck","bmi":"BMI",
    "smoker":"Smoker","stroke":"Stroke","heartdiseaseorattack":"HeartDiseaseorAttack",
    "physactivity":"PhysActivity","fruits":"Fruits","veggies":"Veggies",
    "hvyalcoholconsump":"HvyAlcoholConsump","anyhealthcare":"AnyHealthcare",
    "nodocbccost":"NoDocbcCost","genhlth":"GenHlth","menthlth":"MentHlth",
    "physhlth":"PhysHlth","diffwalk":"DiffWalk","sex":"Sex","age":"Age",
    "education":"Education","income":"Income",
}

# Train on BRFSS
print("Loading BRFSS and training models...")
brfss = pd.read_csv("Diabetes.csv")
X = brfss.drop("Diabetes_012", axis=1)
y = brfss["Diabetes_012"].apply(lambda v: 0 if v == 0 else 1)
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

baseline = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1)
baseline.fit(X_train[TIER1], y_train)

oracle = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1)
oracle.fit(X_train[TIER1 + TIER2], y_train)
print("Done.\n")

# Test on your 75 collected participants
survey = pd.read_csv("/Users/rithvikhanumolu/Downloads/cleaned_diabetes_survey.csv").rename(columns=COL_MAP)
survey["target"] = survey["label"].map({"No": 0, "Yes": 1})
y_true = survey["target"].values

prob_base   = baseline.predict_proba(survey[TIER1])[:, 1]
prob_oracle = oracle.predict_proba(survey[TIER1 + TIER2])[:, 1]

def best_threshold(y_true, probs):
    """Youden's J: threshold that maximises sensitivity + specificity - 1."""
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    j = tpr - fpr
    return float(thresholds[np.argmax(j)])

thresh_base   = best_threshold(y_true, prob_base)
thresh_oracle = best_threshold(y_true, prob_oracle)
print(f"Optimal thresholds — Baseline: {thresh_base:.3f}  |  Oracle: {thresh_oracle:.3f}\n")

pred_base   = (prob_base   >= thresh_base).astype(int)
pred_oracle = (prob_oracle >= thresh_oracle).astype(int)

pos = y_true == 1
neg = y_true == 0

print("=" * 55)
print(f"  Results on your 75 participants ({y_true.sum()} with diabetes)")
print("=" * 55)
print(f"\n  {'Metric':30s} {'Baseline':>10s} {'Oracle':>10s}  {'Delta':>10s}")
print(f"  {'-'*62}")

def row(name, a, b):
    print(f"  {name:30s} {a:>10.4f} {b:>10.4f}  {b-a:>+10.4f}")

auc_b  = roc_auc_score(y_true, prob_base)
auc_o  = roc_auc_score(y_true, prob_oracle)
aprc_b = average_precision_score(y_true, prob_base)
aprc_o = average_precision_score(y_true, prob_oracle)
acc_b  = accuracy_score(y_true, pred_base)
acc_o  = accuracy_score(y_true, pred_oracle)
prec_b = precision_score(y_true, pred_base,  zero_division=0)
prec_o = precision_score(y_true, pred_oracle, zero_division=0)
rec_b  = recall_score(y_true, pred_base,  zero_division=0)
rec_o  = recall_score(y_true, pred_oracle, zero_division=0)
f1_b   = f1_score(y_true, pred_base,  zero_division=0)
f1_o   = f1_score(y_true, pred_oracle, zero_division=0)

row("AUC-ROC",   auc_b,  auc_o)
row("AUPRC",     aprc_b, aprc_o)
row("Accuracy",  acc_b,  acc_o)
row("Precision", prec_b, prec_o)
row("Recall",    rec_b,  rec_o)
row("F1",        f1_b,   f1_o)

print(f"\n  {'Mean risk — positives':30s} {prob_base[pos].mean():>10.3f} {prob_oracle[pos].mean():>10.3f}")
print(f"  {'Mean risk — negatives':30s} {prob_base[neg].mean():>10.3f} {prob_oracle[neg].mean():>10.3f}")
print(f"  {'Separation gap':30s} {prob_base[pos].mean()-prob_base[neg].mean():>+10.3f} {prob_oracle[pos].mean()-prob_oracle[neg].mean():>+10.3f}")

print(f"\n  Individual risk scores for the 5 diabetes-positive participants:")
print(f"  {'Participant':38s} {'Baseline':>10s} {'Oracle':>10s} {'GT label':>10s}")
print(f"  {'-'*70}")
pos_rows = survey[survey["target"] == 1].copy()
pos_rows["prob_base"]   = prob_base[pos]
pos_rows["prob_oracle"] = prob_oracle[pos]
for _, r in pos_rows.iterrows():
    pid = str(r.get("participant_id", r.name))[:36]
    print(f"  {pid:38s} {r.prob_base:>10.3f} {r.prob_oracle:>10.3f} {'Diabetes':>10s}")

print(f"\n  Baseline  classification report:")
print(classification_report(y_true, pred_base, target_names=["No Diabetes","Diabetes"], zero_division=0))
print(f"  Oracle classification report:")
print(classification_report(y_true, pred_oracle, target_names=["No Diabetes","Diabetes"], zero_division=0))
