"""Phase 3 (n reconciliation + claim spot-checks), Phase 4 (BMI=10 LOO, both models),
Phase 5 (cohort-task mismatch stats). Seed 42."""
import json, numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, recall_score
SEED=42
TIER1=["HighBP","BMI","Smoker","PhysActivity","Fruits","Veggies","HvyAlcoholConsump","GenHlth","Sex","Age"]
TIER2=["HighChol","CholCheck","Stroke","HeartDiseaseorAttack","AnyHealthcare","NoDocbcCost","MentHlth","PhysHlth","DiffWalk","Education","Income"]
ALL21=TIER1+TIER2; OUT="reviewer_response_outputs"

brfss=pd.read_csv("Diabetes.csv")
print("=== PHASE 3: n reconciliation ===")
print("BRFSS total rows:", len(brfss))
Xb=brfss.drop("Diabetes_012",axis=1); yb=brfss["Diabetes_012"].apply(lambda v:0 if v==0 else 1)
Xtr,Xte,ytr,yte=train_test_split(Xb,yb,test_size=0.20,random_state=SEED,stratify=yb)
print(f"train={len(Xtr)}  holdout={len(Xte)}  total={len(Xtr)+len(Xte)}  holdout_pos={int(yte.sum())}")
print(f"claim check: train=202944? {len(Xtr)==202944}   holdout=50736? {len(Xte)==50736}   total=253680? {len(brfss)==253680}")

base_m=RandomForestClassifier(n_estimators=200,random_state=SEED,class_weight="balanced",n_jobs=-1).fit(Xtr[TIER1],ytr)
orac_m=RandomForestClassifier(n_estimators=200,random_state=SEED,class_weight="balanced",n_jobs=-1).fit(Xtr[ALL21],ytr)
t2med=Xtr[TIER2].median()

# ── PHASE 4: BMI=10 leave-one-out (both extractors) ──────────────────────────
print("\n=== PHASE 4: BMI=10 leave-one-out ===")
lla=pd.read_csv("survey_comparison_results.csv"); gpt=pd.read_csv("gpt-4o_survey_comparison_results.csv")
def probs(df,kind):
    X=df[TIER1].copy()
    for f in TIER2:
        X[f]= t2med[f] if kind=="median" else (df[f"gt_{f}"].values if kind=="oracle" else df[f].values)
    return orac_m.predict_proba(X[ALL21])[:,1]
y=lla["true_label"].values
P={"Baseline":base_m.predict_proba(lla[TIER1])[:,1],"Median":probs(lla,"median"),
   "Pers-Llama3":probs(lla,"pers"),"Pers-GPT4o":probs(gpt,"pers"),"Oracle":probs(lla,"oracle")}
bmi=lla["BMI"].values
drop_idx=np.where((y==1)&(bmi<=12))[0]
print("BMI<=12 positive participant index:", drop_idx, "id:", lla.iloc[drop_idx]["participant_id"].tolist())
keep=np.ones(len(y),bool); keep[drop_idx]=False
def auc_set(mask):
    return {a:round(roc_auc_score(y[mask],P[a][mask]),4) for a in P}
print("FULL (N=75):    ", auc_set(np.ones(len(y),bool)))
print("DROP BMI=10(74):", auc_set(keep))
bmi_loo={"full":auc_set(np.ones(len(y),bool)),"drop_bmi10":auc_set(keep),
         "dropped_id":lla.iloc[drop_idx]["participant_id"].tolist()}

# ── PHASE 5: cohort-task mismatch ────────────────────────────────────────────
print("\n=== PHASE 5: cohort-task mismatch ===")
imp=pd.Series(orac_m.feature_importances_,index=ALL21).sort_values(ascending=False)
print("Top oracle importances:", {k:round(v,3) for k,v in imp.head(4).items()})
print(f"BMI+Age share of total importance: {(imp['BMI']+imp['Age'])*100:.1f}%")
surv=lla
pos=surv[surv.true_label==1]; neg=surv[surv.true_label==0]
u_bmi=stats.mannwhitneyu(pos['BMI'],neg['BMI']); u_age=stats.mannwhitneyu(pos['Age'],neg['Age'])
print(f"pos vs neg BMI: {pos['BMI'].mean():.1f} vs {neg['BMI'].mean():.1f}  Mann-Whitney p={u_bmi.pvalue:.3f}")
print(f"pos vs neg Age: {pos['Age'].mean():.1f} vs {neg['Age'].mean():.1f}  Mann-Whitney p={u_age.pvalue:.3f}")
print(f"cohort BMI mean={surv['BMI'].mean():.1f} (BRFSS train mean={Xtr['BMI'].mean():.1f})")
print(f"cohort Age band mean={surv['Age'].mean():.1f} (BRFSS train mean={Xtr['Age'].mean():.1f})")
cohort={"bmi_age_importance_share":round(float((imp['BMI']+imp['Age'])*100),1),
        "pos_vs_neg_bmi":[round(pos['BMI'].mean(),1),round(neg['BMI'].mean(),1),round(float(u_bmi.pvalue),3)],
        "pos_vs_neg_age":[round(pos['Age'].mean(),1),round(neg['Age'].mean(),1),round(float(u_age.pvalue),3)],
        "cohort_vs_brfss_bmi":[round(surv['BMI'].mean(),1),round(Xtr['BMI'].mean(),1)],
        "cohort_vs_brfss_age":[round(surv['Age'].mean(),1),round(Xtr['Age'].mean(),1)],
        "top_importances":{k:round(float(v),3) for k,v in imp.head(6).items()}}
json.dump({"bmi_loo":bmi_loo,"cohort":cohort}, open(f"{OUT}/phase345_results.json","w"), indent=2)
print(f"\nSaved {OUT}/phase345_results.json")
