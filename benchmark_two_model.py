"""
Phase 1 analysis — two-model extraction benchmark + GPT-4o downstream re-analysis.
Compares Llama-3 (survey_comparison_results.csv) vs GPT-4o (gpt-4o_survey_comparison_results.csv).
Baseline/Median/Oracle are model-independent; only Personalized changes with the extractor.
Seed 42, n=2000 paired bootstrap, 10,000-iter exchangeability permutation.
"""
import json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             accuracy_score, recall_score, precision_score, f1_score)

SEED, NBOOT, NPERM = 42, 2000, 10000
TIER1 = ["HighBP","BMI","Smoker","PhysActivity","Fruits","Veggies",
         "HvyAlcoholConsump","GenHlth","Sex","Age"]
TIER2 = ["HighChol","CholCheck","Stroke","HeartDiseaseorAttack","AnyHealthcare",
         "NoDocbcCost","MentHlth","PhysHlth","DiffWalk","Education","Income"]
ALL21 = TIER1+TIER2
BINARY = {"HighChol","CholCheck","Stroke","HeartDiseaseorAttack","AnyHealthcare","NoDocbcCost","DiffWalk"}
OUT = "reviewer_response_outputs"

# ── retrain (seed 42) ─────────────────────────────────────────────────────────
brfss = pd.read_csv("Diabetes.csv")
Xb = brfss.drop("Diabetes_012", axis=1); yb = brfss["Diabetes_012"].apply(lambda v:0 if v==0 else 1)
Xtr,_,ytr,_ = train_test_split(Xb, yb, test_size=0.20, random_state=SEED, stratify=yb)
base_m = RandomForestClassifier(n_estimators=200,random_state=SEED,class_weight="balanced",n_jobs=-1).fit(Xtr[TIER1],ytr)
orac_m = RandomForestClassifier(n_estimators=200,random_state=SEED,class_weight="balanced",n_jobs=-1).fit(Xtr[ALL21],ytr)
t2med = Xtr[TIER2].median()

lla = pd.read_csv("survey_comparison_results.csv")
gpt = pd.read_csv("gpt-4o_survey_comparison_results.csv")
assert (lla["participant_id"].values == gpt["participant_id"].values).all(), "row order mismatch!"
y = lla["true_label"].values

def probs_for(df, use_gt=False, use_median=False):
    X = df[TIER1].copy()
    for f in TIER2:
        if use_median: X[f] = t2med[f]
        elif use_gt:   X[f] = df[f"gt_{f}"].values
        else:          X[f] = df[f].values
    return orac_m.predict_proba(X[ALL21])[:,1]

p_base = base_m.predict_proba(lla[TIER1])[:,1]
p_med  = probs_for(lla, use_median=True)
p_orac = probs_for(lla, use_gt=True)
p_lla  = probs_for(lla)
p_gpt  = probs_for(gpt)

# ── per-feature extraction benchmark ─────────────────────────────────────────
def feat_bench(df, tag):
    rows=[]
    for f in TIER2:
        gt = df[f"gt_{f}"].values.astype(float); pr = df[f].values.astype(float)
        if f in BINARY:
            tp=int(((gt==1)&(pr==1)).sum()); fp=int(((gt==0)&(pr==1)).sum())
            tn=int(((gt==0)&(pr==0)).sum()); fn=int(((gt==1)&(pr==0)).sum())
            rec=tp/(tp+fn) if tp+fn else 0; prec=tp/(tp+fp) if tp+fp else 0
            f1=2*prec*rec/(prec+rec) if prec+rec else 0
            rows.append(dict(model=tag,feature=f,type="binary",base_rate=int(gt.sum()),
                acc=round((tp+tn)/len(gt),3),precision=round(prec,3),recall=round(rec,3),
                f1=round(f1,3),TP=tp,FP=fp,TN=tn,FN=fn,mae="",pearson_r=""))
        else:
            mae=float(np.mean(np.abs(gt-pr))); r=float(np.corrcoef(gt,pr)[0,1]) if np.std(pr)>0 else 0.0
            rows.append(dict(model=tag,feature=f,type="numeric",base_rate=int((gt>0).sum()),
                acc="",precision="",recall="",f1="",TP="",FP="",TN="",FN="",
                mae=round(mae,3),pearson_r=round(r,3)))
    return rows

bench = feat_bench(lla,"Llama3-8B") + feat_bench(gpt,"GPT-4o")
pd.DataFrame(bench).to_csv(f"{OUT}/two_model_extraction_benchmark.csv", index=False)

# ── vector-distance diagnostic (GPT-4o) ──────────────────────────────────────
def vec_dist(df):
    rng = (Xtr[TIER2].max()-Xtr[TIER2].min()).replace(0,1).values
    L = df[TIER2].values.astype(float); G = df[[f"gt_{f}" for f in TIER2]].values.astype(float)
    M = np.tile(t2med.values,(len(df),1))
    d_lm = np.sqrt((((L-M)/rng)**2).sum(1)); d_lg=np.sqrt((((L-G)/rng)**2).sum(1)); d_gm=np.sqrt((((G-M)/rng)**2).sum(1))
    closer = float((d_lg < d_gm).mean())
    return dict(llm_to_median=round(d_lm.mean(),3), llm_to_gt=round(d_lg.mean(),3),
                gt_to_median=round(d_gm.mean(),3), pct_closer_than_median=round(closer*100,1))
vd_gpt = vec_dist(gpt); vd_lla = vec_dist(lla)

# ── downstream stats ─────────────────────────────────────────────────────────
def youden(y,p): fpr,tpr,t=roc_curve(y,p); return float(t[np.argmax(tpr-fpr)])
def ops(y,p):
    t=youden(y,p); pr=(p>=t).astype(int)
    return dict(thr=round(t,4),acc=round(accuracy_score(y,pr),4),
        rec=round(recall_score(y,pr,zero_division=0),4),prec=round(precision_score(y,pr,zero_division=0),4),
        f1=round(f1_score(y,pr,zero_division=0),4),tp=int(((pr==1)&(y==1)).sum()))
def pboot(y,pd_,n=NBOOT,seed=SEED):
    rng=np.random.RandomState(seed); arms=list(pd_); S={a:[] for a in arms}
    for _ in range(n):
        idx=rng.randint(0,len(y),len(y))
        if len(np.unique(y[idx]))<2: continue
        for a in arms: S[a].append(roc_auc_score(y[idx],pd_[a][idx]))
    return {a:(round(roc_auc_score(y,pd_[a]),4),round(np.percentile(S[a],2.5),4),round(np.percentile(S[a],97.5),4)) for a in arms}
def swapperm(y,pa,pb,n=NPERM,seed=SEED):
    obs=roc_auc_score(y,pa)-roc_auc_score(y,pb); rng=np.random.RandomState(seed); nd=[]
    for _ in range(n):
        m=rng.randint(0,2,len(y)).astype(bool)
        nd.append(roc_auc_score(y,np.where(m,pa,pb))-roc_auc_score(y,np.where(m,pb,pa)))
    nd=np.array(nd); return round(float(obs),4),round(float(np.mean(np.abs(nd)>=abs(obs))),4)

arms = {"Baseline":p_base,"Median-imputed":p_med,"Personalized-Llama3":p_lla,
        "Personalized-GPT4o":p_gpt,"Oracle":p_orac}
ci = pboot(y, arms)
opd = {a:ops(y,p) for a,p in arms.items()}
auprc = {a:round(average_precision_score(y,p),4) for a,p in arms.items()}
perm = {
  "GPT4o_vs_baseline": swapperm(y,p_gpt,p_base),
  "GPT4o_vs_median":   swapperm(y,p_gpt,p_med),
  "Llama3_vs_median":  swapperm(y,p_lla,p_med),
}
# per-positive risk
pos = np.where(y==1)[0]
perpos = [{"participant": lla.iloc[k]["participant_id"][:8], "BMI": float(lla.iloc[k]["BMI"]),
           "baseline":round(float(p_base[k]),3),"median":round(float(p_med[k]),3),
           "llama3":round(float(p_lla[k]),3),"gpt4o":round(float(p_gpt[k]),3),
           "oracle":round(float(p_orac[k]),3)} for k in pos]

out = {"parse_rates":{"Llama3":"73/75","GPT4o":"75/75"},
       "vector_distance":{"GPT4o":vd_gpt,"Llama3_recomputed":vd_lla},
       "downstream_auc_ci":{a:ci[a] for a in arms},
       "auprc":auprc,"operating_points":opd,"permutation_swap":perm,"per_positive":perpos}
json.dump(out, open(f"{OUT}/two_model_downstream.json","w"), indent=2)

# ── print ─────────────────────────────────────────────────────────────────────
print("PARSE RATES:  Llama3 73/75   GPT-4o 75/75\n")
print("PER-FEATURE EXTRACTION (recall | f1 for binary; r for numeric):")
b=pd.DataFrame(bench)
for f in TIER2:
    l=b[(b.model=="Llama3-8B")&(b.feature==f)].iloc[0]; g=b[(b.model=="GPT-4o")&(b.feature==f)].iloc[0]
    if f in BINARY:
        print(f"  {f:22s} base={l.base_rate:>2}  Llama3 rec={l.recall:.2f} f1={l.f1:.2f} | GPT4o rec={g.recall:.2f} f1={g.f1:.2f}")
    else:
        print(f"  {f:22s} base={l.base_rate:>2}  Llama3 r={l.pearson_r:+.2f} mae={l.mae:.2f} | GPT4o r={g.pearson_r:+.2f} mae={g.mae:.2f}")
print("\nVECTOR DISTANCE (GPT-4o):", vd_gpt)
print("VECTOR DISTANCE (Llama3):", vd_lla)
print("\nDOWNSTREAM AUC [95% CI]:")
for a in arms: print(f"  {a:22s} {ci[a][0]:.4f} [{ci[a][1]:.4f}, {ci[a][2]:.4f}]  AUPRC={auprc[a]:.3f}  rec={opd[a]['rec']:.2f}({opd[a]['tp']}/5)")
print("\nPERMUTATION (swap, two-tailed):")
for k,v in perm.items(): print(f"  {k:22s} dAUC={v[0]:+.4f}  p={v[1]:.4f}")
print("\nPER-POSITIVE RISK:")
for r in perpos: print(f"  {r['participant']} BMI={r['BMI']:.0f}  base={r['baseline']} med={r['median']} llama={r['llama3']} gpt={r['gpt4o']} orac={r['oracle']}")
print(f"\nSaved {OUT}/two_model_extraction_benchmark.csv and two_model_downstream.json")
