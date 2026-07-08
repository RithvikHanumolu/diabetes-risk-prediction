"""Phase 6 exports + Phase 8 2x2 table.
- per-participant probabilities (all 75, all conditions, both extractors)
- release bundle (structured + extracted, raw free text WITHHELD)
- 2x2 predictive vs extractable table (BRFSS ablation x GPT-4o extraction quality)
"""
import json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
SEED=42
TIER1=["HighBP","BMI","Smoker","PhysActivity","Fruits","Veggies","HvyAlcoholConsump","GenHlth","Sex","Age"]
TIER2=["HighChol","CholCheck","Stroke","HeartDiseaseorAttack","AnyHealthcare","NoDocbcCost","MentHlth","PhysHlth","DiffWalk","Education","Income"]
ALL21=TIER1+TIER2; OUT="reviewer_response_outputs"
brfss=pd.read_csv("Diabetes.csv"); Xb=brfss.drop("Diabetes_012",axis=1); yb=brfss["Diabetes_012"].apply(lambda v:0 if v==0 else 1)
Xtr,_,ytr,_=train_test_split(Xb,yb,test_size=0.20,random_state=SEED,stratify=yb)
base_m=RandomForestClassifier(n_estimators=200,random_state=SEED,class_weight="balanced",n_jobs=-1).fit(Xtr[TIER1],ytr)
orac_m=RandomForestClassifier(n_estimators=200,random_state=SEED,class_weight="balanced",n_jobs=-1).fit(Xtr[ALL21],ytr)
t2med=Xtr[TIER2].median()
lla=pd.read_csv("survey_comparison_results.csv"); gpt=pd.read_csv("gpt-4o_survey_comparison_results.csv")
def probs(df,kind):
    X=df[TIER1].copy()
    for f in TIER2: X[f]=t2med[f] if kind=="median" else (df[f"gt_{f}"].values if kind=="oracle" else df[f].values)
    return orac_m.predict_proba(X[ALL21])[:,1]

# ── per-participant probability export (all 75) ──────────────────────────────
exp=lla[["participant_id","true_label"]+TIER1].copy()
exp["prob_baseline"]=base_m.predict_proba(lla[TIER1])[:,1]
exp["prob_median"]=probs(lla,"median")
exp["prob_personalized_llama3"]=probs(lla,"pers")
exp["prob_personalized_gpt4o"]=probs(gpt,"pers")
exp["prob_oracle"]=probs(lla,"oracle")
exp.to_csv(f"{OUT}/per_participant_probabilities_ALL75.csv",index=False)

# ── release bundle (raw free text WITHHELD by default) ───────────────────────
rel=lla[["participant_id","true_label"]+TIER1].copy()
for f in TIER2: rel[f"gt_{f}"]=lla[f"gt_{f}"]
for f in TIER2: rel[f"llama3_{f}"]=lla[f]
for f in TIER2: rel[f"gpt4o_{f}"]=gpt[f]
rel.to_csv(f"{OUT}/release_bundle_structured_extracted.csv",index=False)
schema={"note":"Release bundle. RAW FREE TEXT (q1-q5) WITHHELD due to re-identification risk in health narratives.",
        "columns":{"participant_id":"random UUID (only identifier)","true_label":"0/1 diabetes",
        "Tier1 (10)":"BRFSS-encoded structured intake","gt_*":"ground-truth Tier-2 self-report",
        "llama3_*":"Llama3-8B extracted Tier-2","gpt4o_*":"GPT-4o extracted Tier-2"},
        "withheld":"q1-q5 free-text answers (available on request under controlled terms after re-id review)"}
json.dump(schema, open(f"{OUT}/release_bundle_SCHEMA.json","w"), indent=2)

# ── 2x2 predictive vs extractable (GPT-4o) ───────────────────────────────────
abl=pd.read_csv("tier2_ablation_results.csv").set_index("feature")  # delta_auc per feature
bench=pd.read_csv(f"{OUT}/two_model_extraction_benchmark.csv")
g=bench[bench.model=="GPT-4o"].set_index("feature")
def extractable(f):
    r=g.loc[f]
    if r["type"]=="binary": return (float(r["f1"])>=0.4) if r["base_rate"]>=5 else None  # untestable if base<5
    return abs(float(r["pearson_r"]))>=0.2
rows=[]
for f in TIER2:
    dauc=float(abl.loc[f,"delta_auc"]); pred=dauc>0
    ext=extractable(f)
    rows.append({"feature":f,"delta_auc_brfss":round(dauc,4),"predictive(+ΔAUC)":pred,
                 "gpt4o_extractable":("untestable(base<5)" if ext is None else ext),
                 "base_rate":int(g.loc[f,"base_rate"])})
tbl=pd.DataFrame(rows)
tbl.to_csv(f"{OUT}/table_2x2_predictive_extractable.csv",index=False)
print(tbl.to_string(index=False))
print("\nQuadrants (GPT-4o):")
pe=tbl[(tbl["predictive(+ΔAUC)"])&(tbl["gpt4o_extractable"]==True)]["feature"].tolist()
pn=tbl[(tbl["predictive(+ΔAUC)"])&(tbl["gpt4o_extractable"]==False)]["feature"].tolist()
print("  PREDICTIVE & EXTRACTABLE:", pe)
print("  PREDICTIVE & NOT-EXTRACTABLE:", pn)
print(f"\nSaved exports to {OUT}/: per_participant_probabilities_ALL75.csv, release_bundle_*, table_2x2_*")
