import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, recall_score, mean_absolute_error
from scipy.stats import pearsonr
np.random.seed(42)
REPO="/Users/rithvikhanumolu/Desktop/Research copy"
TIER1=["HighBP","BMI","Smoker","PhysActivity","Fruits","Veggies","HvyAlcoholConsump","GenHlth","Sex","Age"]
BIN=["HighChol","CholCheck","Stroke","HeartDiseaseorAttack","AnyHealthcare","NoDocbcCost","DiffWalk"]
NUM=["MentHlth","PhysHlth","Education","Income"]; TIER2=BIN+NUM
b=pd.read_csv(f"{REPO}/Diabetes.csv"); yb=b["Diabetes_012"].apply(lambda v:0 if v==0 else 1)
Xtr,_,ytr,_=train_test_split(b.drop("Diabetes_012",axis=1),yb,test_size=0.2,random_state=42,stratify=yb)
s=pd.read_csv(f"{REPO}/survey_comparison_results.csv"); Xs=s[TIER1].astype(float).values
bench=pd.read_csv(f"{REPO}/reviewer_response_outputs/two_model_extraction_benchmark.csv")
def bv(model,feat,col):
    r=bench[(bench.model==model)&(bench.feature==feat)]
    return None if (r.empty or pd.isna(r[col].iloc[0])) else round(float(r[col].iloc[0]),3)
OUT={"protocol":"Tier1->Tier2 per-feature predictor on BRFSS 80/20 train (seed42), StandardScaler+ [binary:LogisticRegression(class_weight=balanced), hard predict()@0.5; numeric:Ridge]. Scored on 75 survey vs same structured GT. No free text, no SHAP, no baseline-risk input.","features":{}}
Xtr1=Xtr[TIER1].values
for f in TIER2:
    g=s[f"gt_{f}"].values.astype(float); ytrf=b.loc[Xtr.index,f]
    if f in BIN:
        m=make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=2000)).fit(Xtr1,ytrf.astype(int))
        pred=m.predict(Xs)
        OUT["features"][f]={"type":"binary","profile_f1":round(f1_score(g,pred,zero_division=0),3),
            "profile_recall":round(recall_score(g,pred,zero_division=0),3),"n_pos_gt":int(g.sum()),
            "llm_gpt4o_f1":bv("GPT-4o",f,"f1"),"llm_llama_f1":bv("Llama3-8B",f,"f1")}
        d=OUT["features"][f]; d["delta_gpt4o_minus_profile_f1"]=None if d["llm_gpt4o_f1"] is None else round(d["llm_gpt4o_f1"]-d["profile_f1"],3)
    else:
        m=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(Xtr1,ytrf.astype(float))
        pred=m.predict(Xs)
        OUT["features"][f]={"type":"numeric","profile_r":round(float(pearsonr(g,pred)[0]),3) if np.std(pred)>0 else 0.0,
            "profile_mae":round(float(mean_absolute_error(g,pred)),3),
            "llm_gpt4o_r":bv("GPT-4o",f,"pearson_r"),"llm_llama_r":bv("Llama3-8B",f,"pearson_r")}
        d=OUT["features"][f]; d["delta_gpt4o_minus_profile_r"]=None if d["llm_gpt4o_r"] is None else round(d["llm_gpt4o_r"]-d["profile_r"],3)
json.dump(OUT,open(f"{REPO}/outputs/profile_only_baseline.json","w"),indent=2)
print("feat                   | profile | GPT-4o | Δ(GPT-profile) | Llama | verdict")
for f in TIER2:
    d=OUT["features"][f]
    if d["type"]=="binary":
        v="TEXT ADDS" if (d["delta_gpt4o_minus_profile_f1"] or 0)>=0.1 else ("~PROFILE" if abs(d["delta_gpt4o_minus_profile_f1"] or 0)<0.1 else "PROFILE>LLM")
        print(f"{f:22s} | F1 {d['profile_f1']:.3f} | {d['llm_gpt4o_f1']} | {d['delta_gpt4o_minus_profile_f1']} | {d['llm_llama_f1']} | {v}")
    else:
        dd=d["delta_gpt4o_minus_profile_r"] or 0
        v="TEXT ADDS" if dd>=0.1 else ("~PROFILE" if abs(dd)<0.1 else "PROFILE>LLM")
        print(f"{f:22s} | r  {d['profile_r']:.3f} | {d['llm_gpt4o_r']} | {dd} | {d['llm_llama_r']} | {v}")
pd.DataFrame([{"feature":f,**OUT["features"][f]} for f in TIER2]).to_csv(f"{REPO}/outputs/profile_only_baseline.csv",index=False)
print("\nSaved outputs/profile_only_baseline.{json,csv}")
