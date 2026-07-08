"""Fix #3 artifact: save fB (Tier-1 baseline) impurity importances + fA sanity check.
Reproduces verify_phase345.py training config exactly (seed 42, n_estimators=200,
class_weight='balanced'). Deterministic; read-only lookup for Limitation 6."""
import json, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
SEED=42
TIER1=["HighBP","BMI","Smoker","PhysActivity","Fruits","Veggies","HvyAlcoholConsump","GenHlth","Sex","Age"]
TIER2=["HighChol","CholCheck","Stroke","HeartDiseaseorAttack","AnyHealthcare","NoDocbcCost","MentHlth","PhysHlth","DiffWalk","Education","Income"]
ALL21=TIER1+TIER2
brfss=pd.read_csv("Diabetes.csv")
Xb=brfss.drop("Diabetes_012",axis=1); yb=brfss["Diabetes_012"].apply(lambda v:0 if v==0 else 1)
Xtr,_,ytr,_=train_test_split(Xb,yb,test_size=0.20,random_state=SEED,stratify=yb)
fB=RandomForestClassifier(n_estimators=200,random_state=SEED,class_weight="balanced",n_jobs=-1).fit(Xtr[TIER1],ytr)
fA=RandomForestClassifier(n_estimators=200,random_state=SEED,class_weight="balanced",n_jobs=-1).fit(Xtr[ALL21],ytr)
impB={k:round(float(v),4) for k,v in zip(TIER1,fB.feature_importances_)}
impA={k:round(float(v),4) for k,v in zip(ALL21,fA.feature_importances_)}
out={"model_fB_tier1_baseline":{"features":TIER1,"impurity_importances":impB,
        "BMI":impB["BMI"],"Age":impB["Age"],
        "BMI_plus_Age_share_pct":round((impB["BMI"]+impB["Age"])*100,1)},
     "model_fA_oracle_sanity_check":{"BMI":impA["BMI"],"Age":impA["Age"],
        "BMI_plus_Age_share_pct":round((impA["BMI"]+impA["Age"])*100,1),
        "reproduces_fig12_0174_0129": round(impA["BMI"],3)==0.174 and round(impA["Age"],3)==0.129},
     "config":{"seed":SEED,"n_estimators":200,"class_weight":"balanced","source":"Diabetes.csv 80/20 stratified split"}}
json.dump(out, open("outputs/fB_impurity_importances.json","w"), indent=2)
print(json.dumps(out, indent=2))
