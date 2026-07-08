import numpy as np, pandas as pd, json
from scipy.stats import pearsonr
REPO="/Users/rithvikhanumolu/Desktop/Research copy"
s=pd.read_csv(f"{REPO}/survey_comparison_results.csv")
# plausible ranges for structured fields
RANGES={"BMI":(13,70),"GenHlth":(1,5),"Age":(1,13),"HighBP":(0,1),"Smoker":(0,1),"PhysActivity":(0,1),
 "Fruits":(0,1),"Veggies":(0,1),"HvyAlcoholConsump":(0,1),"Sex":(0,1),
 "gt_HighChol":(0,1),"gt_CholCheck":(0,1),"gt_Stroke":(0,1),"gt_HeartDiseaseorAttack":(0,1),
 "gt_AnyHealthcare":(0,1),"gt_NoDocbcCost":(0,1),"gt_DiffWalk":(0,1),
 "gt_MentHlth":(0,30),"gt_PhysHlth":(0,30),"gt_Education":(1,6),"gt_Income":(1,8)}
audit={}; bad_rows=set()
for col,(lo,hi) in RANGES.items():
    if col not in s.columns: continue
    v=s[col].astype(float); mask=(v<lo)|(v>hi)
    n=int(mask.sum())
    if n>0: audit[col]={"n_out_of_range":n,"pct":round(100*n/len(s),1),"range":[lo,hi],"values":sorted(v[mask].tolist())}
    bad_rows|=set(np.where(mask)[0].tolist())
# BMI<=12 specifically
bmi_le12=int((s["BMI"]<=12).sum())
summary={"n_participants":len(s),"n_with_any_out_of_range":len(bad_rows),"pct_any":round(100*len(bad_rows)/len(s),1),
 "BMI_le_12":bmi_le12,"BMI_le_12_pct":round(100*bmi_le12/len(s),1),"per_field":audit}
json.dump(summary,open(f"{REPO}/outputs/data_quality_audit.json","w"),indent=2)
pd.DataFrame([{"field":k,**{kk:vv for kk,vv in val.items() if kk!='values'}} for k,val in audit.items()]).to_csv(f"{REPO}/outputs/data_quality_audit.csv",index=False)
print(json.dumps(summary,indent=2))
# sensitivity: MentHlth/PhysHlth extraction r excluding participants with corrupted numeric entries (BMI<=12 as marker of bad intake)
gpt=pd.read_csv(f"{REPO}/gpt-4o_survey_comparison_results.csv")
keep=(s["BMI"]>12).values
for f in ["MentHlth","PhysHlth"]:
    g=gpt[f"gt_{f}"].values.astype(float); p=gpt[f].values.astype(float)
    r_all=pearsonr(g,p)[0]; r_clean=pearsonr(g[keep],p[keep])[0]
    print(f"\nGPT-4o {f} r: all75={r_all:.3f}  excl-BMI<=12(n={keep.sum()})={r_clean:.3f}")
