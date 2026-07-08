import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
REPO="/Users/rithvikhanumolu/Desktop/Research copy"
d=pd.read_csv(f"{REPO}/reviewer_response_outputs/per_participant_probabilities_ALL75.csv")
y=d["true_label"].values.astype(int)
ci=json.load(open(f"{REPO}/reviewer_response_outputs/two_model_downstream.json"))["downstream_auc_ci"]
# 4 canonical arms (match Table 6), CIs read from canonical artifact
arms=[("Baseline","prob_baseline","Baseline"),("Median-imputed","prob_median","Median-imputed"),
      ("Personalized-Llama3","prob_personalized_llama3","Personalized (LLM)"),("Oracle","prob_oracle","Oracle")]
col={"Baseline":"#888888","Median-imputed":"#2c7fb8","Personalized-Llama3":"#d95f0e","Oracle":"#31a354"}
fig,(axL,axR)=plt.subplots(1,2,figsize=(12,5))
for key,pc,lab in arms:
    fpr,tpr,_=roc_curve(y,d[pc].values); auc=ci[key][0]
    axL.plot(fpr,tpr,label=f"{lab} (AUC={auc:.3f})",color=col[key],lw=2)
axL.plot([0,1],[0,1],"k--",lw=1,alpha=.5); axL.set_xlabel("False positive rate"); axL.set_ylabel("True positive rate")
axL.set_title("Survey ROC (N=75, 5 positive)"); axL.legend(fontsize=9,loc="lower right")
labs=[a[2] for a in arms]; pts=[ci[a[0]][0] for a in arms]
lo=[ci[a[0]][0]-ci[a[0]][1] for a in arms]; hi=[ci[a[0]][2]-ci[a[0]][0] for a in arms]
ypos=np.arange(len(arms))[::-1]
axR.errorbar(pts,ypos,xerr=[lo,hi],fmt="o",color="#333",capsize=5,ms=7)
for x,yy in zip(pts,ypos): axR.annotate(f"{x:.3f}",(x,yy),textcoords="offset points",xytext=(0,8),ha="center",fontsize=9)
axR.axvline(0.5,ls="--",color="grey",alpha=.6); axR.set_yticks(ypos); axR.set_yticklabels(labs)
axR.set_xlabel("AUC-ROC (95% bootstrap CI)"); axR.set_xlim(0.2,1.0); axR.set_title("AUC with 95% CI (canonical, = Table 6)")
plt.tight_layout()
for ext in ("png","pdf"): fig.savefig(f"{REPO}/manuscript_build/fig_median_arm_comparison.{ext}",dpi=200,bbox_inches="tight")
plt.close()
print("Regenerated fig_median_arm_comparison from canonical CIs:")
for a in arms: print(f"  {a[2]:20s} {ci[a[0]][0]:.3f} [{ci[a[0]][1]:.3f}, {ci[a[0]][2]:.3f}]")
