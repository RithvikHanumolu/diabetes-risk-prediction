# Regenerate fig_median_arm_recall (positive-case detection) with correct "Personalized" spelling,
# reading recall values from the canonical median_arm_comparison.csv (no retraining).
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
REPO="/Users/rithvikhanumolu/Desktop/Research copy"
d=pd.read_csv(f"{REPO}/reviewer_response_outputs/median_arm_comparison.csv").set_index("arm")
arms=["Baseline","Median-imputed","Personalised","Oracle"]  # csv uses British key for the personalized arm
disp=["Baseline","Median-imputed","Personalized","Oracle"]
COLORS=["#E63946","#F4A100","#2196F3","#4CAF50"]
npos=5
recall=[d.loc[a,"Recall"] for a in arms]; tp=[int(d.loc[a,"TP"]) for a in arms]
fig,ax=plt.subplots(figsize=(10,5.5))
bars=ax.bar(disp,recall,color=COLORS,edgecolor="white")
for b,r,t in zip(bars,recall,tp):
    ax.text(b.get_x()+b.get_width()/2, r+0.02, f"{t}/{npos}\n({r*100:.0f}%)", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.axhline(0.5,ls="--",color="grey",alpha=.6)
ax.set_ylim(0,1.28); ax.set_ylabel("Recall (Sensitivity) at Youden's J Threshold",fontsize=11)
ax.set_title("Positive-Case Detection: How Many of the 5 Diabetes Cases Were Found?",fontsize=12)
plt.setp(ax.get_xticklabels(),rotation=12,ha="right",fontsize=10.5)
plt.tight_layout()
for ext in ("png","pdf"): fig.savefig(f"{REPO}/manuscript_build/fig_median_arm_recall.{ext}",dpi=300,bbox_inches="tight")
plt.close(); print("Regenerated fig_median_arm_recall:", list(zip(disp,tp)))
