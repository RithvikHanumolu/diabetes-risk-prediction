"""
Phase 6 figure regeneration — clean, caption-free assets (LaTeX \\captionof is the only caption).
Regenerates ONLY the three defective figures, writing into manuscript_build/:
  fig01.png  pipeline diagram (no baked caption; corrected title / N=202,944 / 4-arm)
  fig07.png  risk distribution -> STRIP/DOT plot (no violin; 5 positives can't support a density)
  fig08.png  individual 5 positives -> clean grouped bars, clean P1..P5 labels, no baked caption
Data: survey_results_with_probs.csv (seed-42 pipeline output). No API calls.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT = "manuscript_build"
C_BASE, C_PERS, C_ORA = "#E63946", "#2196F3", "#4CAF50"
d = pd.read_csv("survey_results_with_probs.csv")
y = d["true_label"].values
prob_base = d["prob_baseline"].values; prob_pers = d["prob_personalised"].values; prob_oracle = d["prob_oracle"].values
pos = np.where(y == 1)[0]
thr_pers, thr_base = 0.050, 0.821

# ── fig01: pipeline diagram (corrected, NO baked caption) ────────────────────
fig, ax = plt.subplots(figsize=(14, 6)); ax.set_xlim(0, 14); ax.set_ylim(0, 6); ax.axis("off")
def box(x,y,w,h,label,sub="",color="#E3F2FD"):
    ax.add_patch(mpatches.FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.1",
        facecolor=color,edgecolor="#555",linewidth=1.5))
    ax.text(x+w/2,y+h/2+(0.15 if sub else 0),label,ha="center",va="center",fontsize=9,fontweight="bold")
    if sub: ax.text(x+w/2,y+h/2-0.22,sub,ha="center",va="center",fontsize=7.5,color="#555",style="italic")
def arrow(x1,x2,yy=3.0):
    ax.annotate("",xy=(x2,yy),xytext=(x1,yy),arrowprops=dict(arrowstyle="-|>",color="#333",lw=1.8))
box(0.2,1.5,2.4,3.0,"BRFSS\nPublic Dataset","N=202,944 train\n(BRFSS 2015)","#E8F5E9")
box(0.2,0.1,2.4,1.2,"Survey\nParticipants","N=75 (Tier 1 +\nFree-Text Q&A)","#FFF9C4")
box(3.2,2.0,2.3,2.0,"Stage 1 & 2\nModel Training","Baseline (Tier 1)\nOracle (Tier 1+2)","#E3F2FD")
box(6.1,2.0,2.3,2.0,"Stage 3\nSHAP Explainer","Top-5 drivers\nper participant","#FCE4EC")
box(9.0,2.0,2.3,2.0,"Stage 4\nLLM Extraction","Llama-3 / GPT-4o\nfree-text -> Tier 2","#EDE7F6")
box(11.5,1.0,2.3,4.0,"Stage 5\nComparison","Baseline | Median |\nPersonalized | Oracle\n(4-arm)","#FFF3E0")
arrow(2.6,3.2,3.3)
ax.annotate("",xy=(3.2+2.3/2,2.0),xytext=(2.6,1.0),
            arrowprops=dict(arrowstyle="-|>",color="#333",lw=1.5,connectionstyle="arc3,rad=-0.3"))
arrow(5.5,6.1,3.0); arrow(8.4,9.0,3.0); arrow(11.3,11.5,3.0)
ax.text(5.8,3.15,"Risk\nScore",ha="center",fontsize=7.5,color="#555")
ax.text(8.7,3.15,"Questions\n+ Answers",ha="center",fontsize=7.5,color="#555")
ax.text(7.25,4.35,"Tier 1 features\n+ Free-text answers",ha="center",fontsize=8,color="#9C27B0",style="italic")
for x,label,color in [(1.4,"Training Phase","#388E3C"),(4.35,"Baseline &\nOracle Models","#1565C0"),
    (7.25,"SHAP-guided\nquestion gen","#C62828"),(10.15,"LLM Feature\nExtraction","#6A1B9A"),
    (12.65,"Evaluation","#E65100")]:
    ax.text(x,4.7,label,ha="center",fontsize=8.5,fontweight="bold",color=color)
ax.set_title("Simulated Single-Pass Feature-Extraction Pipeline for Diabetes Risk Screening",
             fontsize=13,fontweight="bold",pad=10)
plt.tight_layout(); fig.savefig(f"{OUT}/fig01.png",dpi=200,bbox_inches="tight"); plt.close()

# ── fig07: STRIP/DOT plot (replaces violin) ──────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
rng = np.random.RandomState(42)
for ax,(name,probs,col) in zip(axes,[("Baseline",prob_base,C_BASE),
                                      ("Personalised",prob_pers,C_PERS),("Oracle",prob_oracle,C_ORA)]):
    for cls,lab in [(0,"No Diabetes\n(n=70)"),(1,"Diabetes\n(n=5)")]:
        m = y==cls; xs = cls + (rng.rand(m.sum())-0.5)*0.18
        ax.scatter(xs, probs[m], s=(120 if cls==1 else 28),
                   color=col if cls==1 else "#9e9e9e",
                   alpha=(0.9 if cls==1 else 0.5), edgecolor="white", linewidth=0.6, zorder=3)
        ax.hlines(np.median(probs[m]), cls-0.22, cls+0.22, color="#333", lw=1.4, zorder=4)
    ax.set_xticks([0,1]); ax.set_xticklabels(["No Diabetes\n(n=70)","Diabetes\n(n=5)"])
    ax.set_xlabel("True Label"); ax.set_title(name, color=col, fontweight="bold")
    ax.set_xlim(-0.5,1.5)
axes[0].set_ylabel("Predicted Diabetes Risk Probability")
fig.suptitle("Predicted Risk by True Status (individual points; horizontal bar = median)",
             fontsize=12, fontweight="bold")
plt.tight_layout(); fig.savefig(f"{OUT}/fig07.png",dpi=200,bbox_inches="tight"); plt.close()

# ── fig08: individual 5 positives, clean labels, NO baked caption ────────────
pb,pp,po = prob_base[pos], prob_pers[pos], prob_oracle[pos]
x = np.arange(len(pos)); w = 0.25
fig, ax = plt.subplots(figsize=(8.5, 5))
for off,vals,lab,c in [(-w,pb,"Baseline",C_BASE),(0,pp,"Personalised",C_PERS),(w,po,"Oracle",C_ORA)]:
    bars = ax.bar(x+off, vals, w, label=lab, color=c, alpha=0.85, edgecolor="white")
    for bar in bars:
        h=bar.get_height(); ax.text(bar.get_x()+bar.get_width()/2, h+0.006, f"{h:.3f}",
                                    ha="center", va="bottom", fontsize=8)
ax.axhline(thr_pers, color=C_PERS, ls="--", lw=1.2, alpha=0.7, label=f"Personalised threshold ({thr_pers:.3f})")
ax.axhline(thr_base, color=C_BASE, ls=":",  lw=1.2, alpha=0.7, label=f"Baseline threshold ({thr_base:.3f})")
ax.set_xticks(x); ax.set_xticklabels([f"P{i+1}" for i in range(len(pos))], fontsize=11)
ax.set_xlabel("Diabetes-positive participant")
ax.set_ylabel("Predicted Diabetes Risk Probability")
ax.set_title("Predicted Risk for the 5 Diabetes-Positive Participants")
ax.set_ylim([0, max(pb.max(),pp.max(),po.max())*1.35]); ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
plt.tight_layout(); fig.savefig(f"{OUT}/fig08.png",dpi=200,bbox_inches="tight"); plt.close()

print("Regenerated (caption-free):", f"{OUT}/fig01.png, fig07.png, fig08.png")
print("fig08 P1-P5 baseline:", [round(float(v),3) for v in pb])
