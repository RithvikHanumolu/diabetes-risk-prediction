"""
Phase 4 — free-text re-identification scan + scrubbed release variant.
Scans the five free-text answers (q1-q5) per participant for potentially
re-identifying content and emits (a) a per-record flag report and (b) a scrubbed CSV.

Default project recommendation: WITHHOLD raw free text unless this report is reviewed
and cleared. This script supports the alternative (scrubbed) variant.

Input : Clean Diabetes Survey.xlsx (participant_id + Q1..Q5)
Output: reviewer_response_outputs/freetext_flag_report.csv
        reviewer_response_outputs/release_freetext_SCRUBBED.csv
"""
import re, pandas as pd
OUT="reviewer_response_outputs"
df=pd.read_excel("Clean Diabetes Survey.xlsx")
QCOLS=[c for c in df.columns if c.upper().startswith("Q")][:5]

# Heuristic re-identification patterns (flag for human review; conservative)
PATTERNS={
 "email":      r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
 "phone":      r"(?:\+?\d[\d\-\s().]{7,}\d)",
 "url":        r"https?://\S+|www\.\S+",
 "age_exact":  r"\b(?:I am|I'm|aged?)\s+\d{1,3}\b",
 "proper_noun":r"\b(?:Dr\.?|Doctor|Nurse|Mr\.?|Mrs\.?|Ms\.?)\s+[A-Z][a-z]+",
 "place":      r"\b(?:in|from|at)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b",
 "rare_cond":  r"\b(?:transplant|HIV|cancer|amputat|dialysis|wheelchair|rare disease)\b",
 "money_id":   r"\b\d{3,}\b",  # long digit strings (IDs, amounts)
}
SCRUB={k:re.compile(v, re.IGNORECASE) for k,v in PATTERNS.items()}

rows=[]; scrubbed=df[["participant_id"]].copy()
for col in QCOLS: scrubbed[col]=df[col]
for i,r in df.iterrows():
    flags={}
    for col in QCOLS:
        txt="" if pd.isna(r[col]) else str(r[col])
        hit=[name for name,rx in SCRUB.items() if rx.search(txt)]
        if hit:
            flags[col]=";".join(hit)
            red=txt
            for name in hit: red=SCRUB[name].sub(f"[REDACTED-{name}]", red)
            scrubbed.at[i,col]=red
    rows.append({"participant_id":r["participant_id"],
                 "n_flagged_answers":len(flags),
                 "flags":" | ".join(f"{k}:{v}" for k,v in flags.items()) if flags else "CLEAN"})

rep=pd.DataFrame(rows)
rep.to_csv(f"{OUT}/freetext_flag_report.csv", index=False)
scrubbed.to_csv(f"{OUT}/release_freetext_SCRUBBED.csv", index=False)
n_flag=(rep.n_flagged_answers>0).sum()
print(f"Scanned {len(df)} participants x {len(QCOLS)} answers.")
print(f"Flagged for human review: {n_flag}/{len(df)} participants.")
print(f"Flag categories: {rep[rep.n_flagged_answers>0]['flags'].head(10).tolist()}")
print(f"\nSaved: {OUT}/freetext_flag_report.csv  (per-record flags)")
print(f"Saved: {OUT}/release_freetext_SCRUBBED.csv  (redacted variant)")
print("RECOMMENDATION: withhold raw free text in the primary release; ship structured + extracted")
print("features only (release_bundle_structured_extracted.csv). Use the scrubbed variant only after")
print("a human reviews freetext_flag_report.csv and confirms residual risk is acceptable.")
