"""
Phase 1 — Second, stronger extractor (model-agnostic).
Reuses the EXACT prompt + delimiter/regex parsing + training-median fallback from
fair_comparison.py. ONLY the model changes. Backends: openai | anthropic | ollama.

Model read from CLI arg; API key from environment ONLY (never hard-coded).
Outputs are written ALONGSIDE the Llama-3 artifacts (originals preserved).

Run:  EXTRACTOR=openai MODEL=gpt-4o python3 gpt4_extraction.py
"""
import os, re, json, sys, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import shap

# ── Config (identical to fair_comparison.py) ─────────────────────────────────
BRFSS_PATH   = "Diabetes.csv"
SURVEY_PATH  = "/Users/rithvikhanumolu/Downloads/cleaned_diabetes_survey.csv"
RANDOM_STATE = 42
TEST_SIZE    = 0.20
EXTRACTOR    = os.environ.get("EXTRACTOR", "openai")
MODEL        = os.environ.get("MODEL", "gpt-4o")

TIER1 = ["HighBP","BMI","Smoker","PhysActivity","Fruits","Veggies",
         "HvyAlcoholConsump","GenHlth","Sex","Age"]
TIER2 = ["HighChol","CholCheck","Stroke","HeartDiseaseorAttack","AnyHealthcare",
         "NoDocbcCost","MentHlth","PhysHlth","DiffWalk","Education","Income"]
SURVEY_COL_MAP = {
    "highbp":"HighBP","highchol":"HighChol","cholcheck":"CholCheck","bmi":"BMI",
    "smoker":"Smoker","stroke":"Stroke","heartdiseaseorattack":"HeartDiseaseorAttack",
    "physactivity":"PhysActivity","fruits":"Fruits","veggies":"Veggies",
    "hvyalcoholconsump":"HvyAlcoholConsump","anyhealthcare":"AnyHealthcare",
    "nodocbccost":"NoDocbcCost","genhlth":"GenHlth","menthlth":"MentHlth",
    "physhlth":"PhysHlth","diffwalk":"DiffWalk","sex":"Sex","age":"Age",
    "education":"Education","income":"Income",
}
TIER2_ENCODING = {
    "HighChol":"binary  0 = no high cholesterol, 1 = high cholesterol",
    "CholCheck":"binary  0 = no cholesterol check in past 5 years, 1 = had check",
    "Stroke":"binary  0 = never had stroke, 1 = have had stroke",
    "HeartDiseaseorAttack":"binary  0 = no coronary heart disease / heart attack, 1 = yes",
    "AnyHealthcare":"binary  0 = no health insurance / coverage, 1 = has coverage",
    "NoDocbcCost":"binary  0 = could see doctor when needed, 1 = could not due to cost",
    "MentHlth":"integer 0–30: days in past 30 days mental health was not good",
    "PhysHlth":"integer 0–30: days in past 30 days physical health was not good",
    "DiffWalk":"binary  0 = no serious difficulty walking / climbing stairs, 1 = yes",
    "Education":"integer 1–6 (1=no school, 2=grades 1–8, 3=grades 9–11, "
                "4=grade 12/GED, 5=some college, 6=college graduate)",
    "Income":"integer 1–8 (1=<$10k, 2=$10–15k, 3=$15–20k, 4=$20–25k, "
             "5=$25–35k, 6=$35–50k, 7=$50–75k, 8=>$75k)",
}
BINARY_TIER2 = {"HighChol","CholCheck","Stroke","HeartDiseaseorAttack",
                "AnyHealthcare","NoDocbcCost","DiffWalk"}

def clip_tier2(feat, val):
    try: val = float(val)
    except (TypeError, ValueError): val = 0.0
    if feat in BINARY_TIER2: return int(np.clip(round(val), 0, 1))
    if feat in ("MentHlth","PhysHlth"): return int(np.clip(round(val), 0, 30))
    if feat == "Education": return int(np.clip(round(val), 1, 6))
    if feat == "Income": return int(np.clip(round(val), 1, 8))
    return int(round(val))

# ── Model backends (model is the ONLY thing that changes) ────────────────────
def make_caller():
    if EXTRACTOR == "openai":
        import openai
        key = os.environ.get("OPENAI_API_KEY")
        if not key: sys.exit("ACTION REQUIRED: set OPENAI_API_KEY")
        client = openai.OpenAI(api_key=key)
        def call(prompt):
            r = client.chat.completions.create(
                model=MODEL, messages=[{"role":"user","content":prompt}], temperature=0.2)
            return r.choices[0].message.content.strip()
        return call
    if EXTRACTOR == "anthropic":
        import anthropic
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key: sys.exit("ACTION REQUIRED: set ANTHROPIC_API_KEY")
        client = anthropic.Anthropic(api_key=key)
        def call(prompt):
            r = client.messages.create(model=MODEL, max_tokens=1024, temperature=0.2,
                                       messages=[{"role":"user","content":prompt}])
            return r.content[0].text.strip()
        return call
    if EXTRACTOR == "ollama":
        import openai
        client = openai.OpenAI(base_url="http://localhost:11434/v1/", api_key="ollama")
        def call(prompt):
            r = client.chat.completions.create(
                model=MODEL, messages=[{"role":"user","content":prompt}], temperature=0.2)
            return r.choices[0].message.content.strip()
        return call
    sys.exit(f"unknown EXTRACTOR {EXTRACTOR}")

# ── Train BRFSS models (seed 42 — identical to fair_comparison) ───────────────
print(f"[{EXTRACTOR}:{MODEL}] training BRFSS models (seed 42)…")
brfss = pd.read_csv(BRFSS_PATH)
Xb = brfss.drop("Diabetes_012", axis=1)
yb = brfss["Diabetes_012"].apply(lambda v: 0 if v == 0 else 1)
Xtr, _, ytr, _ = train_test_split(Xb, yb, test_size=TEST_SIZE,
                                  random_state=RANDOM_STATE, stratify=yb)
baseline_model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE,
                                        class_weight="balanced", n_jobs=-1).fit(Xtr[TIER1], ytr)
oracle_model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE,
                                      class_weight="balanced", n_jobs=-1).fit(Xtr[TIER1+TIER2], ytr)
tier2_medians = Xtr[TIER2].median().to_dict()

# ── Load survey (identical) ──────────────────────────────────────────────────
survey_raw = pd.read_csv(SURVEY_PATH)
survey = survey_raw.rename(columns=SURVEY_COL_MAP)
survey["target"] = survey["label"].map({"No":0,"Yes":1})
for feat in TIER1:
    survey[feat] = survey[feat].fillna(Xtr[feat].median())
for feat in TIER2:
    survey[feat] = survey[feat].fillna(tier2_medians[feat])
answer_cols = ["q1","q2","q3","q4","q5"]
survey_answers = survey_raw[answer_cols].copy()

shap_explainer = shap.TreeExplainer(baseline_model)
shap_vals_survey = shap_explainer(survey[TIER1])
encoding_guide_str = "\n".join(f"  {k}: {v}" for k,v in TIER2_ENCODING.items())

call = make_caller()
records, raw_dump, n_parse_ok, n_fail = [], {}, 0, 0

for i in range(len(survey)):
    row = survey.iloc[i]
    row_t1 = {f: float(row[f]) for f in TIER1}
    row_gt = {f: float(row[f]) for f in TIER2}
    true_lbl = int(row["target"])
    base_prob = float(baseline_model.predict_proba(pd.DataFrame([row_t1]))[0,1])
    sv = shap_vals_survey[i].values
    if sv.ndim == 2: sv = sv[:,1]
    top5 = sorted(dict(zip(TIER1, sv.astype(float))).items(),
                  key=lambda kv: abs(kv[1]), reverse=True)[:5]
    top5_str = ";  ".join(f"{k} {'↑' if v>0 else '↓'}{abs(v):.3f}" for k,v in top5)
    parts = []
    for j,col in enumerate(answer_cols, start=1):
        val = survey_answers.iloc[i][col]
        if pd.notna(val) and str(val).strip():
            parts.append(f"  Answer {j}: {str(val).strip()}")
    answers_text = "\n".join(parts) if parts else "  (no text answers provided)"

    prompt = f"""You are a clinical NLP system that extracts structured health features from
patient-provided free-text survey responses.

A diabetes risk screening participant completed a basic intake form (Tier 1 data below)
and provided free-text answers to personalized follow-up questions. Your task is to
extract structured BRFSS-encoded Tier 2 feature values from those answers.

──────────────────────────────────────────────────────────────────
PARTICIPANT TIER 1 PROFILE (structured intake):
{json.dumps(row_t1, indent=2)}

BASELINE DIABETES RISK PROBABILITY: {base_prob:.3f}
TOP SHAP DRIVERS (features most influencing the baseline risk score):
{top5_str}

──────────────────────────────────────────────────────────────────
PARTICIPANT FREE-TEXT ANSWERS TO PERSONALIZED FOLLOW-UP QUESTIONS:
{answers_text}

──────────────────────────────────────────────────────────────────
TIER 2 FEATURES TO EXTRACT (output integer values matching BRFSS encoding):
{encoding_guide_str}

──────────────────────────────────────────────────────────────────
INSTRUCTIONS:
1. Read the free-text answers carefully for any direct or implied information about each Tier 2 feature.
2. If a feature is explicitly mentioned (e.g. "I have high cholesterol", "my cholesterol was 200"),
   use that information directly.
3. If a feature is not mentioned, infer the most clinically plausible value from the participant's
   overall Tier 1 profile and any contextual clues in their answers.
4. All output values must be integers matching the BRFSS encoding above.

Output ONLY the JSON object between the delimiters, with no additional text:

JSON_START
{{
  "HighChol": <integer>,
  "CholCheck": <integer>,
  "Stroke": <integer>,
  "HeartDiseaseorAttack": <integer>,
  "AnyHealthcare": <integer>,
  "NoDocbcCost": <integer>,
  "MentHlth": <integer 0-30>,
  "PhysHlth": <integer 0-30>,
  "DiffWalk": <integer>,
  "Education": <integer 1-6>,
  "Income": <integer 1-8>
}}
JSON_END
"""
    inferred = None
    try:
        raw = call(prompt)
        raw_dump[str(survey_raw.iloc[i]["participant_id"])] = raw
        m = re.search(r"JSON_START\s*(\{.*?\})\s*JSON_END", raw, re.DOTALL)
        if not m:
            m = re.search(r"\{[^{}]+\}", raw, re.DOTALL)
        if m:
            raw_json = json.loads(m.group(1) if m.lastindex else m.group(0))
            inferred = {}
            for feat in TIER2:
                v = raw_json.get(feat)
                if v is None: v = tier2_medians[feat]
                inferred[feat] = clip_tier2(feat, v)
            n_parse_ok += 1; print(f"  [{i+1:>3}/{len(survey)}] ✓")
        else:
            n_fail += 1; print(f"  [{i+1:>3}/{len(survey)}] ✗ no JSON -> medians")
    except Exception as e:
        n_fail += 1; print(f"  [{i+1:>3}/{len(survey)}] ✗ {e}")
        raw_dump[str(survey_raw.iloc[i]["participant_id"])] = f"ERROR: {e}"
    if inferred is None:
        inferred = {f: clip_tier2(f, tier2_medians[f]) for f in TIER2}
    records.append(row_t1 | inferred
                   | {f"gt_{k}": v for k,v in row_gt.items()}
                   | {"true_label": true_lbl,
                      "participant_id": survey_raw.iloc[i]["participant_id"]})
    time.sleep(0.05)

df = pd.DataFrame(records)
tag = MODEL.replace(":","_").replace("/","_")
df.to_csv(f"{tag}_survey_comparison_results.csv", index=False)
json.dump(raw_dump, open(f"{tag}_extracted_raw.json","w"), indent=2)
print(f"\nParse success: {n_parse_ok}/{len(survey)}  (fail->median: {n_fail})")
print(f"Saved {tag}_survey_comparison_results.csv and {tag}_extracted_raw.json")
