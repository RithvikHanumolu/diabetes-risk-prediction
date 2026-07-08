# --- Data manipulation and numerical operations ---
import pandas as pd
import numpy as np

# --- Data visualization libraries ---
import matplotlib.pyplot as plt
import seaborn as sns

# --- Scikit-learn: Model selection and evaluation ---
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_curve, roc_auc_score

# --- Scikit-learn: Machine learning model ---
from sklearn.ensemble import RandomForestClassifier

# --- Scikit-learn: Decision tree visualization ---
from sklearn.tree import plot_tree

# --- SHAP library ---
import shap

# --- OpenAI library (used to interface with Ollama) ---
import openai # This is the v1.x client

# --- Joblib for model saving ---
import joblib

# --- Configuration ---
csv_path = "Diabetes.csv"
OLLAMA_BASE_URL = "http://localhost:11434/v1/"
OLLAMA_MODEL_NAME = "llama3"

try:
    df = pd.read_csv(csv_path)
    print("Dataset loaded successfully.")
    print("Dataset Columns:", df.columns.tolist())
except FileNotFoundError:
    print(f"Error: The file '{csv_path}' was not found. Please ensure the CSV path is correct.")
    exit()

if 'Diabetes_012' not in df.columns:
    print("Error: 'Diabetes_012' column not found in the dataset. Please check column name.")
    exit()

X = df.drop('Diabetes_012', axis=1)
y = df['Diabetes_012'].apply(lambda x: 0 if x == 0 else 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced')
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy)
print(classification_report(y_test, y_pred))

explainer = shap.TreeExplainer(model)
sample_size = min(5, len(X_test))
X_test_sample = X_test.sample(sample_size, random_state=42)
shap_values = explainer(X_test_sample)

client = openai.OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")

for i in range(len(X_test_sample)):
    print(f"\n--- Processing Sample {i+1}/{len(X_test_sample)} ---")
    person_data_series = X_test_sample.iloc[i]
    person_data = person_data_series.to_dict()
    person_prediction = model.predict_proba(person_data_series.to_frame().T)[0, 1]
    current_sample_shap_values_raw = shap_values[i].values
    if len(current_sample_shap_values_raw.shape) > 1 and current_sample_shap_values_raw.shape[1] > 1:
        individual_shap_values = current_sample_shap_values_raw[:, 1]
    else:
        individual_shap_values = current_sample_shap_values_raw
    shap_impact = {col: individual_shap_values[j] for j, col in enumerate(X.columns)}
    sorted_shap = sorted(shap_impact.items(), key=lambda item: abs(item[1]), reverse=True)

    prompt = f"""
    You are a health assistant helping users understand their diabetes risk.
    Prediction Probability (Diabetes Risk): {person_prediction:.2f}
    User Inputs:
    """ + "\n".join(f"- {k}: {v}" for k, v in person_data.items()) + "\n\n" + \
    "SHAP Explanation (Feature Impact):\n" + "\n".join(f"- {k}: {'↑' if v > 0 else '↓'} {abs(v):.3f}" for k, v in sorted_shap) + \
    "\n\nGenerate 5–10 personalized follow-up questions to ask the user."

    try:
        response = client.chat.completions.create(
            model=OLLAMA_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        questions = response.choices[0].message.content.strip()
        print("\n🤖 Follow-up Questions:\n", questions)

        # Prompt to simulate patient answers
        answer_prompt = f"""
        Based on this profile:
        Prediction: {person_prediction:.2f}
        Inputs: {person_data}
        SHAP Features: {sorted_shap}

        Here are the follow-up questions:
        {questions}

        Please simulate realistic, detailed patient responses to each question based on the user's data.
        """

        answer_response = client.chat.completions.create(
            model=OLLAMA_MODEL_NAME,
            messages=[{"role": "user", "content": answer_prompt}],
            temperature=0.7
        )
        print("\n🧑 Simulated Patient Responses:\n", answer_response.choices[0].message.content.strip())

    except Exception as e:
        print(f"Error: {e}")

print("\nSaving model...")
joblib.dump(model, "diabetes_model.pkl")
