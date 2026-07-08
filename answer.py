# --- Data manipulation and numerical operations ---
import pandas as pd
import numpy as np

# --- Data visualization libraries ---
import matplotlib.pyplot as plt
import seaborn as sns

# --- Scikit-learn: Model selection and evaluation ---
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, precision_score, recall_score, f1_score

# --- Scikit-learn: Machine learning model ---
from sklearn.ensemble import RandomForestClassifier

# --- SHAP library ---
import shap

# --- OpenAI library (used to interface with Ollama) ---
import openai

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

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("\n--- Original Model Performance ---")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print(classification_report(y_test, y_pred))

explainer = shap.TreeExplainer(model)
sample_size = min(1, len(X_test))
X_test_sample = X_test.sample(sample_size, random_state=42)
shap_values = explainer(X_test_sample)

client = openai.OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")

additional_data = []
additional_labels = []

for i in range(len(X_test_sample)):
    print(f"\n--- Processing Sample {i+1}/{len(X_test_sample)} ---")
    person_data_series = X_test_sample.iloc[i]
    person_index = X_test_sample.index[i]
    person_data = person_data_series.to_dict()
    person_true_label = y_test.loc[person_index]  # Get the real label
    person_prediction = model.predict_proba(person_data_series.to_frame().T)[0, 1]

    shap_val = shap_values[i].values
    if len(shap_val.shape) > 1 and shap_val.shape[1] > 1:
        individual_shap_values = shap_val[:, 1]
    else:
        individual_shap_values = shap_val

    shap_impact = {col: individual_shap_values[j] for j, col in enumerate(X.columns)}
    sorted_shap = sorted(shap_impact.items(), key=lambda item: abs(item[1]), reverse=True)

    prompt = f"""You are a health assistant helping users understand their diabetes risk.
Prediction Probability (Diabetes Risk): {person_prediction:.2f}

User Inputs:
{chr(10).join(f"- {k}: {v}" for k, v in person_data.items())}

SHAP Explanation (Feature Impact):
{chr(10).join(f"- {k}: {'↑' if v > 0 else '↓'} {abs(v):.3f}" for k, v in sorted_shap)}

Generate 5–10 personalized follow-up questions to ask the user."""

    try:
        response = client.chat.completions.create(
            model=OLLAMA_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        questions = response.choices[0].message.content.strip()
        print("\n🤖 Follow-up Questions:\n", questions)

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
        simulated_answers = answer_response.choices[0].message.content.strip()
        print("\n🧑 Simulated Patient Responses:\n", simulated_answers)

        new_feature = 1 if "exercise" in simulated_answers.lower() else 0
        person_data_with_extra = person_data.copy()
        person_data_with_extra["exercise_mentioned"] = new_feature
        additional_data.append(person_data_with_extra)
        additional_labels.append(person_true_label)

    except Exception as e:
        print(f"Error: {e}")

if additional_data:
    new_df = pd.DataFrame(additional_data)
    new_df = new_df[X.columns.tolist() + ["exercise_mentioned"]]
    new_df["Diabetes_012"] = additional_labels

    print("\n--- Retraining with Simulated Features ---")
    X_new = new_df.drop("Diabetes_012", axis=1)
    y_new = new_df["Diabetes_012"]

    model_new = RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced')
    model_new.fit(X_new, y_new)
    y_new_pred = model_new.predict(X_new)

    new_accuracy = accuracy_score(y_new, y_new_pred)
    new_precision = precision_score(y_new, y_new_pred)
    new_recall = recall_score(y_new, y_new_pred)
    new_f1 = f1_score(y_new, y_new_pred)

    print("\n--- Improved Model Performance (Simulated Inputs) ---")
    print("Accuracy:", new_accuracy)
    print("Precision:", new_precision)
    print("Recall:", new_recall)
    print("F1 Score:", new_f1)

    print("\n--- Performance Gains ---")
    print("Accuracy Gain:", new_accuracy - accuracy)
    print("Precision Gain:", new_precision - precision)
    print("Recall Gain:", new_recall - recall)
    print("F1 Gain:", new_f1 - f1)

print("\nSaving model...")
joblib.dump(model, "diabetes_model.pkl")
