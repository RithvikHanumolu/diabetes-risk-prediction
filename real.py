# --- Data manipulation and numerical operations ---
import pandas as pd
import numpy as np

# --- Data visualization libraries ---
import matplotlib.pyplot as plt
import seaborn as sns

# --- Scikit-learn: Model selection and evaluation ---
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_curve, roc_auc_score, precision_score, recall_score, f1_score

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
# IMPORTANT: Replace with the actual path to your Diabetes.csv file
csv_path = "Diabetes.csv"

# --- Ollama Configuration ---
OLLAMA_BASE_URL = "http://localhost:11434/v1/" # Default Ollama API endpoint
OLLAMA_MODEL_NAME = "llama3" # <--- IMPORTANT: Change this to the model you have downloaded in Ollama (e.g., "mistral", "phi3")

# --- Load dataset ---
try:
    df = pd.read_csv(csv_path)
    print("Dataset loaded successfully.")
    print("Dataset Columns:", df.columns.tolist())
except FileNotFoundError:
    print(f"Error: The file '{csv_path}' was not found. Please ensure the CSV path is correct.")
    exit() # Exit if the dataset cannot be loaded

# --- Prepare features and target ---
# Ensure 'Diabetes_012' column exists before dropping/accessing
if 'Diabetes_012' not in df.columns:
    print("Error: 'Diabetes_012' column not found in the dataset. Please check column name.")
    exit()

X = df.drop('Diabetes_012', axis=1)
y = df['Diabetes_012']

# --- Convert to binary classification: 0 = no diabetes, 1/2 = diabetes ---
y = y.apply(lambda x: 0 if x == 0 else 1)
print(f"Target variable transformed to binary: {y.unique()}")

# --- Train-test split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train set size: {len(X_train)} samples")
print(f"Test set size: {len(X_test)} samples")
print(f"Class distribution in test set (0: No Diabetes, 1: Diabetes): {y_test.value_counts(normalize=True)}")


# --- Train Random Forest model ---
print("\n💪 Training Random Forest model...")
model = RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced') # Added class_weight for imbalanced data
model.fit(X_train, y_train)
print("✅ Model training complete.")


# --- Evaluate model performance ---
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n--- Original Model Performance ---")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))


# --- Plot feature importances ---
print("\n📈 Plotting Feature Importances...")
importances = model.feature_importances_
indices = np.argsort(importances)

plt.figure(figsize=(10, 6))
plt.title('Feature Importances')
plt.barh(range(len(indices)), importances[indices], align='center')
plt.yticks(range(len(indices)), [X.columns[i] for i in indices])
plt.xlabel('Relative Importance')
plt.tight_layout()
plt.show() # Display the plot


# --- ROC Curve and AUC Score ---
print("\n📉 Plotting ROC Curve...")
# predict_proba returns probabilities for [class 0, class 1]
y_prob = model.predict_proba(X_test)[:, 1] # Probability of the positive class (diabetes)
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', label=f'ROC Curve (AUC = {auc_score:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.show() # Display the plot


# --- Visualize a decision tree from the forest ---
print("\n🌳 Visualizing a sample Decision Tree from the forest...")
tree_index = 0
max_depth = 3
feature_names = list(X.columns) # Ensure feature names are lists

plt.figure(figsize=(20, 10))
# Check if model has enough estimators before plotting
if len(model.estimators_) > tree_index:
    plot_tree(model.estimators_[tree_index], feature_names=feature_names, max_depth=max_depth, filled=True, rounded=True)
    plt.title(f'Decision Tree #{tree_index} (max depth={max_depth})')
    plt.tight_layout()
    plt.show() # Display the plot
else:
    print(f"Cannot plot tree: model has fewer than {tree_index + 1} estimators.")


# --- SHAP Explanation on smaller test subset ---
print("\n🔍 Running SHAP on a sample of the test set for individual explanations...")

# Reduce sample size for faster SHAP computation and manageable LLM calls
# Ensure sample_size is not larger than X_test
sample_size = min(1, len(X_test)) # Use up to 5 samples, or fewer if X_test is smaller
if sample_size == 0:
    print("No test samples available for SHAP explanation.")
    # Exit here if no samples are available, as the rest of the script depends on it
    exit()

X_test_sample = X_test.sample(sample_size, random_state=42) # Ensure random_state for reproducibility

# Create SHAP explainer (use model and background dataset)
explainer = shap.TreeExplainer(model)

# Get SHAP values for the sample. This returns a shap.Explanation object.
shap_values = explainer(X_test_sample)


# --- SHAP summary plot (bar) ---
print("\n📈 SHAP summary plot (bar): Top features influencing diabetes risk")
shap.summary_plot(shap_values.values, X_test_sample, plot_type="bar", max_display=10)
plt.show() # Display the plot


# --- SHAP summary plot (dot) ---
print("\n📈 SHAP summary plot (dot): Each dot is a person, showing feature effect")
shap.summary_plot(shap_values.values, X_test_sample, plot_type="dot", max_display=10)
plt.show() # Display the plot


# --- Local explanations per sample using waterfall plots and LLM ---
print("\n🔍 Generating Local SHAP explanations and personalized questions per sample using Ollama:")

# Initialize Ollama client once outside the loop
try:
    client = openai.OpenAI(
        base_url=OLLAMA_BASE_URL,
        api_key="ollama" # Dummy API key for local Ollama
    )
    # Test connection by listing models (optional, but good for debugging)
    # client.models.list()
    print(f"✅ Successfully initialized Ollama client with base URL: {OLLAMA_BASE_URL}")
except openai.APIConnectionError as e:
    print(f"\n❌ Ollama Connection Error: Could not connect to Ollama server at {OLLAMA_BASE_URL}. Is Ollama running? Error: {e}")
    exit()
except Exception as e:
    print(f"\n❌ An unexpected error occurred during Ollama client initialization: {e}")
    exit()

# Initialize lists to store additional data and labels for retraining
additional_data = []
additional_labels = []

for i in range(len(X_test_sample)):
    print(f"\n--- Processing Sample {i+1}/{len(X_test_sample)} ---")

    # 1. Get the patient's data (feature values) for this specific sample
    person_data_series = X_test_sample.iloc[i] # Get as a Series to preserve column names
    person_index = X_test_sample.index[i] # Get the original index to retrieve true label
    person_data = person_data_series.to_dict() # Convert to dictionary for easy printing/prompting

    # 2. Get the prediction probability for this specific sample (of diabetes)
    person_prediction = model.predict_proba(person_data_series.to_frame().T)[0, 1]
    person_true_label = y_test.loc[person_index] # Get the true label for this sample

    # 3. Get the numerical SHAP values for this specific sample (for the positive class, i.e., diabetes=1)
    current_sample_shap_values_raw = shap_values[i].values
    
    # SHAP values can be 1D for single output models or 2D for multi-class.
    # For binary classification with positive class as 1, we often take the second column.
    if len(current_sample_shap_values_raw.shape) > 1 and current_sample_shap_values_raw.shape[1] > 1:
        individual_shap_values = current_sample_shap_values_raw[:, 1] # Extract values for the positive class (class 1)
    else:
        individual_shap_values = current_sample_shap_values_raw # It's already 1D, likely for the positive class or single output

    # Create a dictionary mapping feature names to their SHAP values for sorting and display
    shap_impact = {col: individual_shap_values[j] for j, col in enumerate(X.columns)}

    # Sort SHAP values by absolute impact to highlight most important features in the prompt
    sorted_shap = sorted(shap_impact.items(), key=lambda item: abs(item[1]), reverse=True)

    print(f"   Prediction probability (diabetes risk): {person_prediction:.3f}")
    print(f"   True Label: {person_true_label}")


    # --- Construct the prompt for generating follow-up questions ---
    prompt_questions = f"""You are a health assistant helping users understand their diabetes risk.
Prediction Probability (Diabetes Risk): {person_prediction:.2f}

User Inputs:
{chr(10).join(f"- {k}: {v}" for k, v in person_data.items())}

SHAP Explanation (Feature Impact):
{chr(10).join(f"- {k}: {'↑' if v > 0 else '↓'} {abs(v):.3f}" for k, v in sorted_shap)}

Generate 5–10 personalized follow-up questions to ask the user based on their data and the feature impacts. Focus on actionable insights or clarifying information that could influence their risk.
Focus especially on the features with the biggest SHAP impact (↑ or ↓), and ask questions that a real doctor might ask.
    Use natural language, not technical terms. The following are questions that doctors use to predict diabetes in their patients,
    use the following questions as a guide, you are not limited to them in any way:

    Do you test your blood sugar levels? If no, why?


How many times per day do you test? One, Two, Three, Four, Five or more


When do you test? (Before breakfast, before lunch/dinner, after meals, at bedtime, other)


Have you had LOW blood sugars? If yes, how often? (Daily, Weekly, Monthly, Other)


What time(s) of day do most of your low blood sugars occur? (Morning, Mid Day, Afternoon, Evening, Night)


How do you treat low blood sugars?


Have you ever lost consciousness or required assistance to reverse low blood sugar?


When did it last occur? How often?


Do you ever have HIGH blood sugar levels? If yes, how often? (Daily, Weekly, Monthly, Other)


What time(s) of day do most of your high blood sugars occur? (Morning, Mid Day, Afternoon, Evening, Night)


How do you treat high blood sugars?


What is your sex?


Is there a family history of diabetes?


What is your Race / Ethnicity?


Do you have any other health problems? (High BP, Heart disease, Cholesterol, etc.)


Do you have any of the following problems? (Vision / Hearing issues – use glasses? use hearing aids?)


List any medications and when you take them


How often do you see your doctor?


When did you last see your eye doctor?


Do you live alone? If not, who do you live with?


Do you smoke? If quit, when? If yes, how much?


Do you drink alcohol? (Type, how much, how often)


Do you work? If yes: What shift? What hours?


Is there much stress in your life? How do you handle it?


Do you ever get depressed? (A lot / Some / A little)


Do you exercise? If yes: Type of exercise; Frequency; Length


Do you have limitations on exercise?


Have you had previous instruction on diet? If yes: Where? When?


Do you have a meal plan? Calories? How much do you follow it? (0–100%)


Do you follow dietary restrictions or special meals? (Vegetarian, Low-carb, etc.)


Has your weight changed in the last 6 months? (Pounds gained/lost)


What is your Height, Age, Current weight?


Are you happy with your weight? What would you like to weigh?


What was your highest weight? If current is less, how did you lose weight?


Do you have any food allergies?


Do you have any food/beverage intolerances?


How is your appetite? (Good / Fair / Poor)


Any eating/digestion problems? (Chewing, Swallowing, Stomachache, etc.)


Who prepares meals at home?


Who does the grocery shopping?


Do you follow any cultural/religious dietary restrictions?


Do you take vitamins or nutrition supplements? (Multivitamins, Iron, etc.)


Has there been any recent change in your appetite?


Do you take herbal supplements? (Garlic, Ginseng, etc.)


Check favorite beverages and amount: Coffee / Tea (cups/day); What do you add? (Milk, Sugar, etc.); Juice, Soda, Water (amount)


What do you eat in a typical day? (Time + meals/snacks, content, quantity)


How often do you eat listed foods? (Bread, Sausage, Pasta, Candy, etc.) Frequency: Daily, 1–3x/week, 4+ x/week, Monthly, Rarely; Quantity


How many times/week do you eat: Breakfast, Lunch, Dinner


What dairy products do you eat/drink? (Milk, Yogurt, Cheese – fat content)


Milk intake: How many cups per day?


If using: Lactaid / Soy milk / Rice milk — how much?


What fruits do you like? How often? (Canned in syrup/juice, Fresh, Frozen, etc.)


What vegetables do you like? How often? (Fresh, Canned, Frozen)


Foods you dislike and will not eat


How often do you eat out (restaurants, cafeterias, etc.)?


What eating concerns do you have?
"""

    questions = ""
    simulated_answers = ""

    try:
        # Call Ollama to generate questions
        response_questions = client.chat.completions.create(
            model=OLLAMA_MODEL_NAME,
            messages=[{"role": "user", "content": prompt_questions}],
            temperature=0.7 # Adjust creativity as needed
        )
        questions = response_questions.choices[0].message.content.strip()
        print("\n🤖 Follow-up Questions:\n", questions)

        # --- Construct the prompt for simulating patient responses ---
        prompt_answers = f"""
Based on this patient's profile and the questions asked:
Prediction Probability (Diabetes Risk): {person_prediction:.2f}
Patient Inputs:
{chr(10).join(f"- {k}: {v}" for k, v in person_data.items())}
SHAP Feature Impacts:
{chr(10).join(f"- {k}: {'↑' if v > 0 else '↓'} {abs(v):.3f}" for k, v in sorted_shap)}

Here are the follow-up questions for the patient:
{questions}

Please simulate realistic, detailed patient responses to each question based on the provided user data. If a question asks about a lifestyle factor not explicitly in the data (e.g., "Do you exercise?"), provide a plausible, detailed response that might imply a new feature. For example, if the patient says "Yes, I exercise regularly," this could imply a positive lifestyle factor. If they say "No, I don't have time," it implies a negative one.
"""
        # Call Ollama to simulate answers
        response_answers = client.chat.completions.create(
            model=OLLAMA_MODEL_NAME,
            messages=[{"role": "user", "content": prompt_answers}],
            temperature=0.7 # Adjust creativity as needed
        )
        simulated_answers = response_answers.choices[0].message.content.strip()
        print("\n🧑 Simulated Patient Responses:\n", simulated_answers)

        # --- Feature Engineering based on simulated answers ---
        # This part assumes you want to add a new feature 'exercise_mentioned'
        # based on whether the simulated answers mention "exercise".
        # This is a simple example; more complex NLP could be used here.
        new_feature_exercise = 1 if "exercise" in simulated_answers.lower() else 0
        
        # Create a copy of the original person_data and add the new feature
        person_data_with_extra = person_data.copy()
        person_data_with_extra["exercise_mentioned"] = new_feature_exercise
        
        # Append to lists for retraining
        additional_data.append(person_data_with_extra)
        additional_labels.append(person_true_label) # Use the true label for retraining

    except openai.APIConnectionError as e: # Specific error for connection issues
        print(f"\n❌ Ollama Connection Error: Could not connect to Ollama server at {OLLAMA_BASE_URL}. Is Ollama running and is the model '{OLLAMA_MODEL_NAME}' downloaded? Error: {e}")
    except openai.APIStatusError as e: # Catches other API status errors (e.g., model not found by Ollama)
        print(f"\n❌ Ollama API Error (Status {e.status_code}): {e.response} - Check if model '{OLLAMA_MODEL_NAME}' is loaded in Ollama. Error: {e}")
    except Exception as e:
        print(f"\n❌ An unexpected error occurred during Ollama call or processing: {e}")
    print("\n" + "="*80) # Separator for clarity

    # --- Display waterfall plot for the current sample ---
    # Ensure shap_values[i] has a .data attribute if it's a shap.Explanation object
    # and that the correct index for the positive class is used.
    # The original line `shap.plots.waterfall(shap_values[i][:, 1], show=False)` assumes `shap_values[i]` is a numpy array
    # If `shap_values` is a shap.Explanation object, it's more robust to use `shap_values[i]` directly.
    # The `shap_values[i].values[:, 1]` extracts the SHAP values for the positive class (class 1).
    if len(shap_values[i].values.shape) > 1 and shap_values[i].values.shape[1] > 1:
        shap.plots.waterfall(shap_values[i][:, 1], show=False)
    else:
        shap.plots.waterfall(shap_values[i], show=False) # For single output models or if already sliced

    plt.title(f'SHAP Waterfall Plot for Sample {i+1} (Diabetes Risk: {person_prediction:.2f})')
    plt.tight_layout()
    plt.show() # Display the plot


# --- Retrain model with simulated features if additional data was collected ---
if additional_data:
    print("\n--- Retraining with Simulated Features ---")
    # Convert list of dicts to DataFrame
    new_df = pd.DataFrame(additional_data)

    # Ensure all original columns from X are present, filling missing with 0 or appropriate default
    # Then add the new 'exercise_mentioned' column
    for col in X.columns:
        if col not in new_df.columns:
            new_df[col] = 0 # Or np.nan, or a mean/median if appropriate

    # Reorder columns to match original X and then add the new feature
    # This ensures consistency if the original X had a specific column order
    X_new_cols = X.columns.tolist() + ["exercise_mentioned"]
    new_df = new_df[X_new_cols]

    # Assign labels
    y_new = pd.Series(additional_labels, name="Diabetes_012")

    # Train a new model with the augmented data
    model_new = RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced')
    model_new.fit(new_df, y_new) # Fit on the new DataFrame

    # Evaluate the new model on the new data
    y_new_pred = model_new.predict(new_df)

    new_accuracy = accuracy_score(y_new, y_new_pred)
    new_precision = precision_score(y_new, y_new_pred)
    new_recall = recall_score(y_new, y_new_pred)
    new_f1 = f1_score(y_new, y_new_pred)

    print("\n--- Improved Model Performance (Simulated Inputs) ---")
    print("Accuracy:", new_accuracy)
    print("Precision:", new_precision)
    print("Recall:", new_recall)
    print("F1 Score:", new_f1)

    print("\n--- Performance Gains (compared to original model on its test set) ---")
    print("Accuracy Gain:", new_accuracy - accuracy)
    print("Precision Gain:", new_precision - precision)
    print("Recall Gain:", new_recall - recall)
    print("F1 Gain:", new_f1 - f1)
else:
    print("\nNo additional data collected for retraining.")


# --- Save model to file ---
print("\n💾 Saving trained model...")
try:
    joblib.dump(model, "diabetes_model.pkl") # Saves the original model
    print("✅ Original model saved to diabetes_model.pkl")
    # If you want to save the new model (model_new) instead, change the line above:
    # joblib.dump(model_new, "diabetes_model_with_simulated_features.pkl")
    # print("✅ New model with simulated features saved to diabetes_model_with_simulated_features.pkl")
except Exception as e:
    print(f"Error saving model: {e}")

