# --- Data manipulation and numerical operations ---
import pandas as pd
import numpy as np
import json # Import the json library for parsing LLM output
import re # Import regex for potential text extraction if LLM isn't perfect
import gc # Import garbage collector
import time # Import time for sleep

# --- Data visualization libraries ---
# import matplotlib.pyplot as plt # We'll comment this out as we are removing all plots
# import seaborn as sns # We'll comment this out as we are removing all plots

# --- Scikit-learn: Model selection and evaluation ---
from sklearn.model_selection import train_test_split

# --- Scikit-learn: Machine learning model ---
from sklearn.ensemble import RandomForestClassifier

# --- Scikit-learn: Decision tree visualization ---
# from sklearn.tree import plot_tree # We'll comment this out as we are removing all plots

# --- SHAP library ---
import shap

# --- OpenAI library (used to interface with Ollama) ---
import openai # This is the v1.x client

# --- Joblib for model saving ---
import joblib

# --- Configuration ---
# IMPORTANT: Replace with the actual path to your Diabetes.csv file
csv_path = "Diabetes.csv" # This path needs to be updated by the user if different

# --- Ollama Configuration ---
OLLAMA_BASE_URL = "http://localhost:11434/v1/" # Default Ollama API endpoint
OLLAMA_MODEL_NAME = "llama3" # <--- IMPORTANT: Changed to a lighter model for performance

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
# We'll keep a small test set to demonstrate SHAP on
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train set size: {len(X_train)} samples")
print(f"Test set size: {len(X_test)} samples")
print(f"Class distribution in test set (0: No Diabetes, 1: Diabetes): {y_test.value_counts(normalize=True)}")

# ✅ 1. Limit Sample Size - MOVED THIS LINE HERE to fix "X_test is not defined" error
sample_size = min(1000, len(X_test)) # Hard cap to 1-2 samples for testing


# --- Train Random Forest model (this is your initial model) ---
print("\n💪 Training initial Random Forest model...")
model = RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced')
model.fit(X_train, y_train)
print("✅ Initial Model training complete.")


# --- Plot feature importances ---
print("\n📈 Plotting Feature Importances... (SKIPPED FOR UNINTERRUPTED RUN)")
importances = model.feature_importances_
indices = np.argsort(importances)

# plt.figure(figsize=(10, 6)) # REMOVED: Plotting code
# plt.title('Feature Importances') # REMOVED: Plotting code
# plt.barh(range(len(indices)), importances[indices], align='center') # REMOVED: Plotting code
# plt.yticks(range(len(indices)), [X.columns[i] for i in indices]) # REMOVED: Plotting code
# plt.xlabel('Relative Importance') # REMOVED: Plotting code
# plt.tight_layout() # REMOVED: Plotting code
# plt.show() # REMOVED: This line causes the script to pause


# --- Visualize a decision tree from the forest ---
print("\n🌳 Visualizing a sample Decision Tree from the forest... (SKIPPED FOR UNINTERRUPTED RUN)")
tree_index = 0
max_depth = 3
feature_names = list(X.columns) # Ensure feature names are lists

# plt.figure(figsize=(20, 10)) # REMOVED: Plotting code
# Check if model has enough estimators before plotting
if len(model.estimators_) > tree_index:
    # plot_tree(model.estimators_[tree_index], feature_names=feature_names, max_depth=max_depth, filled=True, rounded=True) # REMOVED: Plotting code
    # plt.title(f'Decision Tree #{tree_index} (max depth={max_depth})') # REMOVED: Plotting code
    # plt.tight_layout() # REMOVED: Plotting code
    # plt.show() # REMOVED: This line causes the script to pause
    pass # Added 'pass' to maintain valid syntax if block
else:
    print(f"Cannot plot tree: model has fewer than {tree_index + 1} estimators.")


# --- SHAP Explanation on smaller test subset ---
print("\n🔍 Running SHAP on a sample of the test set for individual explanations...")

# ✅ 1. Limit Sample Size
# This line is now correctly placed after X_test is defined
if sample_size == 0:
    print("No test samples available for SHAP explanation.")
    exit()

X_test_sample = X_test.sample(sample_size, random_state=42) # Ensure random_state for reproducibility
y_test_sample = y_test.loc[X_test_sample.index] # Get true labels for the sample

# Create SHAP explainer (use model and background dataset)
explainer = shap.TreeExplainer(model)

# Get SHAP values for the sample. This returns a shap.Explanation object.
shap_values_obj = explainer(X_test_sample) # Renamed to avoid conflict with loop variable


# --- SHAP summary plot (bar) ---
print("\n📈 SHAP summary plot (bar): Top features influencing diabetes risk (SKIPPED FOR UNINTERRUPTED RUN)")
# shap.summary_plot(shap_values_obj.values, X_test_sample, plot_type="bar", max_display=10) # REMOVED: Plotting code
# plt.show() # REMOVED: This line causes the script to pause


# --- SHAP summary plot (dot) ---
print("\n📈 SHAP summary plot (dot): Each dot is a person, showing feature effect (SKIPPED FOR UNINTERRUPTED RUN)")
# shap.summary_plot(shap_values_obj.values, X_test_sample, plot_type="dot", max_display=10) # REMOVED: Plotting code
# plt.show() # REMOVED: This line causes the script to pause


# --- Local explanations per sample using waterfall plots and LLM ---
print("\n🔍 Generating Local SHAP explanations and personalized questions per sample using Ollama:")

# Initialize Ollama client once outside the loop
try:
    client = openai.OpenAI(
        base_url=OLLAMA_BASE_URL,
        api_key="ollama" # Dummy API key for local Ollama
    )
    print(f"✅ Successfully initialized Ollama client with base URL: {OLLAMA_BASE_URL}")
except openai.APIConnectionError as e:
    print(f"\n❌ Ollama Connection Error: Could not connect to Ollama server at {OLLAMA_BASE_URL}. Is Ollama running? Error: {e}")
    exit()
except Exception as e:
    print(f"\n❌ An unexpected error occurred during Ollama client initialization: {e}")
    exit()

# List to store augmented data (patient_id, original features, new granular features, true_label)
augmented_data_list = []

for i in range(sample_size): # Iterate based on the limited sample_size
    print(f"\n--- Processing Sample {i+1}/{sample_size} ---")
    # Try/except to handle crashes gracefully
    try:
        # 1. Get the patient's data (feature values) for this specific sample
        person_data_series = X_test_sample.iloc[i] # Get as a Series to preserve column names
        person_index = X_test_sample.index[i] # Get the original index to retrieve true label
        patient_features = person_data_series.to_dict() # Convert to dictionary for easy printing/prompting

        # 2. Get the prediction probability for this specific sample (of diabetes)
        person_prediction_prob = model.predict_proba(person_data_series.to_frame().T)[0, 1]
        person_prediction_class = 1 if person_prediction_prob >= 0.5 else 0 # Predicted class
        person_true_label = y_test.loc[person_index] # Get the true label for this sample

        # 3. Get the numerical SHAP values for this specific sample (for the positive class, i.e., diabetes=1)
        # Use shap_values_obj for this
        current_sample_shap_values_raw = shap_values_obj[i].values
        if len(current_sample_shap_values_raw.shape) > 1 and current_sample_shap_values_raw.shape[1] > 1:
            individual_shap_values = current_sample_shap_values_raw[:, 1] # Extract values for the positive class (class 1)
        else:
            individual_shap_values = current_sample_shap_values_raw # It's already 1D, likely for the positive class or single output

        # Create a dictionary mapping feature names to their SHAP values for sorting and display
        shap_impact = {col: individual_shap_values[j] for j, col in enumerate(X.columns)}

        # ✅ 5. Reduce Prompt Bloat - Get top 5 important features
        top_shap = sorted(shap_impact.items(), key=lambda item: abs(item[1]), reverse=True)[:5]
        top_shap_str = ", ".join([f"{col}: {'↑' if value > 0 else '↓'} {abs(value):.3f}" for col, value in top_shap])

        print(f" Original Model Prediction Probability (Diabetes Risk): {person_prediction_prob:.3f}")
        print(f" Original Model Predicted Class: {person_prediction_class}")
        print(f" True Label for this Sample: {person_true_label}")

        # --- Print user's inputs, SHAP values, model prediction, and model's chance ---
        print("\n--- Initial Model Output for this Sample ---")
        print("User's Inputs (Feature Values):")
        for k, v in patient_features.items():
            print(f" - {k}: {v}")
        print("\nSHAP Values (Top 5 Impact on Prediction):")
        print(top_shap_str)
        print(f"\nModel Prediction Probability (Chance of Diabetes): {person_prediction_prob:.3f}")
        print(f"Model's Predicted Class: {person_prediction_class}")


        # --- Construct the prompt for generating follow-up questions ---
        # MODIFICATION: Changed "5-10" to "exactly 10"
        prompt_questions = f"""You are a health assistant helping users understand their diabetes risk.
Prediction Probability (Diabetes Risk): {person_prediction_prob:.2f}

User Inputs:
{chr(10).join(f"- {k}: {v}" for k, v in patient_features.items())}

SHAP Explanation (Top 5 Feature Impact):
{top_shap_str}

Generate EXACTLY 10 personalized follow-up questions to ask the user based on their data and the feature impacts. Focus on actionable insights or clarifying information that could influence their risk.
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
How often do you eat listed foods? (Bread, Sausage, Pasta, Candy, etc.) Frequency: Daily, 1–3x/week, 4+ x_week, Monthly, Rarely; Quantity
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
        simulated_answers_dict = {} # Initialize empty dict for granular data
        ollama_refined_prediction_text = "" # To store Ollama's narrative prediction

        # ✅ 3. Track Prompt + Output Lengths
        print(f"[Sample {i+1}] Prompt (questions) size: {len(prompt_questions.split())} words")

        # Call Ollama to generate questions
        response_questions = client.chat.completions.create(
            model=OLLAMA_MODEL_NAME,
            messages=[{"role": "user", "content": prompt_questions}],
            temperature=0.7
        )
        questions = response_questions.choices[0].message.content.strip()
        print("\n🤖 Follow-up Questions:\n", questions)

        # --- Construct the prompt for simulating patient responses in JSON ---
        # MODIFICATION: Relaxed the strict 0/1 wording while maintaining numerical requirement
        prompt_answers = f"""
Based on this patient's profile and the questions asked:
Initial Diabetes Prediction Probability: {person_prediction_prob:.2f}
Patient Inputs:
{chr(10).join(f"- {k}: {v}" for k, v in patient_features.items())}
SHAP Feature Impacts (Top 5):
{top_shap_str}

Here are the follow-up questions for the patient:
{questions}

Please simulate realistic, detailed patient responses to each question.
**Crucially, format your entire response as a single JSON object.**
The keys in the JSON object should represent flattened, granular features using underscores (e.g., "QuitSmoking_Attempts", "Exercise_FrequencyPerWeek").
**Ensure ALL values are numerical (e.g., integers, floats, or booleans represented as 0/1). If a concept is categorical, represent it numerically (e.g., with 0/1 for presence/absence, or a count). Avoid any text values.**

Follow these examples for granularity, flattening, booleans, and counts, ensuring all values are numerical:

**Smoking:**
"Smoking_QuitAttempts": 3,
"Smoking_QuitMethod_NicotinePatches_Used": 1,
"Smoking_QuitMethod_ColdTurkey_Used": 0,
"Smoking_RelapseReason_Stress_Impact": 1,
"Smoking_RelapseReason_SocialEvents_Impact": 0

**Fruit Consumption:**
"Diet_FruitServingsPerDay": 2.5,
"Diet_FavoriteFruit_Apple": 1,
"Diet_FavoriteFruit_Banana": 0,
"Diet_PreparesFruits_Fresh": 1,
"Diet_PreparesFruits_Canned": 0

**Alcohol Consumption:**
"Alcohol_DrinksPerWeek": 8,
"Alcohol_DrinkType_Beer": 1,
"Alcohol_DrinkType_Vodka": 0,
"Alcohol_Triggers_SocialEvents": 1,
"Alcohol_Triggers_Stress": 0

**Mental Health:**
"MentalHealth_BadDaysPerMonth": 8,
"MentalHealth_CopingMethod_DeepBreathing": 1,
"MentalHealth_CopingMethod_Walking": 1,
"MentalHealth_CopingMethod_Meditation": 0,
"MentalHealth_HasDepression": 1,
"MentalHealth_HasAnxiety": 0

**General Health/Lifestyle:**
- For questions about managing conditions: use keys like "HealthManagement_BP_MedicationAdherence": 1, "HealthManagement_Chol_ManagementMethod_Diet": 1, "HealthManagement_HasRegularCheckups": 1
- For exercise: "Exercise_HasRoutine": 1, "Exercise_FrequencyPerWeek": 3, "Exercise_Type_Yoga": 1, "Exercise_Type_Walking": 0
- For weight: "Weight_ChangeLast6Months_Lbs": -5.0, "Weight_SatisfiedWithWeight": 1

If a question asks about a lifestyle factor not explicitly in the original data, provide a plausible, detailed numerical response following the JSON, flattened, and numerical (0/1 or count) format.
Ensure the output starts and ends with a JSON object {{...}}.
"""
        # ✅ 3. Track Prompt + Output Lengths
        print(f"[Sample {i+1}] Prompt (answers) size: {len(prompt_answers.split())} words")

        # Call Ollama to simulate answers
        response_answers = client.chat.completions.create(
            model=OLLAMA_MODEL_NAME,
            messages=[{"role": "user", "content": prompt_answers}],
            temperature=0.7,
            response_format={"type": "json_object"} # Instruct Ollama to respond with a JSON object
        )
        simulated_answers_json_str = response_answers.choices[0].message.content.strip()
        print("\n🧑 Simulated Patient Responses (Flattened JSON):\n", simulated_answers_json_str)

        # --- Parse the JSON output from Ollama ---
        simulated_answers_dict = {}
        try:
            simulated_answers_dict = json.loads(simulated_answers_json_str)
            print("\n✅ Successfully parsed JSON response from Ollama.")
            # Basic type conversion for common boolean and numerical values from LLM strings
            for key, value in simulated_answers_dict.items():
                if isinstance(value, str):
                    if value.lower() == 'true':
                        simulated_answers_dict[key] = 1 # Convert true to 1
                    elif value.lower() == 'false':
                        simulated_answers_dict[key] = 0 # Convert false to 0
                    else:
                        # Try to convert to int or float if it looks like a number
                        try:
                            if '.' in value:
                                simulated_answers_dict[key] = float(value)
                            else:
                                simulated_answers_dict[key] = int(value)
                        except ValueError:
                            # If it's still a string and not convertible, it's a problem given the new prompt.
                            # For robustness, we might want to log this or consider it NaN/0.
                            print(f"Warning: Value for '{key}' is still non-numeric: '{value}'")
                            simulated_answers_dict[key] = np.nan # Or 0, depending on desired behavior for non-numeric
                # Convert Python booleans to 0/1 if they somehow slip through
                elif isinstance(value, bool):
                    simulated_answers_dict[key] = 1 if value else 0
        except json.JSONDecodeError as e:
            print(f"\n❌ Error parsing JSON from Ollama: {e}")
            print(f"Raw Ollama output: {simulated_answers_json_str[:500]}...") # Print first 500 chars for debug
            # Fallback or skip if parsing fails
            continue # Skip to next sample if JSON parsing fails


        # ✅ 6. Optional: Streamline Logic - Commented out generate_narrative_response() for now
        # --- Send back to Ollama for a more accurate *narrative* prediction/interpretation ---
        # # We can pass the parsed dictionary to the narrative prompt for better context
        # prompt_ollama_refined_prediction = f"""
        # Based on the initial diabetes prediction probability ({person_prediction_prob:.2f}), the user's original input data:
        # {chr(10).join(f"- {k}: {v}" for k, v in patient_features.items())}
        # the SHAP values indicating feature impact:
        # {chr(10).join(f"- {k}: {'↑' if v > 0 else '↓'} {v:.3f}" for k, v in sorted_shap)}
        # and the newly gathered DETAILED, FLATTENED information from the simulated patient responses (as a dictionary):
        # {json.dumps(simulated_answers_dict, indent=2)}

        # As a health assistant, provide a refined narrative interpretation of this patient's diabetes risk. Do not give a new numerical prediction or a simple "yes/no" classification. Instead, explain how the new, granular information from the simulated responses might alter the overall understanding of their risk. Highlight any factors that now seem more or less concerning due to these specific details, and offer a qualitative assessment of their current risk profile, considering all available details.
        # """
        # # ✅ 3. Track Prompt + Output Lengths
        # print(f"[Sample {i+1}] Prompt (narrative) size: {len(prompt_ollama_refined_prediction.split())} words")
        # response_ollama_refined_prediction = client.chat.completions.create(
        #     model=OLLAMA_MODEL_NAME,
        #     messages=[{"role": "user", "content": prompt_ollama_refined_prediction}],
        #     temperature=0.7
        # )
        # ollama_refined_prediction_text = response_ollama_refined_prediction.choices[0].message.content.strip()
        # print("\n🧠 Ollama's Refined Narrative Risk Interpretation (with granular details):\n", ollama_refined_prediction_text)


        # --- Store data for augmented dataset creation ---
        # Combine original features, parsed granular features, and true label
        current_augmented_row = patient_features.copy()
        current_augmented_row.update(simulated_answers_dict) # Add/update with granular features
        current_augmented_row['true_diabetes_label'] = person_true_label
        augmented_data_list.append(current_augmented_row)

    except openai.APIConnectionError as e:
        print(f"\n❌ Ollama Connection Error: Could not connect to Ollama server at {OLLAMA_BASE_URL}. Is Ollama running and is the model '{OLLAMA_MODEL_NAME}' downloaded? Error: {e}")
    except openai.APIStatusError as e:
        print(f"\n❌ Ollama API Error (Status {e.status_code}): {e.response} - Check if model '{OLLAMA_MODEL_NAME}' is loaded in Ollama. Error: {e}")
    except Exception as e:
        print(f"\n❌ An unexpected error occurred during Ollama call or processing: {e}")
    print("\n" + "="*80) # Separator for clarity

    # --- Display waterfall plot for the current sample ---
    print(f"SHAP Waterfall Plot for Sample {i+1} (Diabetes Risk: {person_prediction_prob:.2f}) (SKIPPED FOR UNINTERRUPTED RUN)")
    # if len(shap_values_obj[i].values.shape) > 1 and shap_values_obj[i].values.shape[1] > 1:
    #     shap.plots.waterfall(shap_values_obj[i][:, 1], show=False) # REMOVED: Plotting code
    # else:
    #     shap.plots.waterfall(shap_values_obj[i], show=False) # For single output models or if already sliced # REMOVED: Plotting code

    # plt.title(f'SHAP Waterfall Plot for Sample {i+1} (Diabetes Risk: {person_prediction_prob:.2f})') # REMOVED: Plotting code
    # plt.tight_layout() # REMOVED: Plotting code
    # plt.show() # REMOVED: This line causes the script to pause

    # ✅ 2. Clear Memory After Each Sample
    del person_data_series, patient_features, individual_shap_values, shap_impact, top_shap, questions, simulated_answers_dict # narrative_response if uncommented
    gc.collect()
    time.sleep(2) # let CPU rest


# --- Final step: Create the augmented DataFrame ---
if augmented_data_list:
    # Use from_records to handle varying keys across dictionaries
    augmented_df = pd.DataFrame.from_records(augmented_data_list)
    print("\n--- Augmented Dataset Created ---")
    print(augmented_df.head())
    print(f"Augmented dataset shape: {augmented_df.shape}")
    new_llm_columns = [col for col in augmented_df.columns if col not in X.columns and col != 'true_diabetes_label']
    print(f"New columns added by LLM: {new_llm_columns}")

    # Save the augmented dataset for your research
    augmented_df.to_csv("augmented_diabetes_data.csv", index=False)
    print("\n✅ Augmented dataset saved to augmented_diabetes_data.csv")
    print("\nIMPORTANT NOTE FOR YOUR RESEARCH:")
    print("While the LLM is prompted for flattened, boolean, and count features, its adherence can vary.")
    print("You WILL need to perform further robust data cleaning and type conversion on 'augmented_diabetes_data.csv'.")
    print("This includes:")
    print(" - Handling potential `NaN` values where LLM couldn't provide a specific feature.")
    print(" - Ensuring all boolean features are actual Python booleans (True/False) or 0/1 integers.")
    print(" - Ensuring all count/numerical features are proper numerical types.")
    print(" - Potentially creating one-hot encodings for any remaining categorical text features if they exist.")
else:
    print("\nNo augmented data was collected.")


# --- Save initial model to file ---
print("\n💾 Saving initial trained model...")
try:
    joblib.dump(model, "initial_diabetes_model.pkl")
    print("✅ Initial model saved to initial_diabetes_model.pkl")
except Exception as e:
    print(f"Error saving model: {e}")