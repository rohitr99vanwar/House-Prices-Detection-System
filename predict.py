import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load model and features
model = joblib.load("models/model.pkl")
features = joblib.load("models/features.pkl")

# User input questions
feature_questions = {
    "LotArea": "Enter Lot Area (in sq ft): ",
    "YearBuilt": "Enter Year Built (e.g., 2003): ",
    "GrLivArea": "Enter Above ground living area (in sq ft): ",
    "TotRmsAbvGrd": "Enter Total rooms above ground: ",
    "GarageCars": "Enter Number of garage cars: ",
    "1stFlrSF": "Enter 1st floor area (in sq ft): ",
    "2ndFlrSF": "Enter 2nd floor area (in sq ft): ",
    "GarageArea": "Enter Garage area (in sq ft): ",
    "OverallQual": "Enter Overall quality (1-10): ",
    "OverallCond": "Enter Overall condition (1-10): "
}

# Collect input from user
user_input = {}
print("Please enter the following details about the house:")
for feature, question in feature_questions.items():
    while True:
        val = input(question)
        try:
            val = float(val)
            user_input[feature] = [val]
            break
        except ValueError:
            print("Invalid input! Please enter a numeric value.")

# Prepare input DataFrame
input_df_partial = pd.DataFrame(user_input)
input_df = input_df_partial.reindex(columns=features, fill_value=0)

# Predict and convert to INR
prediction_usd = model.predict(input_df)[0]
usd_to_inr = 82
prediction_inr = prediction_usd * usd_to_inr

# Show price
print(f"\n🏠 Predicted House Price: ₹{prediction_inr:,.2f} INR")

# ---------------- 📊 Graph Section ----------------
sns.set(style="whitegrid")
plt.figure(figsize=(12, 6))

input_keys = list(user_input.keys())
input_values = [val[0] for val in user_input.values()]

bars = sns.barplot(x=input_keys, y=input_values, palette="Blues_d", edgecolor='black')

# Data labels
for bar in bars.patches:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f'{bar.get_height():,.0f}',
        ha='center',
        va='bottom',
        fontsize=10,
        fontweight='bold'
    )

# Predicted Price Annotation
plt.text(
    len(input_keys) - 1,
    max(input_values) * 0.95,
    f'Predicted Price: ₹{prediction_inr:,.0f}',
    fontsize=14,
    color='crimson',
    fontweight='bold',
    ha='right',
    va='top',
    bbox=dict(facecolor='white', edgecolor='red', boxstyle='round,pad=0.4')
)

# Titles and labels
plt.title("House Feature Inputs vs Predicted Price (INR)", fontsize=16, fontweight='bold')
plt.xlabel("Feature", fontsize=12)
plt.ylabel("Value", fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()
