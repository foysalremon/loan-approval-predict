# Import necessary libraries
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# =====================
# Load dataset
# =====================
df_path = "data/loan_prediction_data.csv"
try:
    df = pd.read_csv(df_path)
    print(f"Dataset Loaded. Shape: {df.shape}")
except FileNotFoundError:
    print(f"Error: '{df_path}' not found. Please place the CSV file in this folder.")
    exit()

# =====================
# Data Preprocessing 
# =====================
target_column = 'Loan_Status'

# Target Encoding (Y/N -> 1/0)
le = LabelEncoder()
df[target_column] = le.fit_transform(df[target_column])
print(f"Target Encoded: {le.classes_}")

# Combine Applicant and Coapplicant income for a stronger feature
df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']

# Log Transformation (Handling Outliers)
df['LoanAmount_Log'] = np.log(df['LoanAmount'] + 1)
df['Total_Income_Log'] = np.log(df['Total_Income'] + 1)

# Drop columns that are now redundant or irrelevant
cols_to_drop = ['Loan_ID', 'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Total_Income']
df_clean = df.drop(columns=cols_to_drop)
print(f"Columns dropped: {cols_to_drop}")

# =====================
# Target & features
# =====================
X = df_clean.drop(target_column, axis=1)
y = df_clean[target_column]

# =====================
# Column split
# =====================
numeric_features = ['LoanAmount_Log', 'Loan_Amount_Term', 'Credit_History', 'Total_Income_Log']
categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']

# =====================
# Preprocessing
# =====================
# Numeric Pipeline: Impute
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical Pipeline: Impute
cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine into Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, numeric_features),
        ('cat', cat_transformer, categorical_features)
    ])

# =====================
# Model Definition
# =====================
# Using RandomForest with class_weight='balanced' for the 2:1 imbalance
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=2,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

# =====================
# Full Pipeline
# =====================
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', rf_model)
])

# =====================
# Train-test split
# ====================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Starting Model Training...")
pipeline.fit(X_train, y_train)
print("Training Completed.")

# =====================
# Evaluation
# =====================
y_pred = pipeline.predict(X_test)
print("\n--- Model Evaluation ---")
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =====================
# Save model 
# =====================
with open("model/loan_approval_pipeline.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("Random Forest pipeline saved as 'loan_approval_pipeline.pkl'")