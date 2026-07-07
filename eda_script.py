import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import kagglehub
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import shap
import joblib

# Set visualization style for professional charts
sns.set_theme(style="whitegrid")

def run_initial_eda():
    """
    Runs the initial Exploratory Data Analysis (EDA) on the financial ledger.
    """
    print("Fetching dataset using kagglehub...")
    try:
        # Download latest version (or get cached path)
        dataset_path = kagglehub.dataset_download("mtalaltariq/paysim-data")
        print(f"Dataset path: {dataset_path}")
        
        # Find the CSV file inside the downloaded directory
        csv_files = [f for f in os.listdir(dataset_path) if f.endswith('.csv')]
        if not csv_files:
            print("Error: No CSV file found in the downloaded dataset.")
            return None
        
        file_path = os.path.join(dataset_path, csv_files[0])
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Please ensure you have 'kagglehub' installed (pip install kagglehub).")
        return None

    print(f"Loading data from {file_path}. This might take a few seconds...\n")
    # Load the data
    df = pd.read_csv(file_path)

    # 1. The Macro View (Shape and Size)
    print("--- 1. MACRO VIEW ---")
    print(f"Total Transactions (Rows): {df.shape[0]:,}")
    print(f"Data Points per Transaction (Columns): {df.shape[1]}")
    
    # 2. Schema Check (Data types and missing values)
    print("\n--- 2. SCHEMA & MISSING DATA ---")
    print(df.isnull().sum())
    
    # 3. Class Imbalance (The most critical part for fraud detection)
    print("\n--- 3. FRAUD CLASS IMBALANCE ---")
    fraud_counts = df['isFraud'].value_counts()
    fraud_percentage = (fraud_counts[1] / len(df)) * 100
    
    print(f"Legitimate Transactions: {fraud_counts[0]:,}")
    print(f"Fraudulent Transactions: {fraud_counts[1]:,}")
    print(f"Percentage of Fraud: {fraud_percentage:.3f}%\n")
    
    # 4. Data Visualization: Fraud by Transaction Type
    print("Generating Visualization: Fraud by Transaction Type...")
    plt.figure(figsize=(10, 6))
    
    # Filter only fraudulent transactions for the plot
    fraud_data = df[df['isFraud'] == 1]
    
    sns.countplot(x='type', data=fraud_data, hue='type', palette='Reds', legend=False)
    plt.title('Count of Fraudulent Transactions by Transfer Type', fontsize=14)
    plt.ylabel('Number of Fraudulent Transactions')
    plt.xlabel('Transaction Type')
    
    print("Close the pop-up graph window to finish the script.")
    plt.show()
    
    return df

def run_preprocessing(df):
    """
    Cleans the data and engineers new features for the machine learning model.
    """
    print("\n--- 5. DATA PREPROCESSING & FEATURE ENGINEERING ---")
    
    # 1. Filter out irrelevant transaction types
    print("Filtering dataset to only include 'TRANSFER' and 'CASH_OUT'...")
    df_clean = df.loc[df['type'].isin(['TRANSFER', 'CASH_OUT'])].copy()
    
    # 2. Feature Engineering: Balance Discrepancies
    # Legitimate transactions should balance perfectly. Fraudsters often cause mathematical anomalies.
    print("Engineering new features (Tracking balance errors)...")
    df_clean['errorBalanceOrig'] = df_clean['newbalanceOrig'] + df_clean['amount'] - df_clean['oldbalanceOrg']
    df_clean['errorBalanceDest'] = df_clean['oldbalanceDest'] + df_clean['amount'] - df_clean['newbalanceDest']
    
    # 3. Drop unneeded string identifiers and noise
    print("Dropping string identifier columns (nameOrig, nameDest, isFlaggedFraud)...")
    cols_to_drop = ['nameOrig', 'nameDest', 'isFlaggedFraud']
    df_clean = df_clean.drop(columns=cols_to_drop)
    
    # 4. Convert categories to numbers (ML models can't read text)
    print("Encoding 'type' column (TRANSFER = 0, CASH_OUT = 1)...")
    df_clean['type'] = df_clean['type'].map({'TRANSFER': 0, 'CASH_OUT': 1})
    
    # --- ADVANCED FEATURE: Temporal/Time-based patterns ---
    print("Engineering time-based feature (Hour of Day)...")
    # 'step' maps to hours in PaySim. Modulo 24 gives us the hour of the day (0-23)
    df_clean['hour_of_day'] = df_clean['step'] % 24
    
    print(f"Preprocessing complete! New dataset shape: {df_clean.shape[0]:,} rows and {df_clean.shape[1]} columns.\n")
    
    # --- NEW: Visualize the engineered features ---
    print("Generating Visualization: Engineered Balance Errors...")
    plt.figure(figsize=(12, 5))
    
    # Plot 1: errorBalanceOrig
    plt.subplot(1, 2, 1)
    sns.boxplot(x='isFraud', y='errorBalanceOrig', hue='isFraud', data=df_clean, legend=False)
    plt.title('Origin Account Balance Error')
    plt.yscale('symlog') # symlog handles large ranges and negative numbers
    plt.ylabel('Error Amount (Log Scale)')
    
    # Plot 2: errorBalanceDest
    plt.subplot(1, 2, 2)
    sns.boxplot(x='isFraud', y='errorBalanceDest', hue='isFraud', data=df_clean, legend=False)
    plt.title('Destination Account Balance Error')
    plt.yscale('symlog')
    plt.ylabel('')
    
    plt.tight_layout()
    print("Close the pop-up graph window to continue to model training.")
    plt.show()

    return df_clean

def run_model_training(df):
    """
    Splits data, handles class imbalance via SMOTE, and trains an XGBoost model.
    """
    print("\n--- 6. MODEL TRAINING & EVALUATION ---")
    
    # 1. Define Features (X) and Target (y)
    print("Isolating features and target variable...")
    X = df.drop(columns=['isFraud'])
    y = df['isFraud']
    
    # 2. Train-Test Split
    # stratify=y ensures the 20% test set has the exact same tiny ratio of fraud as the whole dataset
    print("Splitting data into 80% Train and 20% Test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 3. Handle Class Imbalance with SMOTE
    # CRITICAL: We only synthesize data on the TRAINING set. The test set must remain untouched.
    print("Applying SMOTE to balance the training data (This may take a minute or two)...")
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    print(f"SMOTE Complete! Training data is balanced. New training shape: {X_train_sm.shape[0]:,} rows.")
    
    # 4. Train the Model
    print("Training XGBoost Classifier...")
    model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
    model.fit(X_train_sm, y_train_sm)
    
    # 5. Evaluate the Model
    print("\nEvaluating model on the untouched test data...")
    y_pred = model.predict(X_test)
    
    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_pred))
    
    # --- NEW: BUSINESS IMPACT ANALYSIS ---
    print("\n--- BUSINESS IMPACT ANALYSIS ---")
    # Assuming an average cost of $50 for an auditor to manually investigate a flagged transaction
    fraud_caught = X_test[(y_test == 1) & (y_pred == 1)]
    fraud_missed = X_test[(y_test == 1) & (y_pred == 0)]
    false_alarms = X_test[(y_test == 0) & (y_pred == 1)]

    money_saved = fraud_caught['amount'].sum()
    money_lost = fraud_missed['amount'].sum()
    investigation_cost = len(false_alarms) * 50

    print(f"Total Financial Loss Prevented (True Positives): ${money_saved:,.2f}")
    print(f"Total Financial Loss (Missed Fraud): ${money_lost:,.2f}")
    print(f"Cost of False Alarms (Wasted Audit Time): ${investigation_cost:,.2f}")
    print(f"NET VALUE GENERATED BY MODEL: ${(money_saved - investigation_cost):,.2f}")

    # --- NEW: EXPLAINABLE AI (SHAP) ---
    print("\nGenerating SHAP values for Model Explainability (Crucial for Consulting/Audit)...")
    # We use a random sample for SHAP because calculating it on the entire test set takes too long
    shap_sample = X_test.sample(n=1000, random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(shap_sample)

    plt.figure(figsize=(10, 6))
    plt.title('SHAP Feature Importance (Why the model flagged transactions)')
    shap.summary_plot(shap_values, shap_sample, show=False)
    plt.tight_layout()
    print("Close the SHAP graph window to continue.")
    plt.show()
    
    # --- NEW: MODEL EXPORT ---
    print("\nSaving model for production deployment...")
    joblib.dump(model, 'xgboost_fraud_model.pkl')
    print("Model successfully saved as 'xgboost_fraud_model.pkl'")
    
    # 6. Visualize Confusion Matrix
    print("\nGenerating Confusion Matrix visualization...")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Legitimate', 'Fraud'], 
                yticklabels=['Legitimate', 'Fraud'])
    plt.title('Fraud Detection Confusion Matrix')
    plt.ylabel('Actual Class')
    plt.xlabel('Predicted Class')
    
    print("Close the pop-up graph window to finish the script.")
    plt.show()
    
    return model

if __name__ == "__main__":
    raw_df = run_initial_eda()
    if raw_df is not None:
        clean_df = run_preprocessing(raw_df)
        trained_model = run_model_training(clean_df)
        trained_model = run_model_training(clean_df)