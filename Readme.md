🛡️ Enterprise Financial Fraud Detection Engine

📖 Project Overview

This project is an end-to-end machine learning pipeline and interactive dashboard designed to detect fraudulent financial transactions. Built with a focus on Explainable AI (XAI) and Business ROI, this tool mimics the solutions deployed by top-tier consulting firms for enterprise audit and risk management.

The model analyzes synthetic mobile money ledger data (PaySim) to identify illicit transfers and cash-outs, successfully handling extreme class imbalance (where fraud represents < 0.2% of transactions) using SMOTE.

🚀 Live Demo

(Insert your Streamlit Community Cloud link here once deployed)

🛠️ Tech Stack

Data Engineering & Analysis: Pandas, NumPy

Machine Learning: XGBoost, Scikit-Learn, imbalanced-learn (SMOTE)

Explainable AI (XAI): SHAP (Shapley Additive exPlanations)

Frontend Dashboard: Streamlit

Data Visualization: Matplotlib, Seaborn

📊 Business Impact & Performance

In a consulting context, models are evaluated on their operational and financial impact.

Recall (Fraud): 1.00 - The model successfully identified ~100% of illicit transactions in the test set, minimizing financial loss.

Precision (Fraud): 0.95 - 95% of flagged transactions were actual fraud, drastically reducing the operational cost of human auditors investigating false alarms (False Positives).

Explainability: Integrated SHAP values to provide a transparent audit trail for every flagged transaction, ensuring regulatory compliance.

🧠 Key Features Engineered

Instead of relying purely on raw ledger data, custom features were engineered to capture mathematical anomalies typical of fraudulent behavior:

errorBalanceOrig: Tracks discrepancies between the origin account's expected balance and actual new balance.

errorBalanceDest: Tracks discrepancies in the destination account.

hour_of_day: Captures temporal patterns in illicit activity.

💻 How to Run Locally

Clone the repository:

git clone [https://github.com/YourUsername/EY-Fraud-Engine.git](https://github.com/YourUsername/EY-Fraud-Engine.git)
cd EY-Fraud-Engine



Install dependencies:

pip install -r requirements.txt



Run the EDA and Training Script (Generates the model):

python eda_script.py



(Note: This requires kagglehub to download the 500MB PaySim dataset)

Launch the Streamlit Dashboard:

streamlit run app.py



📈 Future Enhancements

Integrate a cloud database (e.g., AWS RDS or Firebase) to store historical transaction risk scores.

Implement a temporal graph neural network (GNN) to map the flow of illicit funds across multiple compromised accounts.