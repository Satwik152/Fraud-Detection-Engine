import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import plotly.graph_objects as go  # Added for modern interactive charts

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="EY-Tier Fraud Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS INJECTION (TAILWIND / SAAS STYLE) ---
st.markdown("""
<style>
    /* Import modern Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

    /* Apply font globally */
    html, body, [class*="css"]  {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: #f8fafc !important; /* Base text color */
    }
    
    /* App Background */
    .stApp {
        background-color: #0f172a; /* Tailwind slate-900 */
    }

    /* Style the Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1e293b; /* Tailwind slate-800 */
        border-right: 1px solid #334155; /* Tailwind slate-700 */
        box-shadow: 4px 0 6px -1px rgba(0, 0, 0, 0.3);
    }
    
    /* Style standard headers */
    h1, h2, h3 {
        color: #f8fafc !important; /* Tailwind slate-50 */
        font-weight: 700 !important;
        letter-spacing: -0.025em;
    }

    /* Style Metric Cards */
    [data-testid="stMetric"] {
        background-color: #1e293b;
        border-radius: 0.75rem; /* rounded-xl */
        padding: 1.5rem; /* p-6 */
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3), 0 2px 4px -1px rgba(0, 0, 0, 0.2);
        border: 1px solid #334155;
        transition: transform 0.2s ease;
    }
    
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
    }

    /* Metric Values and Labels */
    [data-testid="stMetricValue"] {
        color: #f8fafc;
        font-weight: 700;
        font-size: 2.25rem;
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8; /* Tailwind slate-400 */
        font-weight: 600;
        text-transform: uppercase;
        font-size: 0.875rem;
        letter-spacing: 0.05em;
    }
    
    /* Submit Button Styling */
    .stButton>button {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
        color: white;
        font-weight: 600;
        border-radius: 0.5rem;
        border: none;
        padding: 0.5rem 1rem;
        width: 100%;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.4);
        transform: translateY(-2px);
        color: white;
    }
    
    /* Custom Alert Banners */
    .alert-fraud {
        background-color: #450a0a; /* Dark Red */
        border-left: 6px solid #ef4444;
        color: #fca5a5;
        padding: 1.5rem;
        border-radius: 0.5rem;
        font-weight: 700;
        font-size: 1.25rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .alert-safe {
        background-color: #052e16; /* Dark Green */
        border-left: 6px solid #22c55e;
        color: #86efac;
        padding: 1.5rem;
        border-radius: 0.5rem;
        font-weight: 700;
        font-size: 1.25rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
        display: flex;
        align-items: center;
        gap: 10px;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL ---
@st.cache_resource # Caches the model so it doesn't reload on every click
def load_model():
    try:
        model = joblib.load('xgboost_fraud_model.pkl')
        return model
    except FileNotFoundError:
        st.error("Model file 'xgboost_fraud_model.pkl' not found. Please run the EDA script first to train and save the model.")
        st.stop()

model = load_model()

# --- MAIN DASHBOARD UI ---
st.title("🛡️ Enterprise Fraud Detection Engine")
st.markdown("""
<div style="color: #94a3b8; font-size: 1.1rem; margin-bottom: 2rem;">
Evaluates financial ledger transactions in real-time. Utilizes an XGBoost machine learning model to predict the probability of a fraudulent transfer or cash-out, providing SHAP-based feature explainability for audit compliance.
</div>
""", unsafe_allow_html=True)

# --- SIDEBAR: USER INPUTS ---
st.sidebar.markdown("### ⚙️ Transaction Simulator")
st.sidebar.markdown("<p style='color: #94a3b8; font-size: 0.9rem;'>Enter transaction details below to simulate a real-time ledger event.</p>", unsafe_allow_html=True)

with st.sidebar.form("transaction_form"):
    trans_type = st.selectbox("Transaction Type", options=["TRANSFER", "CASH_OUT"])
    amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=250000.0, step=1000.0)
    
    st.markdown("<hr style='margin: 10px 0;'>", unsafe_allow_html=True)
    st.markdown("##### 🏦 Origin Account")
    oldbalanceOrg = st.number_input("Old Balance", min_value=0.0, value=250000.0, key="old_orig")
    newbalanceOrig = st.number_input("New Balance", min_value=0.0, value=0.0, key="new_orig")
    
    st.markdown("<hr style='margin: 10px 0;'>", unsafe_allow_html=True)
    st.markdown("##### 🏢 Destination Account")
    oldbalanceDest = st.number_input("Old Balance", min_value=0.0, value=50000.0, key="old_dest")
    newbalanceDest = st.number_input("New Balance", min_value=0.0, value=300000.0, key="new_dest")
    
    st.markdown("<hr style='margin: 10px 0;'>", unsafe_allow_html=True)
    step = st.slider("Time of Transaction (Hour of Day)", min_value=0, max_value=23, value=3)
    
    submit_button = st.form_submit_button(label="Run Deep Risk Analysis ➔")

# --- PROCESSING & PREDICTION ---
if submit_button:
    # 1. Feature Engineering (Recreating the logic from our training script)
    errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg
    errorBalanceDest = oldbalanceDest + amount - newbalanceDest
    type_encoded = 0 if trans_type == "TRANSFER" else 1
    hour_of_day = step % 24

    # 2. Construct the DataFrame exactly as the model expects it
    input_data = pd.DataFrame({
        'step': [step],
        'type': [type_encoded],
        'amount': [amount],
        'oldbalanceOrg': [oldbalanceOrg],
        'newbalanceOrig': [newbalanceOrig],
        'oldbalanceDest': [oldbalanceDest],
        'newbalanceDest': [newbalanceDest],
        'errorBalanceOrig': [errorBalanceOrig],
        'errorBalanceDest': [errorBalanceDest],
        'hour_of_day': [hour_of_day]
    })

    # 3. Model Prediction
    with st.spinner("Analyzing ledger integrity and computing risk matrix..."):
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0][1] # Probability of being Fraud (Class 1)

    # --- UI DISPLAY ---
    st.markdown("### 📊 Analysis Results")
    
    # We use columns to create dashboard cards
    col1, col2, col3 = st.columns([1, 1, 1.5])
    
    with col1:
        st.metric(label="Transaction Value", value=f"${amount:,.0f}")
    with col2:
        st.metric(label="AI Risk Score", value=f"{prediction_proba * 100:.1f}%")
    with col3:
        # Custom HTML alerts replacing the standard st.success/st.error
        if prediction == 1:
            st.markdown("""
                <div class="alert-fraud">
                    ⚠️ HIGH RISK: FRAUD DETECTED
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div class="alert-safe">
                    ✅ LOW RISK: LEGITIMATE
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<br><hr>", unsafe_allow_html=True)

    # --- ADVANCED DASHBOARD VISUALS (SIDE-BY-SIDE) ---
    chart_col1, chart_col2 = st.columns([1, 1.5])
    
    with chart_col1:
        st.markdown("### 🎯 Risk Distribution")
        st.markdown("<p style='color: #94a3b8; font-size: 0.9rem;'>AI confidence probability breakdown.</p>", unsafe_allow_html=True)
        
        # Modern Plotly Donut Chart
        fig_donut = go.Figure(data=[go.Pie(
            labels=['Fraud Risk', 'Legitimate'],
            values=[prediction_proba, 1 - prediction_proba],
            hole=0.75, # Creates the modern donut shape
            marker=dict(colors=['#ef4444', '#3b82f6'], line=dict(color='#0f172a', width=3)),
            textinfo='none',
            hoverinfo='label+percent'
        )])
        
        fig_donut.update_layout(
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5, font=dict(color="#f8fafc")),
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            annotations=[dict(
                text=f"{prediction_proba*100:.1f}%", 
                x=0.5, y=0.5, 
                font_size=36, 
                font_color="#f8fafc", 
                showarrow=False,
                font_weight="bold"
            )]
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with chart_col2:
        # --- SHAP EXPLAINABILITY ---
        st.markdown("### 🧠 Model Explainability (Audit Trail)")
        st.markdown("""
        <p style='color: #94a3b8; font-size: 0.9rem;'>
        Features pushing the risk score higher (red) vs. lower (blue).
        </p>
        """, unsafe_allow_html=True)
        
        # Generate SHAP explanation for this single instance
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_data)
        
        # Create matplotlib figure for SHAP with customized styling
        fig, ax = plt.subplots(figsize=(8, 4.5))
        fig.patch.set_facecolor('#0f172a') # Match dark background
        ax.set_facecolor('#0f172a')
        
        # Extract top 8 features for a cleaner, less cluttered visual
        shap_df = pd.DataFrame({
            'Feature': input_data.columns,
            'Impact': shap_values[0]
        }).sort_values(by='Impact', key=abs, ascending=False).head(8)
        
        colors = ['#ef4444' if val > 0 else '#3b82f6' for val in shap_df['Impact']] # Tailwind Red and Blue
        bars = ax.barh(shap_df['Feature'], shap_df['Impact'], color=colors, height=0.6, edgecolor='none')
        
        # Styling the plot to look modern
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#334155')
        ax.spines['bottom'].set_color('#334155')
        ax.tick_params(axis='both', colors='#94a3b8', labelsize=10)
        
        ax.set_xlabel("Impact on Risk Score (Red = Fraud Risk, Blue = Legitimate)", color='#94a3b8', weight='bold')
        ax.invert_yaxis() # Highest impact at the top
        
        st.pyplot(fig)
    
    # Business insight text
    st.markdown("""
    <div style='background-color: #1e293b; border-left: 4px solid #3b82f6; padding: 1rem; border-radius: 0.25rem; margin-top: 1rem;'>
        <b style='color: #60a5fa;'>💡 Consulting Insight:</b><br> 
        <span style='color: #e2e8f0;'>Notice how <b>errorBalanceOrig</b> (mathematical anomalies in the origin account) 
        and <b>amount</b> typically act as the strongest indicators of illicit activity. 
        Legitimate transfers generally maintain perfect ledger balancing.</span>
    </div>
    """, unsafe_allow_html=True)
else:
    # State when the app first loads before button click
    st.info("👈 Please enter the transaction details in the sidebar and click 'Run Deep Risk Analysis' to evaluate the ledger entry.")