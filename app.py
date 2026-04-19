import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
from pathlib import Path

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  CUSTOM CSS — Balanced Blue-Grey Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Main background — soft blue-grey */
.stApp {
    background: #f0f4f8;
    color: #1e293b;
}

/* Sidebar — white */
section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 2px solid #e2e8f0 !important;
}
section[data-testid="stSidebar"] * {
    color: #1e293b !important;
}

/* ── Header */
.header-bar {
    background: linear-gradient(135deg, #1e40af 0%, #3b82f6 60%, #06b6d4 100%);
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 28px;
    display: flex;
    align-items: center;
    gap: 20px;
    box-shadow: 0 4px 24px rgba(59,130,246,0.30);
}
.header-title {
    font-size: 26px;
    font-weight: 700;
    color: #ffffff;
    margin: 0;
    letter-spacing: -0.5px;
}
.header-sub {
    font-size: 14px;
    color: rgba(255,255,255,0.85);
    margin: 5px 0 0 0;
    font-weight: 400;
}
.header-badge {
    background: rgba(255,255,255,0.25);
    color: #ffffff;
    font-size: 11px;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 20px;
    letter-spacing: 1px;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace;
    margin-left: 10px;
    border: 1px solid rgba(255,255,255,0.5);
}

/* ── Section label */
.section-title {
    font-size: 11px;
    font-weight: 700;
    color: #2563eb;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 14px;
    font-family: 'JetBrains Mono', monospace;
    border-bottom: 2px solid #dbeafe;
    padding-bottom: 8px;
}

/* ── Sidebar metric boxes */
.metric-box {
    background: #f0f9ff;
    border: 1px solid #bae6fd;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    margin-bottom: 10px;
}
.metric-val {
    font-size: 28px;
    font-weight: 700;
    color: #1e40af;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: -1px;
}
.metric-lbl {
    font-size: 11px;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 3px;
    font-weight: 600;
}

/* ── Risk result blocks */
.risk-high {
    background: linear-gradient(135deg, #fff1f2, #ffe4e6);
    border: 2px solid #f87171;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(239,68,68,0.15);
}
.risk-medium {
    background: linear-gradient(135deg, #fffbeb, #fef3c7);
    border: 2px solid #fbbf24;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(245,158,11,0.15);
}
.risk-low {
    background: linear-gradient(135deg, #f0fdf4, #dcfce7);
    border: 2px solid #4ade80;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(34,197,94,0.15);
}
.risk-label {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace;
    margin-bottom: 8px;
}
.risk-percent {
    font-size: 60px;
    font-weight: 800;
    letter-spacing: -3px;
    line-height: 1;
    margin-bottom: 10px;
}
.risk-desc {
    font-size: 14px;
    color: #334155;
    line-height: 1.6;
    font-weight: 400;
}

/* ── Result metric cards */
.res-metric {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.res-metric-val {
    font-size: 24px;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: -1px;
}
.res-metric-lbl {
    font-size: 11px;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
    font-weight: 600;
}

/* ── Factor bars */
.factor-row {
    display: flex;
    align-items: center;
    margin-bottom: 10px;
    gap: 10px;
}
.factor-name {
    font-size: 13px;
    color: #1e293b;
    width: 185px;
    flex-shrink: 0;
    font-weight: 500;
}
.factor-bar-bg {
    flex: 1;
    height: 8px;
    background: #e2e8f0;
    border-radius: 4px;
    overflow: hidden;
}
.factor-bar-fill {
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, #3b82f6, #06b6d4);
}
.factor-pct {
    font-size: 12px;
    color: #475569;
    font-family: 'JetBrains Mono', monospace;
    width: 38px;
    text-align: right;
    font-weight: 500;
}

/* ── All labels visible */
label, p, span {
    color: #1e293b !important;
    font-size: 14px !important;
}
h1, h2, h3, h4, h5 {
    color: #0f172a !important;
    font-weight: 700 !important;
}

/* ── Inputs */
.stSelectbox > div > div {
    background: #ffffff !important;
    border: 1.5px solid #cbd5e1 !important;
    color: #1e293b !important;
    border-radius: 8px !important;
}
.stNumberInput > div > div > input {
    background: #ffffff !important;
    border: 1.5px solid #cbd5e1 !important;
    color: #1e293b !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
}

/* ── Predict button */
.stButton > button {
    background: linear-gradient(135deg, #1e40af, #3b82f6) !important;
    color: #ffffff !important;
    border: none !important;
    padding: 14px 32px !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 16px !important;
    width: 100% !important;
    box-shadow: 0 4px 14px rgba(59,130,246,0.35) !important;
}
.stButton > button:hover {
    opacity: 0.92 !important;
}

/* ── Download button */
.stDownloadButton > button {
    background: #f0fdf4 !important;
    color: #166534 !important;
    border: 1px solid #86efac !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

/* ── Progress bar */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #3b82f6, #06b6d4) !important;
}

hr { border-color: #e2e8f0 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  LOAD MODEL FILES
# ─────────────────────────────────────────────
@st.cache_resource
def load_model_files():
    base      = Path('churn_model_files')
    model     = joblib.load(base / 'best_model.pkl')
    encoders  = joblib.load(base / 'label_encoders.pkl')
    features  = joblib.load(base / 'feature_columns.pkl')
    threshold = joblib.load(base / 'best_threshold.pkl')
    metadata  = {}
    meta_path = base / 'model_metadata.json'
    if meta_path.exists():
        with open(meta_path) as f:
            metadata = json.load(f)
    return model, encoders, features, threshold, metadata


try:
    model, encoders, features, threshold, metadata = load_model_files()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error   = str(e)


# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-bar">
    <div style="font-size:44px">📡</div>
    <div>
        <p class="header-title">
            Customer Churn Predictor
            <span class="header-badge">Live</span>
        </p>
        <p class="header-sub">
            ML-powered churn risk scoring &nbsp;·&nbsp;
            Telco Customer Dataset &nbsp;·&nbsp; A/B Tested Model
        </p>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 Model Info")
    st.markdown("---")

    if model_loaded and metadata:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-val">{metadata.get('test_auc','N/A')}</div>
            <div class="metric-lbl">ROC-AUC Score</div>
        </div>
        <div class="metric-box">
            <div class="metric-val">{metadata.get('test_f1','N/A')}</div>
            <div class="metric-lbl">F1 Score</div>
        </div>
        <div class="metric-box">
            <div class="metric-val">{metadata.get('cv_auc_mean','N/A')}</div>
            <div class="metric-lbl">CV AUC (5-Fold)</div>
        </div>
        <div class="metric-box">
            <div class="metric-val">{threshold:.2f}</div>
            <div class="metric-lbl">Decision Threshold</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown(f"**Model :** `{metadata.get('model_name','Unknown')}`")
        st.markdown(f"**Trained :** {metadata.get('saved_at','N/A')}")
        st.markdown(f"**Features :** {metadata.get('n_features','N/A')}")
        st.markdown(f"**Train samples :** {metadata.get('train_samples','N/A')}")
        st.markdown(f"**Churn rate :** {float(metadata.get('churn_rate',0))*100:.1f}%")
    else:
        st.warning("Model files not found.")

    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown("""
Predicts whether a telecom customer will churn
using a model trained on the **Telco Customer Churn** dataset.

**Pipeline used:**
- ✅ Leakage-free preprocessing
- ✅ A/B Test: LR vs RF vs XGBoost
- ✅ 5-Fold Stratified CV
- ✅ GridSearchCV tuning
- ✅ Threshold optimisation
    """)


# ─────────────────────────────────────────────
#  ERROR GUARD
# ─────────────────────────────────────────────
if not model_loaded:
    st.error(f"❌ Could not load model files: `{load_error}`")
    st.info("Make sure `churn_model_files/` folder exists with all 5 files.")
    st.stop()


# ─────────────────────────────────────────────
#  INPUT FORM
# ─────────────────────────────────────────────
st.markdown("### 📝 Enter Customer Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="section-title">Account Info</div>', unsafe_allow_html=True)
    tenure         = st.slider("Tenure (months)", 0, 72, 12)
    senior_citizen = st.selectbox("Senior Citizen",  ["No", "Yes"])
    partner        = st.selectbox("Has Partner",     ["Yes", "No"])
    dependents     = st.selectbox("Has Dependents",  ["No", "Yes"])

with col2:
    st.markdown('<div class="section-title">Services</div>', unsafe_allow_html=True)
    phone_service     = st.selectbox("Phone Service",     ["Yes", "No"])
    multiple_lines    = st.selectbox("Multiple Lines",    ["No", "Yes", "No phone service"])
    internet_service  = st.selectbox("Internet Service",  ["Fiber optic", "DSL", "No"])
    online_security   = st.selectbox("Online Security",   ["No", "Yes", "No internet service"])
    online_backup     = st.selectbox("Online Backup",     ["Yes", "No", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support      = st.selectbox("Tech Support",      ["No", "Yes", "No internet service"])
    streaming_tv      = st.selectbox("Streaming TV",      ["No", "Yes", "No internet service"])
    streaming_movies  = st.selectbox("Streaming Movies",  ["No", "Yes", "No internet service"])

with col3:
    st.markdown('<div class="section-title">Billing</div>', unsafe_allow_html=True)
    contract        = st.selectbox("Contract Type", [
                        "Month-to-month", "One year", "Two year"])
    paperless       = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method  = st.selectbox("Payment Method", [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)"])
    monthly_charges = st.number_input(
        "Monthly Charges ($)", min_value=0.0, max_value=200.0,
        value=65.0, step=0.5)
    total_charges   = st.number_input(
        "Total Charges ($)", min_value=0.0, max_value=10000.0,
        value=float(tenure * monthly_charges), step=10.0,
        help="Auto-filled as tenure × monthly charges")

st.markdown("---")
predict_btn = st.button("⚡  Predict Churn Risk", type="primary")


# ─────────────────────────────────────────────
#  PREDICTION
# ─────────────────────────────────────────────
if predict_btn:

    raw_input = {
        'gender'           : 'Male',
        'SeniorCitizen'    : 1 if senior_citizen == "Yes" else 0,
        'Partner'          : partner,
        'Dependents'       : dependents,
        'tenure'           : tenure,
        'PhoneService'     : phone_service,
        'MultipleLines'    : multiple_lines,
        'InternetService'  : internet_service,
        'OnlineSecurity'   : online_security,
        'OnlineBackup'     : online_backup,
        'DeviceProtection' : device_protection,
        'TechSupport'      : tech_support,
        'StreamingTV'      : streaming_tv,
        'StreamingMovies'  : streaming_movies,
        'Contract'         : contract,
        'PaperlessBilling' : paperless,
        'PaymentMethod'    : payment_method,
        'MonthlyCharges'   : monthly_charges,
        'TotalCharges'     : total_charges,
    }

    input_df = pd.DataFrame([raw_input])

    for col, le in encoders.items():
        if col in input_df.columns:
            try:
                input_df[col] = le.transform(input_df[col])
            except ValueError:
                input_df[col] = 0

    for col in features:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[features]

    prob     = model.predict_proba(input_df)[0][1]
    prob_pct = prob * 100

    if prob >= 0.70:
        risk_level = "HIGH RISK"
        risk_class = "risk-high"
        risk_color = "#dc2626"
        risk_emoji = "🔴"
        risk_desc  = "This customer is very likely to churn. Immediate retention action recommended — consider a discount, contract upgrade, or personal outreach."
    elif prob >= 0.40:
        risk_level = "MEDIUM RISK"
        risk_class = "risk-medium"
        risk_color = "#d97706"
        risk_emoji = "🟡"
        risk_desc  = "This customer shows moderate churn signals. Monitor closely and consider a proactive offer before the next billing cycle."
    else:
        risk_level = "LOW RISK"
        risk_class = "risk-low"
        risk_color = "#16a34a"
        risk_emoji = "🟢"
        risk_desc  = "This customer is likely to stay. No immediate action needed — continue standard engagement."

    st.markdown("---")
    st.markdown("### 📊 Prediction Result")

    res1, res2 = st.columns([1, 1.6])

    with res1:
        st.markdown(f"""
        <div class="{risk_class}">
            <div class="risk-label" style="color:{risk_color}">{risk_emoji} &nbsp;{risk_level}</div>
            <div class="risk-percent" style="color:{risk_color}">{prob_pct:.1f}%</div>
            <div style="font-size:13px;color:#475569;margin-bottom:14px;font-weight:600">
                churn probability
            </div>
            <div class="risk-desc">{risk_desc}</div>
        </div>
        """, unsafe_allow_html=True)

    with res2:
        st.markdown("**Probability Gauge**")
        st.progress(float(prob))

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"""
            <div class="res-metric">
                <div class="res-metric-val" style="color:{risk_color}">{prob_pct:.1f}%</div>
                <div class="res-metric-lbl">Churn Prob</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="res-metric">
                <div class="res-metric-val" style="color:#16a34a">{100-prob_pct:.1f}%</div>
                <div class="res-metric-lbl">Stay Prob</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="res-metric">
                <div class="res-metric-val" style="color:#3b82f6">{threshold:.2f}</div>
                <div class="res-metric-lbl">Threshold</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Key Risk Factors**")

        risk_factors = []
        if contract == "Month-to-month":
            risk_factors.append(("Month-to-month contract", 88))
        if tenure < 12:
            risk_factors.append(("Tenure < 12 months", 75))
        if internet_service == "Fiber optic":
            risk_factors.append(("Fiber optic internet", 72))
        if tech_support == "No":
            risk_factors.append(("No tech support", 65))
        if monthly_charges > 70:
            risk_factors.append(("High monthly charges", 62))
        if online_security == "No":
            risk_factors.append(("No online security", 58))
        if payment_method == "Electronic check":
            risk_factors.append(("Electronic check payment", 45))
        if paperless == "Yes":
            risk_factors.append(("Paperless billing", 38))

        if not risk_factors:
            risk_factors.append(("No major risk signals", 8))

        for name, score in risk_factors[:5]:
            st.markdown(f"""
            <div class="factor-row">
                <div class="factor-name">{name}</div>
                <div class="factor-bar-bg">
                    <div class="factor-bar-fill" style="width:{score}%"></div>
                </div>
                <div class="factor-pct">{score}%</div>
            </div>
            """, unsafe_allow_html=True)

    # Recommended actions
    st.markdown("---")
    st.markdown("### 💡 Recommended Actions")

    a1, a2, a3 = st.columns(3)

    with a1:
        if contract == "Month-to-month":
            st.markdown("""
            <div style="background:#fff7ed;border:1.5px solid #fb923c;
                        border-radius:12px;padding:18px;color:#1e293b">
                <b style="color:#c2410c;font-size:14px;display:block;margin-bottom:8px">
                📋 Offer a Contract Upgrade</b>
                Customers on 1–2 year contracts churn 3× less.
                Offer a discount to lock them in long-term.
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#f0fdf4;border:1.5px solid #4ade80;
                        border-radius:12px;padding:18px;color:#1e293b">
                <b style="color:#15803d;font-size:14px;display:block;margin-bottom:8px">
                ✅ Contract Looks Stable</b>
                Customer is on a fixed-term contract —
                low contract-related churn risk.
            </div>""", unsafe_allow_html=True)

    with a2:
        if tech_support == "No" or online_security == "No":
            st.markdown("""
            <div style="background:#fff7ed;border:1.5px solid #fb923c;
                        border-radius:12px;padding:18px;color:#1e293b">
                <b style="color:#c2410c;font-size:14px;display:block;margin-bottom:8px">
                🛡️ Offer Add-on Services</b>
                Customers without tech support or security features
                churn significantly more. Offer a free trial.
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#f0fdf4;border:1.5px solid #4ade80;
                        border-radius:12px;padding:18px;color:#1e293b">
                <b style="color:#15803d;font-size:14px;display:block;margin-bottom:8px">
                ✅ Add-ons In Place</b>
                Customer has protective services subscribed —
                this reduces churn risk notably.
            </div>""", unsafe_allow_html=True)

    with a3:
        if monthly_charges > 70:
            st.markdown("""
            <div style="background:#fff7ed;border:1.5px solid #fb923c;
                        border-radius:12px;padding:18px;color:#1e293b">
                <b style="color:#c2410c;font-size:14px;display:block;margin-bottom:8px">
                💰 Review Pricing</b>
                High monthly charges correlate with churn.
                Consider a loyalty discount or bundle offer.
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#f0fdf4;border:1.5px solid #4ade80;
                        border-radius:12px;padding:18px;color:#1e293b">
                <b style="color:#15803d;font-size:14px;display:block;margin-bottom:8px">
                ✅ Charges Are Reasonable</b>
                Monthly charges are within a range that does
                not strongly predict churn.
            </div>""", unsafe_allow_html=True)

    # Input summary
    with st.expander("📋 View Full Input Summary"):
        summary = {
            'Tenure (months)'  : tenure,
            'Monthly Charges'  : f"${monthly_charges:.2f}",
            'Total Charges'    : f"${total_charges:.2f}",
            'Contract'         : contract,
            'Internet Service' : internet_service,
            'Tech Support'     : tech_support,
            'Online Security'  : online_security,
            'Payment Method'   : payment_method,
            'Senior Citizen'   : senior_citizen,
            'Partner'          : partner,
            'Dependents'       : dependents,
            'Paperless Billing': paperless,
        }
        st.table(pd.DataFrame.from_dict(
            summary, orient='index', columns=['Value']))


# ─────────────────────────────────────────────
#  BATCH PREDICTION
# ─────────────────────────────────────────────
st.markdown("---")
with st.expander("📂 Batch Prediction — Upload a CSV"):
    st.markdown("""
    Upload a CSV with the same columns as the Telco training data
    to get churn predictions for multiple customers at once.
    """)

    uploaded = st.file_uploader("Upload CSV", type=['csv'])

    if uploaded:
        try:
            batch_df    = pd.read_csv(uploaded)
            original_df = batch_df.copy()

            if 'customerID' in batch_df.columns:
                batch_df = batch_df.drop('customerID', axis=1)
            if 'Churn' in batch_df.columns:
                batch_df = batch_df.drop('Churn', axis=1)

            if 'TotalCharges' in batch_df.columns:
                batch_df['TotalCharges'] = pd.to_numeric(
                    batch_df['TotalCharges'], errors='coerce')
                batch_df['TotalCharges'] = batch_df['TotalCharges'].fillna(
                    batch_df['TotalCharges'].median())

            for col, le in encoders.items():
                if col in batch_df.columns:
                    batch_df[col] = batch_df[col].apply(
                        lambda x: le.transform([x])[0]
                        if x in le.classes_ else 0)

            for col in features:
                if col not in batch_df.columns:
                    batch_df[col] = 0
            batch_df = batch_df[features]

            probs = model.predict_proba(batch_df)[:, 1]
            preds = (probs >= threshold).astype(int)

            original_df['Churn_Probability'] = (probs * 100).round(2)
            original_df['Churn_Prediction']  = np.where(preds==1, 'Churn', 'No Churn')
            original_df['Risk_Level']        = pd.cut(
                probs, bins=[0, 0.4, 0.7, 1.0],
                labels=['Low', 'Medium', 'High'])

            b1, b2, b3 = st.columns(3)
            b1.metric("Total Customers", len(original_df))
            b2.metric("Predicted Churn", int(preds.sum()),
                      f"{preds.mean()*100:.1f}%")
            b3.metric("High Risk", int((probs >= 0.7).sum()))

            st.dataframe(original_df, use_container_width=True)

            csv = original_df.to_csv(index=False).encode()
            st.download_button(
                "⬇️  Download Predictions CSV",
                csv, "churn_predictions.csv", "text/csv")

        except Exception as e:
            st.error(f"Error processing file: {e}")
            st.info("Make sure your CSV matches the Telco training data columns.")
