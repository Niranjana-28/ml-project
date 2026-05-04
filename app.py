"""
STEP 3: Insurance Fraud Detection — Streamlit UI
Run: streamlit run step3_ui_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib, json, os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Insurance Fraud Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
    h1, h2, h3 { font-family: 'Space Mono', monospace; }

    .main { background-color: #0d1117; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1a1f2e, #1e2536);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #58a6ff; }
    .metric-label { font-size: 0.8rem; color: #8b949e; margin-top: 4px; letter-spacing: 1px; text-transform: uppercase; }

    /* Result box */
    .fraud-box {
        background: linear-gradient(135deg, #3d1a1a, #4d1f1f);
        border: 2px solid #f85149;
        border-radius: 16px;
        padding: 32px;
        text-align: center;
    }
    .legit-box {
        background: linear-gradient(135deg, #0d2818, #0f3320);
        border: 2px solid #3fb950;
        border-radius: 16px;
        padding: 32px;
        text-align: center;
    }
    .result-icon { font-size: 3.5rem; }
    .result-title { font-size: 1.8rem; font-weight: 700; font-family: 'Space Mono', monospace; margin: 12px 0 8px; }
    .result-prob  { font-size: 1rem; color: #8b949e; }

    /* Sidebar */
    .css-1d391kg { background-color: #161b22; }

    /* Gauge bar */
    .gauge-container { margin: 16px 0; }
    .gauge-bg {
        background: #21262d;
        border-radius: 8px;
        height: 12px;
        overflow: hidden;
    }
    .gauge-fill {
        height: 100%;
        border-radius: 8px;
        transition: width 0.5s ease;
    }

    div[data-testid="stTabs"] button { font-family: 'Space Mono', monospace; font-size: 0.85rem; }
    .stButton > button {
        background: linear-gradient(90deg, #1f6feb, #388bfd);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 28px;
        font-weight: 600;
        width: 100%;
    }
    .stButton > button:hover { opacity: 0.85; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Load artefacts
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model    = joblib.load('fraud_model.pkl')
    scaler   = joblib.load('scaler.pkl')
    encoders = joblib.load('encoders.pkl')
    with open('model_metrics.json') as f:
        metrics = json.load(f)
    return model, scaler, encoders, metrics

try:
    model, scaler, encoders, metrics = load_artifacts()
    artifacts_loaded = True
except FileNotFoundError:
    artifacts_loaded = False


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_input(data: dict, scaler, encoders, features: list) -> np.ndarray:
    df = pd.DataFrame([data])
    for col, le in encoders.items():
        df[col] = le.transform(df[col])
    # engineered features
    df['claim_per_year']      = df['claim_amount'] / (df['policy_years'] + 1)
    df['high_claim']          = (df['claim_amount'] > 25_000).astype(int)
    df['late_night_accident'] = ((df['accident_hour'] >= 0) & (df['accident_hour'] <= 4)).astype(int)
    df['no_evidence']         = ((df['police_report'] == 0) & (df['num_witnesses'] == 0)).astype(int)
    df['repeat_claimant']     = (df['num_prev_claims'] > 2).astype(int)
    df = df[features]
    return scaler.transform(df)


def risk_color(prob: float) -> str:
    if prob < 0.3: return '#3fb950'
    if prob < 0.6: return '#d29922'
    return '#f85149'


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar nav
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 FraudGuard")
    st.markdown("##### Insurance Fraud Detection System")
    st.divider()
    page = st.radio("Navigation", ["🏠 Dashboard", "🔎 Predict Claim", "📊 Model Analytics", "📂 Batch Predict"])
    st.divider()
    if artifacts_loaded:
        st.success("✅ Model loaded")
        st.caption(f"AUC-ROC: **{metrics['auc_roc']}**")
    else:
        st.error("❌ Model not found. Run steps 1 & 2 first.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Dashboard
# ═════════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.title("🔍 Insurance Fraud Detection")
    st.markdown("*AI-powered system to identify fraudulent insurance claims*")
    st.divider()

    if not artifacts_loaded:
        st.warning("⚠️  Run `step1_generate_dataset.py` then `step2_train_model.py` first.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    kpis = [
        ("AUC-ROC Score",     f"{metrics['auc_roc']:.2%}",    "Model discrimination"),
        ("Avg Precision",     f"{metrics['avg_precision']:.2%}", "Precision-Recall area"),
        ("Accuracy",          f"{metrics['accuracy']:.2%}",   "Overall accuracy"),
        ("Fraud Rate",        f"{metrics['fraud_rate_train']:.1%}", "In training data"),
    ]
    for col, (label, val, sub) in zip([c1, c2, c3, c4], kpis):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
                <div style="font-size:0.72rem;color:#484f58;margin-top:6px">{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.divider()
    st.subheader("🔑 Top 15 Most Important Features")
    st.markdown("*What the model looks at most when deciding if a claim is suspicious*")
    fi = pd.Series(metrics['feature_importance']).nlargest(15).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')
    norm = plt.Normalize(fi.min(), fi.max())
    colors = plt.cm.YlOrRd(norm(fi.values))
    ax.barh(fi.index, fi.values, color=colors, height=0.65)
    ax.set_xlabel('Importance Score', color='#8b949e')
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values(): spine.set_edgecolor('#30363d')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Predict Claim
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔎 Predict Claim":
    st.title("🔎 Predict Claim Fraud")
    st.markdown("Fill in the claim details to get an instant fraud probability assessment.")

    if not artifacts_loaded:
        st.warning("⚠️  Run steps 1 & 2 first."); st.stop()

    with st.form("claim_form"):
        st.subheader("👤 Policyholder")
        r1c1, r1c2, r1c3 = st.columns(3)
        age            = r1c1.slider("Age", 18, 80, 35)
        income         = r1c2.number_input("Annual Income ($)", 20_000, 200_000, 65_000, 1_000)
        policy_years   = r1c3.slider("Policy Duration (years)", 0, 30, 5)
        marital_status = r1c1.selectbox("Marital Status", ['single','married','divorced','widowed'])
        education      = r1c2.selectbox("Education", ['high_school','bachelors','masters','phd'])
        num_prev_claims= r1c3.slider("Previous Claims", 0, 10, 0)

        st.subheader("🚗 Vehicle & Policy")
        r2c1, r2c2, r2c3 = st.columns(3)
        vehicle_type   = r2c1.selectbox("Vehicle Type", ['sedan','suv','truck','sports','luxury'])
        vehicle_age    = r2c2.slider("Vehicle Age (years)", 0, 20, 4)
        coverage_type  = r2c3.selectbox("Coverage Type", ['basic','standard','premium'])

        st.subheader("📋 Incident Details")
        r3c1, r3c2, r3c3 = st.columns(3)
        accident_type  = r3c1.selectbox("Accident Type", ['collision','theft','fire','weather','vandalism'])
        claim_amount   = r3c2.number_input("Claim Amount ($)", 500, 100_000, 8_000, 500)
        accident_hour  = r3c3.slider("Accident Hour (0–23)", 0, 23, 14)
        num_witnesses  = r3c1.slider("Number of Witnesses", 0, 10, 2)
        police_report  = r3c2.radio("Police Report Filed?", [1, 0], format_func=lambda x: "Yes" if x else "No")
        injury_claimed = r3c3.radio("Injury Claimed?", [0, 1], format_func=lambda x: "Yes" if x else "No")

        submitted = st.form_submit_button("🔍 Analyse Claim", use_container_width=True)

    if submitted:
        raw = dict(
            age=age, income=income, policy_years=policy_years,
            num_prev_claims=num_prev_claims, claim_amount=claim_amount,
            vehicle_age=vehicle_age, accident_hour=accident_hour,
            num_witnesses=num_witnesses, police_report=police_report,
            injury_claimed=injury_claimed, coverage_type=coverage_type,
            accident_type=accident_type, vehicle_type=vehicle_type,
            marital_status=marital_status, education=education,
        )
        X_inp = preprocess_input(raw, scaler, encoders, metrics['features'])
        prob  = float(model.predict_proba(X_inp)[0, 1])
        label = prob > 0.5

        col_res, col_gauge = st.columns([1, 1])
        with col_res:
            if label:
                st.markdown(f"""
                <div class="fraud-box">
                    <div class="result-icon">🚨</div>
                    <div class="result-title" style="color:#f85149">FRAUD DETECTED</div>
                    <div class="result-prob">Fraud probability: <strong style="color:#f85149">{prob:.1%}</strong></div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="legit-box">
                    <div class="result-icon">✅</div>
                    <div class="result-title" style="color:#3fb950">CLAIM LEGITIMATE</div>
                    <div class="result-prob">Fraud probability: <strong style="color:#3fb950">{prob:.1%}</strong></div>
                </div>""", unsafe_allow_html=True)

        with col_gauge:
            st.markdown("#### Risk Breakdown")
            risk_factors = {
                "High Claim Amount": 1 if claim_amount > 25_000 else 0,
                "No Police Report":  1 if police_report == 0 else 0,
                "No Witnesses":      1 if num_witnesses == 0 else 0,
                "Late Night Incident": 1 if accident_hour <= 4 else 0,
                "Repeat Claimant":   1 if num_prev_claims > 2 else 0,
                "New Policy":        1 if policy_years < 1 else 0,
            }
            for factor, triggered in risk_factors.items():
                icon = "🔴" if triggered else "🟢"
                st.markdown(f"{icon} {factor}")

            color = risk_color(prob)
            pct   = int(prob * 100)
            st.markdown(f"""
            <div class="gauge-container">
                <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                    <span style="color:#8b949e;font-size:0.85rem">Risk Meter</span>
                    <span style="color:{color};font-weight:700">{pct}%</span>
                </div>
                <div class="gauge-bg">
                    <div class="gauge-fill" style="width:{pct}%;background:{color}"></div>
                </div>
            </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Model Analytics
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Analytics":
    st.title("📊 Model Analytics")
    if not artifacts_loaded:
        st.warning("Run steps 1 & 2 first."); st.stop()

    st.subheader("Feature Importance (Top 15)")
    fi = pd.Series(metrics['feature_importance']).nlargest(15).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')
    norm = plt.Normalize(fi.min(), fi.max())
    colors = plt.cm.YlOrRd(norm(fi.values))
    ax.barh(fi.index, fi.values, color=colors, height=0.65)
    ax.set_xlabel('Importance Score', color='#8b949e')
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values(): spine.set_edgecolor('#30363d')
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.divider()
    st.subheader("Dataset Preview")
    if os.path.exists('insurance_fraud_dataset.csv'):
        df = pd.read_csv('insurance_fraud_dataset.csv')
        st.dataframe(df.head(100), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots()
            fig.patch.set_facecolor('#0d1117')
            ax.set_facecolor('#161b22')
            counts = df['is_fraud'].value_counts()
            ax.pie(counts, labels=['Legit','Fraud'],
                   colors=['#3fb950','#f85149'],
                   autopct='%1.1f%%', startangle=90,
                   textprops={'color':'#c9d1d9'})
            ax.set_title('Class Distribution', color='#c9d1d9')
            st.pyplot(fig); plt.close()
        with c2:
            fig, ax = plt.subplots()
            fig.patch.set_facecolor('#0d1117')
            ax.set_facecolor('#161b22')
            for label, color in [(0,'#3fb950'),(1,'#f85149')]:
                subset = df[df['is_fraud']==label]['claim_amount']
                ax.hist(subset, bins=40, alpha=0.6, color=color,
                        label='Legit' if label==0 else 'Fraud')
            ax.set_xlabel('Claim Amount ($)', color='#8b949e')
            ax.set_ylabel('Count', color='#8b949e')
            ax.set_title('Claim Amount Distribution', color='#c9d1d9')
            ax.legend(); ax.tick_params(colors='#8b949e')
            for spine in ax.spines.values(): spine.set_edgecolor('#30363d')
            st.pyplot(fig); plt.close()
    else:
        st.info("Run step 1 to generate the dataset first.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Batch Predict
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📂 Batch Predict":
    st.title("📂 Batch Prediction")
    st.markdown("Upload a CSV of claims to score them all at once.")
    if not artifacts_loaded:
        st.warning("Run steps 1 & 2 first."); st.stop()

    st.info(f"Expected columns: `age, income, policy_years, num_prev_claims, claim_amount, vehicle_age, accident_hour, num_witnesses, police_report, injury_claimed, coverage_type, accident_type, vehicle_type, marital_status, education`")

    uploaded = st.file_uploader("Upload Claims CSV", type=["csv"])

    if st.button("📥 Use sample dataset (first 50 rows)"):
        if os.path.exists('insurance_fraud_dataset.csv'):
            df_sample = pd.read_csv('insurance_fraud_dataset.csv').drop(columns=['is_fraud']).head(50)
            uploaded = None
            df_batch = df_sample
        else:
            st.warning("Generate the dataset first."); st.stop()
    elif uploaded:
        df_batch = pd.read_csv(uploaded)
    else:
        st.stop()

    with st.spinner("Scoring claims …"):
        results = []
        for _, row in df_batch.iterrows():
            X_i = preprocess_input(row.to_dict(), scaler, encoders, metrics['features'])
            p   = float(model.predict_proba(X_i)[0, 1])
            results.append({'fraud_probability': round(p, 4),
                            'prediction': '🚨 FRAUD' if p > 0.5 else '✅ LEGIT',
                            'risk_level': 'HIGH' if p > 0.7 else ('MEDIUM' if p > 0.4 else 'LOW')})

    df_out = pd.concat([df_batch.reset_index(drop=True),
                        pd.DataFrame(results)], axis=1)

    fraud_count = sum(1 for r in results if r['prediction'] == '🚨 FRAUD')
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Claims", len(df_out))
    m2.metric("Fraud Detected", fraud_count)
    m3.metric("Fraud Rate", f"{fraud_count/len(df_out):.1%}")

    st.dataframe(df_out, use_container_width=True)
    csv_out = df_out.to_csv(index=False)
    st.download_button("⬇️  Download Results CSV", csv_out, "fraud_predictions.csv", "text/csv")