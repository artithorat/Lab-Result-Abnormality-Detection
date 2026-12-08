import json
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Lab Result Abnormality Detection", page_icon="🧪", layout="wide")
st.title("🧪 Lab Result Abnormality Detection & Clinical Risk Prediction")
st.caption("MIMIC-III Clinical Lab Analytics | Isolation Forest (Anomaly Detection) + Random Forest (Mortality Risk)")


@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE_DIR, "cleaned_data.csv"))
    d_labitems = pd.read_csv(os.path.join(BASE_DIR, "D_LABITEMS.csv"))
    itemid_label_map = d_labitems.set_index("ITEMID")["LABEL"].to_dict()
    df["LABEL"] = df["ITEMID"].map(itemid_label_map)
    return df


@st.cache_resource
def load_models():
    rf_model = joblib.load(os.path.join(BASE_DIR, "rf_model.pkl"))
    iso_model = joblib.load(os.path.join(BASE_DIR, "iso_model.pkl"))
    metrics_path = os.path.join(BASE_DIR, "metrics_summary.json")
    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return rf_model, iso_model, metrics


df = load_data()
rf_model, iso_model, metrics = load_models()

# Top KPI row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Lab Measurements", f"{len(df):,}")
col2.metric("Hospital Admissions", f"{metrics.get('admission_count', df['HADM_ID'].nunique()):,}")
col3.metric("5-Fold CV ROC-AUC", f"{metrics.get('cv_roc_auc_mean', 'N/A')}")
col4.metric("Test ROC-AUC", f"{metrics.get('test_roc_auc', 'N/A')}")

tab_predict, tab_eda, tab_perf = st.tabs([
    "🔍 Interactive Prediction",
    "📊 Exploratory Data Analysis",
    "📈 Model Performance",
])

# --- Tab 1: Interactive Prediction ---
with tab_predict:
    st.subheader("Enter Patient Lab Values & Admission Info")
    c1, c2, c3 = st.columns(3)
    with c1:
        hb = st.number_input("Hemoglobin (g/dL)", min_value=1.0, max_value=25.0, value=10.5, step=0.1, format="%.2f")
    with c2:
        cr = st.number_input("Creatinine (mg/dL)", min_value=0.1, max_value=20.0, value=1.2, step=0.1, format="%.2f")
    with c3:
        diag_default = int(metrics.get("median_diagnosis_count", 9))
        diag_count = st.number_input("Diagnosis Count", min_value=0, max_value=50, value=diag_default, step=1)

    if st.button("Run Abnormality & Risk Prediction", type="primary"):
        iso_input = np.array([[hb, cr]])
        iso_pred = int(iso_model.predict(iso_input)[0])  # 1 = normal, -1 = anomaly
        anomaly_flag = 1 if iso_pred == -1 else 0

        rf_input = np.array([[hb, cr, float(diag_count), float(anomaly_flag)]])
        rf_pred = int(rf_model.predict(rf_input)[0])
        rf_prob = float(rf_model.predict_proba(rf_input)[0][1])

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.markdown("#### 🤖 Isolation Forest (Lab Outlier Check)")
            if anomaly_flag == 0:
                st.success("✅ **Normal Lab Profile** (within expected cluster)")
            else:
                st.warning("⚠️ **Abnormal Lab Outlier Detected** (unusual Hemoglobin/Creatinine combination)")

        with res_col2:
            st.markdown("#### 🎯 Random Forest (Hospital Mortality Risk)")
            st.metric("Estimated Mortality Risk Probability", f"{rf_prob * 100:.1f}%")
            if rf_pred == 0:
                st.success("✅ **Low Risk** (Predicted Outcome: Survived)")
            else:
                st.error("⚠️ **Elevated Risk** (Predicted Outcome: High Mortality Risk)")

# --- Tab 2: EDA ---
with tab_eda:
    st.subheader("📁 Sample Clinical Lab Data")
    st.dataframe(df[["HADM_ID", "LABEL", "VALUENUM", "VALUEUOM", "FLAG", "DIAGNOSIS_COUNT", "MORTALITY"]].head(15), use_container_width=True)

    eda_c1, eda_c2 = st.columns(2)
    with eda_c1:
        st.markdown("#### Hemoglobin Distribution by Mortality")
        hb_df = df[df["LABEL"] == "Hemoglobin"].dropna(subset=["VALUENUM"])
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.kdeplot(data=hb_df, x="VALUENUM", hue="MORTALITY", fill=True, common_norm=False, alpha=0.45, ax=ax)
        ax.set_xlabel("Hemoglobin (g/dL)")
        ax.set_ylabel("Density")
        st.pyplot(fig)

    with eda_c2:
        st.markdown("#### Creatinine Distribution by Mortality")
        cr_df = df[df["LABEL"] == "Creatinine"].dropna(subset=["VALUENUM"])
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        sns.kdeplot(data=cr_df[cr_df["VALUENUM"] <= 15], x="VALUENUM", hue="MORTALITY", fill=True, common_norm=False, alpha=0.45, ax=ax2)
        ax2.set_xlabel("Creatinine (mg/dL, <= 15)")
        ax2.set_ylabel("Density")
        st.pyplot(fig2)

# --- Tab 3: Model Performance ---
with tab_perf:
    st.subheader("Evaluation Metrics (Test Set & 5-Fold Stratified CV)")
    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{metrics.get('test_accuracy', 0):.2%}")
        m2.metric("Test ROC-AUC", f"{metrics.get('test_roc_auc', 0):.4f}")
        m3.metric("Macro F1-Score", f"{metrics.get('test_macro_f1', 0):.4f}")
        m4.metric("Mortality Recall", f"{metrics.get('mortality_class_recall', 0):.2%}")
        st.write("**Best GridSearchCV Hyperparameters:**", metrics.get("best_params", {}))

    plots_dir = os.path.join(BASE_DIR, "plots")
    p1, p2 = st.columns(2)
    with p1:
        cm_path = os.path.join(plots_dir, "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion Matrix (Random Forest)")
        iso_path = os.path.join(plots_dir, "isolation_outliers.png")
        if os.path.exists(iso_path):
            st.image(iso_path, caption="Isolation Forest Anomaly Detection")
    with p2:
        fi_path = os.path.join(plots_dir, "feature_importance.png")
        if os.path.exists(fi_path):
            st.image(fi_path, caption="Feature Importance")
        pr_path = os.path.join(plots_dir, "precision_recall_curve.png")
        if os.path.exists(pr_path):
            st.image(pr_path, caption="Precision-Recall Curve")

st.markdown("---")
st.caption("Lab Result Abnormality Detection | Python, Pandas, Scikit-learn, Isolation Forest, Random Forest & Streamlit")
