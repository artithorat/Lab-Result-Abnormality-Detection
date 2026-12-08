"""
Training pipeline for Lab Result Abnormality Detection & Mortality Risk Prediction.
Reads cleaned_data.csv and D_LABITEMS.csv, engineers admission-level features,
trains an Isolation Forest (unsupervised anomaly detection) and a Random Forest
Classifier (supervised mortality risk prediction with GridSearchCV + StratifiedKFold),
and saves models, metrics, and evaluation plots.
"""

import json
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "cleaned_data.csv")
LABITEMS_PATH = os.path.join(BASE_DIR, "D_LABITEMS.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def load_and_prepare_data():
    """Load cleaned_data.csv and D_LABITEMS.csv and build admission-level dataset."""
    df = pd.read_csv(DATA_PATH)
    d_labitems = pd.read_csv(LABITEMS_PATH)

    itemid_to_label = d_labitems.set_index("ITEMID")["LABEL"].to_dict()
    df["LABEL"] = df["ITEMID"].map(itemid_to_label)

    # Focus on Hemoglobin and Creatinine measurements
    target_df = df[df["LABEL"].isin(["Hemoglobin", "Creatinine"])].dropna(subset=["VALUENUM"]).copy()
    target_df["VALUENUM"] = target_df["VALUENUM"].astype(float)

    # Admission-level mean lab values
    lab_pivot = (
        target_df.pivot_table(
            index="HADM_ID",
            columns="LABEL",
            values="VALUENUM",
            aggfunc="mean",
        )
        .reset_index()
    )
    lab_pivot = lab_pivot[["HADM_ID", "Hemoglobin", "Creatinine"]].dropna().copy()

    # Merge admission-level outcomes and diagnosis counts
    adm_info = (
        target_df[["HADM_ID", "MORTALITY", "DIAGNOSIS_COUNT"]]
        .drop_duplicates(subset=["HADM_ID"])
        .copy()
    )
    adm_info["DIAGNOSIS_COUNT"] = adm_info["DIAGNOSIS_COUNT"].fillna(0).astype(float)
    adm_info["MORTALITY"] = adm_info["MORTALITY"].astype(int)

    adm_df = lab_pivot.merge(adm_info, on="HADM_ID", how="inner").reset_index(drop=True)
    return target_df, adm_df


def train_isolation_forest(adm_df: pd.DataFrame):
    """Train Isolation Forest pipeline on Hemoglobin & Creatinine."""
    X_iso = adm_df[["Hemoglobin", "Creatinine"]].values

    iso_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("iso", IsolationForest(contamination=0.05, random_state=42)),
    ])
    iso_pipeline.fit(X_iso)

    raw_preds = iso_pipeline.predict(X_iso)  # 1 = normal, -1 = anomaly
    adm_df["anomaly"] = np.where(raw_preds == -1, 1, 0)

    # Save outlier scatter plot
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=adm_df,
        x="Hemoglobin",
        y="Creatinine",
        hue="anomaly",
        palette={0: "#1f77b4", 1: "#d62728"},
        alpha=0.75,
    )
    plt.title("Isolation Forest: Detected Lab Value Anomalies")
    plt.xlabel("Mean Hemoglobin (g/dL)")
    plt.ylabel("Mean Creatinine (mg/dL)")
    plt.legend(title="Anomaly (1 = Abnormal)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "isolation_outliers.png"), dpi=150)
    plt.close()

    return iso_pipeline, adm_df


def train_random_forest(adm_df: pd.DataFrame):
    """Train Random Forest Classifier for Hospital Mortality Risk Prediction."""
    feature_cols = ["Hemoglobin", "Creatinine", "DIAGNOSIS_COUNT", "anomaly"]
    X = adm_df[feature_cols].values
    y = adm_df["MORTALITY"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [5, 10, 20],
        "min_samples_split": [2, 5],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_rf = RandomForestClassifier(class_weight="balanced", random_state=42)
    grid = GridSearchCV(base_rf, param_grid, cv=cv, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)

    best_rf = grid.best_estimator_
    y_pred = best_rf.predict(X_test)
    y_proba = best_rf.predict_proba(X_test)[:, 1]

    cv_roc_auc = cross_val_score(best_rf, X, y, cv=cv, scoring="roc_auc")
    test_roc_auc = roc_auc_score(y_test, y_proba)
    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    # Confusion Matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Survived (0)", "Mortality (1)"],
        yticklabels=["Survived (0)", "Mortality (1)"],
    )
    plt.title("Confusion Matrix - Mortality Risk (Random Forest)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # Feature Importance plot
    plt.figure(figsize=(7, 4))
    sns.barplot(x=feature_cols, y=best_rf.feature_importances_, hue=feature_cols, palette="viridis", legend=False)
    plt.title("Feature Importance - Mortality Risk Prediction")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=150)
    plt.close()

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    plt.figure(figsize=(6, 4))
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Mortality Prediction)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "precision_recall_curve.png"), dpi=150)
    plt.close()

    metrics = {
        "total_lab_rows": int(len(pd.read_csv(DATA_PATH))),
        "admission_count": int(len(adm_df)),
        "anomaly_count": int(adm_df["anomaly"].sum()),
        "mortality_positive_count": int(adm_df["MORTALITY"].sum()),
        "best_params": grid.best_params_,
        "cv_roc_auc_mean": round(float(cv_roc_auc.mean()), 4),
        "cv_roc_auc_std": round(float(cv_roc_auc.std()), 4),
        "test_roc_auc": round(float(test_roc_auc), 4),
        "test_accuracy": round(float(report_dict["accuracy"]), 4),
        "test_macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 4),
        "mortality_class_recall": round(float(report_dict["1"]["recall"]), 4),
        "mortality_class_precision": round(float(report_dict["1"]["precision"]), 4),
        "feature_cols": feature_cols,
        "median_diagnosis_count": float(adm_df["DIAGNOSIS_COUNT"].median()),
    }
    return best_rf, metrics


def main():
    print("Loading and preparing admission-level dataset...")
    target_df, adm_df = load_and_prepare_data()
    print(f"Filtered lab rows: {len(target_df)} | Admissions: {len(adm_df)}")

    print("Training Isolation Forest...")
    iso_model, adm_df = train_isolation_forest(adm_df)

    print("Training Random Forest Classifier (Mortality Risk)...")
    rf_model, metrics = train_random_forest(adm_df)

    joblib.dump(iso_model, os.path.join(BASE_DIR, "iso_model.pkl"))
    joblib.dump(rf_model, os.path.join(BASE_DIR, "rf_model.pkl"))

    with open(os.path.join(BASE_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete! Metrics summary:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
