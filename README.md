# Lab Result Abnormality Detection & Clinical Risk Prediction

An end-to-end Healthcare Data Science & Machine Learning project built on MIMIC-III clinical lab data (`cleaned_data.csv` & `D_LABITEMS.csv`). It combines **unsupervised anomaly detection** (`IsolationForest`) with **supervised clinical outcome prediction** (`RandomForestClassifier`) and serves interactive predictions via **Streamlit**.

## Tech Stack
- **Language:** Python 3.12
- **Data & Numerical:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn` (`IsolationForest`, `RandomForestClassifier`, `Pipeline`, `StandardScaler`, `GridSearchCV`, `StratifiedKFold`), `joblib`
- **Web App:** `streamlit`

## Project Structure
- `train_models.py` — Clean training pipeline that engineers admission-level features (`Hemoglobin`, `Creatinine`, `DIAGNOSIS_COUNT`, and `IsolationForest` anomaly flags), tunes `RandomForestClassifier` via 5-fold `StratifiedKFold` `GridSearchCV`, and saves `iso_model.pkl`, `rf_model.pkl`, `metrics_summary.json`, and evaluation plots in `plots/`.
- `app.py` — Interactive Streamlit dashboard with live predictions, EDA visualizations, and model evaluation metrics.
- `cleaned_data.csv` & `D_LABITEMS.csv` — Clinical lab measurements and item definitions (`10,961` rows across `502` hospital admissions).
- `requirements.txt` — Python dependencies.

## How to Run Locally
```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (Optional) Retrain models and regenerate plots
python train_models.py

# 3. Launch Streamlit web app
streamlit run app.py
```
