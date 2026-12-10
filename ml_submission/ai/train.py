"""Trains the XGBoost model using the notebook-compatible preprocessing pipeline.
Run from the project root: python -m ai.train"""
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
np.seterr(divide="ignore", over="ignore", invalid="ignore")
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier
from ai.core.notebook_preprocessor import NotebookPreprocessor

NOTEBOOK_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges",
]

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "telco_original.csv").drop(
    columns=["customerID", "TotalCharges"]
)
X, y = df[NOTEBOOK_FEATURES], df["Churn"]
Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=0.8, random_state=42)
target_encoder = LabelEncoder()
ytr = target_encoder.fit_transform(ytr)
yte = target_encoder.transform(yte)
pre = NotebookPreprocessor()
pipe = Pipeline([
    ("pre", pre),
    ("smote", SMOTE(random_state=42)),
    ("clf", XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        eval_metric="logloss",
    )),
]).fit(Xtr, ytr)
p, pr = pipe.predict(Xte), pipe.predict_proba(Xte)[:, 1]
m = dict(
    train_accuracy=round(accuracy_score(ytr, pipe.predict(Xtr)) * 100, 2),
    accuracy=round(accuracy_score(yte, p) * 100, 2),
    precision=round(precision_score(yte, p) * 100, 1),
    recall=round(recall_score(yte, p) * 100, 1),
    f1=round(f1_score(yte, p) * 100, 1),
    roc_auc=round(roc_auc_score(yte, pr), 3),
    confusion_matrix=confusion_matrix(yte, p).tolist(),
    n_train=len(Xtr),
    n_test=len(Xte),
    selected_model="XGBClassifier",
    preprocessing="Notebook LabelEncoder + get_dummies + SMOTE",
)
mean = pipe.named_steps["pre"].transform(Xtr).mean(axis=0)
joblib.dump(dict(pipe=pipe, mean=mean, metrics=m), ROOT / "ai" / "model" / "model.joblib")
print(m)
