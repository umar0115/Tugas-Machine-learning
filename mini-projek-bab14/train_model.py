"""Latih 4 model (RandomizedSearchCV), pilih terbaik berdasarkan skor gabungan, simpan ke .pkl.
Dataset: Adult / Census Income (OpenML, versi 2). Butuh koneksi internet saat pertama kali dijalankan.
Jalankan sekali:  python train_model.py
Hasil: model_terbaik.pkl, feature_info.json, metrik.json (dibaca oleh app.py)."""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
SEED = 42

NUM_STD = ["age", "education-num", "hours-per-week"]
NUM_LOG = ["capital-gain", "capital-loss"]
KAT = ["workclass", "marital-status", "occupation"]
FITUR = ["age", "workclass", "education-num", "marital-status",
         "occupation", "capital-gain", "capital-loss", "hours-per-week"]
INTERPRETABILITY = {"Logistic Regression": 5, "Decision Tree": 5,
                    "Random Forest": 3, "Gradient Boosting": 2}

# ---------- Data ----------
adult = fetch_openml("adult", version=2, as_frame=True)
X_all = adult.data.copy()
y = (adult.target == ">50K").astype(int)
print("Ukuran data:", X_all.shape)
print("Missing value:\n", X_all.isnull().sum()[X_all.isnull().sum() > 0])
print("Sebaran kelas:\n", y.value_counts())

X = X_all[FITUR].copy()
for k in KAT:
    X[k] = X[k].astype(object)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)


# ---------- Pipeline (harus sama persis di training dan di aplikasi) ----------
def pipe(clf):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUM_STD),
        ("log", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("sc", StandardScaler())]), NUM_LOG),
        ("kat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), KAT),
    ])
    return Pipeline([("prep", prep), ("model", clf)])


kandidat = {
    "Logistic Regression": (pipe(LogisticRegression(max_iter=2000, class_weight="balanced")),
                            {"model__C": [0.01, 0.1, 1, 10]}),
    "Decision Tree": (pipe(DecisionTreeClassifier(class_weight="balanced", random_state=SEED)),
                      {"model__max_depth": [5, 8, 12, None],
                       "model__min_samples_leaf": [1, 5, 20, 50]}),
    "Random Forest": (pipe(RandomForestClassifier(class_weight="balanced", random_state=SEED)),
                      {"model__n_estimators": [100, 200], "model__max_depth": [8, 12, None],
                       "model__min_samples_leaf": [1, 5]}),
    "Gradient Boosting": (pipe(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)),
                          {"model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 5, None],
                           "model__max_iter": [100, 200]}),
}

hasil, laporan = {}, {}
for nama, (est, grid) in kandidat.items():
    rs = RandomizedSearchCV(est, grid, n_iter=4, cv=cv, scoring="f1",
                            random_state=SEED, n_jobs=-1).fit(X_tr, y_tr)
    yp, pr = rs.predict(X_te), rs.predict_proba(X_te)[:, 1]
    skor = 0.7 * rs.best_score_ + 0.3 * INTERPRETABILITY[nama] / 5
    hasil[nama] = rs.best_estimator_
    laporan[nama] = {
        "f1_cv": rs.best_score_, "f1": f1_score(y_te, yp), "recall": recall_score(y_te, yp),
        "precision": precision_score(y_te, yp), "akurasi": accuracy_score(y_te, yp),
        "roc_auc": roc_auc_score(y_te, pr), "pr_auc": average_precision_score(y_te, pr),
        "interpretability": INTERPRETABILITY[nama], "skor_gabungan": round(skor, 3),
        "param": str({k.replace("model__", ""): v for k, v in rs.best_params_.items()}),
    }
    print(nama, {k: round(v, 3) for k, v in laporan[nama].items() if k != "param"})

terbaik = max(laporan, key=lambda n: laporan[n]["skor_gabungan"])
print("\nModel terbaik:", terbaik)

joblib.dump(hasil[terbaik], "model_terbaik.pkl")
with open("metrik.json", "w", encoding="utf-8") as f:
    json.dump({"terbaik": terbaik, "metrik": laporan, "n_data": len(X_all)}, f,
              indent=2, ensure_ascii=False, default=float)
info = {
    "nama_model": terbaik, "fitur": FITUR,
    "kategori": {k: sorted(X_tr[k].dropna().unique().tolist()) for k in KAT},
    "rentang": {f: {"min": float(X_tr[f].min()), "max": float(X_tr[f].max()),
                    "median": float(X_tr[f].median())} for f in NUM_STD + NUM_LOG},
}
with open("feature_info.json", "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2, ensure_ascii=False)
print("Tersimpan: model_terbaik.pkl, metrik.json, feature_info.json")
