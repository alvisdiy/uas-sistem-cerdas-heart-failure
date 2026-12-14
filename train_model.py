"""Latih model final Skenario 10 (UAS Sistem Cerdas) dan simpan artefak tunggal.

Model final pilihan (Skenario 10 — 4-Paradigm Ensemble):
  LightGBM + XGBoost + ExtraTrees + Calibrated MLP
  Fitur klinis v3 (termasuk High_Risk_Combo & Chol_missing)
  Threshold cost-sensitive: 0.49
  Hasil acuan Notebook 1 (Colab): Test Acc 91,30% | Prec 0,9135 | Rec 0,9314 | F1 0,9223

Jalankan:  python train_model.py
Hasil:     heart_disease_4paradigm_champion_9130.joblib
"""
from lightgbm import LGBMClassifier  # impor sebelum xgboost untuk hindari konflik OpenMP Windows
from xgboost import XGBClassifier
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from features import BASE_CAT, V3_NUM, ClinicalFeaturesV3

THRESHOLD_FINAL = 0.49
ARTEFAK_PATH = "heart_disease_4paradigm_champion_9130.joblib"


def bangun_komponen():
    """Bangun 4 pipeline paradigma berbeda sesuai Skenario 10."""
    prep_tree_v3 = ColumnTransformer([
        ("num", "passthrough", V3_NUM),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), BASE_CAT),
    ])

    prep_nn_v3 = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", RobustScaler()),
        ]), V3_NUM),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), BASE_CAT),
    ])

    pipe_lgbm_v3 = Pipeline([
        ("feat", ClinicalFeaturesV3()),
        ("prep", prep_tree_v3),
        ("clf", LGBMClassifier(
            n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.04,
            subsample_for_bin=200, colsample_bytree=0.8, subsample=0.8,
            reg_alpha=1.0, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=1,
        )),
    ])

    pipe_xgb_v3 = Pipeline([
        ("feat", ClinicalFeaturesV3()),
        ("prep", prep_tree_v3),
        ("clf", XGBClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.04,
            colsample_bytree=0.75, subsample=0.8, reg_alpha=1.0, reg_lambda=2.0,
            random_state=42, eval_metric="logloss", n_jobs=1,
        )),
    ])

    pipe_et_v3 = Pipeline([
        ("feat", ClinicalFeaturesV3()),
        ("prep", prep_nn_v3),
        ("clf", ExtraTreesClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=2,
            max_features="sqrt", random_state=42, n_jobs=1,
        )),
    ])

    pipe_mlp_v3 = Pipeline([
        ("feat", ClinicalFeaturesV3()),
        ("prep", prep_nn_v3),
        ("clf", CalibratedClassifierCV(
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.5, max_iter=600,
                          early_stopping=True, random_state=42),
            cv=5, method="sigmoid",
        )),
    ])

    return pipe_lgbm_v3, pipe_xgb_v3, pipe_et_v3, pipe_mlp_v3


if __name__ == "__main__":
    df = pd.read_csv("heart.csv")
    X, y = df.drop(columns=["HeartDisease"]), df["HeartDisease"]
    # Split sama persis dengan notebook (stratified 80:20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    pipe_lgbm, pipe_xgb, pipe_et, pipe_mlp = bangun_komponen()
    for m in (pipe_lgbm, pipe_xgb, pipe_et, pipe_mlp):
        m.fit(X_train, y_train)

    weights = [0.25, 0.25, 0.25, 0.25]
    prob = (
        weights[0] * pipe_lgbm.predict_proba(X_test)[:, 1]
        + weights[1] * pipe_xgb.predict_proba(X_test)[:, 1]
        + weights[2] * pipe_et.predict_proba(X_test)[:, 1]
        + weights[3] * pipe_mlp.predict_proba(X_test)[:, 1]
    )
    pred = (prob >= THRESHOLD_FINAL).astype(int)

    print(f"Test Accuracy : {accuracy_score(y_test, pred):.4f}")
    print(f"Test Precision: {precision_score(y_test, pred):.4f}")
    print(f"Test Recall   : {recall_score(y_test, pred):.4f}")
    print(f"Test F1-Score : {f1_score(y_test, pred):.4f}")

    artefak = {
        "nama_model": "Skenario 10 (4-Paradigm Ensemble: LightGBM + XGBoost + ExtraTrees + Calibrated MLP)",
        "lgbm": pipe_lgbm,
        "xgb": pipe_xgb,
        "et": pipe_et,
        "mlp": pipe_mlp,
        "weights": weights,
        "threshold": THRESHOLD_FINAL,
        "features": list(X.columns),
    }
    joblib.dump(artefak, ARTEFAK_PATH)
    print(f"Artefak tersimpan: {ARTEFAK_PATH}")
