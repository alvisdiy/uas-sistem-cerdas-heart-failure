"""Feature engineering klinis untuk model Heart Failure (UAS Sistem Cerdas).

Modul ini dipakai bersama oleh train_model.py dan app.py (Streamlit),
supaya pipeline yang disimpan dengan joblib bisa dimuat ulang tanpa error pickle.
Semua transformasi bersifat deterministik per baris (tidak belajar dari data),
sehingga bebas data leakage.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

BASE_NUM = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
BASE_CAT = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]

ADV_NUM = BASE_NUM + [
    "Chol_missing", "ST_Slope_ord", "Asymptomatic_Pain",
    "MaxHR_Age_Ratio", "HR_Reserve", "Oldpeak_x_Flat", "Oldpeak_per_HR",
    "Flat_and_Angina", "Age_x_Oldpeak",
]

V3_NUM = ADV_NUM + [
    "High_Risk_Combo", "Male_ASY", "Age_per_MaxHR", "BP_x_Age",
]


def buat_fitur_klinis_v2(df_in):
    """Feature engineering klinis v2 (deterministik per baris, anti-leakage)."""
    d = df_in.copy()

    # Forensik missingness SEBELUM recode 0 -> NaN
    d["Chol_missing"] = (d["Cholesterol"] == 0).astype(int)
    d["Cholesterol"] = d["Cholesterol"].replace(0, np.nan)
    d["RestingBP"] = d["RestingBP"].replace(0, np.nan)

    slope_map = {"Up": 0, "Flat": 1, "Down": 2}
    d["ST_Slope_ord"] = d["ST_Slope"].map(slope_map).fillna(1)
    d["Asymptomatic_Pain"] = (d["ChestPainType"] == "ASY").astype(int)

    max_hr_teoritis = 220.0 - d["Age"]
    d["MaxHR_Age_Ratio"] = d["MaxHR"] / max_hr_teoritis
    d["HR_Reserve"] = max_hr_teoritis - d["MaxHR"]
    d["Oldpeak_x_Flat"] = d["Oldpeak"] * (d["ST_Slope"] == "Flat").astype(int)
    d["Oldpeak_per_HR"] = d["Oldpeak"] / (d["MaxHR"] + 1.0)
    d["Flat_and_Angina"] = (
        (d["ST_Slope"] == "Flat").astype(int)
        * (d["ExerciseAngina"] == "Y").astype(int)
    )
    d["Age_x_Oldpeak"] = (d["Age"] * d["Oldpeak"]) / 100.0
    return d


def buat_fitur_klinis_v3(df_in):
    """Feature engineering klinis v3 untuk Skenario 10 (termasuk High_Risk_Combo)."""
    d = buat_fitur_klinis_v2(df_in)
    d["High_Risk_Combo"] = (
        (d["ST_Slope"] != "Up").astype(int)
        + (d["ChestPainType"] == "ASY").astype(int)
        + (d["ExerciseAngina"] == "Y").astype(int)
        + (d["Oldpeak"] > 1.0).astype(int)
        + (d["Chol_missing"] == 1).astype(int)
    )
    d["Male_ASY"] = ((d["Sex"] == "M") & (d["ChestPainType"] == "ASY")).astype(int)
    d["Age_per_MaxHR"] = d["Age"] / (d["MaxHR"] + 1.0)
    d["BP_x_Age"] = (d["RestingBP"].fillna(130) * d["Age"]) / 1000.0
    return d


class ClinicalFeaturesV3(BaseEstimator, TransformerMixin):
    """Transformer sklearn untuk buat_fitur_klinis_v3 (aman di-pickle)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return buat_fitur_klinis_v3(pd.DataFrame(X))
