# UAS Sistem Cerdas — Prediksi Penyakit Jantung

Proyek revisi dan pengembangan UAS Sistem Cerdas berbasis **Heart Failure Prediction Dataset** (Kaggle, 918 pasien, 11 fitur klinis).

## Isi Folder

| File | Keterangan |
|---|---|
| `01_Notebook_UTS_Revisi.ipynb` | Notebook UTS yang direvisi & dikembangkan (Skenario 1–10, deteksi overfitting, artefak tunggal Skenario 10, GUI Gradio) |
| `02_Notebook_Baru_Voting4Paradigma_Imbalance.ipynb` | Notebook baru ide sendiri: studi imbalance terkontrol (Tanpa Penanganan, SMOTE, Class Weighting, ADASYN) + perbandingan dengan artikel & Skenario 10 |
| `app.py` | Deployment **Streamlit** untuk Model Final Skenario 10 (threshold 0,49) |
| `features.py` | Feature engineering klinis v3 (`High_Risk_Combo`, `Chol_missing`) untuk training & aplikasi |
| `train_model.py` | Melatih ulang Skenario 10 → `heart_disease_4paradigm_champion_9130.joblib` |
| `heart_disease_4paradigm_champion_9130.joblib` | Artefak tunggal model final Skenario 10 |
| `heart.csv` | Dataset Heart Failure Prediction (918 pasien) |
| `requirements.txt` | Dependensi Python |
| `PRESENTASI.md` | Naskah presentasi per slide + antisipasi pertanyaan dosen |

## Ringkasan Hasil

- **Model Final Pilihan (Skenario 10 — Notebook 1):** 4-Paradigm Ensemble (**LightGBM + XGBoost + ExtraTrees + Calibrated MLP**), fitur klinis v3, threshold cost-sensitive **0,49** → **Test Accuracy 91,30%**, **Precision 0,9135**, **Recall 0,9314**, **F1-Score 0,9223** (naik ≥ 1% dari baseline reproduksi artikel maupun benchmark artikel 89,30%).
- **Studi Imbalance Terkontrol (Notebook 2):** SMOTE, Class Weighting, dan ADASYN seluruhnya menurunkan CV F1 dibanding tanpa penanganan karena imbalance dataset ringan (55,3% : 44,7%, rasio 1,24:1) dan kelas saling tumpang-tindih.

## Cara Menjalankan

```bash
pip install -r requirements.txt
python train_model.py      # opsional: latih ulang artefak Skenario 10
streamlit run app.py       # jalankan aplikasi web Streamlit
```
