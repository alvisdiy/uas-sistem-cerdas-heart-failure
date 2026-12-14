# Naskah Presentasi UAS Sistem Cerdas

Alur sesuai ketentuan: **Dataset → Pengolahan Data → Skenario Imbalance → Evaluasi → Deployment**.
Estimasi 10–12 menit + demo langsung Streamlit.

## Slide 1 — Judul & Acuan
"Saya merevisi notebook UTS dan membuat notebook baru berdasarkan artikel Almutairi & Dardouri (2025) di jurnal *Information* 16(10) 869, yang memakai hybrid XGBoost + SVM dengan akurasi 89,3% dan F1 0,905. Pengembangan saya: feature engineering klinis v3 (termasuk `High_Risk_Combo` dan `Chol_missing`), ensemble 4 paradigma pada **Skenario 10**, serta studi penanganan imbalance yang terkontrol."

## Slide 2 — Data Understanding
- **Dataset:** Heart Failure Prediction (Kaggle, fedesoriano) — **918 pasien**, **11 fitur klinis**, target `HeartDisease` (`1` = sakit, `0` = normal).
- **Distribusi target:** 55,3% sakit vs 44,7% normal → imbalance **ringan** (rasio **1,24 : 1**).
- **Temuan penting:** `Cholesterol == 0` muncul pada 18,7% pasien (172 baris) — bukan nilai fisiologis, melainkan *missing* terselubung, dan kelompok ini justru **88,4% sakit**. Tidak boleh dihapus; solusinya membuat fitur indikator `Chol_missing` sebelum mengubah `0` menjadi `NaN`.
- **Sinyal terkuat:** `ST_Slope=Flat`, `ChestPainType=ASY`, `ExerciseAngina=Y`, `Oldpeak` tinggi, `MaxHR` rendah.

## Slide 3 — Pengolahan Data (Anti Data Leakage)
- **Split awal:** Stratified 80:20 (`random_state=42`) → **734 data latih**, **184 data uji** (dikunci hingga evaluasi akhir).
- **Feature engineering deterministik per baris** (`features.py`): `Chol_missing`, `MaxHR_Age_Ratio`, `Oldpeak_x_Flat`, `Flat_and_Angina`, serta fitur v3 seperti `High_Risk_Combo`, `Male_ASY`, `Age_per_MaxHR`, `BP_x_Age`.
- **Pipeline anti-leakage:** Imputasi (`SimpleImputer`), scaling (`RobustScaler`), encoding (`OneHotEncoder`), dan resampling (`SMOTE` / `ADASYN` di dalam `imblearn.pipeline.Pipeline`) semuanya dibungkus di dalam pipeline sehingga hanya belajar dari fold latih saat Cross-Validation.

## Slide 4 — Skenario Penanganan Imbalance (Inti Tugas)
Diujikan secara terkontrol pada arsitektur yang sama persis dengan **Repeated Stratified CV 5×3** di data latih (metrik utama **F1-Score**):
- **SMOTE:** membuat sampel sintetis kelas minoritas (`Normal`) melalui **interpolasi** antar-tetangga terdekatnya (*k-nearest neighbors*), bukan rata-rata dan bukan *downsampling*. Wajib di dalam `imblearn` Pipeline agar hanya diterapkan di fold latih.
- **Class Weighting:** data tidak diubah; kesalahan pada kelas minoritas dihukum lebih berat di fungsi *loss* (`scale_pos_weight`, `class_weight='balanced'`, `auto_class_weights`).
- **ADASYN:** seperti SMOTE, tetapi lebih banyak sampel sintetis dibuat di area batas kelas yang sulit.
- **Hasil evaluasi CV F1:** Tanpa penanganan **0,8881** (acuan Colab: 0,8896) vs SMOTE **0,8845** (0,8841) vs Class Weighting **0,8850** (0,8849) vs ADASYN **0,8873** (0,8882).
- **Kesimpulan:** ketiganya **menurunkan** CV F1 karena imbalance dataset ringan (1,24:1) dan kelas saling tumpang-tindih — sampel sintetis `Normal` jatuh di wilayah `Sakit` sehingga batas keputusan kabur. Penanganan yang tepat adalah **Stratified CV + metrik F1/Recall**.

## Slide 5 — Evaluasi & Pemilihan Model Final (Skenario 10)
- **Kenaikan akurasi ≥ 1%:** dari baseline reproduksi artikel (88,59%–89,13%) → **Model Final Pilihan Skenario 10: Test Accuracy 91,30%**, **Precision 0,9135**, **Recall 0,9314**, **F1-Score 0,9223** (naik **+2,00 poin** di atas benchmark artikel 89,30%, dan **+2,17 s.d. +2,71 poin** di atas baseline reproduksi).
- **Arsitektur Skenario 10:** 4-Paradigm Ensemble (**LightGBM + XGBoost + ExtraTrees + Calibrated MLP**) dengan fitur klinis v3 (`High_Risk_Combo`) dan **threshold cost-sensitive 0,49** (menghukum *False Negative* 1,5× lebih berat dari *False Positive*).
- **Catatan kejujuran:** CV F1 Skenario 10 (**0,8870**) bukan yang tertinggi; selisih skor *test*-nya setara **±2 pasien dari 184** sampel uji. Alasan memilih Skenario 10 bukan semata angka test tertinggi, melainkan: **recall klinis tertinggi (93,14%) + threshold cost-sensitive (0,49) + menjawab *future work* artikel acuan**.

## Slide 6 — Deployment Streamlit (Demo Langsung)
- Jalankan `streamlit run app.py` (memuat artefak tunggal `heart_disease_4paradigm_champion_9130.joblib` dan `features.py`).
- Input 11 fitur klinis → tampil probabilitas risiko, status terhadap **threshold 0,49**, rekomendasi tindak lanjut klinis, penjelasan `Cholesterol == 0` (`Chol_missing`), serta disclaimer skrining.

## Antisipasi Pertanyaan Dosen
1. **"Kenapa SMOTE tidak dipakai di model final?"**
   Karena telah diuji secara terkontrol di Notebook 2 dan terbukti **menurunkan CV F1** (dari 0,8881 ke 0,8845; atau 0,8896 ke 0,8841 pada pengujian awal). Pada imbalance ringan (1,24:1) dengan kelas tumpang-tindih, interpolasi SMOTE justru mengaburkan batas kelas. Penanganan yang tepat adalah Stratified CV dan metrik F1/Recall.
2. **"Kenapa Skenario 10 dipilih padahal CV F1-nya (0,8870) bukan yang tertinggi?"**
   Selisih skor *test* antar-kandidat teratas hanya setara ±2 pasien dari 184 data uji. Skenario 10 dipilih karena memberikan **recall klinis tertinggi (93,14%)** untuk menekan *False Negative* (pasien sakit yang terlewat), menerapkan **threshold cost-sensitive (0,49)** yang sesuai triase medis, dan menjawab *future work* artikel acuan dengan 4 paradigma model + `High_Risk_Combo`.
3. **"Bagaimana memastikan tidak ada data leakage?"**
   Train-test split 80:20 dilakukan paling awal sebelum transformasi statistik apa pun (`X_test` dikunci). Semua imputasi, scaling, encoding, dan resampling (`SMOTE`/`ADASYN`) dibungkus di dalam `Pipeline` / `ImbPipeline` sehingga saat CV hanya belajar dari fold latih. Threshold 0,49 juga dicari dari prediksi *Out-of-Fold* (OOF) data latih, bukan dari *test set*.
4. **"Kenapa nilai kolesterol 0 tidak dihapus saja?"**
   Sebanyak 18,7% pasien memiliki `Cholesterol == 0` dan 88,4% di antaranya sakit. Menghapusnya menghilangkan 172 baris dan sinyal klinis kuat; kami merekamnya ke fitur `Chol_missing` sebelum mengubah `0` menjadi `NaN`.
