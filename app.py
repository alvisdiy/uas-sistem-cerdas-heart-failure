"""Deployment Streamlit — Sistem Peringatan Dini Penyakit Jantung.

UAS Sistem Cerdas. Model Final: Skenario 10 (4-Paradigm Ensemble:
LightGBM + XGBoost + ExtraTrees + Calibrated MLP, fitur klinis v3,
threshold cost-sensitive 0,49).
Jalankan lokal:  streamlit run app.py
"""
import lightgbm  # noqa: F401 - impor sebelum xgboost untuk stabilitas OpenMP Windows
import xgboost  # noqa: F401
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="CardioGuard AI — Prediksi Risiko Penyakit Jantung",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARTEFAK_PATH = "heart_disease_4paradigm_champion_9130.joblib"

CUSTOM_CSS = """
<style>
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 58%, #0284c7 100%);
    padding: 1.5rem 1.8rem;
    border-radius: 16px;
    color: #ffffff;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 25px -10px rgba(2, 132, 199, 0.45);
}
.hero-banner h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #ffffff;
}
.hero-banner p {
    margin: 0 0 0.85rem 0;
    font-size: 0.95rem;
    color: #e0f2fe;
}
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.badge-pill {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.28);
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    color: #ffffff;
}
.section-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    margin-bottom: 0.9rem;
}
.section-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 0.5rem;
    border-bottom: 2px solid #bae6fd;
    padding-bottom: 0.3rem;
}
.result-card-risk {
    background: #fef2f2;
    border: 1px solid #fecaca;
    border-left: 6px solid #dc2626;
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    color: #7f1d1d;
}
.result-card-safe {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-left: 6px solid #16a34a;
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    color: #14532d;
}
.result-title {
    font-size: 1.15rem;
    font-weight: 800;
    margin-bottom: 0.35rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def muat_artefak():
    return joblib.load(ARTEFAK_PATH)


artefak = muat_artefak()
threshold = float(artefak.get("threshold", 0.49))


def prediksi_detail(df_input):
    w = artefak["weights"]
    p_lgbm = float(artefak["lgbm"].predict_proba(df_input)[0, 1])
    p_xgb = float(artefak["xgb"].predict_proba(df_input)[0, 1])
    p_et = float(artefak["et"].predict_proba(df_input)[0, 1])
    p_mlp = float(artefak["mlp"].predict_proba(df_input)[0, 1])
    p_ens = w[0] * p_lgbm + w[1] * p_xgb + w[2] * p_et + w[3] * p_mlp
    return {
        "ensemble": p_ens,
        "LightGBM (Leaf-wise)": p_lgbm,
        "XGBoost (Depth-wise)": p_xgb,
        "ExtraTrees (Bagging)": p_et,
        "Calibrated MLP (Neural Net)": p_mlp,
    }


PRESETS = {
    "Risiko Tinggi (Contoh Klinis)": {
        "age": 54, "sex": "M", "chest": "ASY", "resting_bp": 140,
        "cholesterol": 0, "fasting_bs": 0, "ecg": "Normal", "max_hr": 118,
        "angina": "Y", "oldpeak": 1.8, "slope": "Flat",
    },
    "Risiko Rendah (Contoh Normal)": {
        "age": 38, "sex": "F", "chest": "ATA", "resting_bp": 120,
        "cholesterol": 210, "fasting_bs": 0, "ecg": "Normal", "max_hr": 170,
        "angina": "N", "oldpeak": 0.0, "slope": "Up",
    },
    "Risiko Tinggi (Komplikasi)": {
        "age": 62, "sex": "M", "chest": "NAP", "resting_bp": 150,
        "cholesterol": 245, "fasting_bs": 1, "ecg": "ST", "max_hr": 130,
        "angina": "Y", "oldpeak": 2.2, "slope": "Down",
    },
}

if "preset_data" not in st.session_state:
    st.session_state["preset_data"] = PRESETS["Risiko Tinggi (Contoh Klinis)"]

with st.sidebar:
    st.header("🫀 Ringkasan Model")
    st.markdown("**Model Final:** Skenario 10")
    st.markdown("**Arsitektur:** 4-Paradigm Ensemble (LGBM + XGB + ExtraTrees + Calibrated MLP)")
    st.markdown("**Threshold Klinis:** `0,49` (Cost-Sensitive)")
    st.divider()
    st.metric("Test Accuracy", "91,30%", "+2,00% vs Jurnal")
    st.metric("Test Recall", "93,14%", "+2,14% vs Jurnal")
    st.metric("Test F1-Score", "0,9223", "+1,73% vs Jurnal")
    st.divider()
    st.caption(
        "Dataset: Heart Failure Prediction (Kaggle, 918 pasien). "
        "Split: Stratified 80:20 (`random_state=42`)."
    )

st.markdown(
    """
    <div class="hero-banner">
        <h1>🫀 CardioGuard AI — Sistem Peringatan Dini Penyakit Jantung</h1>
        <p>Clinical Decision Support System berbasis <b>Skenario 10 (4-Paradigm Ensemble)</b> · UAS Sistem Cerdas</p>
        <div class="badge-row">
            <span class="badge-pill">LightGBM + XGBoost + ExtraTrees + Calibrated MLP</span>
            <span class="badge-pill">Test Accuracy: 91,30%</span>
            <span class="badge-pill">Recall: 93,14%</span>
            <span class="badge-pill">F1-Score: 0,9223</span>
            <span class="badge-pill">Threshold: 0,49</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_pred, tab_s10, tab_eval = st.tabs([
    "🩺 Prediksi Pasien",
    "🧠 Penjelasan Skenario 10",
    "📊 Perbandingan & Imbalance",
])

with tab_pred:
    st.markdown("### ⚡ Simulasi Cepat (Klik Contoh Profil Pasien)")
    st.caption("Pilih baris pada tabel contoh di bawah untuk mengisi form otomatis & langsung melihat hasil prediksi:")

    df_examples = pd.DataFrame([
        {
            "Skenario": "Contoh 1 — Risiko Tinggi",
            "Age": 54, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 140,
            "Cholesterol": 0, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 118,
            "ExerciseAngina": "Y", "Oldpeak": 1.8, "ST_Slope": "Flat",
        },
        {
            "Skenario": "Contoh 2 — Normal",
            "Age": 38, "Sex": "F", "ChestPainType": "ATA", "RestingBP": 120,
            "Cholesterol": 210, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 170,
            "ExerciseAngina": "N", "Oldpeak": 0.0, "ST_Slope": "Up",
        },
        {
            "Skenario": "Contoh 3 — Risiko Tinggi (Komplikasi)",
            "Age": 62, "Sex": "M", "ChestPainType": "NAP", "RestingBP": 150,
            "Cholesterol": 245, "FastingBS": 1, "RestingECG": "ST", "MaxHR": 130,
            "ExerciseAngina": "Y", "Oldpeak": 2.2, "ST_Slope": "Down",
        },
    ])

    sel = st.dataframe(
        df_examples,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="simulasi_cepat_tbl",
    )
    selected_rows = sel.selection.rows if sel and hasattr(sel, "selection") else []
    if selected_rows:
        row = df_examples.iloc[selected_rows[0]]
        new_preset = {
            "age": int(row["Age"]),
            "sex": str(row["Sex"]),
            "chest": str(row["ChestPainType"]),
            "resting_bp": int(row["RestingBP"]),
            "cholesterol": int(row["Cholesterol"]),
            "fasting_bs": int(row["FastingBS"]),
            "ecg": str(row["RestingECG"]),
            "max_hr": int(row["MaxHR"]),
            "angina": str(row["ExerciseAngina"]),
            "oldpeak": float(row["Oldpeak"]),
            "slope": str(row["ST_Slope"]),
        }
        if st.session_state.get("last_selected_row") != selected_rows[0]:
            st.session_state["last_selected_row"] = selected_rows[0]
            st.session_state["preset_data"] = new_preset
            st.session_state.pop("last_pred", None)

    d_init = st.session_state["preset_data"]
    kol_kiri, kol_kanan = st.columns([1.25, 1], gap="large")

    with kol_kiri:
        st.markdown('<div class="section-card"><div class="section-title">A. Demografi & Keluhan Utama</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Usia (Age, tahun)", 1, 120, int(d_init["age"]))
        with c2:
            sex = st.selectbox(
                "Jenis Kelamin (Sex)", ["M", "F"],
                index=["M", "F"].index(d_init["sex"]),
                format_func=lambda v: "Laki-laki (M)" if v == "M" else "Perempuan (F)",
            )
        chest_opts = ["ASY", "NAP", "ATA", "TA"]
        chest = st.selectbox(
            "Tipe Nyeri Dada (ChestPainType)", chest_opts,
            index=chest_opts.index(d_init["chest"]),
            format_func=lambda v: {
                "ASY": "ASY — Asimtomatik (tanpa gejala)",
                "NAP": "NAP — Nyeri non-angina",
                "ATA": "ATA — Angina atipikal",
                "TA": "TA — Angina tipikal",
            }[v],
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card"><div class="section-title">B. Pemeriksaan Fisik & Laboratorium</div>', unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            resting_bp = st.number_input("Tekanan Darah Istirahat (RestingBP, mm Hg)", 0, 250, int(d_init["resting_bp"]))
        with c4:
            cholesterol = st.number_input(
                "Kolesterol Serum (mg/dL, 0 = tidak terukur)", 0, 700, int(d_init["cholesterol"])
            )
        fasting_bs = st.selectbox(
            "Gula Darah Puasa > 120 mg/dL (FastingBS)", [0, 1],
            index=[0, 1].index(int(d_init["fasting_bs"])),
            format_func=lambda v: "Ya (1)" if v else "Tidak (0)",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card"><div class="section-title">C. EKG & Tes Latihan</div>', unsafe_allow_html=True)
        c5, c6 = st.columns(2)
        ecg_opts = ["Normal", "ST", "LVH"]
        slope_opts = ["Flat", "Up", "Down"]
        with c5:
            ecg = st.selectbox("Hasil EKG Istirahat (RestingECG)", ecg_opts, index=ecg_opts.index(d_init["ecg"]))
            max_hr = st.number_input("Detak Jantung Maksimum (MaxHR)", 40, 220, int(d_init["max_hr"]))
        with c6:
            slope = st.selectbox("Kemiringan Segmen ST (ST_Slope)", slope_opts, index=slope_opts.index(d_init["slope"]))
            oldpeak = st.number_input("Oldpeak (depresi segmen ST)", -3.0, 7.0, float(d_init["oldpeak"]), step=0.1)
        angina = st.selectbox(
            "Angina Saat Olahraga (ExerciseAngina)", ["N", "Y"],
            index=["N", "Y"].index(d_init["angina"]),
            format_func=lambda v: "Ya (Y)" if v == "Y" else "Tidak (N)",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        jalankan = st.button("🔍 Analisis Risiko Penyakit Jantung", type="primary", use_container_width=True)

    with kol_kanan:
        st.subheader("Hasil Skrining & Triase")
        pasien = pd.DataFrame([{
            "Age": age, "Sex": sex, "ChestPainType": chest,
            "RestingBP": resting_bp, "Cholesterol": cholesterol,
            "FastingBS": fasting_bs, "RestingECG": ecg, "MaxHR": max_hr,
            "ExerciseAngina": angina, "Oldpeak": oldpeak, "ST_Slope": slope,
        }])

        if jalankan or "last_pred" not in st.session_state:
            st.session_state["last_pred"] = prediksi_detail(pasien)
        hasil = st.session_state["last_pred"]
        prob = hasil["ensemble"]

        st.progress(min(max(prob, 0.0), 1.0), text=f"Probabilitas Ensemble Skenario 10: {prob:.1%}")

        if prob >= threshold:
            st.markdown(
                f"""
                <div class="result-card-risk">
                    <div class="result-title">⚠️ BERISIKO PENYAKIT JANTUNG (Kelas 1)</div>
                    <p>Probabilitas risiko <b>{prob:.1%}</b> (≥ ambang cost-sensitive <b>{threshold:.2f}</b>).</p>
                    <ul>
                        <li><b>Prioritas Triase:</b> Segera lakukan pemeriksaan EKG 12-lead &amp; ekokardiografi.</li>
                        <li><b>Rujukan Spesialis:</b> Jadwalkan konsultasi dokter spesialis jantung (kardiolog).</li>
                        <li><b>Evaluasi Klinis:</b> Pantau tekanan darah, profil lipid, dan keluhan nyeri dada saat aktivitas.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.error(f"Status: **BERISIKO** ({prob:.1%} ≥ {threshold:.2f}) — Rujuk pemeriksaan kardiologi lanjutan.")
        else:
            st.markdown(
                f"""
                <div class="result-card-safe">
                    <div class="result-title">✅ RISIKO RENDAH / NORMAL (Kelas 0)</div>
                    <p>Probabilitas risiko <b>{prob:.1%}</b> (&lt; ambang cost-sensitive <b>{threshold:.2f}</b>).</p>
                    <ul>
                        <li><b>Preventif:</b> Pertahankan pola makan rendah lemak jenuh dan aktivitas aerobik rutin.</li>
                        <li><b>Monitoring:</b> Periksa tekanan darah &amp; kolesterol berkala setiap 6–12 bulan.</li>
                        <li><b>Edukasi Gejala:</b> Segera periksa bila muncul nyeri dada atau sesak napas.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.success(f"Status: **RISIKO RENDAH** ({prob:.1%} < {threshold:.2f}) — Tetap jaga pola hidup sehat.")

        st.markdown("#### Kontribusi Probabilitas 4 Paradigma")
        df_komp = pd.DataFrame([
            {"Model Paradigma": k, "Probabilitas Sakit": f"{v:.1%}", "Bobot": "25%"}
            for k, v in hasil.items() if k != "ensemble"
        ])
        st.dataframe(df_komp, use_container_width=True, hide_index=True)

        if cholesterol == 0:
            st.warning("Indikator `Chol_missing = 1` aktif karena Kolesterol = 0 (missing terselubung).")

with tab_s10:
    st.subheader("Arsitektur & Cara Kerja Model Final: Skenario 10")
    st.markdown(
        """
        **Skenario 10 (4-Paradigm Ensemble + Fitur Klinis v3 + Cost-Sensitive Threshold 0,49)** adalah model final pilihan
        yang dikembangkan dari revisi notebook UTS untuk menjawab *future work* artikel acuan *Almutairi & Dardouri (2025)*.

        #### 1. Mengapa Menggabungkan 4 Paradigma Berbeda?
        Keempat model memiliki cara belajar yang berbeda sehingga kesalahan prediksinya tidak saling berkorelasi penuh (*soft voting* dengan bobot seimbang `0,25` masing-masing):
        - **LightGBM (`leaf-wise` boosting):** tumbuh berdasarkan daun dengan penurunan loss terbesar; sangat baik menangkap interaksi non-linier tajam.
        - **XGBoost (`depth-wise` boosting):** tumbuh seimbang per level kedalaman dengan regularisasi L1/L2 (`reg_alpha=1.0`, `reg_lambda=2.0`), stabil terhadap overfitting.
        - **ExtraTrees (`randomized bagging`):** membangun 400 pohon dengan pemisahan acak untuk menekan varians pada dataset berukuran sedang (918 baris).
        - **Calibrated MLP (`neural network`):** jaringan saraf tiruan `(64, 32)` dengan `RobustScaler` dan kalibrasi *sigmoid* (`CalibratedClassifierCV`) untuk menangkap pola kontinu yang halus.

        #### 2. Feature Engineering Klinis v3 (Deterministik Per Baris, Anti-Leakage)
        - **`Chol_missing`:** merekam kondisi `Cholesterol == 0` sebelum diubah menjadi `NaN`. Pada dataset ini, **18,7% pasien** memiliki kolesterol `0` dan kelompok ini **88,4% terdiagnosis sakit** — sehingga menghapusnya akan menghilangkan sinyal klinis penting.
        - **`High_Risk_Combo`:** skor komposit risiko klinis (penjumlahan faktor `ST_Slope != Up`, `ChestPainType == ASY`, `ExerciseAngina == Y`, `Oldpeak > 1.0`, `Chol_missing == 1`).
        - **Fitur interaksi fisiologis lainnya:** `ST_Slope_ord`, `Asymptomatic_Pain`, `MaxHR_Age_Ratio`, `HR_Reserve`, `Oldpeak_x_Flat`, `Oldpeak_per_HR`, `Flat_and_Angina`, `Age_x_Oldpeak`, `Male_ASY`, `Age_per_MaxHR`, `BP_x_Age`.

        #### 3. Cost-Sensitive Threshold `0,49` & Kejujuran Metodologi
        - Threshold `0,49` dicari dari probabilitas *Out-of-Fold* (OOF) data latih dengan menghukum **False Negative (1,5×)** lebih berat daripada **False Positive (1,0×)** karena pasien sakit yang dipulangkan sebagai sehat jauh lebih berisiko.
        - **Catatan kejujuran:** CV F1 Skenario 10 (**0,8870**) bukan yang tertinggi di antara seluruh skenario, dan selisih skor *test*-nya setara **±2 pasien dari 184** sampel uji. Skenario 10 tetap dipilih karena memberikan **recall klinis tertinggi (93,14%)**, memakai **threshold cost-sensitive (0,49)**, dan **menjawab *future work* artikel** — bukan semata mengejar *test accuracy* tertinggi (`91,30%`).
        """
    )

with tab_eval:
    st.subheader("Perbandingan Model & Studi Imbalance Terkontrol")
    df_perbandingan = pd.DataFrame([
        ["Artikel Almutairi & Dardouri (2025)", "-", "89,30%", "0,9000", "0,9100", "0,9050"],
        ["Notebook 2 — Baseline Reproduksi (Hybrid XGB+SVM)", "0,8847", "89,13%", "0,8942", "0,9118", "0,9029"],
        ["Notebook 2 — 4-Paradigma (Tanpa Penanganan)", "0,8881", "89,67%", "0,8952", "0,9216", "0,9082"],
        ["Notebook 2 — 4-Paradigma + SMOTE", "0,8845", "89,67%", "0,8952", "0,9216", "0,9082"],
        ["Notebook 2 — 4-Paradigma + Class Weighting", "0,8850", "89,67%", "0,8952", "0,9216", "0,9082"],
        ["Notebook 2 — 4-Paradigma + ADASYN", "0,8873", "89,67%", "0,8952", "0,9216", "0,9082"],
        ["Model Final Pilihan — Notebook 1 Skenario 10 (Th 0,49)", "0,8870", "91,30%", "0,9135", "0,9314", "0,9223"],
    ], columns=["Model / Skenario", "CV F1", "Test Acc", "Precision", "Recall", "Test F1"])
    st.dataframe(df_perbandingan, use_container_width=True, hide_index=True)

    st.markdown(
        """
        - **Mengapa SMOTE, Class Weighting, dan ADASYN tidak dipakai di model final?**
          Studi terkontrol di Notebook 2 (Repeated Stratified CV 5×3 di data latih) membuktikan ketiganya **menurunkan CV F1** dibanding tanpa penanganan, karena imbalance dataset ini tergolong ringan (**55,3% Sakit : 44,7% Normal**, rasio **1,24 : 1**) dan fitur antar-kelas saling tumpang-tindih. Sampel sintetis interpolasi SMOTE/ADASYN justru mengaburkan batas keputusan. Penanganan yang tepat adalah **Stratified CV + metrik F1/Recall**.
        - **Kenaikan akurasi ≥ 1% tercapai:** dari baseline reproduksi (`88,59%`–`89,13%`) → **Skenario 10 (`91,30%`)**, meningkat lebih dari **2 poin persentase** sekaligus melampaui benchmark artikel (`89,30%`).
        """
    )

st.divider()
st.info(
    "**Penjelasan Nilai Kolesterol 0 (`Chol_missing`):** Pada dataset Heart Failure Prediction, "
    "nilai kolesterol `0` bukan nilai fisiologis melainkan *missing value* terselubung (18,7% pasien). "
    "Kelompok dengan kolesterol `0` memiliki proporsi penyakit jantung 88,4%, sehingga pipeline "
    "mengubah `0` menjadi `NaN` sekaligus membuat fitur indikator `Chol_missing` sebelum imputasi."
)
st.caption(
    "**Disclaimer Skrining:** Aplikasi ini adalah alat bantu skrining akademik untuk UAS Sistem Cerdas, "
    "bukan pengganti diagnosis medis oleh dokter."
)
