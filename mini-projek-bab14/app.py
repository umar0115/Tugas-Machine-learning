# app.py - Aplikasi Deployment Mini Project Bab 14 (Prediksi Penghasilan / Adult Income)
# Jalankan dengan: streamlit run app.py
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Folder tempat app.py berada (supaya path file benar di Streamlit Cloud)
BASE_DIR = Path(__file__).parent

st.set_page_config(page_title="Prediksi Penghasilan", page_icon="💼", layout="centered")

LABEL = {
    "age": "Usia (tahun)",
    "workclass": "Jenis pekerjaan (workclass)",
    "education-num": "Tingkat pendidikan (1-16)",
    "marital-status": "Status pernikahan",
    "occupation": "Bidang pekerjaan (occupation)",
    "capital-gain": "Capital gain (USD)",
    "capital-loss": "Capital loss (USD)",
    "hours-per-week": "Jam kerja per minggu",
}


@st.cache_resource
def muat_model():
    return joblib.load(BASE_DIR / "model_terbaik.pkl")


@st.cache_data
def muat_json(nama_file):
    with open(BASE_DIR / nama_file, encoding="utf-8") as f:
        return json.load(f)


try:
    model = muat_model()
    info = muat_json("feature_info.json")
    metrik = muat_json("metrik.json")
except FileNotFoundError as e:
    st.error(f"File tidak ditemukan: {e.filename}. Pastikan model_terbaik.pkl, "
             f"feature_info.json, dan metrik.json ada di folder {BASE_DIR}.")
    st.stop()

st.title("Prediksi Penghasilan Tahunan > 50K USD")
st.caption(f"Model terbaik: {metrik['terbaik']} | Mini Project Machine Learning Bab 14")

tab_prediksi, tab_model = st.tabs(["Cek Prediksi", "Perbandingan Model"])

# ---------------- Tab 1: Prediksi ----------------
with tab_prediksi:
    st.write("Masukkan profil seseorang (data sensus Amerika Serikat 1994 / UCI Adult).")
    nilai = {}
    for nama in info["fitur"]:
        label = LABEL.get(nama, nama)
        if nama in info["kategori"]:
            nilai[nama] = st.selectbox(label, info["kategori"][nama])
        else:
            r = info["rentang"][nama]
            nilai[nama] = st.number_input(label, min_value=int(r["min"]),
                                          max_value=int(r["max"]),
                                          value=int(r["median"]), step=1)

    if st.button("Prediksi", type="primary"):
        data_baru = pd.DataFrame([nilai], columns=info["fitur"])
        prediksi = model.predict(data_baru)[0]
        probabilitas = model.predict_proba(data_baru)[0][1]
        st.progress(float(probabilitas), text=f"Probabilitas penghasilan > 50K: {probabilitas:.1%}")
        if prediksi == 1:
            st.success("Diprediksi berpenghasilan > 50K USD")
        else:
            st.info("Diprediksi berpenghasilan <= 50K USD")
        st.caption("Hanya untuk pembelajaran. Data tahun 1994 dan tidak boleh dipakai "
                   "untuk keputusan nyata tentang seseorang.")

# ---------------- Tab 2: Perbandingan model ----------------
with tab_model:
    st.subheader("Hasil evaluasi model")
    tabel = pd.DataFrame(metrik["metrik"]).T
    kolom = ["f1_cv", "f1", "recall", "precision", "akurasi", "roc_auc", "pr_auc",
             "interpretability", "skor_gabungan"]
    tabel = tabel[kolom].astype(float).round(3)
    tabel.columns = ["F1 (CV)", "F1 (Test)", "Recall", "Precision", "Akurasi", "ROC-AUC",
                     "PR-AUC", "Interpretability (1-5)", "Skor Gabungan"]
    st.dataframe(tabel.sort_values("Skor Gabungan", ascending=False), width="stretch")
    st.success(f"Model terpilih: **{metrik['terbaik']}** "
               f"(skor gabungan tertinggi dari {metrik['n_data']:,} data).")

    st.bar_chart(tabel[["F1 (CV)", "F1 (Test)", "Recall", "Precision"]], stack=False)

    with st.expander("Cara membaca metrik"):
        st.markdown(
            "- **F1**: keseimbangan precision dan recall untuk kelas > 50K (metrik utama).\n"
            "- **Recall**: dari semua orang berpenghasilan > 50K, berapa yang berhasil terdeteksi.\n"
            "- **Precision**: dari semua yang diprediksi > 50K, berapa yang benar.\n"
            "- **Akurasi** kurang bisa diandalkan di sini karena kelas > 50K adalah minoritas.\n"
            "- **Skor gabungan** = 0,7 x F1 (CV) + 0,3 x interpretability / 5."
        )
    with st.expander("Parameter terbaik hasil tuning"):
        for nama, m in metrik["metrik"].items():
            st.write(f"**{nama}**: `{m['param']}`")
