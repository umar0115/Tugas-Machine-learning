# Mini Project Bab 14: Prediksi Penghasilan (Adult Income)

Mini project end-to-end (CRISP-DM): komparasi 4 model, tuning, dan deployment Streamlit.
Dataset: *Adult / Census Income* (UCI, via OpenML). Target: penghasilan tahunan > 50K USD.

## Isi folder
| File | Fungsi |
|---|---|
| `Praktikum_14.ipynb` | Notebook utama: EDA, preprocessing, 4 model + tuning, evaluasi, serialisasi |
| `train_model.py` | Versi skrip dari pelatihan (hasilnya sama dengan notebook) |
| `app.py` | Aplikasi Streamlit (tab Cek Prediksi dan Perbandingan Model) |
| `requirements.txt` | Library yang dibutuhkan |
| `.streamlit/config.toml` | Tema tampilan |

File berikut **dibuat otomatis** saat notebook atau `train_model.py` dijalankan, lalu harus ditaruh di folder ini:
`model_terbaik.pkl`, `feature_info.json`, `metrik.json`.

## Cara membuat file model
**Opsi A (Colab):** upload `Praktikum_14.ipynb`, jalankan *Run all*, lalu pindahkan file yang ter-download ke folder ini.
**Opsi B (Mac):**
```bash
pip install -r requirements.txt
python train_model.py
```

## Menjalankan aplikasi
```bash
pip install -r requirements.txt
streamlit run app.py
```
Buka `http://localhost:8501`.

## Deploy ke Streamlit Community Cloud
1. Pastikan `model_terbaik.pkl`, `feature_info.json`, dan `metrik.json` sudah ada dan ikut di-commit.
2. Di share.streamlit.io pilih repo ini, branch `main`, dan Main file path `mini-projek-bab14/app.py`.
3. Gunakan `requirements.txt` hasil Colab (versi scikit-learn terkunci) agar model bisa dimuat.

> Hanya untuk pembelajaran. Data sensus 1994, tidak untuk keputusan nyata tentang seseorang.
