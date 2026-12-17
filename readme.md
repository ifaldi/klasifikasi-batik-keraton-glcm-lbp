# Klasifikasi Motif Batik Keraton Berbasis Ekstraksi Fitur Tekstur GLCM dan LBP Menggunakan Algoritma Support Vector Machine dan Random Forest

Proyek akhir mata kuliah **Pengolahan Citra Digital (PCD-B)** untuk mengklasifikasikan 4 motif Batik Keraton (*Kawung, Mega Mendung, Parang, Truntum*) menggunakan ekstraksi fitur tekstur **Gray-Level Co-occurrence Matrix (GLCM)** dan **Local Binary Pattern (LBP)** dengan algoritma **Support Vector Machine (SVM)** dan **Random Forest**.

## Dataset

- **Nama:** Dataset Batik Keraton
- **Tautan:** https://www.kaggle.com/datasets/stefaron/dataset-batik-keraton
- **Jumlah Citra Valid:** 1.835 citra (pembagian 80% latih: 1.468 | 20% uji: 367)
  - `Kawung`: 506 citra
  - `Mega_Mendung`: 475 citra
  - `Parang`: 459 citra
  - `Truntum`: 395 citra

## Metodologi & Rujukan Jurnal

1. **Andono, P. N., & Rachmawanto, E. H. (2021)** — *Evaluasi Ekstraksi Fitur GLCM dan LBP Menggunakan Multikernel SVM untuk Klasifikasi Batik*, *Jurnal RESTI*, Vol. 5 No. 1, pp. 1–9 (pembagian data 80:20 dan penggabungan fitur GLCM + LBP).
2. **Priyambodo, A., Isnanto, R., & Sanjaya, R. (2026)** — *Handcrafted Feature Ablation for Batik Nitik Classification Under Provenance-Aware Evaluation*, *Journal of Information Systems and Informatics (JISI)*, Vol. 8 No. 3, pp. 3677–3700 (pra-pemrosesan *grayscale* `64×64`, GLCM 32-level 4 arah × 6 properti = 24 fitur, LBP `P=8, R=1, method='uniform'` = 10 bin, `Pipeline` `StandardScaler`, SVM RBF `C=10, gamma='scale'`, Random Forest `n_estimators=300`).

## Struktur File

```text
batik_streamlit/
├── Klasifikasi_Batik_Keraton_GLCM_LBP.ipynb   # Notebook pelatihan & evaluasi (Google Colab)
├── app.py                                      # Aplikasi web demo (Streamlit)
├── model_batik.pkl                             # Model terlatih (scikit-learn 1.6.1)
├── requirements.txt                            # Daftar dependensi Python
└── README.md                                   # Dokumentasi & panduan penggunaan
```

## Ringkasan Hasil Evaluasi

| Skenario Fitur | Model | 5-Fold CV Acc | CV F1 | Test Acc | Test F1 | Train (s) | Test (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GLCM only | SVM (RBF) | 0.6451 ± 0.0240 | 0.6467 | 0.6431 | 0.6414 | 0.6170 | 0.0282 |
| LBP only | SVM (RBF) | 0.6655 ± 0.0271 | 0.6642 | 0.6866 | 0.6829 | 0.4731 | 0.0226 |
| **GLCM + LBP** | **SVM (RBF)** | **0.7153 ± 0.0316** | **0.7149** | **0.7847** | **0.7837** | **0.5183** | **0.0243** |
| GLCM only | Random Forest | 0.6301 ± 0.0223 | 0.6303 | 0.6294 | 0.6240 | 2.5205 | 0.0370 |
| LBP only | Random Forest | 0.6894 ± 0.0086 | 0.6878 | 0.6948 | 0.6924 | 2.4919 | 0.0511 |
| GLCM + LBP | Random Forest | 0.6934 ± 0.0305 | 0.6921 | 0.7248 | 0.7224 | 2.7381 | 0.0571 |

Model terbaik diperoleh pada kombinasi **GLCM + LBP + SVM (RBF)** dengan akurasi data uji **78,47%** dan *weighted F1-score* **78,37%**.

## Cara Menjalankan

### 1. Pelatihan & Evaluasi Model (Google Colab)
1. Unggah folder `Dataset_Batik_Keraton` ke Google Drive (berisi subfolder `Kawung`, `Mega_Mendung`, `Parang`, dan `Truntum`).
2. Buka `Klasifikasi_Batik_Keraton_GLCM_LBP.ipynb` di [Google Colab](https://www.google.com/search?q=https%3A%2F%2Fcolab.research.google.com%2F).
3. Sesuaikan variabel `DATA_DIR` pada **Sel 1** dengan lokasi folder dataset di Google Drive.
4. Jalankan seluruh sel secara berurutan dari **Sel 1** hingga **Sel 5C**.
5. Unduh file `model_batik.pkl` yang dihasilkan pada **Sel 5C** ke folder proyek lokal.

### 2. Aplikasi Web Demo (Streamlit Lokal)
1. Pastikan **Python 3.10/3.11** sudah terinstal di komputer.
2. Letakkan `app.py`, `requirements.txt`, dan `model_batik.pkl` dalam satu folder yang sama.
3. Buka terminal (atau Terminal di VS Code) di dalam folder tersebut, lalu instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
   *(Versi `scikit-learn` dikunci ke `1.6.1` agar kompatibel dengan `model_batik.pkl` hasil ekspor Colab.)*
4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
5. Browser akan otomatis membuka halaman aplikasi di `http://localhost:8501`. Unggah citra batik (`.jpg`, `.jpeg`, `.png`, atau `.webp`) untuk melihat hasil prediksi motif beserta grafik probabilitasnya.
