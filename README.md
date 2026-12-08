---
title: Multilingual Customer Feedback Intelligence
emoji: 💬
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8501
pinned: false
---

# FSB Advanced AI Engineering — Kelompok 1

**Status:** Paket MVP runnable. Metrik ilmiah dan status online hanya dapat dinyatakan setelah menjalankan dataset resmi serta deployment.

## 1. Instalasi Anaconda Prompt (Windows)

```bat
conda create -n fsb-feedback python=3.11 -y
conda activate fsb-feedback
python -m pip install -r requirements.txt
python check_environment.py --profile core
```

### Pilih environment sesuai kebutuhan

Jalankan perintah di environment Conda yang aktif. Profil default adalah `core`;
library yang tidak dipilih tidak menyebabkan pemeriksaan gagal.

| Profil | Instalasi | Pemeriksaan |
| --- | --- | --- |
| Core (baseline, API, dashboard) | `python -m pip install -r requirements.txt` | `python check_environment.py` |
| EDA & notebook | `python -m pip install -r requirements-eda.txt` | `python check_environment.py --profile eda` |
| Transformer (termasuk EDA) | `python -m pip install -r requirements-transformers.txt` | `python check_environment.py --profile transformer` |
| Boosting (termasuk EDA) | `python -m pip install -r requirements-optional.txt` | `python check_environment.py --profile boosting` |

Untuk GPU NVIDIA, instal build PyTorch yang sesuai OS dan CUDA terlebih dahulu
mengikuti [panduan resmi PyTorch](https://pytorch.org/get-started/locally/), lalu
instal requirements Transformer. `CUDA available: False` berarti GPU CUDA tidak
tersedia dalam environment saat itu; CPU tetap dapat lolos preflight.
Instal kedua requirements Transformer dan optional sebelum menjalankan
`python check_environment.py --profile all`.

Untuk notebook VS Code, daftarkan kernel:
```bat
python -m ipykernel install --user --name fsb-feedback --display-name "Python (FSB Feedback)"
```
Pilih kernel tersebut pada notebook. Notebook
`Preflight_Boosting_Libraries.ipynb` menguji XGBoost, LightGBM, dan CatBoost
pada data sintetis, bukan mengukur sentimen NusaX. Hasilnya tidak boleh
dipakai sebagai metrik ilmiah. Versi dependency yang terinstal dapat dicatat
dengan `python -m pip freeze` untuk reproduksibilitas.

## 2. Dataset RESMI NusaX-Senti

```bat
python scripts/download_data.py
```

Sumber: https://github.com/IndoNLP/nusax dan https://huggingface.co/datasets/indonlp/NusaX-senti. Tiga bahasa: `ind`, `eng`, `jav`.

Dataset memiliki split asli `train`, `validation`, `test` dan struktur `id`, `text`, `label`. Jangan menggabungkan atau membuat split acak lintas bahasa: NusaX bersifat paralel. `jav` bukan label spesifik Jawa Timur. Jangan mengklaim akurasi Jawa Timuran tanpa data uji teranotasi secara terpisah.

## 3. Train, validasi, dan evaluasi

```bat
python -m src.train
python -m pytest -q
```

Output:
- `models/sentiment_model.joblib` (artefak training)
- `reports/metrics.json` (hasil test set)
- `reports/test_predictions.csv` (prediksi aktual)
- `reports/label_distribution.csv`

Dua model kandidat (word- dan char-TF-IDF + Logistic Regression) dipilih berdasarkan **validation macro-F1**, kemudian model terpilih dievaluasi pada test sekali. Metrik terdiri dari Accuracy, Macro Precision/Recall/F1 dan confusion matrix per bahasa.

## 4. API dan dashboard lokal

Terminal pertama:
```bat
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Akses `http://127.0.0.1:8000/docs` dan `http://127.0.0.1:8000/health`.

Terminal kedua:
```bat
streamlit run app.py
```

Akses `http://localhost:8501`.

Pengujian API via CMD Windows:
```bat
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"text\":\"Pelayanan sangat baik\",\"language\":\"ind\"}"
```

Dashboard menjalankan model secara langsung supaya deployment publik hanya perlu satu service. REST API lokal adalah komponen terpisah yang dapat dideploy di layanan lain jika dibutuhkan.

## 5. Smoke test tanpa dataset (HANYA untuk pengujian teknis)

```bat
python scripts/make_smoke_data.py
python -m src.train --data-dir data_smoke --out-dir reports_smoke --model-dir models_smoke
```

**PERINGATAN:** data tersebut 100% sintetis. Metrik yang diperoleh bukan hasil eksperimen ilmiah; JANGAN masukkan ke paper. Sebelum training resmi, jalankan `python scripts/download_data.py`, lalu `python -m src.train` kembali. Pastikan `reports/metrics.json` baru berasal dari NusaX resmi.

## 6. Web online — Hugging Face Spaces (Docker)

1. Buat akun Hugging Face, lalu `New Space` dengan nama `fsb-feedback-kelompok1`, SDK **Docker**, visibility **Public**.
2. Jalankan training pada dataset resmi di komputer lokal hingga berkas `models/sentiment_model.joblib` dan `reports/metrics.json` terbentuk.
3. Upload kode aplikasi, `requirements.txt`, `Dockerfile`, `README.md`, seluruh folder `src`, `models`, dan `reports` ke repository Space. Jangan upload komentar pelanggan nyata, token, atau berkas CSV mentah.
4. Periksa build logs, lalu uji URL `https://huggingface.co/spaces/USERNAME/fsb-feedback-kelompok1`.
5. Verifikasi prediksi tiga bahasa, unggah CSV, unduh CSV, dan tab Evaluasi. Jika ingin API terpisah, host `src.api:app` di service Python/container terpisah.

**Catatan:** Paket ini belum di-deploy; tidak ada klaim URL aktif. Dockerfile mengasumsikan model sudah dilatih dan disertakan. Biaya dan kuota hosting dapat berubah. Periksa ToS/privasi sebelum dipakai publik.

## 7. Contoh input CSV

```csv
text,language
Pelayanan cepat dan ramah,ind
The product is excellent,eng
Pelayanane apik tenan,jav
```

## 8. Rencana Jawa Timuran

Buat dataset eksternal tambahan (mis. 90–150 komentar asli yang disetujui untuk penggunaan riset) dengan pedoman anotasi tiga kelas, dua anotator, adjudikasi, dan perhitungan Cohen's kappa. Jangan memakai data ini untuk tuning setelah dipakai sebagai uji final. Laporkan nilai secara terpisah sebagai uji robustness dialek Jawa Timuran, bukan sebagai NusaX `jav`.

## 9. Keamanan

Aplikasi publik demonstrasi: batasi unggahan hingga 1.000 baris; hindari PII. Pembatasan ukuran berkas juga perlu dikonfigurasi pada host. Belum ada autentikasi pengguna, rate limiting, observability, atau audit keamanan produksi. `joblib` hanya boleh memuat model dari sumber tepercaya.

## 10. Pembagian PIC

1. Koordinator / paper dan literatur.
2. Dataset / EDA dan evaluasi Jawa Timuran.
3. Model / validasi dan metrics.
4. API / unit tests dan hosting.
5. Dashboard / UX, QA, presentasi.
