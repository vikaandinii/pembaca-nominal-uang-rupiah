# Menjalankan Model dan API

## Menjalankan Model

Notebook training MobileNetV2 untuk klasifikasi uang kertas ada di:

```text
notebooks/mobilenetv2-training.ipynb
```

Buka notebook tersebut dengan Jupyter Notebook/Lab atau Google Colab, lalu jalankan cell secara berurutan. Dataset uang kertas tersedia di `dataset_uang/`, dengan folder berdasarkan nominal (`idr_1000`, `idr_2000`, `idr_5000`, `idr_10000`, `idr_20000`, `idr_50000`, dan `idr_100000`).

Foto dataset disimpan menggunakan Git LFS. Jika foto belum muncul setelah clone, pasang dan tarik objek LFS:

```bash
git lfs install
git lfs pull
```

Jika membuka notebook di Google Colab, unggah atau mount repositori beserta folder `dataset_uang/`, lalu pastikan path dataset di notebook mengarah ke folder tersebut.

## Menjalankan API

Pastikan bobot model tersedia di `models/mobilenetv2_rupiah.keras` (uang kertas) dan `models/best_mobilenetv2.pt` (uang koin). Dari direktori repository, instal dependency:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Jalankan API:

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

## Mencoba API dengan Postman

Dokumentasi interaktif tersedia di <http://127.0.0.1:8000/docs>. Untuk mencoba lewat Postman, buat request `POST` ke endpoint berikut:

- `http://127.0.0.1:8000/predict` untuk satu uang kertas.
- `http://127.0.0.1:8000/predict/batch` untuk beberapa uang kertas.
- `http://127.0.0.1:8000/coin` untuk satu uang koin.
- `http://127.0.0.1:8000/coin/batch` untuk beberapa uang koin.

Di tab **Body** → **form-data**, tambahkan key `file` bertipe **File** untuk endpoint satu gambar. Untuk endpoint batch, tambahkan beberapa baris dengan key `files`, semuanya bertipe **File**, lalu pilih gambar yang akan diuji. Klik **Send** untuk melihat hasil prediksi.
