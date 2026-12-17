# Forecasting Penjualan Harian Pisang Keju Kaisar

Pipeline Python end-to-end untuk preprocessing data penjualan, feature engineering deret waktu, pelatihan dan perbandingan model regresi dengan scikit-learn, serta prediksi penjualan harian 7 hari ke depan secara rekursif.

> **Catatan data:** seluruh angka berasal dari **data contoh (sintetis)** tim A26-CS243, bukan data penjualan aktual UMKM. Hasil prediksi hanya untuk demonstrasi dan validasi prototipe.

---

## Permasalahan yang Ingin Diselesaikan

Pisang Keju Kaisar adalah UMKM olahan pisang goreng di Surabaya yang dijalankan pemilik bersama istri, dengan pembeli utama mahasiswa. Sampai saat ini penjualan dicatat manual di buku dan baru dijumlahkan setelah gerai tutup sekitar pukul 22.00, sehingga pembukuan sering berlangsung hingga pukul 00.00–01.00 dan pernah sampai pukul 02.00 ketika harus mencari selisih hitungan. Dampaknya, waktu istirahat pemilik berkurang dan waktu untuk membuat konten promosi menjadi terbatas.

Selain masalah pencatatan, pemilik belum memiliki gambaran terukur mengenai penjualan ke depan. Perencanaan stok bahan, jumlah persiapan, dan promosi masih mengandalkan perkiraan atau ingatan, padahal penjualan dipengaruhi pola hari dalam minggu, hari hujan, dan libur kuliah. Tanpa perkiraan yang konsisten, risiko bahan berlebih (terbuang) atau bahan kurang (kehilangan penjualan) sulit ditekan.

Repository ini berfokus pada bagian **perkiraan penjualan harian**, yaitu menjawab permasalahan berikut:

1. **Belum ada data penjualan digital yang siap dipakai** — pencatatan manual di buku membuat riwayat penjualan tidak terstruktur dan sulit diolah. Pipeline ini menyediakan proses pembersihan data, agregasi harian, dan feature engineering yang reproducible.
2. **Pemilik tidak punya perkiraan penjualan harian yang terukur** — dibutuhkan estimasi total penjualan **7 hari ke depan** agar persiapan bahan, tenaga, dan promosi dapat direncanakan lebih awal.
3. **Pola penjualan dipengaruhi faktor luar** — hari hujan dan libur kuliah menurunkan penjualan, sedangkan hari tutup membuat penjualan nol. Model perlu memperhitungkan faktor-faktor ini agar estimasi lebih masuk akal.
4. **Perlu dasar pemilihan model yang dapat dipertanggungjawabkan** — beberapa model regresi dibandingkan pada data latih/uji dan metrik yang sama (MAE, RMSE, MAPE), lalu model terbaik disajikan lewat REST API agar dapat dipakai back-end dan front-end.
5. **Hasil perkiraan harus mudah dipakai dan aman** — API mengembalikan estimasi 7 hari beserta label **“Estimasi”** dan **“Data contoh”**, serta menolak input tidak lengkap dengan pesan galat yang jelas, bukan membuat aplikasi gagal.

Karena data penjualan nyata belum tersedia, seluruh proses memakai **data contoh (sintetis)** tim A26-CS243. Tujuan akhirnya adalah prototipe untuk demonstrasi dan validasi bersama pemilik UMKM, bukan alat operasional langsung.

---

## 1. Dataset yang Diinspeksi

### `transaksi_bersih.csv`

- **17.140 baris**, **11 kolom**, 1 baris = 1 item/penjualan.
- Periode: 1 November 2025 – 31 Oktober 2026.
- 355 tanggal memiliki transaksi; 10 tanggal lainnya merupakan hari tutup/hilang.

| Kolom | Tipe saat dibaca | Nilai kosong | Catatan |
|---|---|---:|---|
| `id_transaksi` | teks | 0 | ID unik |
| `tanggal` | teks | 0 | Format `YYYY-MM-DD` |
| `jam` | teks | 433 | Tidak dipakai untuk agregasi harian |
| `menu` | teks | 0 | 11 menu baku |
| `jumlah` | integer | 0 | 1–5 porsi |
| `topping` | teks | 11.123 | Kosong = tanpa topping, **bukan data hilang** |
| `harga_satuan` | integer | 0 | Rupiah |
| `harga_topping` | integer | 0 | Rupiah |
| `total` | integer | 0 | Rupiah |
| `hari_hujan` | teks | 0 | `Ya` / `Tidak` |
| `status` | teks | 0 | Seluruhnya `selesai` |

### `kualitas_harian.csv`

- **365 baris**, **4 kolom**, satu baris per tanggal.
- Tidak ada tanggal duplikat dan tidak ada tanggal yang hilang.

| Kolom | Tipe saat dibaca | Nilai kosong | Catatan |
|---|---|---:|---|
| `tanggal` | teks | 0 | Kunci merge |
| `jumlah_transaksi` | integer | 0 | Jumlah transaksi menurut tim Data Science |
| `status_hari` | teks | 0 | `lengkap`, `tutup`, `hilang`, `sebagian` |
| `libur_kuliah` | integer | 0 | 0/1 |

Status hari: **351 lengkap**, **7 tutup**, **3 hilang**, **4 sebagian**.

---

## 2. Aturan Preprocessing

1. **Topping kosong** diisi `"tanpa topping"` pada tingkat transaksi. Hasilnya disimpan di `data/processed/transaksi_bersih_clean.csv`.
2. **Agregasi harian** memakai seluruh baris dengan `tanggal` dan `total` valid. Baris dengan `jam` kosong **tetap diikutkan** karena jam tidak diperlukan untuk total harian.
3. Data harian digabung dengan `kualitas_harian.csv` berdasarkan `tanggal`.
4. Status hari diperlakukan berbeda:

| Status | Target `total_penjualan` | Masuk training? | Alasan |
|---|---|---|---|
| `lengkap` | Nilai aktual | Ya | Data harian utuh |
| `tutup` | **0** | Ya | Gerai memang tutup; nol adalah nilai sebenarnya |
| `hilang` | **NaN** | Tidak | Tidak ada catatan; tidak boleh diisi 0 |
| `sebagian` | **NaN** | Tidak | Total terlalu rendah karena transaksi sore/malam tidak tercatat |

5. Hari `hilang` dan `sebagian` juga membuat lag/rolling di hari-hari berikutnya bernilai NaN. Baris yang terkena dampak dikeluarkan dari dataset training agar tidak ada lag yang tercemar nilai palsu.

Hasil: **307 baris siap latih** dari 365 hari. Sebanyak 58 baris dikeluarkan karena:
- 7 hari pertama belum punya cukup history untuk `lag_7`/`rolling_mean_7`,
- 7 hari berstatus `hilang`/`sebagian`,
- hari-hari setelahnya yang lag/rolling-nya masih NaN.

---

## 3. Feature Engineering

Fitur yang dipakai semua model:

| Fitur | Deskripsi |
|---|---|
| `day_of_week` | Hari dalam minggu, 0 = Senin, 6 = Minggu |
| `is_weekend` | 1 bila Sabtu/Minggu |
| `day_of_month` | Tanggal dalam bulan |
| `month` | Bulan 1–12 |
| `libur_kuliah` | Penanda libur kuliah dari `kualitas_harian.csv` |
| `is_closed` | 1 bila hari tutup |
| `hari_hujan` | 1 bila hujan, 0 bila tidak |
| `lag_1` | Penjualan t-1 |
| `lag_2` | Penjualan t-2 |
| `lag_3` | Penjualan t-3 |
| `lag_7` | Penjualan t-7 |
| `rolling_mean_7` | Rata-rata penjualan t-1 sampai t-7 |

**Anti-leakage:** semua lag memakai `shift`, dan `rolling_mean_7` dihitung dari target yang sudah di-`shift(1)`. Nilai target hari ini tidak pernah masuk ke fitur hari ini.

---

## 4. Split dan Model

- **Time-based split**, bukan random split.
- 80% data paling awal untuk train: **245 baris** (2025-11-08 s.d. 2026-08-30).
- 20% data terakhir untuk test: **62 baris** (2026-08-31 s.d. 2026-10-31).
- Tiga model scikit-learn dibandingkan pada fitur, train, dan test yang sama:
  - `RandomForestRegressor`
  - `GradientBoostingRegressor`
  - `RidgeRegression` (baseline linear, memakai `StandardScaler`)
- Tidak memakai AutoML atau API prediksi pihak ketiga.
- `random_state = 42` agar reproducible.

---

## 5. Hasil Perbandingan Model

| Model | MAE (Rp) | RMSE (Rp) | MAPE (%) |
|---|---:|---:|---:|
| RandomForestRegressor **(terbaik)** | 234.717 | 312.697 | 17,60 |
| GradientBoostingRegressor | 245.370 | 324.285 | 18,51 |
| RidgeRegression | 252.777 | 338.951 | 19,79 |

**Model terbaik:** `RandomForestRegressor`, dipilih karena **RMSE test terendah** (tie-break MAE). Model ini juga mencatat MAE dan MAPE terendah.

- MAPE dihitung pada aktual ≠ 0. Pada test ini tidak ada aktual 0, sehingga seluruh 62 baris ikut dihitung.
- Tabel yang sama tersedia di `outputs/model_comparison.md` dan metrik mentah di `outputs/model_comparison.csv`.
- Model disimpan dalam kondisi dilatih pada train split (bukan refit ke seluruh data), sehingga metrik di atas dapat direproduksi.

---

## 6. Prediksi 7 Hari ke Depan

`src/predict.py` melakukan **iterative forecasting**: prediksi hari ke-1 dipakai sebagai `lag_1` untuk hari ke-2, dan seterusnya. Prediksi hari tutup dipaksa 0.

Hasil default dari data terakhir (31 Oktober 2026), dengan asumsi **tidak hujan, bukan libur kuliah, gerai buka**:

| Tanggal | Prediksi Total Penjualan | Hujan | Libur Kuliah | Tutup |
|---|---:|---|---|---|
| 2026-11-01 | Rp 1.204.865 | Tidak | Tidak | Tidak |
| 2026-11-02 | Rp 1.655.436 | Tidak | Tidak | Tidak |
| 2026-11-03 | Rp 1.533.589 | Tidak | Tidak | Tidak |
| 2026-11-04 | Rp 1.508.705 | Tidak | Tidak | Tidak |
| 2026-11-05 | Rp 1.570.234 | Tidak | Tidak | Tidak |
| 2026-11-06 | Rp 1.584.745 | Tidak | Tidak | Tidak |
| 2026-11-07 | Rp 1.435.161 | Tidak | Tidak | Tidak |
| **Total 7 hari** | **Rp 10.492.735** | | | |

Asumsi hujan/libur/tutup dapat diubah lewat argumen CLI:

```bash
python -m src.predict --rain 1,0,0,1,0,0,1 --closed 0,0,0,0,0,0,0
```

---

## 7. Struktur Proyek

```text
.
├── data/
│   ├── transaksi_bersih.csv
│   ├── kualitas_harian.csv
│   └── processed/
│       ├── transaksi_bersih_clean.csv
│       ├── daily_sales.csv
│       ├── dataset_model.csv
│       ├── train.csv
│       ├── test.csv
│       └── preprocessing_summary.json
├── models/
│   ├── best_forecast_model.joblib
│   ├── feature_columns.json
│   └── model_metadata.json
├── outputs/
│   ├── model_comparison.md
│   ├── model_comparison.csv
│   └── forecast_7_days.csv
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   └── api.py
├── tests/
│   ├── conftest.py
│   └── test_api.py
├── Procfile
├── requirements.txt
└── README.md
```

---

## 8. Cara Menjalankan

```bash
# 1. Install dependensi
python -m pip install -r requirements.txt

# 2. Preprocessing: bersihkan transaksi, agregasi harian, feature engineering
python -m src.preprocess

# 3. Training: time-based split, latih 3 model, evaluasi, simpan model terbaik
python -m src.train

# 4. Prediksi 7 hari ke depan secara rekursif
python -m src.predict
```

Script juga bisa dijalankan langsung, misalnya `python src/preprocess.py`, `python src/train.py`, dan `python src/predict.py`.

Artefak model `models/best_forecast_model.joblib` berisi:

```python
{
    "model": estimator_terlatih,
    "model_name": "RandomForestRegressor",
    "feature_columns": [...],
    "target_column": "total_penjualan",
    "test_metrics": {...},
    "train_period": {...},
    "test_period": {...},
}
```

Daftar fitur juga disimpan terpisah di `models/feature_columns.json`.

---

## 9. REST API (FastAPI)

API membungkus model `models/best_forecast_model.joblib` dan logika rekursif `src/predict.py` agar dapat dipakai oleh back-end Express maupun front-end.

### Menjalankan API

```bash
# 1. Install dependensi (termasuk FastAPI, Uvicorn, Pydantic, dan pytest)
python -m pip install -r requirements.txt

# 2. Jalankan server dari root proyek
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

- Dokumentasi interaktif (Swagger UI): `http://127.0.0.1:8000/docs`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`
- CORS terbuka untuk semua origin secara default. Batasi lewat environment variable `CORS_ORIGINS`, misalnya `CORS_ORIGINS=http://localhost:3000,https://frontend.example.com`.

### Endpoint

| Method | Path | Deskripsi |
|---|---|---|
| GET | `/health` | Status server, model yang dimuat, dan versi API. |
| GET | `/forecast/default` | Prediksi 7 hari dari 7 baris terakhir `data/processed/daily_sales.csv`. |
| POST | `/forecast` | Prediksi 7 hari dari history dan kondisi masa depan yang dikirim client. |

Semua response prediksi memuat `label`, `keterangan_data`, `model_name`, `total_prediksi_7_hari`, dan array `forecast` berisi 7 objek. Jika `is_closed = 1`, `prediksi_penjualan` dipaksa `0`.

#### `GET /health`

```bash
curl http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "message": "Server aktif",
  "model_name": "RandomForestRegressor",
  "model_loaded": true,
  "version": "1.0.0",
  "api_version": "1.0.0",
  "forecast_horizon": 7,
  "server_time": "2026-11-29T07:47:57+00:00"
}
```

#### `GET /forecast/default`

```bash
curl "http://127.0.0.1:8000/forecast/default"
curl "http://127.0.0.1:8000/forecast/default?rain=0,1,0,0,0,0,0&libur_kuliah=0,0,0,0,0,0,0&closed=0,0,0,0,0,0,0"
```

Parameter `rain`, `libur_kuliah`, dan `closed` opsional. Masing-masing harus berisi **tepat 7 nilai 0/1** dipisahkan koma; default semua `0`.

Contoh response (dipotong):

```json
{
  "label": "Estimasi",
  "keterangan_data": "Data contoh",
  "model_name": "RandomForestRegressor",
  "total_prediksi_7_hari": 10492735,
  "forecast": [
    {
      "tanggal": "2026-11-01",
      "hari": "Minggu",
      "prediksi_penjualan": 1204865,
      "hari_hujan": 0,
      "libur_kuliah": 0,
      "is_closed": 0
    }
  ],
  "history_terakhir": "2026-10-31",
  "sumber_data": "data/processed/daily_sales.csv",
  "version": "1.0.0"
}
```

#### `POST /forecast`

`history` wajib berisi minimal 7 hari terakhir yang berurutan. Setiap item wajib memuat `tanggal` (`YYYY-MM-DD`), `total_penjualan` (>= 0), `hari_hujan`, `libur_kuliah`, dan `is_closed` (0/1). `future_conditions` opsional dan harus berisi tepat 7 item; field yang tidak dikirim dianggap `0`.

```bash
curl -X POST "http://127.0.0.1:8000/forecast" \
  -H "Content-Type: application/json" \
  -d '{
    "history": [
      {"tanggal": "2026-10-25", "total_penjualan": 798000, "hari_hujan": 0, "libur_kuliah": 0, "is_closed": 0},
      {"tanggal": "2026-10-26", "total_penjualan": 1531000, "hari_hujan": 0, "libur_kuliah": 0, "is_closed": 0},
      {"tanggal": "2026-10-27", "total_penjualan": 933000, "hari_hujan": 1, "libur_kuliah": 0, "is_closed": 0},
      {"tanggal": "2026-10-28", "total_penjualan": 1702000, "hari_hujan": 0, "libur_kuliah": 0, "is_closed": 0},
      {"tanggal": "2026-10-29", "total_penjualan": 1775000, "hari_hujan": 0, "libur_kuliah": 0, "is_closed": 0},
      {"tanggal": "2026-10-30", "total_penjualan": 1797000, "hari_hujan": 0, "libur_kuliah": 0, "is_closed": 0},
      {"tanggal": "2026-10-31", "total_penjualan": 1313000, "hari_hujan": 0, "libur_kuliah": 0, "is_closed": 0}
    ],
    "future_conditions": [
      {"hari_hujan": 0, "libur_kuliah": 0, "is_closed": 0},
      {"hari_hujan": 1, "libur_kuliah": 0, "is_closed": 0},
      {"hari_hujan": 0, "libur_kuliah": 0, "is_closed": 0},
      {"hari_hujan": 0, "libur_kuliah": 1, "is_closed": 0},
      {"hari_hujan": 0, "libur_kuliah": 0, "is_closed": 0},
      {"hari_hujan": 0, "libur_kuliah": 0, "is_closed": 0},
      {"hari_hujan": 0, "libur_kuliah": 0, "is_closed": 1}
    ]
  }'
```

Response memakai format yang sama dengan `GET /forecast/default`, dengan `"sumber_data": "request body"`.

### Format error

Input tidak valid tidak membuat server crash. API mengembalikan HTTP 400 atau 422 dengan JSON terstruktur:

```json
{
  "status": "error",
  "message": "Data historis minimal harus berisi 7 hari terakhir.",
  "errors": [
    {
      "field": "Data historis",
      "message": "Data historis minimal harus berisi 7 hari terakhir."
    }
  ]
}
```

Contoh pesan lain: format tanggal salah, `total_penjualan` negatif, nilai 0/1 tidak valid, tanggal tidak berurutan, atau panjang `future_conditions` bukan 7.

### Menjalankan pengujian

```bash
python -m pytest tests/test_api.py -v
```

### Deployment (Render/Railway)

`Procfile` sudah berisi:

```text
web: uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}
```

Platform akan menyediakan environment variable `PORT`. Pastikan root proyek berisi `models/`, `data/processed/daily_sales.csv`, dan `src/`. Untuk membatasi CORS, set `CORS_ORIGINS` ke origin front-end/back-end yang diizinkan.

---

## 10. Batasan

- Data sintetis; pola hujan, libur kuliah, dan hari tutup adalah asumsi tim, bukan perilaku pembeli aktual.
- Prediksi masa depan membutuhkan asumsi hujan, libur kuliah, dan status tutup. Default-nya 0 (tidak hujan, bukan libur, gerai buka).
- Model membutuhkan minimal 7 hari terakhir yang lengkap untuk menghitung lag dan rolling mean. `predict.py` akan memberi error yang jelas bila history terakhir tidak lengkap.
- MAPE tidak terdefinisi untuk aktual 0; nilai tersebut dikeluarkan dari perhitungan dan jumlahnya dilaporkan.
- Hyperparameter dipilih secara tetap dan reproducible, bukan melalui AutoML.
- Hasil hanya untuk demonstrasi prototipe dan harus ditampilkan dengan label **“Estimasi”** dan **“Data contoh”**.
