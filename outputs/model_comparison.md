## Perbandingan Model Forecasting

| Model | MAE (Rp) | RMSE (Rp) | MAPE (%) |
|---|---:|---:|---:|
| RandomForestRegressor **(terbaik)** | 234.717 | 312.697 | 17,60 |
| GradientBoostingRegressor | 245.370 | 324.285 | 18,51 |
| RidgeRegression | 252.777 | 338.951 | 19,79 |

**Model terbaik:** `RandomForestRegressor` dipilih karena RMSE test terendah (tie-break MAE).

**Catatan evaluasi**

- Split: time-based, 245 baris train (2025-11-08 s.d. 2026-08-30) dan 62 baris test (2026-08-31 s.d. 2026-10-31).
- Metrik dihitung pada data test yang sama untuk semua model.
- MAPE dihitung pada aktual != 0; jumlah baris yang dikeluarkan dilaporkan di CSV.
- Model disimpan dalam kondisi dilatih pada train split (bukan refit ke seluruh data).
