"""Pipeline forecasting penjualan harian Pisang Keju Kaisar.

Modul:
- ``src.preprocess`` : pembersihan transaksi, agregasi harian, dan feature engineering.
- ``src.train``      : time-based split, pelatihan beberapa model, evaluasi, dan penyimpanan model.
- ``src.predict``    : prediksi 7 hari ke depan secara rekursif.
- ``src.api``        : REST API FastAPI untuk menyajikan hasil prediksi.
"""
