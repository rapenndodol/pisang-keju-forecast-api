"""Konfigurasi path, kolom, dan parameter pipeline forecasting.

Semua path diturunkan dari lokasi file ini sehingga script dapat dijalankan
dari mana pun selama struktur proyek tidak berubah.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Path proyek
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# ---------------------------------------------------------------------------
# Nama kolom dan parameter model
# ---------------------------------------------------------------------------
DATE_COLUMN = "tanggal"
TARGET_COLUMN = "total_penjualan"

# Fitur yang dipakai semua model. Urutan ini juga disimpan di artefak model
# agar predict.py selalu memakai urutan kolom yang sama.
FEATURE_COLUMNS = [
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "month",
    "libur_kuliah",
    "is_closed",
    "hari_hujan",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "rolling_mean_7",
]

# Time-based split: 80% data paling awal untuk train, 20% terakhir untuk test.
TEST_SIZE = 0.20
RANDOM_STATE = 42
FORECAST_HORIZON = 7

# ---------------------------------------------------------------------------
# Status kualitas hari dari kualitas_harian.csv
# ---------------------------------------------------------------------------
STATUS_COMPLETE = "lengkap"
STATUS_CLOSED = "tutup"
STATUS_MISSING = "hilang"
STATUS_PARTIAL = "sebagian"
VALID_STATUSES = {
    STATUS_COMPLETE,
    STATUS_CLOSED,
    STATUS_MISSING,
    STATUS_PARTIAL,
}

# ---------------------------------------------------------------------------
# Lokasi berkas input dan output
# ---------------------------------------------------------------------------
TRANSACTION_FILE = DATA_DIR / "transaksi_bersih.csv"
QUALITY_FILE = DATA_DIR / "kualitas_harian.csv"

CLEAN_TRANSACTION_FILE = PROCESSED_DIR / "transaksi_bersih_clean.csv"
DAILY_FILE = PROCESSED_DIR / "daily_sales.csv"
DATASET_FILE = PROCESSED_DIR / "dataset_model.csv"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"
PREPROCESS_SUMMARY_FILE = PROCESSED_DIR / "preprocessing_summary.json"

MODEL_FILE = MODELS_DIR / "best_forecast_model.joblib"
FEATURE_FILE = MODELS_DIR / "feature_columns.json"
METADATA_FILE = MODELS_DIR / "model_metadata.json"
COMPARISON_MD = OUTPUTS_DIR / "model_comparison.md"
COMPARISON_CSV = OUTPUTS_DIR / "model_comparison.csv"
FORECAST_FILE = OUTPUTS_DIR / "forecast_7_days.csv"


def ensure_directories() -> None:
    """Buat direktori output bila belum ada."""
    for directory in (DATA_DIR, PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def resolve_data_file(filename: str) -> Path:
    """Cari berkas input di lokasi yang lazim.

    Urutan pencarian:
    1. ``data/<filename>`` (lokasi yang dipakai pipeline ini),
    2. ``<root>/<filename>``,
    3. folder dataset mentah hasil ekstraksi zip
       ``Capstone-data-*/Capstone-data/data/clean/<filename>``.
    """
    candidates = [
        DATA_DIR / filename,
        PROJECT_ROOT / filename,
    ]
    candidates.extend(
        sorted(
            PROJECT_ROOT.glob(
                f"Capstone-data-*/Capstone-data/data/clean/{filename}"
            )
        )
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    checked = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"Berkas '{filename}' tidak ditemukan. Lokasi yang dicek:\n{checked}"
    )
