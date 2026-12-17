"""Pelatihan, evaluasi, dan penyimpanan model forecasting penjualan harian.

Model yang dibandingkan:
- RandomForestRegressor
- GradientBoostingRegressor
- Ridge Regression (baseline linear)

Semua model memakai fitur, data train, dan data test yang sama. Split dilakukan
berdasarkan urutan waktu (80% awal train, 20% akhir test), bukan acak.

Jalankan dari root proyek:
    python -m src.train
atau:
    python src/train.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:  # dipakai saat `python -m src.train`
    from .config import (
        COMPARISON_CSV,
        COMPARISON_MD,
        DATASET_FILE,
        DATE_COLUMN,
        FEATURE_COLUMNS,
        FEATURE_FILE,
        METADATA_FILE,
        MODEL_FILE,
        RANDOM_STATE,
        TARGET_COLUMN,
        TEST_FILE,
        TEST_SIZE,
        TRAIN_FILE,
        ensure_directories,
    )
except ImportError:  # dipakai saat `python src/train.py`
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import (  # type: ignore[no-redef]
        COMPARISON_CSV,
        COMPARISON_MD,
        DATASET_FILE,
        DATE_COLUMN,
        FEATURE_COLUMNS,
        FEATURE_FILE,
        METADATA_FILE,
        MODEL_FILE,
        RANDOM_STATE,
        TARGET_COLUMN,
        TEST_FILE,
        TEST_SIZE,
        TRAIN_FILE,
        ensure_directories,
    )


# ---------------------------------------------------------------------------
# Utilitas
# ---------------------------------------------------------------------------
def _fmt_int(value: Any) -> str:
    return f"{int(value):,}".replace(",", ".")


def _fmt_rupiah(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def _fmt_pct(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value:.2f}".replace(".", ",")


def _iso_date(value: Any) -> str:
    return pd.Timestamp(value).date().isoformat()


def _jsonable(value: Any) -> Any:
    """Ubah tipe numpy/pandas menjadi tipe yang aman untuk JSON."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, int]:
    """MAPE yang aman terhadap aktual nol.

    MAPE tidak terdefinisi bila aktual = 0. Nilai tersebut dikeluarkan dari
    perhitungan dan jumlahnya dilaporkan terpisah.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true != 0)
    ignored = int((~valid).sum())
    if not valid.any():
        return float("nan"), ignored
    mape = np.mean(np.abs((y_true[valid] - y_pred[valid]) / y_true[valid])) * 100.0
    return float(mape), ignored


# ---------------------------------------------------------------------------
# Split dan model
# ---------------------------------------------------------------------------
def time_based_split(
    df: pd.DataFrame, test_size: float = TEST_SIZE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bagi data berdasarkan urutan waktu: awal untuk train, akhir untuk test."""
    if not 0 < test_size < 1:
        raise ValueError("test_size harus berada di antara 0 dan 1.")

    data = df.sort_values(DATE_COLUMN).reset_index(drop=True).copy()
    if len(data) < 10:
        raise ValueError("Data terlalu sedikit untuk split train/test.")

    n_train = int(len(data) * (1.0 - test_size))
    n_train = max(1, min(n_train, len(data) - 1))
    train = data.iloc[:n_train].copy()
    test = data.iloc[n_train:].copy()

    if train[DATE_COLUMN].max() >= test[DATE_COLUMN].min():
        raise ValueError(
            "Time-based split gagal: tanggal train harus seluruhnya sebelum test."
        )
    return train, test


def build_models() -> dict[str, Any]:
    """Definisikan model pembanding dengan parameter yang reproducible."""
    return {
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=800,
            min_samples_leaf=5,
            max_features=0.5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=2,
            subsample=0.9,
            random_state=RANDOM_STATE,
        ),
        "RidgeRegression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
            ]
        ),
    }


def evaluate_model(
    name: str,
    model: Any,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[Any, dict[str, Any]]:
    """Latih satu model pada train dan evaluasi pada train + test."""
    x_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET_COLUMN]
    x_test = test[FEATURE_COLUMNS]
    y_test = test[TARGET_COLUMN]

    model.fit(x_train, y_train)
    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)

    test_mape, mape_ignored = safe_mape(y_test.to_numpy(), test_pred)
    train_mape, _ = safe_mape(y_train.to_numpy(), train_pred)

    result = {
        "model": name,
        "mae": float(mean_absolute_error(y_test, test_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, test_pred))),
        "mape": float(test_mape),
        "n_test": int(len(test)),
        "n_mape_ignored": int(mape_ignored),
        "train_mae": float(mean_absolute_error(y_train, train_pred)),
        "train_rmse": float(np.sqrt(mean_squared_error(y_train, train_pred))),
        "train_mape": float(train_mape),
    }
    return model, result


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def markdown_table(results: list[dict[str, Any]], best_name: str) -> str:
    """Buat tabel Markdown siap salin ke README."""
    lines = [
        "| Model | MAE (Rp) | RMSE (Rp) | MAPE (%) |",
        "|---|---:|---:|---:|",
    ]
    for row in results:
        marker = " **(terbaik)**" if row["model"] == best_name else ""
        lines.append(
            f"| {row['model']}{marker} | {_fmt_rupiah(row['mae'])} | "
            f"{_fmt_rupiah(row['rmse'])} | {_fmt_pct(row['mape'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    ensure_directories()

    if not DATASET_FILE.is_file():
        raise FileNotFoundError(
            f"{DATASET_FILE} belum ada. Jalankan `python -m src.preprocess` terlebih dahulu."
        )

    dataset = pd.read_csv(DATASET_FILE, parse_dates=[DATE_COLUMN])
    required = FEATURE_COLUMNS + [TARGET_COLUMN, DATE_COLUMN]
    missing_columns = [column for column in required if column not in dataset.columns]
    if missing_columns:
        raise ValueError("Kolom dataset tidak lengkap: " + ", ".join(missing_columns))
    if dataset[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().any().any():
        raise ValueError(
            "Dataset model masih mengandung NaN. Periksa ulang hasil preprocessing."
        )

    dataset = dataset.sort_values(DATE_COLUMN).reset_index(drop=True)
    train, test = time_based_split(dataset)

    train.to_csv(TRAIN_FILE, index=False)
    test.to_csv(TEST_FILE, index=False)

    print("=" * 78)
    print("TRAINING & EVALUASI MODEL FORECASTING")
    print("=" * 78)
    print(f"Dataset model : {_fmt_int(len(dataset))} baris")
    print(f"Rentang data  : {_iso_date(dataset[DATE_COLUMN].min())} s.d. {_iso_date(dataset[DATE_COLUMN].max())}")
    print(
        f"Train         : {_fmt_int(len(train))} baris "
        f"({_iso_date(train[DATE_COLUMN].min())} s.d. {_iso_date(train[DATE_COLUMN].max())})"
    )
    print(
        f"Test          : {_fmt_int(len(test))} baris "
        f"({_iso_date(test[DATE_COLUMN].min())} s.d. {_iso_date(test[DATE_COLUMN].max())})"
    )
    print(f"Split         : time-based, {int((1 - TEST_SIZE) * 100)}% awal train / {int(TEST_SIZE * 100)}% akhir test")
    print(f"Fitur ({len(FEATURE_COLUMNS)}): {', '.join(FEATURE_COLUMNS)}")
    print("-" * 78)

    models = build_models()
    fitted_models: dict[str, Any] = {}
    results: list[dict[str, Any]] = []

    for name, model in models.items():
        fitted_model, result = evaluate_model(name, model, train, test)
        fitted_models[name] = fitted_model
        results.append(result)
        print(
            f"{name:<28} MAE={_fmt_rupiah(result['mae']):>10}  "
            f"RMSE={_fmt_rupiah(result['rmse']):>10}  "
            f"MAPE={_fmt_pct(result['mape']):>6}%"
        )

    # Model terbaik: RMSE terendah; MAE dipakai sebagai tie-breaker.
    best_result = min(results, key=lambda row: (row["rmse"], row["mae"]))
    best_name = str(best_result["model"])
    best_model = fitted_models[best_name]

    table = markdown_table(results, best_name)
    print("-" * 78)
    print("Tabel Markdown untuk README:")
    print()
    print(table)
    print()
    print(f"Model terbaik: {best_name} (RMSE terendah, tie-break MAE).")
    if best_result["n_mape_ignored"]:
        print(
            f"Catatan: {best_result['n_mape_ignored']} baris test dengan aktual 0 "
            "dikeluarkan dari MAPE."
        )
    print("-" * 78)

    # Simpan artefak model beserta daftar fitur.
    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "date_column": DATE_COLUMN,
        "test_metrics": {
            "mae": best_result["mae"],
            "rmse": best_result["rmse"],
            "mape": best_result["mape"],
            "n_test": best_result["n_test"],
            "n_mape_ignored": best_result["n_mape_ignored"],
        },
        "train_metrics": {
            "mae": best_result["train_mae"],
            "rmse": best_result["train_rmse"],
            "mape": best_result["train_mape"],
        },
        "train_period": {
            "start": _iso_date(train[DATE_COLUMN].min()),
            "end": _iso_date(train[DATE_COLUMN].max()),
            "rows": int(len(train)),
        },
        "test_period": {
            "start": _iso_date(test[DATE_COLUMN].min()),
            "end": _iso_date(test[DATE_COLUMN].max()),
            "rows": int(len(test)),
        },
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "trained_on": "train split only (80% awal)",
        "notes": [
            "Split berdasarkan urutan waktu, bukan acak.",
            "Model terbaik dipilih berdasarkan RMSE test terendah.",
            "MAPE dihitung pada aktual != 0.",
            "Fitur lag/rolling hanya memakai nilai masa lalu (tidak ada leakage).",
        ],
    }
    joblib.dump(artifact, MODEL_FILE)

    feature_payload = {
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "date_column": DATE_COLUMN,
    }
    with FEATURE_FILE.open("w", encoding="utf-8") as handle:
        json.dump(feature_payload, handle, indent=2, ensure_ascii=False)

    metadata = {key: value for key, value in artifact.items() if key != "model"}
    with METADATA_FILE.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(metadata), handle, indent=2, ensure_ascii=False)

    comparison_df = pd.DataFrame(results)
    comparison_df.to_csv(COMPARISON_CSV, index=False)

    notes = [
        "## Perbandingan Model Forecasting",
        "",
        table,
        "",
        f"**Model terbaik:** `{best_name}` dipilih karena RMSE test terendah "
        "(tie-break MAE).",
        "",
        "**Catatan evaluasi**",
        "",
        f"- Split: time-based, {_fmt_int(len(train))} baris train "
        f"({_iso_date(train[DATE_COLUMN].min())} s.d. {_iso_date(train[DATE_COLUMN].max())}) "
        f"dan {_fmt_int(len(test))} baris test "
        f"({_iso_date(test[DATE_COLUMN].min())} s.d. {_iso_date(test[DATE_COLUMN].max())}).",
        "- Metrik dihitung pada data test yang sama untuk semua model.",
        "- MAPE dihitung pada aktual != 0; jumlah baris yang dikeluarkan dilaporkan di CSV.",
        "- Model disimpan dalam kondisi dilatih pada train split (bukan refit ke seluruh data).",
        "",
    ]
    COMPARISON_MD.write_text("\n".join(notes), encoding="utf-8")

    print(f"Disimpan: {MODEL_FILE}")
    print(f"Disimpan: {FEATURE_FILE}")
    print(f"Disimpan: {METADATA_FILE}")
    print(f"Disimpan: {COMPARISON_MD}")
    print(f"Disimpan: {COMPARISON_CSV}")
    print(f"Disimpan: {TRAIN_FILE}")
    print(f"Disimpan: {TEST_FILE}")
    print("=" * 78)


if __name__ == "__main__":
    main()
