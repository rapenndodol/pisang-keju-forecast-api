"""Prediksi penjualan harian 7 hari ke depan secara rekursif.

Fungsi utama:
    predict_next_days(history, ...) -> pd.DataFrame

Prediksi dilakukan satu hari demi satu hari. Nilai prediksi hari sebelumnya
langsung dipakai sebagai lag untuk hari berikutnya (iterative forecasting),
bukan memprediksi 7 hari sekaligus dengan lag yang masih kosong.

Jalankan demo dari root proyek:
    python -m src.predict
atau:
    python src/predict.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

try:  # dipakai saat `python -m src.predict`
    from .config import (
        DAILY_FILE,
        DATE_COLUMN,
        FEATURE_COLUMNS,
        FORECAST_FILE,
        FORECAST_HORIZON,
        MODEL_FILE,
        TARGET_COLUMN,
        ensure_directories,
    )
except ImportError:  # dipakai saat `python src/predict.py`
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import (  # type: ignore[no-redef]
        DAILY_FILE,
        DATE_COLUMN,
        FEATURE_COLUMNS,
        FORECAST_FILE,
        FORECAST_HORIZON,
        MODEL_FILE,
        TARGET_COLUMN,
        ensure_directories,
    )

EXOG_COLUMNS = ("hari_hujan", "libur_kuliah", "is_closed")


# ---------------------------------------------------------------------------
# Utilitas
# ---------------------------------------------------------------------------
def _fmt_int(value: Any) -> str:
    return f"{int(round(float(value))):,}".replace(",", ".")


def _as_binary(value: Any, name: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Nilai {name} harus 0 atau 1, bukan {value!r}.") from exc
    if number not in (0, 1):
        raise ValueError(f"Nilai {name} harus 0 atau 1, bukan {value!r}.")
    return number


def load_model_bundle(model_path: Path | str = MODEL_FILE) -> dict[str, Any]:
    """Muat artefak model beserta daftar fiturnya."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {path}. Jalankan `python -m src.train` terlebih dahulu."
        )
    bundle = joblib.load(path)
    if isinstance(bundle, dict) and "model" in bundle:
        bundle.setdefault("feature_columns", list(FEATURE_COLUMNS))
        bundle.setdefault("target_column", TARGET_COLUMN)
        return bundle
    # Kompatibilitas bila file berisi estimator mentah.
    return {
        "model": bundle,
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "model_name": type(bundle).__name__,
    }


def load_history(history_path: Path | str = DAILY_FILE) -> pd.DataFrame:
    """Muat data harian hasil preprocessing."""
    path = Path(history_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Data harian tidak ditemukan: {path}. Jalankan `python -m src.preprocess` terlebih dahulu."
        )
    history = pd.read_csv(path, parse_dates=[DATE_COLUMN])
    required = {DATE_COLUMN, TARGET_COLUMN}
    missing = required - set(history.columns)
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan pada data harian: " + ", ".join(sorted(missing))
        )
    return history


def _prepare_history(history: pd.DataFrame) -> pd.DataFrame:
    """Rapikan history dan pastikan 7 hari terakhir memiliki nilai aktual."""
    data = history.copy()
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN], errors="coerce")
    data = data.dropna(subset=[DATE_COLUMN]).sort_values(DATE_COLUMN)
    data = data.drop_duplicates(subset=[DATE_COLUMN], keep="last")
    data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")

    if data.empty:
        raise ValueError("History kosong setelah tanggal tidak valid dibuang.")

    # Reindex kalender penuh agar lag tetap berbasis hari kalender, bukan baris.
    full_index = pd.date_range(data[DATE_COLUMN].min(), data[DATE_COLUMN].max(), freq="D")
    data = (
        data.set_index(DATE_COLUMN)
        .reindex(full_index)
        .rename_axis(DATE_COLUMN)
        .reset_index()
    )

    if len(data) < 7:
        raise ValueError(
            "History minimal harus mencakup 7 hari untuk menghitung lag_7 dan rolling_mean_7."
        )
    last_seven = data[TARGET_COLUMN].tail(7)
    if last_seven.isna().any():
        missing_dates = data.loc[last_seven.index[last_seven.isna()], DATE_COLUMN]
        formatted = ", ".join(
            pd.Timestamp(value).date().isoformat() for value in missing_dates
        )
        raise ValueError(
            "7 hari terakhir history harus berisi penjualan aktual; tanggal bermasalah: "
            + formatted
        )
    if data[TARGET_COLUMN].dropna().lt(0).any():
        raise ValueError("History mengandung penjualan negatif; periksa data terlebih dahulu.")

    return data.reset_index(drop=True)


def _apply_override(
    future: pd.DataFrame,
    column: str,
    values: Sequence[int] | int | None,
) -> None:
    if values is None:
        return
    if np.isscalar(values):
        parsed = [_as_binary(values, column)] * len(future)
    else:
        parsed = [_as_binary(value, column) for value in values]
    if len(parsed) != len(future):
        raise ValueError(
            f"Panjang nilai {column} ({len(parsed)}) harus sama dengan jumlah hari ({len(future)})."
        )
    future[column] = parsed


def build_future_exog(
    last_date: pd.Timestamp,
    days: int,
    future_exog: pd.DataFrame | None = None,
    rain: Sequence[int] | int | None = None,
    libur: Sequence[int] | int | None = None,
    closed: Sequence[int] | int | None = None,
) -> pd.DataFrame:
    """Bangun tabel kondisi masa depan (hujan, libur kuliah, hari tutup).

    Nilai default 0 dipakai bila tidak diberikan:
    - hujan = 0 (asumsi tidak hujan),
    - libur_kuliah = 0 (bukan libur kuliah),
    - is_closed = 0 (gerai buka).

    ``future_exog`` boleh berisi kolom ``tanggal``, ``hari_hujan``,
    ``libur_kuliah``, dan/atau ``status_hari``. Nilai yang tidak tersedia akan
    memakai default.
    """
    if days < 1:
        raise ValueError("days harus minimal 1.")

    future_dates = pd.date_range(
        start=pd.Timestamp(last_date) + pd.Timedelta(days=1),
        periods=days,
        freq="D",
    )
    future = pd.DataFrame(
        {
            DATE_COLUMN: future_dates,
            "hari_hujan": 0,
            "libur_kuliah": 0,
            "is_closed": 0,
        }
    )

    if future_exog is not None:
        exog = future_exog.copy()
        if DATE_COLUMN not in exog.columns:
            raise ValueError(
                f"future_exog harus memiliki kolom '{DATE_COLUMN}'."
            )
        exog[DATE_COLUMN] = pd.to_datetime(exog[DATE_COLUMN], errors="coerce")
        exog = (
            exog.dropna(subset=[DATE_COLUMN])
            .drop_duplicates(subset=[DATE_COLUMN], keep="last")
            .set_index(DATE_COLUMN)
        )
        if "status_hari" in exog.columns and "is_closed" not in exog.columns:
            exog["is_closed"] = (
                exog["status_hari"]
                .astype("string")
                .str.strip()
                .str.lower()
                .eq("tutup")
                .fillna(False)
                .astype(int)
            )
        for column in EXOG_COLUMNS:
            if column in exog.columns:
                future[column] = (
                    future[DATE_COLUMN]
                    .map(exog[column])
                    .fillna(future[column])
                )

    _apply_override(future, "hari_hujan", rain)
    _apply_override(future, "libur_kuliah", libur)
    _apply_override(future, "is_closed", closed)

    for column in EXOG_COLUMNS:
        future[column] = future[column].map(lambda value: _as_binary(value, column))
        future[column] = future[column].astype(int)
    return future


def predict_next_days(
    history: pd.DataFrame,
    model_bundle: dict[str, Any] | None = None,
    days: int = FORECAST_HORIZON,
    future_exog: pd.DataFrame | None = None,
    rain: Sequence[int] | int | None = None,
    libur: Sequence[int] | int | None = None,
    closed: Sequence[int] | int | None = None,
) -> pd.DataFrame:
    """Prediksi ``days`` hari berikutnya secara rekursif dari history terakhir.

    Parameters
    ----------
    history:
        Data harian dengan kolom ``tanggal`` dan ``total_penjualan``.
    model_bundle:
        Hasil ``load_model_bundle``. Bila None, model default dimuat.
    days:
        Jumlah hari yang diprediksi (default 7).
    future_exog:
        Kondisi masa depan opsional (hujan, libur kuliah, status tutup).
    rain, libur, closed:
        Override cepat berupa 0/1 atau urutan 0/1 sepanjang ``days``.

    Returns
    -------
    pd.DataFrame
        Kolom: tanggal, prediksi_total_penjualan, hari_hujan, libur_kuliah,
        is_closed.
    """
    if days < 1:
        raise ValueError("days harus minimal 1.")

    bundle = load_model_bundle() if model_bundle is None else model_bundle
    if "model" not in bundle:
        raise ValueError("model_bundle tidak memiliki key 'model'.")

    feature_columns = list(bundle.get("feature_columns", FEATURE_COLUMNS))
    supported_features = {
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
    }
    unsupported = [column for column in feature_columns if column not in supported_features]
    if unsupported:
        raise ValueError(
            "Model meminta fitur yang belum didukung predict.py: "
            + ", ".join(unsupported)
        )

    data = _prepare_history(history)
    values = data[TARGET_COLUMN].astype(float).tolist()
    last_date = pd.Timestamp(data[DATE_COLUMN].max())

    future = build_future_exog(
        last_date=last_date,
        days=days,
        future_exog=future_exog,
        rain=rain,
        libur=libur,
        closed=closed,
    )

    model = bundle["model"]
    output_rows: list[dict[str, Any]] = []

    for _, row in future.iterrows():
        date = pd.Timestamp(row[DATE_COLUMN])
        is_closed = int(row["is_closed"])

        if is_closed:
            prediction = 0.0
        else:
            full_features = {
                "day_of_week": date.dayofweek,
                "is_weekend": int(date.dayofweek >= 5),
                "day_of_month": date.day,
                "month": date.month,
                "libur_kuliah": int(row["libur_kuliah"]),
                "is_closed": 0,
                "hari_hujan": int(row["hari_hujan"]),
                "lag_1": float(values[-1]),
                "lag_2": float(values[-2]),
                "lag_3": float(values[-3]),
                "lag_7": float(values[-7]),
                "rolling_mean_7": float(np.mean(values[-7:])),
            }
            x_row = pd.DataFrame(
                [{column: full_features[column] for column in feature_columns}]
            )
            prediction = float(model.predict(x_row)[0])
            if not np.isfinite(prediction):
                raise ValueError(
                    f"Model menghasilkan prediksi tidak valid untuk {date.date()}."
                )
            prediction = max(0.0, prediction)

        # Nilai mentah dipakai untuk lag hari berikutnya; output dibulatkan.
        values.append(prediction)
        output_rows.append(
            {
                DATE_COLUMN: date,
                "prediksi_total_penjualan": int(round(prediction)),
                "hari_hujan": int(row["hari_hujan"]),
                "libur_kuliah": int(row["libur_kuliah"]),
                "is_closed": is_closed,
            }
        )

    return pd.DataFrame(output_rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_binary_list(text: str | None, days: int, name: str) -> list[int] | None:
    if text is None:
        return None
    parts = [part.strip() for part in text.split(",") if part.strip()]
    try:
        values = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError(
            f"--{name} harus berupa daftar 0/1 dipisahkan koma, misalnya 1,0,1."
        ) from exc
    if len(values) != days:
        raise ValueError(
            f"--{name} harus berisi {days} nilai, tetapi diberikan {len(values)}."
        )
    if any(value not in (0, 1) for value in values):
        raise ValueError(f"--{name} hanya boleh berisi 0 atau 1.")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prediksi penjualan harian 7 hari ke depan secara rekursif."
    )
    parser.add_argument("--days", type=int, default=FORECAST_HORIZON, help="Jumlah hari prediksi.")
    parser.add_argument("--history", type=Path, default=DAILY_FILE, help="CSV data harian.")
    parser.add_argument("--model", type=Path, default=MODEL_FILE, help="Artefak model joblib.")
    parser.add_argument("--output", type=Path, default=FORECAST_FILE, help="CSV hasil prediksi.")
    parser.add_argument(
        "--rain",
        type=str,
        default=None,
        help="Override hujan 0/1 per hari, contoh: 1,0,0,1,0,0,1.",
    )
    parser.add_argument(
        "--libur",
        type=str,
        default=None,
        help="Override libur kuliah 0/1 per hari.",
    )
    parser.add_argument(
        "--closed",
        type=str,
        default=None,
        help="Override hari tutup 0/1 per hari.",
    )
    args = parser.parse_args()

    try:
        rain = _parse_binary_list(args.rain, args.days, "rain")
        libur = _parse_binary_list(args.libur, args.days, "libur")
        closed = _parse_binary_list(args.closed, args.days, "closed")
    except ValueError as exc:
        parser.error(str(exc))

    ensure_directories()
    bundle = load_model_bundle(args.model)
    history = load_history(args.history)
    result = predict_next_days(
        history=history,
        model_bundle=bundle,
        days=args.days,
        rain=rain,
        libur=libur,
        closed=closed,
    )

    last_date = pd.to_datetime(history[DATE_COLUMN]).max()
    model_name = bundle.get("model_name", type(bundle["model"]).__name__)

    print("=" * 78)
    print("PREDIKSI PENJUALAN HARIAN (REKURSIF)")
    print("=" * 78)
    print(f"Model              : {model_name}")
    print(f"History terakhir   : {pd.Timestamp(last_date).date().isoformat()}")
    print(f"Horizon            : {args.days} hari")
    print(
        "Asumsi hujan       : "
        + ("override dari --rain" if rain is not None else "0 (tidak hujan) untuk semua hari")
    )
    print(
        "Asumsi libur kuliah: "
        + ("override dari --libur" if libur is not None else "0 (bukan libur kuliah)")
    )
    print(
        "Asumsi hari tutup  : "
        + ("override dari --closed" if closed is not None else "0 (gerai buka)")
    )
    print("-" * 78)

    display = result.copy()
    display[DATE_COLUMN] = pd.to_datetime(display[DATE_COLUMN]).dt.strftime("%Y-%m-%d")
    display["prediksi_total_penjualan"] = display["prediksi_total_penjualan"].map(
        lambda value: f"Rp {_fmt_int(value)}"
    )
    display["hari_hujan"] = display["hari_hujan"].map({1: "Ya", 0: "Tidak"})
    display["libur_kuliah"] = display["libur_kuliah"].map({1: "Ya", 0: "Tidak"})
    display["is_closed"] = display["is_closed"].map({1: "Ya", 0: "Tidak"})
    display.columns = [
        "Tanggal",
        "Prediksi Total Penjualan",
        "Hujan",
        "Libur Kuliah",
        "Tutup",
    ]
    print(display.to_string(index=False))
    print("-" * 78)
    total = int(result["prediksi_total_penjualan"].sum())
    print(f"Total {args.days} hari: Rp {_fmt_int(total)}")
    print("-" * 78)
    print("Catatan: hasil ini adalah estimasi dari data contoh (sintetis), bukan data aktual UMKM.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Disimpan: {args.output}")
    print("=" * 78)


if __name__ == "__main__":
    main()
