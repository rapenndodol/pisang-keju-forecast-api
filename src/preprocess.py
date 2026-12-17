"""Preprocessing data penjualan harian dan pembuatan fitur deret waktu.

Alur:
1. Bersihkan data tingkat transaksi (topping kosong -> "tanpa topping").
2. Agregasi harian; baris dengan ``jam`` kosong tetap diikutkan selama
   ``tanggal`` dan ``total`` valid.
3. Gabungkan dengan ``kualitas_harian.csv`` dan terapkan aturan status hari:
   - ``tutup``    : penjualan = 0 (valid untuk training),
   - ``hilang``   : target = NaN (tidak diisi 0),
   - ``sebagian`` : target = NaN dan dikeluarkan dari training.
4. Buat fitur kalender, lag, rolling mean, dan indikator hujan tanpa leakage.
5. Simpan dataset siap latih ke ``data/processed/dataset_model.csv``.

Jalankan dari root proyek:
    python -m src.preprocess
atau:
    python src/preprocess.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # dipakai saat `python -m src.preprocess`
    from .config import (
        CLEAN_TRANSACTION_FILE,
        DAILY_FILE,
        DATASET_FILE,
        DATE_COLUMN,
        FEATURE_COLUMNS,
        PREPROCESS_SUMMARY_FILE,
        QUALITY_FILE,
        STATUS_CLOSED,
        STATUS_COMPLETE,
        STATUS_MISSING,
        STATUS_PARTIAL,
        TARGET_COLUMN,
        TRANSACTION_FILE,
        VALID_STATUSES,
        ensure_directories,
        resolve_data_file,
    )
except ImportError:  # dipakai saat `python src/preprocess.py`
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import (  # type: ignore[no-redef]
        CLEAN_TRANSACTION_FILE,
        DAILY_FILE,
        DATASET_FILE,
        DATE_COLUMN,
        FEATURE_COLUMNS,
        PREPROCESS_SUMMARY_FILE,
        QUALITY_FILE,
        STATUS_CLOSED,
        STATUS_COMPLETE,
        STATUS_MISSING,
        STATUS_PARTIAL,
        TARGET_COLUMN,
        TRANSACTION_FILE,
        VALID_STATUSES,
        ensure_directories,
        resolve_data_file,
    )

TOPPING_MISSING_LABEL = "tanpa topping"

# Pemetaan nilai hujan yang mungkin muncul. Dataset bersih memakai "Ya"/"Tidak",
# tetapi pemetaan ini membuat preprocessing lebih tahan terhadap variasi lama.
RAIN_MAP = {
    "ya": 1.0,
    "y": 1.0,
    "1": 1.0,
    "true": 1.0,
    "hujan": 1.0,
    "tidak": 0.0,
    "n": 0.0,
    "0": 0.0,
    "false": 0.0,
    "tidak hujan": 0.0,
}


# ---------------------------------------------------------------------------
# Utilitas
# ---------------------------------------------------------------------------
def _to_numeric(series: pd.Series) -> pd.Series:
    """Ubah kolom angka menjadi numerik, termasuk format teks rupiah.

    Kolom yang sudah numerik dikembalikan apa adanya agar angka desimal tidak
    salah ditafsirkan. Untuk kolom teks, "Rp" dan pemisah ribuan dibuang.
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip()
    text = (
        text.str.replace("Rp", "", regex=False)
        .str.replace(r"\s+", "", regex=True)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(text, errors="coerce")


def _normalise_rain(series: pd.Series) -> pd.Series:
    """Kembalikan 1 untuk hujan, 0 untuk tidak hujan, NaN bila tidak diketahui."""
    text = series.astype("string").str.strip().str.lower()
    return pd.to_numeric(text.map(RAIN_MAP), errors="coerce")


def _daily_rain(values: pd.Series) -> float:
    """Agregasi indikator hujan per tanggal.

    Nilai dianggap hujan bila ada minimal satu baris bertanda hujan pada tanggal
    tersebut. Jika seluruh baris tidak diketahui, hasilnya NaN.
    """
    mapped = _normalise_rain(values).dropna()
    if mapped.empty:
        return np.nan
    return float(mapped.max())


def _fmt_int(value: Any) -> str:
    """Format bilangan bulat dengan pemisah ribuan gaya Indonesia."""
    return f"{int(value):,}".replace(",", ".")


def _iso_date(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).date().isoformat()


# ---------------------------------------------------------------------------
# 1. Pembersihan tingkat transaksi
# ---------------------------------------------------------------------------
def clean_transactions(transactions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Bersihkan data transaksi dan kembalikan statistik pembersihan.

    Catatan penting: ``jam`` tidak dipakai untuk agregasi harian. Baris dengan
    jam kosong tetap dipertahankan selama tanggal dan total valid.
    """
    df = transactions.copy()
    df.columns = [str(column).strip() for column in df.columns]
    rows_input = len(df)

    # Status: hanya penjualan selesai yang dihitung.
    rows_after_status = rows_input
    excluded_status = 0
    if "status" in df.columns:
        status = df["status"].astype("string").str.strip().str.lower()
        keep = status.eq("selesai").fillna(False)
        excluded_status = int((~keep).sum())
        df = df.loc[keep].copy()
        rows_after_status = len(df)

    # Duplikat persis tidak boleh dihitung dua kali.
    before_dedup = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = before_dedup - len(df)

    # Tanggal dan total adalah kunci validitas agregasi harian.
    if DATE_COLUMN not in df.columns:
        raise ValueError(f"Kolom '{DATE_COLUMN}' tidak ditemukan pada data transaksi.")
    if "total" not in df.columns:
        raise ValueError("Kolom 'total' tidak ditemukan pada data transaksi.")

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    df["total"] = _to_numeric(df["total"])
    if "jumlah" in df.columns:
        df["jumlah"] = _to_numeric(df["jumlah"])
    else:
        df["jumlah"] = np.nan

    # Topping kosong berarti pelanggan tidak menambah topping, bukan data hilang.
    topping_filled = 0
    if "topping" in df.columns:
        topping = df["topping"].astype("string").str.strip().fillna("")
        missing_topping = topping.eq("") | topping.str.lower().isin(
            {"nan", "none", "null"}
        )
        topping_filled = int(missing_topping.sum())
        df["topping"] = topping.mask(missing_topping, TOPPING_MISSING_LABEL)
    else:
        df["topping"] = TOPPING_MISSING_LABEL

    # Hitung jam kosong, tetapi JANGAN membuang barisnya dari agregasi harian.
    jam_missing = 0
    if "jam" in df.columns:
        jam = df["jam"].astype("string").str.strip()
        jam_missing = int((jam.isna() | jam.eq("")).sum())
    else:
        df["jam"] = pd.NA

    # Baris dengan tanggal/total tidak valid tidak dapat dipakai untuk agregasi.
    valid_daily = (
        df[DATE_COLUMN].notna()
        & df["total"].notna()
        & df["total"].ge(0)
    )
    invalid_daily_rows = int((~valid_daily).sum())
    df = df.loc[valid_daily].copy()
    jam_missing_retained = 0
    if "jam" in df.columns:
        jam = df["jam"].astype("string").str.strip()
        jam_missing_retained = int((jam.isna() | jam.eq("")).sum())

    stats = {
        "rows_input": rows_input,
        "rows_after_status_filter": rows_after_status,
        "excluded_non_selesai": excluded_status,
        "duplicates_removed": duplicates_removed,
        "topping_filled": topping_filled,
        "jam_missing_input": jam_missing,
        "jam_missing_retained": jam_missing_retained,
        "invalid_daily_rows": invalid_daily_rows,
        "rows_used_for_daily": len(df),
    }
    return df.sort_values([DATE_COLUMN, "jam"], na_position="last").reset_index(drop=True), stats


# ---------------------------------------------------------------------------
# 2. Agregasi harian
# ---------------------------------------------------------------------------
def aggregate_daily(transactions: pd.DataFrame) -> pd.DataFrame:
    """Agregasi transaksi menjadi satu baris per tanggal.

    ``jam`` sengaja tidak difilter. Selama tanggal dan total valid, transaksi
    dengan jam kosong tetap menyumbang omzet dan porsi harian.
    """
    if "hari_hujan" not in transactions.columns:
        transactions = transactions.copy()
        transactions["hari_hujan"] = pd.NA

    daily = (
        transactions.groupby(DATE_COLUMN, as_index=False)
        .agg(
            total_penjualan_tercatat=("total", "sum"),
            jumlah_porsi_tercatat=("jumlah", lambda values: values.sum(min_count=1)),
            jumlah_transaksi=("total", "size"),
            hari_hujan=("hari_hujan", _daily_rain),
        )
        .sort_values(DATE_COLUMN)
        .reset_index(drop=True)
    )
    return daily


# ---------------------------------------------------------------------------
# 3. Kalender harian + aturan status kualitas
# ---------------------------------------------------------------------------
def build_daily_calendar(
    daily: pd.DataFrame,
    quality: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Gabungkan agregasi harian dengan status kualitas dan terapkan aturan target."""
    quality = quality.copy()
    quality.columns = [str(column).strip() for column in quality.columns]
    if DATE_COLUMN not in quality.columns:
        raise ValueError(f"Kolom '{DATE_COLUMN}' tidak ditemukan pada kualitas_harian.csv.")
    if "status_hari" not in quality.columns:
        raise ValueError("Kolom 'status_hari' tidak ditemukan pada kualitas_harian.csv.")

    quality[DATE_COLUMN] = pd.to_datetime(quality[DATE_COLUMN], errors="coerce")
    quality = quality.loc[quality[DATE_COLUMN].notna()].copy()
    if quality[DATE_COLUMN].duplicated().any():
        duplicates = quality.loc[quality[DATE_COLUMN].duplicated(), DATE_COLUMN]
        raise ValueError(
            "kualitas_harian.csv memiliki tanggal duplikat: "
            + ", ".join(_iso_date(value) or "?" for value in duplicates.head(10))
        )

    quality["status_hari"] = quality["status_hari"].astype("string").str.strip().str.lower()
    unknown_status = sorted(set(quality["status_hari"].dropna()) - VALID_STATUSES)
    if unknown_status:
        raise ValueError(
            "Status hari tidak dikenal: " + ", ".join(unknown_status)
        )

    if "jumlah_transaksi" in quality.columns:
        quality = quality.rename(columns={"jumlah_transaksi": "jumlah_transaksi_kualitas"})
    else:
        quality["jumlah_transaksi_kualitas"] = np.nan
    if "libur_kuliah" not in quality.columns:
        quality["libur_kuliah"] = 0

    if daily.empty:
        raise ValueError(
            "Tidak ada transaksi valid untuk agregasi harian. "
            "Periksa kolom tanggal/total pada transaksi_bersih.csv."
        )
    if quality.empty:
        raise ValueError(
            "kualitas_harian.csv tidak memiliki tanggal valid."
        )

    start = min(daily[DATE_COLUMN].min(), quality[DATE_COLUMN].min())
    end = max(daily[DATE_COLUMN].max(), quality[DATE_COLUMN].max())
    if pd.isna(start) or pd.isna(end):
        raise ValueError("Tidak ada tanggal valid pada data transaksi atau kualitas harian.")

    calendar = pd.DataFrame(
        {DATE_COLUMN: pd.date_range(start=start, end=end, freq="D")}
    )
    merged = calendar.merge(daily, on=DATE_COLUMN, how="left").merge(
        quality[
            [
                DATE_COLUMN,
                "status_hari",
                "libur_kuliah",
                "jumlah_transaksi_kualitas",
            ]
        ],
        on=DATE_COLUMN,
        how="left",
    )

    quality_missing_dates = int(merged["status_hari"].isna().sum())
    merged["status_hari"] = merged["status_hari"].fillna(STATUS_MISSING)
    merged["libur_kuliah"] = (
        pd.to_numeric(merged["libur_kuliah"], errors="coerce").fillna(0).astype(int)
    )
    merged["jumlah_transaksi_kualitas"] = (
        pd.to_numeric(merged["jumlah_transaksi_kualitas"], errors="coerce")
        .fillna(0)
        .astype(int)
    )

    merged = merged.sort_values(DATE_COLUMN).reset_index(drop=True)

    closed = merged["status_hari"].eq(STATUS_CLOSED)
    missing = merged["status_hari"].eq(STATUS_MISSING)
    partial = merged["status_hari"].eq(STATUS_PARTIAL)
    complete = merged["status_hari"].eq(STATUS_COMPLETE)

    # Simpan nilai yang benar-benar tercatat untuk audit.
    merged["total_penjualan_tercatat"] = pd.to_numeric(
        merged["total_penjualan_tercatat"], errors="coerce"
    )
    merged["jumlah_porsi_tercatat"] = pd.to_numeric(
        merged["jumlah_porsi_tercatat"], errors="coerce"
    )

    # Target model:
    # - tutup    -> 0 (penjualan nol sebenarnya)
    # - hilang   -> NaN (JANGAN 0)
    # - sebagian -> NaN (dikeluarkan dari training)
    # - lengkap  -> nilai tercatat
    total_model = merged["total_penjualan_tercatat"].copy()
    porsi_model = merged["jumlah_porsi_tercatat"].copy()
    total_model = total_model.mask(closed, 0.0).mask(missing | partial, np.nan)
    porsi_model = porsi_model.mask(closed, 0.0).mask(missing | partial, np.nan)

    merged[TARGET_COLUMN] = total_model
    merged["jumlah_porsi"] = porsi_model

    # Indikator hujan. Hari tutup/hilang tidak punya transaksi, jadi nilai hujan
    # tidak teramati; untuk model diisi 0 dan status hari tetap menjelaskan kondisinya.
    merged["hari_hujan_teramati"] = merged["hari_hujan"].notna().astype(int)
    merged["hari_hujan"] = (
        pd.to_numeric(merged["hari_hujan"], errors="coerce").fillna(0).astype(int)
    )

    # Jumlah transaksi aktual: 0 untuk hari tutup, NaN untuk hari hilang.
    merged["jumlah_transaksi"] = pd.to_numeric(
        merged["jumlah_transaksi"], errors="coerce"
    )
    merged.loc[closed, "jumlah_transaksi"] = 0
    merged.loc[missing, "jumlah_transaksi"] = np.nan

    merged["is_closed"] = closed.astype(int)
    merged["is_missing"] = missing.astype(int)
    merged["is_partial"] = partial.astype(int)
    merged["is_valid_target"] = (
        (complete & merged["total_penjualan_tercatat"].notna()) | closed
    ).astype(int)

    # Audit kontradiksi status vs isi data.
    closed_with_rows = int(
        (closed & merged["total_penjualan_tercatat"].notna()).sum()
    )
    missing_with_rows = int(
        (missing & merged["total_penjualan_tercatat"].notna()).sum()
    )
    complete_without_rows = int(
        (complete & merged["total_penjualan_tercatat"].isna()).sum()
    )
    rain_unobserved_complete = int(
        (complete & merged["hari_hujan_teramati"].eq(0)).sum()
    )

    ordered_columns = [
        DATE_COLUMN,
        TARGET_COLUMN,
        "jumlah_porsi",
        "total_penjualan_tercatat",
        "jumlah_porsi_tercatat",
        "jumlah_transaksi",
        "jumlah_transaksi_kualitas",
        "hari_hujan",
        "hari_hujan_teramati",
        "status_hari",
        "libur_kuliah",
        "is_closed",
        "is_missing",
        "is_partial",
        "is_valid_target",
    ]
    merged = merged[ordered_columns]

    stats = {
        "quality_missing_dates_filled_as_missing": quality_missing_dates,
        "status_counts": {
            key: int(value)
            for key, value in merged["status_hari"].value_counts().items()
        },
        "closed_with_rows": closed_with_rows,
        "missing_with_rows": missing_with_rows,
        "complete_without_rows": complete_without_rows,
        "rain_unobserved_complete": rain_unobserved_complete,
    }
    return merged, stats


# ---------------------------------------------------------------------------
# 4. Feature engineering deret waktu
# ---------------------------------------------------------------------------
def add_time_series_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan fitur kalender, lag, rolling mean, dan indikator operasional.

    Anti-leakage:
    - ``lag_k`` memakai ``shift(k)`` sehingga hanya nilai masa lalu.
    - ``rolling_mean_7`` memakai target yang sudah di-shift 1 hari, lalu
      dihitung pada 7 hari sebelumnya. Nilai target hari ini tidak pernah masuk.
    """
    df = daily.sort_values(DATE_COLUMN).reset_index(drop=True).copy()

    df["day_of_week"] = df[DATE_COLUMN].dt.dayofweek.astype(int)
    df["is_weekend"] = df["day_of_week"].ge(5).astype(int)
    df["day_of_month"] = df[DATE_COLUMN].dt.day.astype(int)
    df["month"] = df[DATE_COLUMN].dt.month.astype(int)

    for lag in (1, 2, 3, 7):
        df[f"lag_{lag}"] = df[TARGET_COLUMN].shift(lag)

    # shift(1) penting: rolling hanya melihat t-1 sampai t-7, bukan t.
    df["rolling_mean_7"] = (
        df[TARGET_COLUMN]
        .shift(1)
        .rolling(window=7, min_periods=7)
        .mean()
    )
    return df


def build_model_dataset(
    featured: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Buang baris yang tidak bisa dipakai untuk training dan siapkan dataset."""
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required if column not in featured.columns]
    if missing_columns:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing_columns)
        )

    rows_before = len(featured)
    target_missing = int(featured[TARGET_COLUMN].isna().sum())
    feature_missing = int(featured[FEATURE_COLUMNS].isna().any(axis=1).sum())

    model_df = featured.dropna(subset=required).copy()
    model_df = model_df.sort_values(DATE_COLUMN).reset_index(drop=True)

    columns = [DATE_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN, "status_hari"]
    model_df = model_df[columns]

    stats = {
        "rows_before_drop": rows_before,
        "rows_after_drop": len(model_df),
        "rows_dropped": rows_before - len(model_df),
        "target_missing_rows": target_missing,
        "feature_missing_rows": feature_missing,
        "date_min": _iso_date(model_df[DATE_COLUMN].min()),
        "date_max": _iso_date(model_df[DATE_COLUMN].max()),
    }
    return model_df, stats


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main() -> None:
    ensure_directories()

    transaction_path = resolve_data_file(TRANSACTION_FILE.name)
    quality_path = resolve_data_file(QUALITY_FILE.name)

    print("=" * 78)
    print("PREPROCESSING PENJUALAN HARIAN - PISANG KEJU KAISAR")
    print("=" * 78)
    print(f"Transaksi : {transaction_path}")
    print(f"Kualitas  : {quality_path}")

    transactions_raw = pd.read_csv(transaction_path)
    quality_raw = pd.read_csv(quality_path)

    transactions, cleaning_stats = clean_transactions(transactions_raw)
    daily_observed = aggregate_daily(transactions)
    daily, calendar_stats = build_daily_calendar(daily_observed, quality_raw)
    featured = add_time_series_features(daily)
    model_df, dataset_stats = build_model_dataset(featured)

    # Simpan transaksi yang sudah dibersihkan (topping terisi).
    transactions.to_csv(CLEAN_TRANSACTION_FILE, index=False)
    # Simpan kalender harian lengkap (termasuk hari tutup/hilang/sebagian).
    daily.to_csv(DAILY_FILE, index=False)
    # Simpan dataset siap latih (hanya baris dengan fitur dan target lengkap).
    model_df.to_csv(DATASET_FILE, index=False)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "transactions": str(transaction_path),
            "quality": str(quality_path),
        },
        "cleaning": cleaning_stats,
        "calendar": calendar_stats,
        "dataset": dataset_stats,
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "outputs": {
            "clean_transactions": str(CLEAN_TRANSACTION_FILE),
            "daily_sales": str(DAILY_FILE),
            "dataset_model": str(DATASET_FILE),
        },
        "notes": [
            "Topping kosong diisi 'tanpa topping' karena bukan data hilang.",
            "Baris dengan jam kosong tetap dipakai untuk agregasi harian.",
            "Hari tutup dipertahankan sebagai penjualan 0.",
            "Hari hilang dan sebagian diberi target NaN dan tidak masuk training.",
            "Lag dan rolling mean hanya memakai nilai masa lalu (shift).",
        ],
    }
    with PREPROCESS_SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("-" * 78)
    print(f"Baris transaksi dibaca                     : {_fmt_int(cleaning_stats['rows_input'])}")
    print(f"Topping kosong -> 'tanpa topping'          : {_fmt_int(cleaning_stats['topping_filled'])}")
    print(f"Baris dengan jam kosong (tetap diikutkan)  : {_fmt_int(cleaning_stats['jam_missing_retained'])}")
    print(f"Baris tanggal/total tidak valid (dibuang)  : {_fmt_int(cleaning_stats['invalid_daily_rows'])}")
    print(f"Baris dipakai untuk agregasi harian        : {_fmt_int(cleaning_stats['rows_used_for_daily'])}")
    print("-" * 78)
    status_counts = calendar_stats["status_counts"]
    print("Status hari:")
    for status in (STATUS_COMPLETE, STATUS_CLOSED, STATUS_MISSING, STATUS_PARTIAL):
        print(f"  - {status:<8}: {_fmt_int(status_counts.get(status, 0))} hari")
    print("-" * 78)
    print(f"Dataset model (siap latih)                 : {_fmt_int(dataset_stats['rows_after_drop'])} baris")
    print(f"Baris dibuang (target/fitur NaN)           : {_fmt_int(dataset_stats['rows_dropped'])}")
    print(f"Rentang dataset model                      : {dataset_stats['date_min']} s.d. {dataset_stats['date_max']}")
    print(f"Fitur ({len(FEATURE_COLUMNS)}): {', '.join(FEATURE_COLUMNS)}")
    print("-" * 78)
    print(f"Disimpan: {CLEAN_TRANSACTION_FILE}")
    print(f"Disimpan: {DAILY_FILE}")
    print(f"Disimpan: {DATASET_FILE}")
    print(f"Disimpan: {PREPROCESS_SUMMARY_FILE}")
    print("=" * 78)


if __name__ == "__main__":
    main()
