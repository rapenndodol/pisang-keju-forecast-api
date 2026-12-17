"""REST API FastAPI untuk forecasting penjualan 7 hari ke depan.

Endpoint:
    GET  /health           -> status server, model, dan versi API.
    GET  /forecast/default -> prediksi dari 7 hari terakhir daily_sales.csv.
    POST /forecast         -> prediksi dari history yang dikirim client.

Jalankan dari root proyek:
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

try:  # dipakai saat `uvicorn src.api:app`
    from .config import (
        DAILY_FILE,
        DATE_COLUMN,
        FORECAST_HORIZON,
        MODEL_FILE,
        TARGET_COLUMN,
    )
    from .predict import load_history, load_model_bundle, predict_next_days
except ImportError:  # dipakai saat `python src/api.py`
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import (  # type: ignore[no-redef]
        DAILY_FILE,
        DATE_COLUMN,
        FORECAST_HORIZON,
        MODEL_FILE,
        TARGET_COLUMN,
    )
    from src.predict import (  # type: ignore[no-redef]
        load_history,
        load_model_bundle,
        predict_next_days,
    )

logger = logging.getLogger(__name__)

API_VERSION = "1.0.0"
APP_TITLE = "API Forecasting Penjualan Harian"
APP_DESCRIPTION = (
    "REST API untuk menyajikan estimasi penjualan harian 7 hari ke depan "
    "dari model RandomForestRegressor yang sudah dilatih. "
    "Seluruh angka berasal dari data contoh (sintetis), bukan data aktual UMKM."
)
LABEL = "Estimasi"
KETERANGAN_DATA = "Data contoh"

HARI_INDONESIA = (
    "Senin",
    "Selasa",
    "Rabu",
    "Kamis",
    "Jumat",
    "Sabtu",
    "Minggu",
)
BINARY_FIELDS = {"hari_hujan", "libur_kuliah", "is_closed"}
FIELD_LABELS = {
    "history": "Data historis",
    "future_conditions": "Kondisi masa depan (future_conditions)",
    "tanggal": "Tanggal",
    "total_penjualan": "Total penjualan",
    "hari_hujan": "Hari hujan",
    "libur_kuliah": "Libur kuliah",
    "is_closed": "Status tutup (is_closed)",
}


# ---------------------------------------------------------------------------
# Model Pydantic (validasi input ketat)
# ---------------------------------------------------------------------------
class HistoryItem(BaseModel):
    """Satu hari data historis penjualan."""

    model_config = ConfigDict(strict=True, extra="forbid")

    tanggal: str
    total_penjualan: float = Field(ge=0, allow_inf_nan=False)
    hari_hujan: int = Field(ge=0, le=1)
    libur_kuliah: int = Field(ge=0, le=1)
    is_closed: int = Field(ge=0, le=1)

    @field_validator("tanggal")
    @classmethod
    def validasi_tanggal(cls, value: str) -> str:
        return _validasi_format_tanggal(value)


class FutureCondition(BaseModel):
    """Kondisi satu hari ke depan. Field yang tidak dikirim bernilai 0."""

    model_config = ConfigDict(strict=True, extra="forbid")

    hari_hujan: int = Field(default=0, ge=0, le=1)
    libur_kuliah: int = Field(default=0, ge=0, le=1)
    is_closed: int = Field(default=0, ge=0, le=1)


class ForecastRequest(BaseModel):
    """Payload POST /forecast."""

    model_config = ConfigDict(strict=True, extra="forbid")

    history: list[HistoryItem]
    future_conditions: list[FutureCondition] | None = None

    @field_validator("history")
    @classmethod
    def validasi_history(cls, value: list[HistoryItem]) -> list[HistoryItem]:
        if len(value) < FORECAST_HORIZON:
            raise ValueError(
                "Data historis minimal harus berisi 7 hari terakhir."
            )

        parsed_dates = [date.fromisoformat(item.tanggal) for item in value]
        if len(set(parsed_dates)) != len(parsed_dates):
            raise ValueError(
                "Tanggal pada data historis tidak boleh duplikat."
            )

        ordered = sorted(parsed_dates)
        last_seven = ordered[-FORECAST_HORIZON:]
        for sebelumnya, berikutnya in zip(last_seven, last_seven[1:]):
            if (berikutnya - sebelumnya).days != 1:
                raise ValueError(
                    "Data historis harus berisi 7 hari terakhir yang berurutan "
                    "tanpa tanggal yang terlewat."
                )
        return value

    @field_validator("future_conditions")
    @classmethod
    def validasi_future_conditions(
        cls, value: list[FutureCondition] | None
    ) -> list[FutureCondition] | None:
        if value is not None and len(value) != FORECAST_HORIZON:
            raise ValueError(
                "future_conditions harus berisi tepat 7 hari. "
                "Kosongkan field ini bila ingin memakai nilai default 0."
            )
        return value


class ForecastItemResponse(BaseModel):
    tanggal: str
    hari: str
    prediksi_penjualan: int
    hari_hujan: int
    libur_kuliah: int
    is_closed: int


class ForecastResponse(BaseModel):
    label: str
    keterangan_data: str
    model_name: str
    total_prediksi_7_hari: int
    forecast: list[ForecastItemResponse]
    history_terakhir: str
    sumber_data: str
    version: str


# ---------------------------------------------------------------------------
# Utilitas validasi
# ---------------------------------------------------------------------------
def _validasi_format_tanggal(value: str) -> str:
    """Pastikan tanggal berupa teks ISO YYYY-MM-DD yang benar-benar valid."""
    if not isinstance(value, str):
        raise ValueError("Tanggal harus berupa teks berformat YYYY-MM-DD.")
    if len(value) != 10:
        raise ValueError(
            f"Format tanggal '{value}' tidak valid. Gunakan format YYYY-MM-DD."
        )
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(
            f"Format tanggal '{value}' tidak valid. Gunakan format YYYY-MM-DD."
        ) from exc
    if parsed.isoformat() != value:
        raise ValueError(
            f"Format tanggal '{value}' tidak valid. Gunakan format YYYY-MM-DD."
        )
    return value


def _parse_binary_csv(
    value: str | None,
    name: str,
    expected: int = FORECAST_HORIZON,
) -> list[int] | None:
    """Ubah query string '0,1,...' menjadi list 0/1 sepanjang ``expected``."""
    if value is None:
        return None

    parts = [part.strip() for part in value.split(",")]
    if len(parts) != expected:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Parameter '{name}' harus berisi {expected} nilai 0/1 "
                f"dipisahkan koma, contoh: {','.join(['0'] * expected)}."
            ),
        )

    parsed: list[int] = []
    for posisi, part in enumerate(parts, start=1):
        if part == "":
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Parameter '{name}' memiliki nilai kosong pada posisi "
                    f"{posisi}."
                ),
            )
        if part not in {"0", "1"}:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Parameter '{name}' hanya boleh berisi 0 atau 1. "
                    f"Nilai '{part}' tidak valid."
                ),
            )
        parsed.append(int(part))
    return parsed


def _field_label(loc: tuple[Any, ...]) -> str:
    """Buat label field yang mudah dibaca dari lokasi error Pydantic."""
    parts = [part for part in loc if part not in ("body", "query", "path")]
    if not parts:
        return "Input"

    if parts[0] == "history":
        if len(parts) == 1:
            return "Data historis"
        if isinstance(parts[1], int):
            if len(parts) == 2:
                return f"Data historis ke-{parts[1] + 1}"
            field = FIELD_LABELS.get(str(parts[2]), str(parts[2]))
            return f"{field} pada data historis ke-{parts[1] + 1}"
        return "Data historis"

    if parts[0] == "future_conditions":
        if len(parts) == 1:
            return "Kondisi masa depan (future_conditions)"
        if isinstance(parts[1], int):
            if len(parts) == 2:
                return f"Kondisi masa depan ke-{parts[1] + 1}"
            field = FIELD_LABELS.get(str(parts[2]), str(parts[2]))
            return f"{field} pada future_conditions ke-{parts[1] + 1}"
        return "Kondisi masa depan (future_conditions)"

    return FIELD_LABELS.get(str(parts[-1]), str(parts[-1]))


def _pesan_error_validasi(error: dict[str, Any]) -> str:
    """Terjemahkan satu error Pydantic menjadi pesan berbahasa Indonesia."""
    loc = tuple(error.get("loc", ()))
    label = _field_label(loc)
    tipe = str(error.get("type", ""))
    field = str(loc[-1]) if loc else ""
    msg = str(error.get("msg", ""))

    if tipe == "missing":
        if field == "history":
            return "Data historis wajib diisi."
        if loc == ("body",):
            return "Body request wajib diisi."
        return f"{label} wajib diisi."

    if tipe == "value_error":
        pesan = msg.removeprefix("Value error, ").strip()
        return pesan or f"{label} tidak valid."

    if tipe in {"int_type", "int_parsing", "int_from_float"}:
        if field in BINARY_FIELDS:
            return f"{label} harus bernilai 0 atau 1."
        return f"{label} harus berupa bilangan bulat."

    if tipe in {"float_type", "float_parsing", "decimal_type", "decimal_parsing"}:
        return f"{label} harus berupa angka yang valid."

    if tipe in {"greater_than_equal", "greater_than"}:
        if field == TARGET_COLUMN:
            return "Total penjualan tidak boleh negatif."
        return f"{label} nilainya terlalu kecil."

    if tipe in {"less_than_equal", "less_than"}:
        if field in BINARY_FIELDS:
            return f"{label} harus bernilai 0 atau 1."
        return f"{label} nilainya terlalu besar."

    if tipe in {"string_type", "string_unicode"}:
        return f"{label} harus berupa teks."

    if tipe in {"list_type", "tuple_type", "set_type"}:
        return f"{label} harus berupa daftar."

    if tipe in {"model_type", "model_attributes_type", "dict_type"}:
        return f"Format {label} tidak valid."

    if tipe == "extra_forbidden":
        return f"Field '{field}' tidak dikenali."

    if tipe == "json_invalid":
        return "Body JSON tidak valid."

    if tipe == "bool_type":
        return f"{label} harus bernilai 0 atau 1."

    return f"{label} tidak valid."


# ---------------------------------------------------------------------------
# Pemuatan model dan data
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _get_model_bundle() -> dict[str, Any]:
    """Muat model sekali, lalu pakai ulang untuk semua request."""
    return load_model_bundle(MODEL_FILE)


def _model_name(bundle: dict[str, Any]) -> str:
    nama = bundle.get("model_name")
    if nama:
        return str(nama)
    model = bundle.get("model")
    return type(model).__name__ if model is not None else "Tidak diketahui"


def _load_default_history() -> pd.DataFrame:
    """Ambil 7 hari terakhir dari data/processed/daily_sales.csv."""
    history = load_history(DAILY_FILE)
    history[DATE_COLUMN] = pd.to_datetime(history[DATE_COLUMN], errors="coerce")
    history = (
        history.dropna(subset=[DATE_COLUMN])
        .sort_values(DATE_COLUMN)
        .drop_duplicates(subset=[DATE_COLUMN], keep="last")
    )
    if len(history) < FORECAST_HORIZON:
        raise ValueError(
            "Data historis pada daily_sales.csv minimal harus berisi "
            "7 hari terakhir."
        )
    return history.tail(FORECAST_HORIZON).reset_index(drop=True)


def _susun_response(
    result: pd.DataFrame,
    bundle: dict[str, Any],
    last_history_date: date,
    sumber_data: str,
) -> dict[str, Any]:
    """Ubah DataFrame hasil predict.py menjadi format JSON API."""
    forecast: list[dict[str, Any]] = []
    for row in result.itertuples(index=False):
        tanggal_prediksi = pd.Timestamp(row.tanggal).date()
        is_closed = int(row.is_closed)
        prediksi = (
            0
            if is_closed == 1
            else max(0, int(round(float(row.prediksi_total_penjualan))))
        )
        forecast.append(
            {
                "tanggal": tanggal_prediksi.isoformat(),
                "hari": HARI_INDONESIA[tanggal_prediksi.weekday()],
                "prediksi_penjualan": prediksi,
                "hari_hujan": int(row.hari_hujan),
                "libur_kuliah": int(row.libur_kuliah),
                "is_closed": is_closed,
            }
        )

    return {
        "label": LABEL,
        "keterangan_data": KETERANGAN_DATA,
        "model_name": _model_name(bundle),
        "total_prediksi_7_hari": int(
            sum(item["prediksi_penjualan"] for item in forecast)
        ),
        "forecast": forecast,
        "history_terakhir": last_history_date.isoformat(),
        "sumber_data": sumber_data,
        "version": API_VERSION,
    }


# ---------------------------------------------------------------------------
# Aplikasi FastAPI
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    """Muat model saat startup agar request pertama tidak lambat."""
    try:
        _get_model_bundle()
    except Exception:  # pragma: no cover - bergantung pada artefak model
        logger.exception("Model gagal dimuat saat startup; /health akan melaporkannya.")
    yield


app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
)

_raw_origins = os.getenv("CORS_ORIGINS", "*").strip()
_origins = [origin.strip() for origin in _raw_origins.split(",") if origin.strip()]
if not _origins:
    _origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials="*" not in _origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Kembalikan error validasi 422 dengan pesan berbahasa Indonesia."""
    pesan: list[str] = []
    detail: list[dict[str, str]] = []
    for error in exc.errors():
        terjemahan = _pesan_error_validasi(error)
        if terjemahan not in pesan:
            pesan.append(terjemahan)
        detail.append(
            {
                "field": _field_label(tuple(error.get("loc", ()))),
                "message": terjemahan,
            }
        )

    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "message": " ".join(pesan) or "Input tidak valid.",
            "errors": detail,
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request, exc: HTTPException
) -> JSONResponse:
    """Format error HTTP (misalnya query parameter salah) secara konsisten."""
    detail = exc.detail
    if isinstance(detail, dict):
        content = {"status": "error", **detail}
    else:
        content = {"status": "error", "message": str(detail)}
    return JSONResponse(
        status_code=exc.status_code,
        content=content,
        headers=exc.headers,
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    """Kesalahan data dari predict.py dikembalikan sebagai HTTP 400."""
    return JSONResponse(
        status_code=400,
        content={"status": "error", "message": str(exc)},
    )


@app.exception_handler(FileNotFoundError)
async def file_not_found_handler(
    request: Request, exc: FileNotFoundError
) -> JSONResponse:
    """Artefak model/data yang hilang dikembalikan sebagai HTTP 503."""
    return JSONResponse(
        status_code=503,
        content={
            "status": "error",
            "message": f"Berkas yang dibutuhkan tidak ditemukan: {exc}",
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Jangan pernah membocorkan traceback ke client."""
    logger.exception("Kesalahan internal saat memproses request.")
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "Terjadi kesalahan internal pada server. Silakan coba lagi.",
        },
    )


@app.get("/health", tags=["Health"], summary="Cek status server")
def health() -> Any:
    """Ping server sekaligus informasi model dan versi API."""
    try:
        bundle = _get_model_bundle()
    except Exception as exc:
        logger.exception("Model gagal dimuat saat pengecekan health.")
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "message": f"Server aktif, tetapi model gagal dimuat: {exc}",
                "model_name": None,
                "model_loaded": False,
                "version": API_VERSION,
                "api_version": API_VERSION,
                "forecast_horizon": FORECAST_HORIZON,
                "server_time": datetime.now(timezone.utc).isoformat(),
            },
        )

    return {
        "status": "ok",
        "message": "Server aktif",
        "model_name": _model_name(bundle),
        "model_loaded": True,
        "version": API_VERSION,
        "api_version": API_VERSION,
        "forecast_horizon": FORECAST_HORIZON,
        "server_time": datetime.now(timezone.utc).isoformat(),
    }


@app.get(
    "/forecast/default",
    response_model=ForecastResponse,
    tags=["Forecast"],
    summary="Prediksi 7 hari dari data historis default",
)
def forecast_default(
    rain: str | None = Query(
        default=None,
        description=(
            "Kondisi hujan 7 hari ke depan, 0/1 dipisahkan koma. "
            "Contoh: 0,1,0,0,0,0,0. Default semua 0."
        ),
    ),
    libur_kuliah: str | None = Query(
        default=None,
        description=(
            "Kondisi libur kuliah 7 hari ke depan, 0/1 dipisahkan koma. "
            "Default semua 0."
        ),
    ),
    closed: str | None = Query(
        default=None,
        description=(
            "Status tutup 7 hari ke depan, 0/1 dipisahkan koma. "
            "Default semua 0 (gerai buka)."
        ),
    ),
) -> dict[str, Any]:
    """Prediksi memakai 7 baris terakhir data/processed/daily_sales.csv."""
    rain_values = _parse_binary_csv(rain, "rain")
    libur_values = _parse_binary_csv(libur_kuliah, "libur_kuliah")
    closed_values = _parse_binary_csv(closed, "closed")

    bundle = _get_model_bundle()
    history = _load_default_history()
    last_history_date = pd.Timestamp(history[DATE_COLUMN].max()).date()

    result = predict_next_days(
        history=history,
        model_bundle=bundle,
        days=FORECAST_HORIZON,
        rain=rain_values,
        libur=libur_values,
        closed=closed_values,
    )
    return _susun_response(
        result=result,
        bundle=bundle,
        last_history_date=last_history_date,
        sumber_data="data/processed/daily_sales.csv",
    )


@app.post(
    "/forecast",
    response_model=ForecastResponse,
    tags=["Forecast"],
    summary="Prediksi 7 hari dari history yang dikirim client",
)
def forecast(payload: ForecastRequest) -> dict[str, Any]:
    """Terima history harian dan kondisi masa depan, lalu prediksi rekursif."""
    bundle = _get_model_bundle()

    history = pd.DataFrame(
        [
            {
                DATE_COLUMN: item.tanggal,
                TARGET_COLUMN: item.total_penjualan,
                "hari_hujan": item.hari_hujan,
                "libur_kuliah": item.libur_kuliah,
                "is_closed": item.is_closed,
            }
            for item in payload.history
        ]
    )
    history[DATE_COLUMN] = pd.to_datetime(
        history[DATE_COLUMN], format="%Y-%m-%d", errors="raise"
    )
    history = history.sort_values(DATE_COLUMN).reset_index(drop=True)
    last_history_date = pd.Timestamp(history[DATE_COLUMN].max()).date()

    if payload.future_conditions is None:
        rain_values = libur_values = closed_values = None
    else:
        rain_values = [item.hari_hujan for item in payload.future_conditions]
        libur_values = [item.libur_kuliah for item in payload.future_conditions]
        closed_values = [item.is_closed for item in payload.future_conditions]

    result = predict_next_days(
        history=history,
        model_bundle=bundle,
        days=FORECAST_HORIZON,
        rain=rain_values,
        libur=libur_values,
        closed=closed_values,
    )
    return _susun_response(
        result=result,
        bundle=bundle,
        last_history_date=last_history_date,
        sumber_data="request body",
    )


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(
        "src.api:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
