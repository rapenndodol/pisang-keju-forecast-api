"""Pengujian otomatis REST API forecasting penjualan.

Jalankan dari root proyek:
    python -m pytest tests/test_api.py -v
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import DAILY_FILE

client = TestClient(app)

MANDATORY_KEYS = {
    "label",
    "keterangan_data",
    "model_name",
    "total_prediksi_7_hari",
    "forecast",
}
FORECAST_KEYS = {
    "tanggal",
    "hari",
    "prediksi_penjualan",
    "hari_hujan",
    "libur_kuliah",
    "is_closed",
}
HARI_VALID = {
    "Senin",
    "Selasa",
    "Rabu",
    "Kamis",
    "Jumat",
    "Sabtu",
    "Minggu",
}


@pytest.fixture(scope="module")
def history_payload() -> list[dict[str, object]]:
    """7 hari terakhir dari data historis default, siap dikirim ke POST."""
    data = pd.read_csv(DAILY_FILE).tail(7)
    return [
        {
            "tanggal": pd.Timestamp(row.tanggal).date().isoformat(),
            "total_penjualan": float(row.total_penjualan),
            "hari_hujan": int(row.hari_hujan),
            "libur_kuliah": int(row.libur_kuliah),
            "is_closed": int(row.is_closed),
        }
        for row in data.itertuples(index=False)
    ]


def _assert_forecast_shape(data: dict) -> None:
    assert MANDATORY_KEYS.issubset(data)
    assert data["label"] == "Estimasi"
    assert data["keterangan_data"] == "Data contoh"
    assert isinstance(data["model_name"], str) and data["model_name"]
    assert isinstance(data["total_prediksi_7_hari"], int)
    assert isinstance(data["forecast"], list)
    assert len(data["forecast"]) == 7

    total = 0
    tanggal_list: list[date] = []
    for item in data["forecast"]:
        assert set(item) == FORECAST_KEYS
        assert item["hari"] in HARI_VALID
        assert isinstance(item["prediksi_penjualan"], int)
        assert item["prediksi_penjualan"] >= 0
        assert item["hari_hujan"] in (0, 1)
        assert item["libur_kuliah"] in (0, 1)
        assert item["is_closed"] in (0, 1)
        if item["is_closed"] == 1:
            assert item["prediksi_penjualan"] == 0
        total += item["prediksi_penjualan"]
        tanggal_list.append(date.fromisoformat(item["tanggal"]))

    assert data["total_prediksi_7_hari"] == total
    for sebelumnya, berikutnya in zip(tanggal_list, tanggal_list[1:]):
        assert (berikutnya - sebelumnya).days == 1


def test_health_check() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_name"]
    assert data["version"]
    assert data["api_version"]
    assert data["forecast_horizon"] == 7


def test_forecast_default() -> None:
    response = client.get("/forecast/default")

    assert response.status_code == 200
    data = response.json()
    _assert_forecast_shape(data)
    assert data["sumber_data"] == "data/processed/daily_sales.csv"
    assert data["history_terakhir"] == "2026-10-31"


def test_forecast_default_with_query_conditions() -> None:
    response = client.get(
        "/forecast/default",
        params={
            "rain": "1,0,0,1,0,0,1",
            "libur_kuliah": "0,0,1,0,0,0,0",
            "closed": "0,0,0,0,0,0,1",
        },
    )

    assert response.status_code == 200
    data = response.json()
    _assert_forecast_shape(data)
    assert [item["hari_hujan"] for item in data["forecast"]] == [1, 0, 0, 1, 0, 0, 1]
    assert [item["libur_kuliah"] for item in data["forecast"]] == [0, 0, 1, 0, 0, 0, 0]
    assert [item["is_closed"] for item in data["forecast"]] == [0, 0, 0, 0, 0, 0, 1]
    assert data["forecast"][-1]["prediksi_penjualan"] == 0


def test_forecast_default_all_closed() -> None:
    response = client.get(
        "/forecast/default",
        params={"closed": "1,1,1,1,1,1,1"},
    )

    assert response.status_code == 200
    data = response.json()
    _assert_forecast_shape(data)
    assert all(item["is_closed"] == 1 for item in data["forecast"])
    assert all(item["prediksi_penjualan"] == 0 for item in data["forecast"])
    assert data["total_prediksi_7_hari"] == 0


def test_forecast_default_rejects_wrong_parameter_length() -> None:
    response = client.get("/forecast/default", params={"rain": "1,0"})

    assert response.status_code == 400
    data = response.json()
    assert data["status"] == "error"
    assert "rain" in data["message"]
    assert "7" in data["message"]


def test_forecast_default_rejects_non_binary_parameter() -> None:
    response = client.get(
        "/forecast/default",
        params={"libur_kuliah": "0,0,2,0,0,0,0"},
    )

    assert response.status_code == 400
    data = response.json()
    assert data["status"] == "error"
    assert "0 atau 1" in data["message"]


def test_forecast_dynamic_valid(history_payload: list[dict[str, object]]) -> None:
    payload = {
        "history": history_payload,
        "future_conditions": [
            {"hari_hujan": 1, "libur_kuliah": 0, "is_closed": 0}
            for _ in range(7)
        ],
    }

    response = client.post("/forecast", json=payload)

    assert response.status_code == 200
    data = response.json()
    _assert_forecast_shape(data)
    assert data["sumber_data"] == "request body"
    assert data["history_terakhir"] == "2026-10-31"
    assert all(item["hari_hujan"] == 1 for item in data["forecast"])
    assert all(item["is_closed"] == 0 for item in data["forecast"])


def test_forecast_dynamic_without_future_conditions(
    history_payload: list[dict[str, object]],
) -> None:
    response = client.post("/forecast", json={"history": history_payload})

    assert response.status_code == 200
    data = response.json()
    _assert_forecast_shape(data)
    assert all(item["hari_hujan"] == 0 for item in data["forecast"])
    assert all(item["libur_kuliah"] == 0 for item in data["forecast"])
    assert all(item["is_closed"] == 0 for item in data["forecast"])


def test_forecast_dynamic_forces_zero_on_closed_day(
    history_payload: list[dict[str, object]],
) -> None:
    payload = {
        "history": history_payload,
        "future_conditions": [
            {"is_closed": 1 if index == 6 else 0}
            for index in range(7)
        ],
    }

    response = client.post("/forecast", json=payload)

    assert response.status_code == 200
    data = response.json()
    _assert_forecast_shape(data)
    assert data["forecast"][-1]["is_closed"] == 1
    assert data["forecast"][-1]["prediksi_penjualan"] == 0


def test_forecast_rejects_less_than_seven_days(
    history_payload: list[dict[str, object]],
) -> None:
    response = client.post("/forecast", json={"history": history_payload[-6:]})

    assert response.status_code in (400, 422)
    data = response.json()
    assert data["status"] == "error"
    assert "minimal" in data["message"].lower()
    assert "7" in data["message"]


def test_forecast_rejects_empty_history() -> None:
    response = client.post("/forecast", json={"history": []})

    assert response.status_code in (400, 422)
    data = response.json()
    assert data["status"] == "error"
    assert "minimal" in data["message"].lower()


def test_forecast_rejects_empty_body() -> None:
    response = client.post("/forecast", json={})

    assert response.status_code in (400, 422)
    data = response.json()
    assert data["status"] == "error"
    assert "historis" in data["message"].lower()


def test_forecast_rejects_invalid_date(
    history_payload: list[dict[str, object]],
) -> None:
    history = [dict(item) for item in history_payload]
    history[-1]["tanggal"] = "2026-13-40"

    response = client.post("/forecast", json={"history": history})

    assert response.status_code in (400, 422)
    data = response.json()
    assert data["status"] == "error"
    assert "tanggal" in data["message"].lower()
    assert "YYYY-MM-DD" in data["message"]


def test_forecast_rejects_non_consecutive_dates(
    history_payload: list[dict[str, object]],
) -> None:
    history = [dict(item) for item in history_payload]
    history[-1]["tanggal"] = "2026-11-05"  # melewati beberapa tanggal

    response = client.post("/forecast", json={"history": history})

    assert response.status_code in (400, 422)
    data = response.json()
    assert data["status"] == "error"
    assert "berurutan" in data["message"].lower()


def test_forecast_rejects_invalid_binary_value(
    history_payload: list[dict[str, object]],
) -> None:
    history = [dict(item) for item in history_payload]
    history[-1]["hari_hujan"] = 2

    response = client.post("/forecast", json={"history": history})

    assert response.status_code in (400, 422)
    data = response.json()
    assert data["status"] == "error"
    assert "0 atau 1" in data["message"]


def test_forecast_rejects_negative_sales(
    history_payload: list[dict[str, object]],
) -> None:
    history = [dict(item) for item in history_payload]
    history[-1]["total_penjualan"] = -1

    response = client.post("/forecast", json={"history": history})

    assert response.status_code in (400, 422)
    data = response.json()
    assert data["status"] == "error"
    assert "negatif" in data["message"].lower()


def test_forecast_rejects_wrong_future_conditions_length(
    history_payload: list[dict[str, object]],
) -> None:
    payload = {
        "history": history_payload,
        "future_conditions": [{"hari_hujan": 0}] * 6,
    }

    response = client.post("/forecast", json=payload)

    assert response.status_code in (400, 422)
    data = response.json()
    assert data["status"] == "error"
    assert "tepat 7" in data["message"].lower()


def test_forecast_rejects_wrong_data_type(
    history_payload: list[dict[str, object]],
) -> None:
    history = [dict(item) for item in history_payload]
    history[-1]["total_penjualan"] = "seratus ribu"

    response = client.post("/forecast", json={"history": history})

    assert response.status_code in (400, 422)
    data = response.json()
    assert data["status"] == "error"
    assert "angka" in data["message"].lower()


def test_cors_header_is_present() -> None:
    response = client.get(
        "/health",
        headers={"Origin": "http://localhost:3000"},
    )

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") in (
        "*",
        "http://localhost:3000",
    )
