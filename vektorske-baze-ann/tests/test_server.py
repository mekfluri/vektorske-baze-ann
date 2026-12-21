"""Testovi API-ja bez Faiss-a (traži fastapi i httpx)."""
import csv
import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app import server  # noqa: E402
from ann_bench.benchmark import CSV_FIELDS  # noqa: E402

NAME = "test_api_rezultati.csv"


@pytest.fixture()
def client():
    path = os.path.join(server.RESULTS_DIR, NAME)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        base = dict(dataset="random", n_base=1000, n_queries=10, dim=8, k=10, threads=1, repeats=1,
                    timestamp="2026-01-01T00:00:00", latency_p50_ms=0.1, latency_p95_ms=0.2, build_s=0.5)
        w.writerow(dict(base, index="Flat", factory="Flat", params="–", sweep_param="", sweep_value="",
                        recall=1.0, qps=100, memory_mb=4.0))
        w.writerow(dict(base, index="HNSW32", factory="HNSW32", params="efSearch=16", sweep_param="efSearch",
                        sweep_value=16, recall=0.9, qps=900, memory_mb=5.0))
        w.writerow(dict(base, index="HNSW32", factory="HNSW32", params="efSearch=8", sweep_param="efSearch",
                        sweep_value=8, recall=0.8, qps=800, memory_mb=5.0))
    yield TestClient(server.app)
    os.remove(path)


def test_files_and_results(client):
    names = [f["name"] for f in client.get("/api/results/files").json()]
    assert NAME in names
    data = client.get("/api/results", params={"file": NAME}).json()
    assert len(data["rows"]) == 3
    pareto = {r["params"]: r["pareto"] for r in data["rows"]}
    assert pareto == {"–": True, "efSearch=16": True, "efSearch=8": False}


def test_bad_file_name(client):
    assert client.get("/api/results", params={"file": "../config/experiment.yaml"}).status_code == 400


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "ANN Benchmark" in r.text


def test_config_roundtrip(client):
    cfg = client.get("/api/config").json()
    assert any(ic["factory"] == "Flat" for ic in cfg["indexes"])
