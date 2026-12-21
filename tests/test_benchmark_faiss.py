"""Mali eksperiment od početka do kraja (traži faiss-cpu)."""
import csv

import pytest

faiss = pytest.importorskip("faiss")

from ann_bench.benchmark import run_experiment  # noqa: E402

CFG = {
    "dataset": {"name": "random", "n_base": 5000, "n_queries": 100, "dim": 32, "n_clusters": 20},
    "k": 10, "threads": 1, "repeats": 1, "latency_queries": 10, "max_train": 5000,
    "indexes": [
        {"name": "Flat", "factory": "Flat"},
        {"name": "IVF64,Flat", "factory": "IVF64,Flat", "param": "nprobe", "values": [1, 64]},
        {"name": "HNSW16", "factory": "HNSW16", "build": {"efConstruction": 40},
         "param": "efSearch", "values": [16, 128]},
        {"name": "IVF64,PQ8", "factory": "IVF64,PQ8", "param": "nprobe", "values": [8]},
        {"name": "IVF64,PQ8 + Refine", "factory": "IVF64,PQ8,RFlat", "param": "nprobe", "values": [64],
         "search_params": {"k_factor": 8}},
        {"name": "IVF64_HNSW16,Flat", "factory": "IVF64_HNSW16,Flat", "param": "nprobe", "values": [64],
         "search_params": {"quantizer_efSearch": 64}},
    ],
}


def test_small_experiment(tmp_path):
    cfg = dict(CFG, output=str(tmp_path / "r_{timestamp}.csv"))
    events = []
    path = run_experiment(cfg, events.append)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by = {(r["index"], r["params"]): float(r["recall"]) for r in rows}

    assert by[("Flat", "–")] == 1.0
    assert by[("IVF64,Flat", "nprobe=64")] == 1.0            # sve grupe = tačna pretraga
    assert by[("IVF64,Flat", "nprobe=1")] <= by[("IVF64,Flat", "nprobe=64")]
    assert by[("HNSW16", "efSearch=128")] > 0.9
    assert by[("IVF64,PQ8 + Refine", "nprobe=64, k_factor=8")] >= by[("IVF64,PQ8", "nprobe=8")]
    assert by[("IVF64_HNSW16,Flat", "nprobe=64, quantizer_efSearch=64")] > 0.95
    assert not any(e["type"] == "step" and e["status"] == "error" for e in events)
    assert all(float(r["qps"]) > 0 and float(r["memory_mb"]) > 0 for r in rows)


def test_plots(tmp_path):
    pytest.importorskip("matplotlib")
    from ann_bench.plots import make_all
    cfg = dict(CFG, output=str(tmp_path / "r_{timestamp}.csv"))
    path = run_experiment(cfg)
    made = make_all(path, str(tmp_path), 0.9)
    assert any(p.endswith("_odziv_qps.png") for p in made)
