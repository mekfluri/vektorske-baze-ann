"""Čitanje CSV rezultata i izbor najboljih konfiguracija."""
from __future__ import annotations

import csv
import os

NUMERIC = ["recall", "qps", "latency_p50_ms", "latency_p95_ms", "memory_mb", "build_s",
           "n_base", "n_queries", "dim", "k", "threads", "repeats"]


def read_results(path: str) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for key in NUMERIC:
                if r.get(key) not in (None, ""):
                    r[key] = float(r[key])
            rows.append(r)
    return rows


def list_result_files(results_dir: str) -> list[dict]:
    if not os.path.isdir(results_dir):
        return []
    files = []
    for name in os.listdir(results_dir):
        if name.lower().endswith(".csv") and not name.startswith("tabela_"):
            p = os.path.join(results_dir, name)
            files.append({"name": name, "mtime": os.path.getmtime(p), "size": os.path.getsize(p)})
    return sorted(files, key=lambda x: x["mtime"], reverse=True)


def best_per_index(rows: list[dict], target: float) -> list[dict]:
    """Za svaki indeks: najbrža konfiguracija koja dostiže ciljni odziv."""
    best: dict[str, dict] = {}
    for r in rows:
        if r["recall"] + 1e-9 < target:
            continue
        cur = best.get(r["index"])
        if cur is None or r["qps"] > cur["qps"]:
            best[r["index"]] = r
    return sorted(best.values(), key=lambda r: -r["qps"])
