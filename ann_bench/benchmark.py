"""Glavna petlja eksperimenta.

Pokretanje iz komandne linije (iz korena projekta):

    python -m ann_bench.benchmark --config config/quick.yaml
    python -m ann_bench.benchmark --config config/experiment.yaml

Rezultat je CSV fajl u folderu results/ (jedan red po konfiguraciji indeksa).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import os
import threading
from typing import Callable

from .config import expand_runs, load_config, normalize, params_label
from .datasets import load_dataset
from .indexes import build_index, index_size_mb, set_search_params
from .metrics import measure_search, recall_at_k

CSV_FIELDS = [
    "index", "factory", "params", "sweep_param", "sweep_value",
    "recall", "qps", "latency_p50_ms", "latency_p95_ms", "memory_mb", "build_s",
    "dataset", "n_base", "n_queries", "dim", "k", "threads", "repeats", "timestamp",
]

Event = dict
Callback = Callable[[Event], None]


def _n(v) -> str:
    """Broj sa razmakom kao separatorom hiljada: 1 000 000."""
    return f"{v:,.0f}".replace(",", " ")


class Stopped(Exception):
    """Eksperiment je zaustavljen na zahtev korisnika."""


def _resolve_output(template: str) -> str:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = template.replace("{timestamp}", stamp)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return path


def step_ids(cfg: dict) -> list[dict]:
    """Koraci koji se prikazuju u interfejsu (Tok izvršavanja)."""
    steps = [{"id": "data", "title": "Učitavanje podataka"}]
    for ic in cfg["indexes"]:
        if ic.get("enabled", True):
            steps.append({"id": f"idx:{ic['name']}", "title": ic["name"]})
    steps.append({"id": "export", "title": "Izvoz rezultata"})
    return steps


def run_experiment(cfg: dict, on_event: Callback | None = None,
                   stop_event: threading.Event | None = None) -> str:
    """Pokreće ceo eksperiment i vraća putanju CSV fajla sa rezultatima."""
    import faiss

    cfg = normalize(cfg)
    emit = on_event or (lambda e: None)

    def log(msg: str):
        emit({"type": "log", "message": msg})

    def step(sid: str, status: str, detail: str = "", progress: float | None = None):
        emit({"type": "step", "id": sid, "status": status, "detail": detail, "progress": progress})

    def check_stop():
        if stop_event is not None and stop_event.is_set():
            raise Stopped()

    faiss.omp_set_num_threads(cfg["threads"])
    k = cfg["k"]
    out_path = _resolve_output(cfg["output"])
    emit({"type": "output", "path": out_path})

    # 1) podaci
    step("data", "running", "učitavanje…")
    ds = load_dataset(cfg["dataset"], k, seed=cfg["seed"], log=log)
    log(f"učitano {_n(ds.n_base)} vektora, d = {ds.dim}, upita: {_n(ds.n_queries)}")
    step("data", "done", f"{ds.name} · {_n(ds.n_base)} vektora · d = {ds.dim}")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        f.flush()

        for ic in cfg["indexes"]:
            if not ic.get("enabled", True):
                continue
            sid = f"idx:{ic['name']}"
            check_stop()
            step(sid, "running", "izgradnja indeksa…", 0.0)
            log(f"{ic['name']}: izgradnja ({ic['factory']})…")
            try:
                index, build_s = build_index(ic["factory"], ds.xb, ds.metric, ic.get("build"),
                                             cfg["max_train"], cfg["seed"])
                mem_mb = index_size_mb(index)
            except Exception as e:  # pogrešan factory string, premalo podataka za treniranje…
                log(f"{ic['name']}: GREŠKA pri izgradnji: {e}")
                step(sid, "error", str(e))
                continue
            log(f"{ic['name']}: izgrađen za {build_s:.1f} s, veličina {mem_mb:.1f} MB")

            runs = expand_runs(ic)
            for i, params in enumerate(runs):
                check_stop()
                label = params_label(params)
                step(sid, "running", f"merenje {label} ({i + 1} od {len(runs)})", i / len(runs))
                try:
                    set_search_params(index, params)
                    ids, qps, p50, p95 = measure_search(index, ds.xq, k, cfg["repeats"],
                                                        cfg["latency_queries"])
                except Exception as e:
                    log(f"{ic['name']} [{label}]: GREŠKA: {e}")
                    continue
                rec = recall_at_k(ids, ds.gt, k)
                sweep = ic.get("param") or ""
                writer.writerow({
                    "index": ic["name"], "factory": ic["factory"], "params": label,
                    "sweep_param": sweep, "sweep_value": params.get(sweep, "") if sweep else "",
                    "recall": f"{rec:.4f}", "qps": f"{qps:.1f}",
                    "latency_p50_ms": f"{p50:.3f}", "latency_p95_ms": f"{p95:.3f}",
                    "memory_mb": f"{mem_mb:.2f}", "build_s": f"{build_s:.2f}",
                    "dataset": ds.name, "n_base": ds.n_base, "n_queries": ds.n_queries,
                    "dim": ds.dim, "k": k, "threads": cfg["threads"], "repeats": cfg["repeats"],
                    "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                })
                f.flush()
                log(f"{ic['name']} [{label}]: recall@{k} = {rec:.3f}, QPS = {_n(qps)}")
            step(sid, "done", f"{len(runs)} konfiguracija · {mem_mb:.1f} MB", 1.0)
            del index
            gc.collect()

    step("export", "done", os.path.basename(out_path))
    log(f"rezultati: {out_path}")
    return out_path


def _console(event: Event):
    if event["type"] == "log":
        print("[INFO]", event["message"], flush=True)
    elif event["type"] == "step" and event["status"] == "error":
        print("[GREŠKA]", event["id"], event["detail"], flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ANN benchmark (Faiss)")
    ap.add_argument("--config", default="config/experiment.yaml")
    ap.add_argument("--output", help="putanja CSV fajla (prepisuje 'output' iz konfiguracije)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.output:
        cfg["output"] = args.output
    path = run_experiment(cfg, _console)
    print(path)


if __name__ == "__main__":
    main()
