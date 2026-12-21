"""Čitanje i provera konfiguracije eksperimenta (YAML)."""
from __future__ import annotations

import copy

import yaml

DEFAULTS = {
    "dataset": {"name": "sift1m", "path": "data/sift", "n_queries": 10_000},
    "k": 10,
    "threads": 1,
    "repeats": 3,
    "latency_queries": 200,
    "max_train": 500_000,
    "seed": 0,
    "output": "results/results_{timestamp}.csv",
    "indexes": [],
}


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return normalize(cfg)


def save_config(cfg: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(normalize(cfg), f, allow_unicode=True, sort_keys=False)


def normalize(cfg: dict) -> dict:
    out = copy.deepcopy(DEFAULTS)
    for key, value in (cfg or {}).items():
        if key == "dataset":
            out["dataset"].update(value or {})
        else:
            out[key] = value
    if not isinstance(out["indexes"], list):
        raise ValueError("'indexes' mora biti lista")
    norm = []
    for i, ic in enumerate(out["indexes"]):
        if not ic.get("factory"):
            raise ValueError(f"Indeks #{i + 1} nema 'factory'")
        ic = dict(ic)
        ic.setdefault("name", ic["factory"])
        ic.setdefault("enabled", True)
        ic.setdefault("build", {})
        ic.setdefault("search_params", {})
        if ic.get("param") and not ic.get("values"):
            raise ValueError(f"Indeks {ic['name']}: zadat je 'param' bez 'values'")
        norm.append(ic)
    out["indexes"] = norm
    for key in ("k", "threads", "repeats", "latency_queries", "max_train"):
        out[key] = int(out[key])
    return out


def expand_runs(ic: dict) -> list[dict]:
    """Sve kombinacije parametara pretrage za jedan indeks."""
    fixed = dict(ic.get("search_params") or {})
    if ic.get("param"):
        return [{ic["param"]: v, **fixed} for v in ic["values"]]
    return [fixed]


def params_label(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items()) if params else "–"
