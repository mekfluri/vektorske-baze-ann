"""Grafici i tabele za rad (PNG + CSV).

    python -m ann_bench.plots results/results_XXXX.csv --out results/ --target 0.9

Pravi:
  * odziv_qps.png                – odnos odziva i broja upita u sekundi (svi indeksi)
  * parametar_<indeks>.png       – uticaj nprobe / efSearch na odziv i brzinu
  * tabela_najbolji_<cilj>.csv   – najbrža konfiguracija svakog indeksa za ciljni odziv
"""
from __future__ import annotations

import argparse
import csv
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .results import best_per_index, read_results  # noqa: E402

PALETTE = ["#E67E22", "#2E74B5", "#8E44AD", "#27AE60", "#C0392B", "#16A085", "#7F8C8D"]
NAVY = "#1F3864"


def _setup():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})


def _groups(rows):
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["index"], []).append(r)
    return groups


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def _num(v) -> str:
    return f"{v:,.0f}".replace(",", " ")


def plot_recall_qps(rows, out_path, target=None):
    _setup()
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    color_i = 0
    for name, g in _groups(rows).items():
        g = sorted(g, key=lambda r: r["recall"])
        if len(g) == 1:  # npr. Flat: jedna tačka
            ax.scatter([g[0]["recall"]], [g[0]["qps"]], color="#4B5563", zorder=3, label=name)
            continue
        c = PALETTE[color_i % len(PALETTE)]
        color_i += 1
        ax.plot([r["recall"] for r in g], [r["qps"] for r in g], "-o", ms=3.5, lw=1.6, color=c, label=name)
    if target:
        ax.axvline(target, color=NAVY, ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("odziv (recall@k)")
    ax.set_ylabel("upita u sekundi (QPS)")
    ax.grid(True, which="major", color="#EDF0F5")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_param_effect(rows, index_name, out_path):
    g = [r for r in rows if r["index"] == index_name and r.get("sweep_param")]
    if len(g) < 2:
        return False
    param = g[0]["sweep_param"]
    g = sorted(g, key=lambda r: float(r["sweep_value"]))
    labels = [str(r["sweep_value"]) for r in g]
    x = list(range(len(g)))
    _setup()
    fig, ax1 = plt.subplots(figsize=(6.0, 3.4), dpi=200)
    ax1.plot(x, [r["recall"] for r in g], "-o", ms=3.5, color="#2E74B5", label="odziv")
    ax1.set_ylabel("odziv", color="#2E74B5")
    ax1.set_ylim(0, 1.02)
    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(x, [r["qps"] for r in g], "--s", ms=3.5, color="#E67E22", label="QPS")
    ax2.set_ylabel("upita u sekundi", color="#E67E22")
    ax1.set_xticks(x, labels)
    ax1.set_xlabel(param)
    ax1.set_title(index_name, fontsize=9, color=NAVY)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return True


def write_best_table(rows, target, out_path):
    best = best_per_index(rows, target)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Indeks", "Parametri", "Odziv", "QPS", "Latencija p50 (ms)", "Memorija (MB)", "Izgradnja (s)"])
        for r in best:
            w.writerow([r["index"], r["params"], f"{r['recall']:.3f}", _num(r["qps"]),
                        f"{r['latency_p50_ms']:.2f}", f"{r['memory_mb']:.1f}", f"{r['build_s']:.1f}"])
    return best


def make_all(csv_path, out_dir, target=0.9):
    rows = read_results(csv_path)
    if not rows:
        raise ValueError("CSV fajl nema redova.")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(csv_path))[0]
    made = []
    p = os.path.join(out_dir, f"{base}_odziv_qps.png")
    plot_recall_qps(rows, p, target)
    made.append(p)
    for name in _groups(rows):
        p = os.path.join(out_dir, f"{base}_parametar_{_slug(name)}.png")
        if plot_param_effect(rows, name, p):
            made.append(p)
    t = f"{target:.2f}".replace(".", "_")
    p = os.path.join(out_dir, f"tabela_najbolji_{base}_{t}.csv")
    write_best_table(rows, target, p)
    made.append(p)
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description="Grafici i tabele iz CSV rezultata")
    ap.add_argument("csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--target", type=float, default=0.9)
    args = ap.parse_args(argv)
    for p in make_all(args.csv, args.out, args.target):
        print(p)


if __name__ == "__main__":
    main()
