"""Mere: odziv (recall@k), broj upita u sekundi, latencija."""
from __future__ import annotations

import time

import numpy as np


def recall_at_k(ids: np.ndarray, gt: np.ndarray, k: int) -> float:
    """Udeo pravih k suseda koje je indeks pronašao, usrednjen po svim upitima.

    ``ids`` – rezultat pretrage (nq, >=k); -1 znači da indeks nije vratio rezultat.
    ``gt``  – tačni susedi (nq, >=k).
    """
    ids = np.asarray(ids)[:, :k]
    gt = np.asarray(gt)[:, :k]
    if ids.shape[0] != gt.shape[0]:
        raise ValueError("ids i gt moraju imati isti broj upita")
    hits = (ids[:, :, None] == gt[:, None, :]).any(axis=2).sum()
    return float(hits) / float(gt.shape[0] * k)


def measure_search(index, xq: np.ndarray, k: int, repeats: int = 3, latency_queries: int = 200):
    """Meri pretragu.

    * QPS: cela serija upita odjednom, ``repeats`` puta, uzima se medijana.
    * latencija: upiti jedan po jedan (prvih ``latency_queries``), p50 i p95 u ms.

    Vraća (ids, qps, p50_ms, p95_ms).
    """
    repeats = max(1, int(repeats))
    qps_values = []
    ids = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        _, ids = index.search(xq, k)
        dt = time.perf_counter() - t0
        qps_values.append(len(xq) / dt if dt > 0 else float("inf"))

    n_lat = min(int(latency_queries), len(xq))
    lat = np.empty(n_lat)
    for i in range(n_lat):
        q = xq[i : i + 1]
        t0 = time.perf_counter()
        index.search(q, k)
        lat[i] = (time.perf_counter() - t0) * 1000.0
    p50 = float(np.percentile(lat, 50)) if n_lat else float("nan")
    p95 = float(np.percentile(lat, 95)) if n_lat else float("nan")
    return ids, float(np.median(qps_values)), p50, p95


def pareto_mask(recall: np.ndarray, qps: np.ndarray) -> np.ndarray:
    """True za konfiguracije koje nijedna druga ne nadmašuje i po odzivu i po brzini."""
    recall = np.asarray(recall, dtype=float)
    qps = np.asarray(qps, dtype=float)
    n = len(recall)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        better = (recall >= recall[i]) & (qps >= qps[i]) & ((recall > recall[i]) | (qps > qps[i]))
        if better.any():
            mask[i] = False
    return mask
