"""Učitavanje skupova podataka i računanje tačnih suseda (ground truth).

Podržani izvori (ključ ``name`` u delu ``dataset`` konfiguracije):

* ``sift1m``  – fajlovi sift_base.fvecs, sift_query.fvecs, sift_groundtruth.ivecs
                (format INRIA TEXMEX, http://corpus-texmex.irisa.fr/)
* ``hdf5``    – fajl u formatu ANN-Benchmarks (ključevi train, test, neighbors)
* ``npy``     – sopstveni vektori u .npy fajlovima
* ``random``  – sintetički, grupisani (klasterovani) vektori; ne traži nikakve fajlove
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass
class Dataset:
    name: str
    xb: np.ndarray          # bazni vektori (n, d), float32
    xq: np.ndarray          # upitni vektori (nq, d), float32
    gt: np.ndarray          # tačni susedi (nq, >=k), int64
    metric: str = "l2"      # "l2" ili "ip"

    @property
    def dim(self) -> int:
        return int(self.xb.shape[1])

    @property
    def n_base(self) -> int:
        return int(self.xb.shape[0])

    @property
    def n_queries(self) -> int:
        return int(self.xq.shape[0])


# ---------------------------------------------------------------- formati TEXMEX
def read_fvecs(path: str) -> np.ndarray:
    """Čita .fvecs: svaki red je [d (int32), d brojeva float32]."""
    a = np.fromfile(path, dtype=np.int32)
    if a.size == 0:
        raise ValueError(f"Fajl je prazan ili ne postoji: {path}")
    d = int(a[0])
    if d <= 0 or a.size % (d + 1) != 0:
        raise ValueError(f"Neispravan .fvecs fajl: {path}")
    return a.reshape(-1, d + 1)[:, 1:].copy().view(np.float32)


def read_ivecs(path: str) -> np.ndarray:
    """Čita .ivecs: svaki red je [d (int32), d celih brojeva int32]."""
    a = np.fromfile(path, dtype=np.int32)
    if a.size == 0:
        raise ValueError(f"Fajl je prazan ili ne postoji: {path}")
    d = int(a[0])
    if d <= 0 or a.size % (d + 1) != 0:
        raise ValueError(f"Neispravan .ivecs fajl: {path}")
    return a.reshape(-1, d + 1)[:, 1:].copy()


def write_fvecs(path: str, x: np.ndarray) -> None:
    """Upisuje matricu u .fvecs format (koristi se u testovima)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = x.view(np.int32)
    out.tofile(path)


# ---------------------------------------------------------------- tačni susedi
def compute_ground_truth(xb: np.ndarray, xq: np.ndarray, k: int, metric: str = "l2") -> np.ndarray:
    """Tačnih k suseda pretragom grubom silom (Faiss IndexFlat)."""
    import faiss

    d = xb.shape[1]
    index = faiss.IndexFlatL2(d) if metric == "l2" else faiss.IndexFlatIP(d)
    index.add(xb)
    _, ids = index.search(xq, k)
    return ids.astype(np.int64)


def _f32(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32)


def _limit(ds_cfg: dict, xb, xq, gt):
    """Primenjuje n_base / n_queries. Ako se baza skrati, stari ground truth više ne važi."""
    n_base = ds_cfg.get("n_base")
    n_queries = ds_cfg.get("n_queries")
    if n_base and int(n_base) < len(xb):
        xb = xb[: int(n_base)]
        gt = None
    if n_queries and int(n_queries) < len(xq):
        xq = xq[: int(n_queries)]
        if gt is not None:
            gt = gt[: int(n_queries)]
    return xb, xq, gt


# ---------------------------------------------------------------- izvori
def _load_sift1m(ds_cfg: dict):
    path = ds_cfg.get("path", "data/sift")
    files = {
        "base": os.path.join(path, "sift_base.fvecs"),
        "query": os.path.join(path, "sift_query.fvecs"),
        "gt": os.path.join(path, "sift_groundtruth.ivecs"),
    }
    missing = [f for f in files.values() if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(
            "Nedostaju fajlovi skupa SIFT1M: " + ", ".join(missing)
            + ". Pogledaj TODO.md, korak 'Podaci'."
        )
    xb = read_fvecs(files["base"])
    xq = read_fvecs(files["query"])
    gt = read_ivecs(files["gt"]).astype(np.int64)
    return xb, xq, gt, "l2"


def _load_hdf5(ds_cfg: dict):
    try:
        import h5py
    except ImportError as e:  # pragma: no cover
        raise ImportError("Za HDF5 skupove instaliraj paket h5py (vidi TODO.md).") from e
    path = ds_cfg["path"]
    with h5py.File(path, "r") as f:
        xb = np.array(f["train"])
        xq = np.array(f["test"])
        gt = np.array(f["neighbors"]).astype(np.int64)
        distance = f.attrs.get("distance", "euclidean")
    if isinstance(distance, bytes):
        distance = distance.decode()
    metric = "ip" if distance in ("angular", "dot", "ip") else "l2"
    if distance == "angular":  # kosinusna sličnost = skalarni proizvod normalizovanih vektora
        xb = xb / np.linalg.norm(xb, axis=1, keepdims=True)
        xq = xq / np.linalg.norm(xq, axis=1, keepdims=True)
    return xb, xq, gt, metric


def _load_npy(ds_cfg: dict, seed: int):
    xb = np.load(ds_cfg["base"])
    if ds_cfg.get("queries"):
        xq = np.load(ds_cfg["queries"])
    else:  # upiti = slučajno izabrani bazni vektori sa malo šuma
        rng = np.random.default_rng(seed)
        nq = int(ds_cfg.get("n_queries", 1000))
        idx = rng.choice(len(xb), size=min(nq, len(xb)), replace=False)
        xq = xb[idx] + rng.normal(0, 0.01 * float(np.std(xb)), size=(len(idx), xb.shape[1]))
    return xb, xq, None, ds_cfg.get("metric", "l2")


def make_clustered(n_base: int, n_queries: int, dim: int, n_clusters: int = 100, seed: int = 0):
    """Sintetički vektori grupisani oko n_clusters centara (realniji od čistog šuma)."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1, size=(n_clusters, dim)).astype(np.float32) * 4
    def sample(n):
        labels = rng.integers(0, n_clusters, size=n)
        return centers[labels] + rng.normal(0, 1, size=(n, dim)).astype(np.float32)
    return sample(n_base), sample(n_queries)


def load_dataset(ds_cfg: dict, k: int, seed: int = 0, log=print) -> Dataset:
    name = ds_cfg.get("name", "sift1m").lower()
    if name == "sift1m":
        xb, xq, gt, metric = _load_sift1m(ds_cfg)
    elif name == "hdf5":
        xb, xq, gt, metric = _load_hdf5(ds_cfg)
    elif name == "npy":
        xb, xq, gt, metric = _load_npy(ds_cfg, seed)
    elif name == "random":
        xb, xq = make_clustered(
            int(ds_cfg.get("n_base", 100_000)),
            int(ds_cfg.get("n_queries", 1_000)),
            int(ds_cfg.get("dim", 128)),
            int(ds_cfg.get("n_clusters", 100)),
            seed,
        )
        gt, metric = None, "l2"
    else:
        raise ValueError(f"Nepoznat skup podataka: {name} (sift1m | hdf5 | npy | random)")

    xb, xq, gt = _limit(ds_cfg, _f32(xb), _f32(xq), gt)
    if gt is None or gt.shape[1] < k:
        log(f"računam tačne susede (k = {k}) pretragom grubom silom…")
        gt = compute_ground_truth(xb, xq, k, metric)
    return Dataset(name=name, xb=xb, xq=xq, gt=gt, metric=metric)
