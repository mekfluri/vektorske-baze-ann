"""Pravljenje Faiss indeksa i podešavanje parametara pretrage."""
from __future__ import annotations

import os
import tempfile
import time

import numpy as np


def _faiss():
    import faiss  # uvoz ovde, da bi ostatak paketa radio i bez Faiss-a (npr. testovi metrika)
    return faiss


def metric_type(metric: str):
    faiss = _faiss()
    return faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2


def core_index(index):
    """Skida omotače (IndexRefine, IndexPreTransform) i vraća osnovni indeks."""
    faiss = _faiss()
    idx = faiss.downcast_index(index)
    while True:
        if isinstance(idx, faiss.IndexRefine):
            idx = faiss.downcast_index(idx.base_index)
        elif isinstance(idx, faiss.IndexPreTransform):
            idx = faiss.downcast_index(idx.index)
        else:
            return idx


def _ivf(index):
    faiss = _faiss()
    try:
        return faiss.extract_index_ivf(core_index(index))
    except RuntimeError as e:
        raise ValueError("Parametar važi samo za IVF indekse (npr. IVF4096,Flat).") from e


def _hnsw_objects(index):
    """Svi HNSW grafovi u indeksu: glavni (HNSW32) i/ili grubi kvantizator (IVF4096_HNSW32)."""
    faiss = _faiss()
    found = []
    core = core_index(index)
    if hasattr(core, "hnsw"):
        found.append(core.hnsw)
    try:
        ivf = faiss.extract_index_ivf(core)
        q = faiss.downcast_index(ivf.quantizer)
        if hasattr(q, "hnsw"):
            found.append(q.hnsw)
    except RuntimeError:
        pass
    return found


def apply_build_params(index, params: dict) -> None:
    """Parametri izgradnje (pre dodavanja vektora). Podržano: efConstruction."""
    for name, value in (params or {}).items():
        if name == "efConstruction":
            graphs = _hnsw_objects(index)
            if not graphs:
                raise ValueError("efConstruction važi samo za indekse sa HNSW grafom.")
            for h in graphs:
                h.efConstruction = int(value)
        else:
            raise ValueError(f"Nepoznat parametar izgradnje: {name}")


def set_search_params(index, params: dict) -> None:
    """Parametri pretrage.

    * nprobe              – broj IVF grupa koje se pregledaju
    * efSearch            – broj kandidata u HNSW pretrazi
    * quantizer_efSearch  – efSearch HNSW kvantizatora u IVF..._HNSW.. indeksu
    * k_factor            – koliko puta više kandidata se prerangira (indeks sa ,RFlat)
    * ostalo              – prosleđuje se Faiss ParameterSpace-u
    """
    faiss = _faiss()
    top = faiss.downcast_index(index)
    for name, value in (params or {}).items():
        if name == "nprobe":
            _ivf(index).nprobe = int(value)
        elif name == "efSearch":
            core = core_index(index)
            if not hasattr(core, "hnsw"):
                raise ValueError("efSearch važi samo za HNSW indekse (npr. HNSW32).")
            core.hnsw.efSearch = int(value)
        elif name == "quantizer_efSearch":
            q = faiss.downcast_index(_ivf(index).quantizer)
            if not hasattr(q, "hnsw"):
                raise ValueError("quantizer_efSearch traži IVF indeks sa HNSW kvantizatorom.")
            q.hnsw.efSearch = int(value)
        elif name == "k_factor":
            if not isinstance(top, faiss.IndexRefine):
                raise ValueError("k_factor traži indeks sa prerangiranjem (dodaj ,RFlat u factory).")
            top.k_factor = float(value)
        else:
            faiss.ParameterSpace().set_index_parameter(index, name, float(value))


def build_index(factory: str, xb: np.ndarray, metric: str = "l2", build_params: dict | None = None,
                max_train: int = 500_000, seed: int = 0):
    """Pravi indeks iz index_factory stringa, trenira ga i dodaje vektore.

    Vraća (index, vreme_izgradnje_u_sekundama). Vreme obuhvata treniranje i dodavanje.
    """
    faiss = _faiss()
    index = faiss.index_factory(xb.shape[1], factory, metric_type(metric))
    apply_build_params(index, build_params or {})
    t0 = time.perf_counter()
    if not index.is_trained:
        if len(xb) > max_train:
            rng = np.random.default_rng(seed)
            train = xb[rng.choice(len(xb), size=max_train, replace=False)]
        else:
            train = xb
        index.train(np.ascontiguousarray(train))
    index.add(xb)
    return index, time.perf_counter() - t0


def index_size_mb(index) -> float:
    """Veličina indeksa kada se zapiše na disk (približno zauzeće memorije)."""
    faiss = _faiss()
    fd, path = tempfile.mkstemp(suffix=".faiss")
    os.close(fd)
    try:
        faiss.write_index(index, path)
        return os.path.getsize(path) / 1e6
    finally:
        os.remove(path)
