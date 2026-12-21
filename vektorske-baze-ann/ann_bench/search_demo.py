"""Demo za odbranu: isti upit u tri indeksa (Flat, HNSW, IVF-PQ) nad rečenicama.

Rečenice se čitaju iz tekstualnog fajla (jedna rečenica po redu), pretvaraju u vektore
modelom iz biblioteke sentence-transformers i normalizuju, pa se sličnost meri
skalarnim proizvodom (= kosinusna sličnost).
"""
from __future__ import annotations

import hashlib
import math
import os
import threading
import time

import numpy as np

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _read_corpus(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        seen, out = set(), []
        for line in f:
            s = line.strip()
            if s and not s.startswith("#") and s not in seen:
                seen.add(s)
                out.append(s)
    return out


def _ivfpq_factory(n: int, d: int) -> tuple[str, int]:
    """Bira IVF-PQ parametre koji mogu da se istreniraju na n vektora."""
    nlist = max(1, min(int(4 * math.sqrt(n)), n // 39))
    m = next(m for m in (48, 32, 24, 16, 12, 8, 6, 4, 2, 1) if d % m == 0)
    nbits = 8 if n >= 10_000 else 4      # 8 bita traži bar 256 tačaka za treniranje (bolje ~10 000)
    return f"IVF{nlist},PQ{m}x{nbits}", nlist


class SearchDemo:
    def __init__(self, corpus_path: str = "data/demo/corpus.txt", model_name: str = DEFAULT_MODEL,
                 cache_dir: str = "data/demo", hnsw_ef: int = 64, nprobe: int = 16):
        self.corpus_path = corpus_path
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.hnsw_ef = hnsw_ef
        self.nprobe = nprobe
        self._lock = threading.Lock()
        self.ready = False
        self.error: str | None = None
        self.info: dict = {}

    # ------------------------------------------------------------ učitavanje
    def status(self) -> dict:
        return {"ready": self.ready, "error": self.error, **self.info,
                "corpus": self.corpus_path, "model": self.model_name}

    def load(self) -> None:
        with self._lock:
            if self.ready:
                return
            try:
                self._load()
                self.ready = True
                self.error = None
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                raise

    def _embed(self, texts: list[str]) -> np.ndarray:
        x = self.model.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
        x = np.ascontiguousarray(x, dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        return x

    def _load(self) -> None:
        import faiss
        from sentence_transformers import SentenceTransformer

        if not os.path.exists(self.corpus_path):
            raise FileNotFoundError(f"Nema korpusa: {self.corpus_path} (vidi TODO.md, korak 'Demo').")
        self.sentences = _read_corpus(self.corpus_path)
        if len(self.sentences) < 20:
            raise ValueError("Korpus mora imati bar 20 rečenica.")
        self.model = SentenceTransformer(self.model_name)

        # vektori se keširaju, da drugo pokretanje bude brzo
        h = hashlib.sha1(("\n".join(self.sentences) + self.model_name).encode("utf-8")).hexdigest()[:12]
        cache = os.path.join(self.cache_dir, f"emb_{h}.npy")
        t0 = time.perf_counter()
        if os.path.exists(cache):
            xb = np.load(cache)
        else:
            xb = self._embed(self.sentences)
            os.makedirs(self.cache_dir, exist_ok=True)
            np.save(cache, xb)
        embed_s = time.perf_counter() - t0
        n, d = xb.shape

        ip = faiss.METRIC_INNER_PRODUCT
        flat = faiss.IndexFlatIP(d)
        flat.add(xb)

        hnsw = faiss.IndexHNSWFlat(d, 32, ip)
        hnsw.hnsw.efSearch = self.hnsw_ef
        hnsw.add(xb)

        factory, nlist = _ivfpq_factory(n, d)
        ivfpq = faiss.index_factory(d, factory, ip)
        ivfpq.train(xb)
        ivfpq.add(xb)
        faiss.extract_index_ivf(ivfpq).nprobe = min(self.nprobe, nlist)

        self.indexes = {
            "flat": {"index": flat, "label": "Flat", "desc": "Tačna pretraga – upoređuje upit sa svakim vektorom."},
            "hnsw": {"index": hnsw, "label": "HNSW32", "desc": f"Hijerarhijski graf · efSearch = {self.hnsw_ef}"},
            "ivfpq": {"index": ivfpq, "label": factory,
                      "desc": f"Dvostepena pretraga + kompresija · nprobe = {min(self.nprobe, nlist)}"},
        }
        self.info = {"n": n, "dim": d, "embed_s": round(embed_s, 2), "ivfpq_factory": factory}

    # ------------------------------------------------------------ pretraga
    def search(self, query: str, k: int = 5) -> dict:
        if not self.ready:
            self.load()
        k = max(1, min(int(k), 50, len(self.sentences)))
        q = self._embed([query])
        out = {}
        for key, item in self.indexes.items():
            index = item["index"]
            index.search(q, k)  # zagrevanje (keš procesora), ne meri se
            t0 = time.perf_counter()
            scores, ids = index.search(q, k)
            ms = (time.perf_counter() - t0) * 1000.0
            results = [
                {"id": int(i), "text": self.sentences[int(i)], "score": float(s)}
                for s, i in zip(scores[0], ids[0]) if i >= 0
            ]
            out[key] = {"label": item["label"], "desc": item["desc"], "ms": ms, "results": results}
        return {"query": query, "k": k, "indexes": out}
