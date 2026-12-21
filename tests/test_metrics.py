"""Testovi koji ne traže Faiss (samo numpy)."""
import numpy as np

from ann_bench.config import expand_runs, normalize, params_label
from ann_bench.datasets import make_clustered, read_fvecs, read_ivecs, write_fvecs
from ann_bench.metrics import pareto_mask, recall_at_k


def test_recall_perfect_and_partial():
    gt = np.array([[1, 2, 3], [4, 5, 6]])
    assert recall_at_k(gt, gt, 3) == 1.0
    ids = np.array([[3, 2, 9], [4, -1, -1]])   # 2 od 3 i 1 od 3 pogođena
    assert abs(recall_at_k(ids, gt, 3) - 3 / 6) < 1e-12


def test_recall_ignores_order():
    gt = np.array([[1, 2, 3]])
    assert recall_at_k(np.array([[3, 1, 2]]), gt, 3) == 1.0


def test_fvecs_roundtrip(tmp_path):
    x = np.random.default_rng(0).normal(size=(50, 16)).astype(np.float32)
    p = tmp_path / "a.fvecs"
    write_fvecs(str(p), x)
    assert np.array_equal(read_fvecs(str(p)), x)


def test_ivecs(tmp_path):
    ids = np.arange(30, dtype=np.int32).reshape(3, 10)
    out = np.empty((3, 11), dtype=np.int32)
    out[:, 0] = 10
    out[:, 1:] = ids
    p = tmp_path / "gt.ivecs"
    out.tofile(str(p))
    assert np.array_equal(read_ivecs(str(p)), ids)


def test_pareto():
    recall = [0.5, 0.9, 0.8, 0.95]
    qps = [1000, 500, 400, 100]
    # (0.8, 400) je lošija od (0.9, 500) po oba kriterijuma
    assert list(pareto_mask(recall, qps)) == [True, True, False, True]


def test_config_expand():
    cfg = normalize({"indexes": [
        {"factory": "Flat"},
        {"factory": "IVF64,Flat", "param": "nprobe", "values": [1, 8]},
        {"factory": "IVF64,PQ8,RFlat", "param": "nprobe", "values": [4], "search_params": {"k_factor": 4}},
    ]})
    runs = [expand_runs(ic) for ic in cfg["indexes"]]
    assert runs[0] == [{}]
    assert runs[1] == [{"nprobe": 1}, {"nprobe": 8}]
    assert runs[2] == [{"nprobe": 4, "k_factor": 4}]
    assert params_label(runs[2][0]) == "nprobe=4, k_factor=4"
    assert cfg["indexes"][0]["name"] == "Flat"


def test_make_clustered_shapes():
    xb, xq = make_clustered(1000, 20, 8, n_clusters=5, seed=1)
    assert xb.shape == (1000, 8) and xq.shape == (20, 8)
