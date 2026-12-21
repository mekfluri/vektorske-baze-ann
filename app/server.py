"""Web aplikacija (FastAPI) – API + statički frontend.

Pokretanje iz korena projekta:

    uvicorn app.server:app --reload --port 8000

pa otvori http://localhost:8000
"""
from __future__ import annotations

import os
import threading
import time

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ann_bench.benchmark import Stopped, run_experiment, step_ids
from ann_bench.config import load_config, normalize, save_config
from ann_bench.metrics import pareto_mask
from ann_bench.results import list_result_files, read_results

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(ROOT, "app", "static")
RESULTS_DIR = os.path.join(ROOT, "results")
CONFIG_PATH = os.path.join(ROOT, "config", "experiment.yaml")
os.makedirs(RESULTS_DIR, exist_ok=True)

# relativne putanje iz konfiguracije (data/..., results/...) važe u odnosu na koren projekta
os.chdir(ROOT)

app = FastAPI(title="ANN Benchmark")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/results-files", StaticFiles(directory=RESULTS_DIR), name="results-files")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


# ------------------------------------------------------------------ rezultati
def _safe_result_path(name: str) -> str:
    base = os.path.basename(name)
    if base != name or not base.lower().endswith(".csv"):
        raise HTTPException(400, "Neispravan naziv fajla.")
    path = os.path.join(RESULTS_DIR, base)
    if not os.path.exists(path):
        raise HTTPException(404, "Fajl ne postoji.")
    return path


@app.get("/api/results/files")
def results_files():
    return list_result_files(RESULTS_DIR)


@app.get("/api/results")
def results(file: str = Query(...)):
    rows = read_results(_safe_result_path(file))
    if rows:
        mask = pareto_mask([r["recall"] for r in rows], [r["qps"] for r in rows])
        for r, m in zip(rows, mask):
            r["pareto"] = bool(m)
    meta = {}
    if rows:
        r0 = rows[0]
        meta = {key: r0.get(key) for key in ("dataset", "n_base", "n_queries", "dim", "k", "threads", "repeats")}
    return {"file": file, "meta": meta, "rows": rows}


@app.get("/api/results/download")
def results_download(file: str = Query(...)):
    path = _safe_result_path(file)
    return FileResponse(path, media_type="text/csv", filename=os.path.basename(path))


class PlotRequest(BaseModel):
    file: str
    target: float = 0.9


@app.post("/api/plots")
def make_plots(req: PlotRequest):
    from ann_bench.plots import make_all  # matplotlib se učitava tek kada zatreba
    path = _safe_result_path(req.file)
    try:
        made = make_all(path, RESULTS_DIR, req.target)
    except Exception as e:
        raise HTTPException(400, str(e))
    return {"files": [{"name": os.path.basename(p), "url": "/results-files/" + os.path.basename(p)} for p in made]}


# ------------------------------------------------------------------ konfiguracija
@app.get("/api/config")
def get_config():
    return load_config(CONFIG_PATH)


@app.post("/api/config")
def put_config(cfg: dict = Body(...)):
    try:
        save_config(cfg, CONFIG_PATH)
    except Exception as e:
        raise HTTPException(400, str(e))
    return {"saved": CONFIG_PATH}


# ------------------------------------------------------------------ eksperiment
class ExperimentRunner:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.state = self._empty()

    @staticmethod
    def _empty():
        return {"running": False, "steps": [], "log": [], "output": None, "error": None,
                "started": None, "finished": None}

    def _on_event(self, e: dict):
        with self.lock:
            if e["type"] == "log":
                self.state["log"].append(time.strftime("%H:%M:%S ") + e["message"])
                self.state["log"] = self.state["log"][-300:]
            elif e["type"] == "step":
                for s in self.state["steps"]:
                    if s["id"] == e["id"]:
                        s.update(status=e["status"], detail=e["detail"], progress=e.get("progress"))
            elif e["type"] == "output":
                self.state["output"] = os.path.basename(e["path"])

    def start(self, cfg: dict):
        with self.lock:
            if self.state["running"]:
                raise HTTPException(409, "Eksperiment je već u toku.")
            cfg = normalize(cfg)
            steps = [{**s, "status": "waiting", "detail": "", "progress": None} for s in step_ids(cfg)]
            self.state = {**self._empty(), "running": True, "steps": steps, "started": time.time()}
            self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(cfg,), daemon=True)
        self.thread.start()

    def _run(self, cfg):
        try:
            run_experiment(cfg, self._on_event, self.stop_event)
        except Stopped:
            self._on_event({"type": "log", "message": "eksperiment je zaustavljen"})
            with self.lock:
                self.state["error"] = "zaustavljeno"
        except Exception as e:
            self._on_event({"type": "log", "message": f"GREŠKA: {type(e).__name__}: {e}"})
            with self.lock:
                self.state["error"] = f"{type(e).__name__}: {e}"
                for s in self.state["steps"]:
                    if s["status"] == "running":
                        s["status"] = "error"
        finally:
            with self.lock:
                self.state["running"] = False
                self.state["finished"] = time.time()

    def stop(self):
        self.stop_event.set()

    def snapshot(self):
        with self.lock:
            return {**self.state, "steps": [dict(s) for s in self.state["steps"]], "log": list(self.state["log"])}


runner = ExperimentRunner()


@app.post("/api/experiment/start")
def experiment_start(cfg: dict = Body(...)):
    try:
        runner.start(cfg)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return runner.snapshot()


@app.post("/api/experiment/stop")
def experiment_stop():
    runner.stop()
    return runner.snapshot()


@app.get("/api/experiment/status")
def experiment_status():
    return runner.snapshot()


# ------------------------------------------------------------------ demo pretraga
_demo = None
_demo_lock = threading.Lock()


def get_demo():
    global _demo
    with _demo_lock:
        if _demo is None:
            from ann_bench.search_demo import DEFAULT_MODEL, SearchDemo
            _demo = SearchDemo(
                corpus_path=os.environ.get("DEMO_CORPUS", "data/demo/corpus.txt"),
                model_name=os.environ.get("DEMO_MODEL", DEFAULT_MODEL),
            )
        return _demo


@app.get("/api/demo/status")
def demo_status():
    return get_demo().status()


@app.post("/api/demo/load")
def demo_load():
    demo = get_demo()
    try:
        demo.load()
    except Exception as e:
        raise HTTPException(500, f"Demo nije učitan: {e}")
    return demo.status()


class SearchRequest(BaseModel):
    query: str
    k: int = 5


@app.post("/api/demo/search")
def demo_search(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(400, "Upit je prazan.")
    demo = get_demo()
    try:
        return demo.search(req.query.strip(), req.k)
    except Exception as e:
        raise HTTPException(500, f"Pretraga nije uspela: {e}")
