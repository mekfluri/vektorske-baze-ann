# ANN Benchmark – efikasnost vektorskih baza podataka

Eksperimentalni deo studijsko istraživačkog rada *„Ефикасност векторских база података: ANN претрага и вишеслојно индексирање”*.
Meri odnos **odziva (recall@k)**, **broja upita u sekundi**, **latencije**, **memorije** i **vremena izgradnje** za više Faiss indeksa
(Flat, IVF, HNSW, IVF-PQ, IVF-PQ sa prerangiranjem, IVF sa HNSW kvantizatorom) i prikazuje rezultate u web aplikaciji.

Šta treba instalirati i preuzeti: **[TODO.md](TODO.md)**.

## Struktura

```
ann_bench/
  datasets.py     učitavanje SIFT1M / HDF5 / .npy / sintetičkih vektora, tačni susedi
  indexes.py      pravljenje indeksa (index_factory), parametri nprobe, efSearch, k_factor…
  metrics.py      recall@k, QPS, latencija, Pareto
  config.py       YAML konfiguracija
  benchmark.py    glavna petlja → results/*.csv   (python -m ann_bench.benchmark)
  plots.py        grafici i tabele za rad         (python -m ann_bench.plots)
  results.py      čitanje CSV rezultata
  search_demo.py  demo: isti upit u Flat, HNSW i IVF-PQ
app/
  server.py       FastAPI (API + statički frontend)
  static/         index.html, styles.css, app.js (bez build koraka)
config/
  experiment.yaml glavni eksperiment (SIFT1M)
  quick.yaml      brza provera na sintetičkim podacima
data/             skupovi podataka (ne ide na GitHub) i demo korpus
results/          CSV rezultati, PNG grafici
tests/            pytest
```

## Ukratko

```bash
pip install -r requirements.txt
pytest -q
python -m ann_bench.benchmark --config config/quick.yaml
uvicorn app.server:app --reload --port 8000     # http://localhost:8000
```

## Konfiguracija indeksa

Svaki indeks u `config/*.yaml`:

| ključ | značenje |
|---|---|
| `name` | naziv u tabelama i graficima |
| `factory` | Faiss `index_factory` string, npr. `IVF4096,PQ16` ili `IVF4096,PQ16,RFlat` |
| `param`, `values` | parametar koji se menja i njegove vrednosti (`nprobe`, `efSearch`, `quantizer_efSearch`, `k_factor`) |
| `search_params` | parametri pretrage koji su isti za sve vrednosti, npr. `{k_factor: 4}` |
| `build` | parametri izgradnje, npr. `{efConstruction: 40}` |
| `enabled` | `false` = preskoči indeks |

## Kako se meri

- **QPS** – svi upiti odjednom, `repeats` puta, uzima se medijana; po podrazumevanoj vrednosti na **jednoj niti** (`threads: 1`).
- **Latencija** – prvih `latency_queries` upita jedan po jedan; p50 i p95 u milisekundama.
- **Memorija** – veličina indeksa zapisanog na disk (`faiss.write_index`).
- **Izgradnja** – treniranje + dodavanje vektora.
- **Odziv** – udeo pravih k suseda (iz ground truth fajla ili pretrage grubom silom) koje je indeks vratio.
