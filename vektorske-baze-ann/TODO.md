# TODO – šta treba instalirati, preuzeti i proveriti

Kod je napisan, ali **ništa nije instalirano ni preuzeto**. Ovo je redosled koraka da aplikacija proradi.
Sve komande se kucaju u korenu projekta (`vektorske-baze-ann/`).

---

## 1. Python okruženje

- [ ] Instaliraj **Python 3.10 ili noviji** (proveri sa `python --version`).
- [ ] Napravi i aktiviraj virtuelno okruženje:
  ```bash
  python -m venv .venv
  # Windows (PowerShell):
  .venv\Scripts\Activate.ps1
  # Linux / macOS:
  source .venv/bin/activate
  ```
- [ ] Instaliraj pakete:
  ```bash
  pip install -r requirements.txt
  ```
  - `faiss-cpu` – indeksi (Flat, IVF, HNSW, PQ).
  - `sentence-transformers` – samo za demo „Uporedna pretraga”; povlači i PyTorch (~1–2 GB). Ako ti demo ne treba odmah, ovu liniju možeš privremeno da zakomentarišeš.
  - `h5py` – samo ako koristiš HDF5 skupove iz ANN-Benchmarks.
- [ ] Ako `pip install faiss-cpu` ne uspe (stariji Python ili neke platforme), koristi conda:
  ```bash
  conda install -c pytorch faiss-cpu
  ```

## 2. Brza provera da sve radi (bez preuzimanja podataka)

- [ ] Testovi:
  ```bash
  pytest -q
  ```
  Očekivano: svi testovi prolaze. `test_benchmark_faiss.py` traži faiss, `test_server.py` traži fastapi i httpx; bez njih se ti testovi preskaču (skipped), ne padaju.
- [ ] Mali eksperiment na sintetičkim vektorima (1–2 minuta, ne traži nikakve fajlove):
  ```bash
  python -m ann_bench.benchmark --config config/quick.yaml
  ```
  Rezultat: `results/quick_<datum_vreme>.csv`.

## 3. Podaci za pravi eksperiment (SIFT1M)

- [ ] Preuzmi **SIFT1M** sa INRIA TEXMEX: http://corpus-texmex.irisa.fr/ – arhiva `sift.tar.gz` (~160 MB).
- [ ] Raspakuj je u `data/sift/`, tako da postoje:
  ```
  data/sift/sift_base.fvecs         (1 000 000 vektora, d = 128)
  data/sift/sift_query.fvecs        (10 000 upita)
  data/sift/sift_groundtruth.ivecs  (tačnih 100 suseda za svaki upit)
  data/sift/sift_learn.fvecs        (ne koristi se, može da ostane)
  ```
- [ ] Alternativa: HDF5 verzija iz ANN-Benchmarks (`sift-128-euclidean.hdf5`, https://ann-benchmarks.com/). Tada u konfiguraciji stavi
  `dataset: {name: hdf5, path: data/sift-128-euclidean.hdf5}` i instaliraj `h5py`.
- [ ] Prvo proba na 100 000 vektora: u `config/experiment.yaml` otkomentariši `n_base: 100000`
  (tačni susedi se tada računaju ponovo, automatski).
- [ ] Pun eksperiment:
  ```bash
  python -m ann_bench.benchmark --config config/experiment.yaml
  ```
  Okvirno trajanje na laptopu: nekoliko minuta do pola sata, najduže traje izgradnja HNSW grafa i treniranje IVF4096 (k-means).
  Preporučeno je bar 4 GB slobodne RAM memorije.

## 4. Web aplikacija

- [ ] Pokreni server:
  ```bash
  uvicorn app.server:app --reload --port 8000
  ```
- [ ] Otvori http://localhost:8000
  - **Rezultati** – izaberi CSV iz `results/`, ciljni odziv, grafik, tabela; dugme „Izvezi grafike za rad (PNG)” pravi slike i tabelu u `results/`.
  - **Novi eksperiment** – iste opcije kao YAML; „Sačuvaj konfiguraciju” upisuje `config/experiment.yaml`, „Pokreni eksperiment” radi u pozadini i prikazuje napredak i log.
  - **Uporedna pretraga** – vidi korak 5.

## 5. Demo „Uporedna pretraga”

- [ ] Pri prvoj pretrazi preuzima se model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (~470 MB, sa Hugging Face-a; potreban internet samo prvi put). Višejezični je, pa radi i za srpski tekst.
  Drugi model: postavi promenljivu okruženja `DEMO_MODEL` pre pokretanja servera.
- [ ] `data/demo/corpus.txt` sadrži samo ~90 primera rečenica (dovoljno da proveriš da sve radi).
  **Za odbranu dodaj veći korpus** (5 000–50 000 rečenica, jedna po redu), npr. rečenice iz članaka sa Vikipedije, iz skripte ili sopstvenih beleški. Sa većim korpusom razlike između Flat, HNSW i IVF-PQ postaju vidljive.
  Drugi fajl: promenljiva okruženja `DEMO_CORPUS=putanja/do/fajla.txt`.
- [ ] Vektori korpusa se keširaju u `data/demo/emb_*.npy`; posle izmene korpusa prave se ponovo, automatski.

## 6. Za rad (poglavlje 7)

- [ ] Iz pravog eksperimenta napravi grafike: u aplikaciji dugme „Izvezi grafike za rad (PNG)” ili
  ```bash
  python -m ann_bench.plots results/<fajl>.csv --out results --target 0.9
  ```
- [ ] Ubaci u rad: `*_odziv_qps.png`, po jedan `*_parametar_*.png` za IVF i HNSW, i tabelu `tabela_najbolji_*.csv`.
- [ ] Zapiši konfiguraciju računara (procesor, RAM, operativni sistem, verzija faiss-cpu) – ide u opis metodologije.

## 7. Moguće greške

- `FileNotFoundError: Nedostaju fajlovi skupa SIFT1M` – korak 3 nije završen ili je putanja pogrešna.
- `OMP: Error #15 ... libiomp5md.dll already initialized` (Windows, kada su učitani i faiss i PyTorch) – pre pokretanja postavi
  `set KMP_DUPLICATE_LIB_OK=TRUE` (cmd) ili `$env:KMP_DUPLICATE_LIB_OK="TRUE"` (PowerShell).
- Upozorenje `WARNING clustering ... please provide at least ... training points` – samo upozorenje; javlja se kod malih skupova (quick test, mali korpus).
- `k_factor traži indeks sa prerangiranjem` – factory mora da se završava sa `,RFlat` (npr. `IVF4096,PQ16,RFlat`).
- PQ16 traži da dimenzija bude deljiva sa 16 (za d = 128 je u redu). Za sopstvene podatke izaberi PQm gde d % m == 0.

## 8. GitHub (lični nalog mekfluri)

- [ ] `git init`, prvi commit, pa novi repozitorijum na https://github.com/mekfluri/ (npr. `vektorske-baze-ann`).
- [ ] `data/sift/`, keš vektora i rezultati su u `.gitignore`; u repozitorijum ide samo kod, konfiguracija i mali korpus.
