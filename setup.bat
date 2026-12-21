@echo off
REM ============================================================
REM  ANN Benchmark - instalacija i pokretanje (Windows, cmd)
REM  Pokretanje:  setup.bat          (paketi + test + server)
REM               setup.bat sift     (isto + preuzimanje SIFT1M)
REM ============================================================
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo.
echo [1/6] Provera Python-a...
where python >nul 2>nul
if errorlevel 1 (
    echo Python nije pronadjen. Instaliram Python 3.12 preko winget...
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    echo.
    echo Python je instaliran. ZATVORI ovaj prozor, otvori novi cmd i ponovo pokreni setup.bat
    pause
    exit /b 1
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
    echo Potreban je Python 3.10 ili noviji. Instaliraj: winget install -e --id Python.Python.3.12
    pause
    exit /b 1
)

echo.
echo [2/6] Virtuelno okruzenje (.venv)...
if not exist ".venv\Scripts\python.exe" python -m venv .venv
call ".venv\Scripts\activate.bat"

echo.
echo [3/6] Instalacija paketa (prvi put traje nekoliko minuta)...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Instalacija paketa nije uspela. Pogledaj gresku iznad i TODO.md, odeljak "Moguce greske".
    pause
    exit /b 1
)

REM faiss i PyTorch na Windows-u ponekad ucitaju dve kopije OpenMP biblioteke
set KMP_DUPLICATE_LIB_OK=TRUE

if /i "%~1"=="sift" (
    echo.
    echo [dodatno] Preuzimanje skupa SIFT1M ^(~161 MB^)...
    if not exist "data\sift\sift_base.fvecs" (
        curl -L -o "data\sift.tar.gz" ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
        if exist "data\sift.tar.gz" (
            tar -xzf "data\sift.tar.gz" -C data
            del "data\sift.tar.gz"
        ) else (
            echo Preuzimanje nije uspelo. Preuzmi rucno sa http://corpus-texmex.irisa.fr/ i raspakuj u data\sift\
        )
    ) else (
        echo SIFT1M je vec u data\sift\
    )
)

echo.
echo [4/6] Testovi...
python -m pytest -q
if errorlevel 1 echo UPOZORENJE: neki testovi nisu prosli - pogledaj izlaz iznad.

echo.
echo [5/6] Brzi eksperiment na sintetickim podacima (1-2 minuta)...
python -m ann_bench.benchmark --config config/quick.yaml

echo.
echo [6/6] Pokrecem aplikaciju na http://localhost:8000  (zaustavljanje: Ctrl+C)
start "" cmd /c "timeout /t 5 >nul & start http://localhost:8000"
python -m uvicorn app.server:app --port 8000
