@echo off
REM Pokretanje aplikacije posle prve instalacije (setup.bat)
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
    echo Prvo pokreni setup.bat
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
set KMP_DUPLICATE_LIB_OK=TRUE
start "" cmd /c "timeout /t 4 >nul & start http://localhost:8000"
python -m uvicorn app.server:app --port 8000
