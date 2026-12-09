@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)

echo Starting AgentLens External Ingestion API (127.0.0.1:8502) and Streamlit UI (8501)...
start /B "" "%PY_EXE%" -m src.external.ingest_server
"%PY_EXE%" -m streamlit run app.py
pause
