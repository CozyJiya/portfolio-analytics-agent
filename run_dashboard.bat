@echo off
REM One-step launcher (Windows): sets up a virtual environment, installs
REM dependencies on first run, and opens the dashboard at http://localhost:8501
cd /d "%~dp0"
where python >nul 2>nul || (echo Python 3.10+ is required: https://www.python.org/downloads/ & pause & exit /b 1)
if not exist .venv (
  echo First run: creating a virtual environment and installing dependencies ^(1-2 minutes^)...
  python -m venv .venv || (pause & exit /b 1)
  .venv\Scripts\python -m pip install --quiet --upgrade pip
  .venv\Scripts\python -m pip install --quiet -r requirements.txt || (pause & exit /b 1)
)
if not exist .env copy .env.example .env >nul
echo Starting the dashboard at http://localhost:8501  (close this window to stop)
start "" /b .venv\Scripts\python -c "import time, webbrowser; time.sleep(5); webbrowser.open('http://localhost:8501')"
.venv\Scripts\python -m streamlit run app_streamlit.py
pause
