#!/usr/bin/env bash
# One-step launcher (Mac / Linux): sets up a virtual environment, installs
# dependencies on first run, and opens the dashboard at http://localhost:8501
set -e
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)
if [ -z "$PY" ]; then echo "Python 3.10+ is required: https://www.python.org/downloads/"; exit 1; fi
if [ ! -d .venv ]; then
  echo "First run: creating a virtual environment and installing dependencies (1-2 minutes)..."
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r requirements.txt
fi
[ -f .env ] || cp .env.example .env
echo "Starting the dashboard at http://localhost:8501  (press Ctrl+C to stop)"
# Open the browser once the server has had a moment to start.
.venv/bin/python -c "import time, webbrowser; time.sleep(4); webbrowser.open('http://localhost:8501')" &
exec .venv/bin/python -m streamlit run app_streamlit.py "$@"
