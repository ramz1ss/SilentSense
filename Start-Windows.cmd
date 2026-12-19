@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || goto error
)
set "PY=.venv\Scripts\python.exe"
if not exist ".venv\ready-v1" (
    "%PY%" -m pip install -r requirements.txt || goto error
    echo ready>.venv\ready-v1
)
"%PY%" -c "import model; model.check()" 2>nul || (
    "%PY%" model.py || goto error
    "%PY%" -c "import model; model.check()" || goto error
)
"%PY%" lipread.py %* || goto error
pause
exit /b 0
:error
echo Setup or transcription stopped. Check the README for help.
pause
exit /b 1
