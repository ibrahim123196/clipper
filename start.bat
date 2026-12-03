@echo off
cd /d "%~dp0"
if not exist .venv (
  echo First time setup - installing, this takes a few minutes...
  python -m venv .venv
  call .venv\Scripts\activate.bat
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate.bat
)
python -m clipper.web
pause
