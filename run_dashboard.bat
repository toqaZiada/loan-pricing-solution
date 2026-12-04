@echo off
setlocal
if not exist ".venv\Scripts\streamlit.exe" (
  echo Missing Streamlit. Follow the setup steps in README.md.
  exit /b 1
)
.venv\Scripts\streamlit.exe run dashboard\app.py

