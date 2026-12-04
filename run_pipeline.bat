@echo off
setlocal
if not exist ".venv\Scripts\python.exe" (
  echo Missing virtual environment. Follow the setup steps in README.md.
  exit /b 1
)
if not exist "data\raw\Loan_Pricing_Relational_2026H1.xlsx" (
  echo Missing data\raw\Loan_Pricing_Relational_2026H1.xlsx
  exit /b 1
)
.venv\Scripts\python.exe scripts\run_pipeline.py --input "data\raw\Loan_Pricing_Relational_2026H1.xlsx"

