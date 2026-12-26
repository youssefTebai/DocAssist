@echo off
rem Double-cliquez sur ce fichier pour ouvrir Mini-MedAssist dans le navigateur.
title Mini-MedAssist
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PYTHONPATH=%~dp0src"

if not exist ".venv\Scripts\python.exe" (
  echo Environnement Python absent : suivez l'etape 1 du fichier README.md.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -m minimedassist.lancement %*
if errorlevel 1 (
  echo.
  echo Mini-MedAssist s'est arrete avec une erreur : lisez le message ci-dessus.
  pause
  exit /b 1
)
