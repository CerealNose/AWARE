@echo off
rem Usage: run_experiment_002.bat dev   or   run_experiment_002.bat all
rem Set AWARE_PYTHON to a Python 3.12 with the packages in pyproject.toml, or activate one first.
setlocal
set PYTHONUTF8=1
set CUDA_DEVICE_ORDER=PCI_BUS_ID
if not defined CUDA_VISIBLE_DEVICES set CUDA_VISIBLE_DEVICES=0
if not defined AWARE_PYTHON set AWARE_PYTHON=python
pushd "%~dp0" || exit /b 1
title AWARE experiment 002, %1 (safe to close: it resumes)
"%AWARE_PYTHON%" -u -W ignore -m aware.exp002.run %1 2>> results\experiment_002_errors.txt
echo exit code %errorlevel%
popd
pause
