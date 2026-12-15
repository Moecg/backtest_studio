@echo off
setlocal
title QuantLab v2 Backtest Studio
cd /d "%~dp0"
python server.py --port 8766 --open
if errorlevel 1 pause
