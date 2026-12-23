@echo off
title Adaptive Learning Platform Launcher
echo ========================================================
echo    Starting Adaptive Learning Platform
echo ========================================================

echo.
echo [1/2] Starting Backend API Server (Port 8000)...
start "ALP Backend (FastAPI)" cmd /k "set PYTHONPATH=backend&& py -3.12 -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload"

timeout /t 3 /nobreak >nul

echo [2/2] Starting Frontend Web Server (Port 5173)...
cd frontend
start "ALP Frontend (Vite React)" cmd /k "npm run dev"

echo.
echo ========================================================
echo   Platform is running!
echo   Frontend: http://localhost:5173
echo   Backend:  http://localhost:8000
echo   API Docs: http://localhost:8000/docs
echo ========================================================
pause
