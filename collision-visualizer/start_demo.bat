@echo off
REM Starts the C++ backend (Flask -> VisualizationRunner.exe) and the 3D visualizer.
cd /d "%~dp0"
start "Collision backend (Flask :5000)" cmd /k python "..\OpenMP\api_server.py"
start "Collision visualizer (Vite :5173)" cmd /k npx vite --open
