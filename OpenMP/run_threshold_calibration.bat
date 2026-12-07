@echo off
setlocal
cd /d "%~dp0"
echo ==========================================
echo Adaptive Selector Threshold Calibration
echo ==========================================
cmake -S . -B build_threshold
if errorlevel 1 goto fail
cmake --build build_threshold --config Release --target ThresholdCalibration
if errorlevel 1 goto fail

if exist "build_threshold\Release\ThresholdCalibration.exe" (
  "build_threshold\Release\ThresholdCalibration.exe"
) else if exist "build_threshold\ThresholdCalibration.exe" (
  "build_threshold\ThresholdCalibration.exe"
) else (
  echo Could not locate ThresholdCalibration.exe
  goto fail
)
if errorlevel 1 goto fail

python generate_threshold_plots.py
if errorlevel 1 (
  echo Python plotting failed. Install matplotlib with: py -m pip install matplotlib
  goto fail
)
echo.
echo COMPLETE. See threshold_graphs and threshold_*.csv in this folder.
pause
exit /b 0
:fail
echo.
echo Calibration did not complete. Check the error messages above.
pause
exit /b 1
