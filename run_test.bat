@echo off
echo ========================================
echo BMS Anomaly Detection System
echo ========================================
echo.

if "%1"=="" (
    echo Usage: run_test.bat ^<filename^>
    echo Example: run_test.bat bms_anomaly_dataset_v5.xlsx
    echo.
    echo This will test your BMS data for anomalies.
    pause
    exit /b 1
)

echo Testing file: %1
echo.

python test_data.py "%1"

echo.
echo Press any key to exit...
pause >nul