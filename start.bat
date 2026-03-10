@echo off
echo ============================================================
echo   DeepGuard AI - Lip-Sync Deepfake Detection System
echo ============================================================
echo.

echo [1/3] Checking Python installation...
python --version
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.9 or higher from https://python.org
    pause
    exit /b 1
)
echo.

echo [2/3] Installing dependencies...
echo This may take a few minutes on first run...
pip install -q flask flask-cors numpy torch librosa opencv-python soundfile werkzeug tqdm pillow
echo.

echo [3/3] Generating demo model...
python train.py
echo.

echo ============================================================
echo   Starting DeepGuard AI Server
echo ============================================================
echo.
echo Backend API: http://localhost:5000
echo Web Interface: Open index.html in your browser
echo.
echo Press CTRL+C to stop the server
echo.

python app.py
