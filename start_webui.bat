@echo off
cd /d D:\ProjectClaudeCode\015-ocr\web_ui
echo Starting Unlimited-OCR Web UI...
echo.
echo Model: Unlimited-OCR (3B)
echo GPU: NVIDIA RTX 3060 Ti
echo CUDA: 12.8 (compat)
echo.
echo Loading model (~15s)...
echo.
start "" "D:\ProjectClaudeCode\015-ocr\python312\python.exe" app.py
echo.
echo Waiting for server...
timeout /t 25 /nobreak >nul
echo.
echo ========================================
echo   Open: http://127.0.0.1:5000
echo ========================================
echo.
pause
