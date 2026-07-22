@echo off
setlocal
chcp 65001 >nul

set "ROOT=%~dp0"
cd /d "%ROOT%"

if not defined OCR_MODEL_DIR set "OCR_MODEL_DIR=%ROOT%model_cache"
if not defined OCR_HOST set "OCR_HOST=127.0.0.1"
if not defined OCR_PORT set "OCR_PORT=5000"

if exist "%ROOT%python312\python.exe" goto embedded
if exist "%ROOT%.venv\Scripts\python.exe" goto venv
where py >nul 2>nul
if %errorlevel% equ 0 goto launcher

echo [错误] 未找到 Python 3.12。
echo 请创建 .venv，或将嵌入式 Python 放在 python312 目录。
pause
exit /b 1

:embedded
set "PYTHON=%ROOT%python312\python.exe"
goto run

:venv
set "PYTHON=%ROOT%.venv\Scripts\python.exe"
goto run

:launcher
echo 正在启动 OCR Web UI：http://%OCR_HOST%:%OCR_PORT%
start "" "http://%OCR_HOST%:%OCR_PORT%"
py -3.12 "%ROOT%web_ui\app.py"
goto end

:run
echo 正在启动 OCR Web UI：http://%OCR_HOST%:%OCR_PORT%
start "" "http://%OCR_HOST%:%OCR_PORT%"
"%PYTHON%" "%ROOT%web_ui\app.py"

:end
if errorlevel 1 (
  echo.
  echo [错误] 服务异常退出，请查看上方日志。
  pause
)
endlocal
