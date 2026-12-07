@echo off
setlocal EnableDelayedExpansion
echo ========================================================
echo   ViewTec FieldOps AI STT Service + ngrok Tunnel
echo ========================================================
echo.

cd /d "%~dp0"

if not exist ".env" (
    echo [INFO] Creating .env from .env.example ...
    copy /Y ".env.example" ".env" >nul
)

REM Read AI_NGROK_DOMAIN from .env if configured
set "NGROK_DOMAIN="
for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
    if /I "%%A"=="AI_NGROK_DOMAIN" set "NGROK_DOMAIN=%%B"
)

echo Starting FastAPI server on http://localhost:8000 ...
start "ViewTec AI STT Server" cmd /k "cd /d "%~dp0" && python -m uvicorn server:app --host 0.0.0.0 --port 8000"

timeout /t 3 /nobreak >nul

where ngrok >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo [WARNING] ngrok was not found in PATH!
    echo Install ngrok via:  winget install Ngrok.Ngrok
    echo Then run:           ngrok config add-authtoken YOUR_NGROK_TOKEN
    if not "!NGROK_DOMAIN!"=="" (
        echo And expose port:    ngrok http --url=!NGROK_DOMAIN! 8000
    ) else (
        echo And expose port:    ngrok http 8000
    )
    pause
    exit /b 1
)

if not "!NGROK_DOMAIN!"=="" (
    echo Starting ngrok tunnel at https://!NGROK_DOMAIN! ...
    ngrok http --url=!NGROK_DOMAIN! 8000
) else (
    echo Starting ngrok tunnel on port 8000 ...
    ngrok http 8000
)
