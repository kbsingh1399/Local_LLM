@echo off
setlocal enabledelayedexpansion

title ⚡ Bare-Metal LLM Studio (Windows 11 / AVX2 + CUDA)
cls

echo ================================================================================
echo   ⚡ BARE-METAL LLM STUDIO - 1-CLICK LAUNCHER
echo   Target: AMD Ryzen 5 5600H (AVX2+FMA3) ^| NVIDIA GTX 1650 ^| 8GB Zero-Copy
echo ================================================================================
echo.

cd /d "%~dp0"

:: 1. Check if infer_engine.exe exists
if not exist "infer_engine.exe" (
    echo [*] Binary infer_engine.exe not found. Running automated build script...
    call build.bat
    if errorlevel 1 (
        echo [!] Build failed. Please ensure MSVC C++ build tools are installed.
        pause
        exit /b 1
    )
)

:: 2. Check if a default model exists, if not trigger 0.5B instant downloader
if not exist "*.gguf" (
    echo [*] No .gguf model found in folder. Downloading instant verification model (Qwen2.5-0.5B)...
    python download_model.py --preset qwen2.5-coder-0.5b-q4_0
)

:: 3. Launch Web Server and Open Browser
echo.
echo [*] Starting Bare-Metal LLM Streaming Server on http://127.0.0.1:8999 ...
echo [*] Opening Web Studio in default browser...
start http://127.0.0.1:8999

python server.py

pause
