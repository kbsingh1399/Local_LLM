@echo off
setlocal enabledelayedexpansion

echo ================================================================================
echo   BARE-METAL C / AVX2 LLM INFERENCE ENGINE BUILD SCRIPT (Windows 11)
echo ================================================================================

REM Check if cl.exe is already on PATH
where cl.exe >nul 2>&1
if %ERRORLEVEL% equ 0 (
    echo [*] Found MSVC compiler on current PATH.
    goto COMPILE
)

REM Search for vcvars64.bat in standard installation directories
set "VCVARS="
if exist "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
    set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" (
    set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" (
    set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat" (
    set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat"
)

if defined VCVARS (
    echo [*] Initializing MSVC x64 Environment: !VCVARS!
    call "!VCVARS!" >nul 2>&1
) else (
    echo [!] Could not locate vcvars64.bat automatically.
    echo [*] Checking for GCC / MinGW / Clang...
    where g++.exe >nul 2>&1
    if %ERRORLEVEL% equ 0 (
        echo [*] Found g++.exe. Compiling with GCC AVX2...
        g++ -O3 -mavx2 -mfma -fopenmp -D_CRT_SECURE_NO_WARNINGS -o infer_engine.exe infer_engine.c -lm -lpsapi
        goto POST_BUILD
    ) else (
        echo [!] No C compiler found on PATH. Please run from VS Developer Command Prompt.
        exit /b 1
    )
)

:COMPILE
echo [*] Compiling infer_engine.c with MSVC (AVX2 + FMA + OpenMP + Fast-Math)...
cl.exe /O2 /arch:AVX2 /fp:fast /openmp /W3 /D_CRT_SECURE_NO_WARNINGS /Fe:infer_engine.exe infer_engine.c

:POST_BUILD
if %ERRORLEVEL% equ 0 (
    echo.
    echo ================================================================================
    echo   BUILD SUCCESSFUL: infer_engine.exe
    echo ================================================================================
    echo [*] Binary generated: %~dp0infer_engine.exe
    del *.obj >nul 2>&1
) else (
    echo.
    echo [!] Compilation failed with error code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)
