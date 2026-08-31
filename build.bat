@echo off
REM ============================================================================
REM  build.bat - one-command Windows build (MSVC, no dependencies)
REM
REM    build.bat            release build  -> infer_engine.exe
REM    build.bat test       build and run the validation suite
REM    build.bat clang      build with clang-cl instead of cl
REM
REM  Every ISA variant (baseline / AVX2 / AVX-512+VNNI) is compiled into the
REM  same .exe and picked at runtime by CPUID, so the binary runs on any x64
REM  machine from a 2009 Nehalem to a Zen 5 and still uses the fastest path.
REM ============================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "MODE=%~1"
set "BUILD=build"
if not exist "%BUILD%" mkdir "%BUILD%"

REM ---------------------------------------------------------------- toolchain
where cl >nul 2>&1
if errorlevel 1 (
    echo [*] MSVC 'cl' not on PATH - looking for a Visual Studio install...
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" (
        for /f "usebackq tokens=*" %%i in (`"!VSWHERE!" -latest -products * ^
            -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
            set "VSPATH=%%i"
        )
        if defined VSPATH (
            echo [*] found: !VSPATH!
            call "!VSPATH!\VC\Auxiliary\Build\vcvars64.bat" >nul
        )
    )
)

where cl >nul 2>&1
if errorlevel 1 (
    echo.
    echo [!] MSVC not found. Either:
    echo     - open an "x64 Native Tools Command Prompt for VS" and rerun, or
    echo     - install the free Build Tools:
    echo       https://visualstudio.microsoft.com/visual-cpp-build-tools/
    echo     - or build with MinGW / clang:   mingw32-make
    echo.
    exit /b 1
)

REM ------------------------------------------------------------------- flags
REM /O2 speed, /Oi intrinsics, /GL whole program opt, /fp:fast, /MT static CRT
set "CC=cl"
set "CFLAGS=/nologo /O2 /Oi /Ot /GL /GS- /fp:fast /MT /W3 /D_CRT_SECURE_NO_WARNINGS /DLLM_BUILD_AVX2 /DLLM_BUILD_AVX512"
set "LDFLAGS=/link /LTCG /OPT:REF /OPT:ICF"

if /i "%MODE%"=="clang" (
    set "CC=clang-cl"
    set "CFLAGS=/nologo /O2 /Oi /fp:fast /MT /W3 /D_CRT_SECURE_NO_WARNINGS /DLLM_BUILD_AVX2 /DLLM_BUILD_AVX512"
    set "LDFLAGS=/link /OPT:REF"
)

echo.
echo   compiler : %CC%
echo   flags    : /O2 /arch:AVX2 (+ AVX-512 variant, runtime dispatch)
echo.

REM ------------------------------------------------- per-ISA translation units
echo [1/5] kernels_generic.c  (SSE2 baseline, runs on any x64)
%CC% %CFLAGS% /c kernels_generic.c /Fo%BUILD%\kernels_generic.obj || goto :fail

echo [2/5] kernels_avx2.c     (/arch:AVX2 - Haswell and newer)
%CC% %CFLAGS% /arch:AVX2 /c kernels_avx2.c /Fo%BUILD%\kernels_avx2.obj || goto :fail

echo [3/5] kernels_avx512.c   (/arch:AVX512 - Skylake-X / Zen 4 and newer)
%CC% %CFLAGS% /arch:AVX512 /c kernels_avx512.c /Fo%BUILD%\kernels_avx512.obj || goto :fail

echo [4/5] engine + dispatch
%CC% %CFLAGS% /c kernels.c      /Fo%BUILD%\kernels.obj      || goto :fail
%CC% %CFLAGS% /c infer_engine.c /Fo%BUILD%\infer_engine.obj || goto :fail

echo [5/5] linking infer_engine.exe
%CC% %CFLAGS% /c main.c /Fo%BUILD%\main.obj || goto :fail
link.exe /OUT:infer_engine.exe /NOLOGO %BUILD%\main.obj %BUILD%\infer_engine.obj %BUILD%\kernels.obj ^
     %BUILD%\kernels_generic.obj %BUILD%\kernels_avx2.obj %BUILD%\kernels_avx512.obj %LDFLAGS% || goto :fail

echo.
echo   OK  : infer_engine.exe
for %%A in (infer_engine.exe) do echo   size: %%~zA bytes
echo.

REM ------------------------------------------------------------------- tests
if /i "%MODE%"=="test" (
    echo [*] building the validation suite...
    %CC% %CFLAGS% /c tests\test_kernels.c /Fo%BUILD%\test_kernels.obj || goto :fail
    link.exe /OUT:%BUILD%\test_kernels.exe /NOLOGO %BUILD%\test_kernels.obj %BUILD%\kernels.obj ^
         %BUILD%\kernels_generic.obj %BUILD%\kernels_avx2.obj %BUILD%\kernels_avx512.obj %LDFLAGS% || goto :fail
    %CC% %CFLAGS% /c tests\test_forward.c /Fo%BUILD%\test_forward.obj || goto :fail
    link.exe /OUT:%BUILD%\test_forward.exe /NOLOGO %BUILD%\test_forward.obj %BUILD%\infer_engine.obj %BUILD%\kernels.obj ^
         %BUILD%\kernels_generic.obj %BUILD%\kernels_avx2.obj %BUILD%\kernels_avx512.obj %LDFLAGS% || goto :fail
    echo.
    echo === 1/2 kernel golden vectors ===
    %BUILD%\test_kernels.exe tests\kernel_vectors.bin || goto :fail
    echo === 2/2 end-to-end forward pass ===
    %BUILD%\test_forward.exe tests || goto :fail
)

echo   quick start:
echo     infer_engine.exe -m model.gguf                 interactive chat
echo     infer_engine.exe -m model.gguf --bench         throughput benchmark
echo     infer_engine.exe --bench-kernels               kernel microbenchmark
echo.
exit /b 0

:fail
echo.
echo [!] BUILD FAILED
exit /b 1
