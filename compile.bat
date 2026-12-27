@echo off
setlocal

:: Configurazione compilatore
set CC=gcc
set CFLAGS=-O2 -I. -Ilibs
set NVCC=nvcc

:: Percorsi
set LIB_DIR=libs
set SRC_DIR=src
set BIN_DIR=bin

:: Crea la cartella di output se non esiste
if not exist "%BIN_DIR%" mkdir "%BIN_DIR%"

:: Gestione argomenti da riga di comando
if "%~1"=="" goto all
if /i "%~1"=="algo" goto algo
if /i "%~1"=="img" goto img
if /i "%~1"=="vid" goto vid
if /i "%~1"=="img_gpu" goto img_gpu

echo Uso: .\compile.bat [algo ^| img ^| vid ^| img_gpu]
echo   (nessun argomento) : compila entrambe le versioni CPU
echo   algo               : compila solo libs\motion_interp.c
echo   img                : compila solo image_framegen.c
echo   vid                : compila solo sequential_framegen.c
echo   img_gpu            : compila parallel_img_framegen_v0.cu con NVCC
exit /b 1

:all
call :build_algo || exit /b 1
call :build_img || exit /b 1
call :build_vid || exit /b 1
echo.
echo [OK] Compilazione completa terminata!
exit /b 0

:algo
call :build_algo || exit /b 1
echo.
echo [OK] Libreria compilata in %BIN_DIR%\motion_interp.o
exit /b 0

:img
call :build_algo || exit /b 1
call :build_img || exit /b 1
echo.
echo [OK] Eseguibile creato: %BIN_DIR%\naive_image_framegen.exe
exit /b 0

:vid
call :build_algo || exit /b 1
call :build_vid || exit /b 1
echo.
echo [OK] Eseguibile creato: %BIN_DIR%\naive_video_framegen.exe
exit /b 0

:img_gpu
call :build_img_gpu || exit /b 1
echo.
echo [OK] Eseguibile creato: %BIN_DIR%\parallel_img_framegen_v0.exe
exit /b 0

:: --- Subroutine di compilazione ---

:build_algo
echo [CC] Compilazione libreria %LIB_DIR%\motion_interp.c ...
%CC% %CFLAGS% -c "%LIB_DIR%\motion_interp.c" -o "%BIN_DIR%\motion_interp.o"
if errorlevel 1 (
    echo [ERRORE] Compilazione di motion_interp.c fallita.
    exit /b 1
)
exit /b 0

:build_img
echo [CC] Compilazione %SRC_DIR%\image_version\image_framegen.c ...
%CC% %CFLAGS% "%SRC_DIR%\image_version\image_framegen.c" "%BIN_DIR%\motion_interp.o" -lm -o "%BIN_DIR%\naive_image_framegen.exe"
if errorlevel 1 (
    echo [ERRORE] Compilazione di image_framegen.c fallita.
    exit /b 1
)
exit /b 0

:build_vid
echo [CC] Compilazione %SRC_DIR%\video_version\sequential_framegen.c ...
%CC% %CFLAGS% "%SRC_DIR%\video_version\sequential_framegen.c" "%BIN_DIR%\motion_interp.o" -lm -o "%BIN_DIR%\naive_video_framegen.exe"
if errorlevel 1 (
    echo [ERRORE] Compilazione di video_framegen.c fallita.
    exit /b 1
)
exit /b 0

:build_img_gpu
echo [NVCC] Compilazione %SRC_DIR%\image_version\parallel_img_framegen_v0.cu ...
%NVCC% -O2 -I. -Ilibs "%SRC_DIR%\image_version\parallel_img_framegen_v0.cu" "%LIB_DIR%\motion_interp.c" -o "%BIN_DIR%\parallel_img_framegen_v0.exe"
if errorlevel 1 (
    echo [ERRORE] Compilazione CUDA fallita.
    exit /b 1
)
exit /b 0
