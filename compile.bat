@echo off
setlocal

:: Configurazione compilatore
set CC=gcc
set CFLAGS=-O2 -I. -Ialgorithms -Ilibs

:: Percorsi
set ALGO_DIR=algorithms
set SRC_DIR=src
set BIN_DIR=bin

:: Crea la cartella di output se non esiste
if not exist "%BIN_DIR%" mkdir "%BIN_DIR%"

:: Gestione argomenti da riga di comando
if "%~1"=="" goto all
if /i "%~1"=="algo" goto algo
if /i "%~1"=="img" goto img
if /i "%~1"=="vid" goto vid

echo Uso: .\compile.bat [algo ^| img ^| vid]
echo   (nessun argomento) : compila tutto
echo   algo               : compila solo algorithms\motion_interp.c
echo   img                : compila solo image_framegen.c
echo   vid                : compila solo video_framegen.c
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
echo [OK] Libreria compilata in %ALGO_DIR%\motion_interp.o
exit /b 0

:img
if not exist "%ALGO_DIR%\motion_interp.o" call :build_algo || exit /b 1
call :build_img || exit /b 1
echo.
echo [OK] Eseguibile creato: %BIN_DIR%\image_framegen.exe
exit /b 0

:vid
if not exist "%ALGO_DIR%\motion_interp.o" call :build_algo || exit /b 1
call :build_vid || exit /b 1
echo.
echo [OK] Eseguibile creato: %BIN_DIR%\video_framegen.exe
exit /b 0

:: --- Subroutine di compilazione ---

:build_algo
echo [CC] Compilazione libreria %ALGO_DIR%\motion_interp.c ...
%CC% %CFLAGS% -c "%ALGO_DIR%\motion_interp.c" -o "%ALGO_DIR%\motion_interp.o"
if errorlevel 1 (
    echo [ERRORE] Compilazione di motion_interp.c fallita.
    exit /b 1
)
exit /b 0

:build_img
echo [CC] Compilazione %SRC_DIR%\image_version\image_framegen.c ...
%CC% %CFLAGS% "%SRC_DIR%\image_version\image_framegen.c" "%ALGO_DIR%\motion_interp.o" -o "%BIN_DIR%\naive_image_framegen.exe"
if errorlevel 1 (
    echo [ERRORE] Compilazione di image_framegen.c fallita.
    exit /b 1
)
exit /b 0

:build_vid
echo [CC] Compilazione %SRC_DIR%\video_version\sequential_framegen.c ...
%CC% %CFLAGS% "%SRC_DIR%\video_version\sequential_framegen.c" "%ALGO_DIR%\motion_interp.o" -o "%BIN_DIR%\naive_video_framegen.exe"
if errorlevel 1 (
    echo [ERRORE] Compilazione di video_framegen.c fallita.
    exit /b 1
)
exit /b 0