@echo off
setlocal
cd /d "%~dp0"
title AlphaLanguage Launcher

set "BASE_ARGS="
if exist "%~dp0AlphaLanguage.exe" (
    set "RUN_CMD=%~dp0AlphaLanguage.exe"
) else if exist "%~dp0venv\Scripts\python.exe" (
    set "RUN_CMD=%~dp0venv\Scripts\python.exe"
    set "BASE_ARGS=main.py"
) else if exist "%~dp0main.py" (
    set "RUN_CMD=python"
    set "BASE_ARGS=main.py"
) else (
    echo [ERROR] AlphaLanguage.exe and main.py were not found in "%~dp0".
    echo Keep launch.bat in the same folder as AlphaLanguage.exe, agent_wiki, and bin.
    pause
    exit /b 1
)

:menu
cls
echo ============================================================================
echo   AlphaLanguage Launcher (v0.19.1)
echo ============================================================================
echo   [1]  Unified Grand Trainer (recommended)
echo   [2]  Ambient Descriptions Inspector (eval-only)
echo   [3]  41x21 World Explorer (Alleys / Open Landscape)
echo   [4]  Discourse Listener Inspector (eval-only)
echo   [5]  Recursive Syntax / Simple v1 (eval-only)
echo   [6]  Compact AlphaLang v2 (eval-only)
echo   [7]  Dual Radio Dialects: Compact-R / Simple-R (eval-only)
echo   [8]  Smart Word Coinage and Fast-Mapping (eval-only)
echo   [9]  Multi-Agent 16x16 Survival PPO (eval-only)
echo   [10] Tactical 20x20 6-Room PPO (eval-only)
echo   [11] Alley Fog-of-War PPO (eval-only)
echo   [12] 2K Lexicon and Morpheme Inspector (eval-only)
echo   [13] Custom arguments (type any --mode / flags)
echo   [Q]  Quit
echo ============================================================================
set "choice="
set /p "choice=Select option [1-13 / Q]: "

if not defined choice goto menu
if /i "%choice%"=="q" exit /b 0
if "%choice%"=="1"  (set "ARGS=--mode unified-trainer" & goto run)
if "%choice%"=="2"  (set "ARGS=--mode ambient --eval-only" & goto run)
if "%choice%"=="3"  (set "ARGS=--mode world" & goto run)
if "%choice%"=="4"  (set "ARGS=--mode discourse --eval-only" & goto run)
if "%choice%"=="5"  (set "ARGS=--mode recursive --eval-only" & goto run)
if "%choice%"=="6"  (set "ARGS=--mode compact --eval-only" & goto run)
if "%choice%"=="7"  (set "ARGS=--mode radio --eval-only" & goto run)
if "%choice%"=="8"  (set "ARGS=--mode coinage --eval-only" & goto run)
if "%choice%"=="9"  (set "ARGS=--mode ma16 --eval-only" & goto run)
if "%choice%"=="10" (set "ARGS=--mode tactical --eval-only" & goto run)
if "%choice%"=="11" (set "ARGS=--mode alley-ppo --eval-only" & goto run)
if "%choice%"=="12" (set "ARGS=--mode lex2k --eval-only" & goto run)
if "%choice%"=="13" goto custom
goto menu

:custom
echo.
echo Example: --mode tactical --resume
echo Modes: unified-trainer, ambient, world, discourse, recursive, compact, radio,
echo        coinage, lex2k, ma16, tactical, alley-ppo, ambient-trainer, trainer2k,
echo        trainer, episodic, wiki, readable, morph, traffic, 2d, v1
set "ARGS="
set /p "ARGS=Arguments> "
if not defined ARGS goto menu
goto run

:run
echo.
echo Launching: %ARGS%
echo ----------------------------------------------------------------------------
"%RUN_CMD%" %BASE_ARGS% %ARGS%
echo ----------------------------------------------------------------------------
pause
goto menu