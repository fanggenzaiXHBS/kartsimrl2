@echo off
REM Launch two-stage overnight PPO training in a new console window (Windows).
REM Usage: scripts\launch_overnight.bat
cd /d "%~dp0.."
start "KartSimRL overnight" powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_overnight.ps1"
