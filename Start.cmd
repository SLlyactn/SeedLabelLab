@echo off
setlocal
cd /d "%~dp0"
python -B main.py demo demo-%RANDOM%-%RANDOM%
exit /b %errorlevel%
