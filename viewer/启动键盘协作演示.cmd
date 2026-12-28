@echo off
chcp 65001 >nul
cd /d "%~dp0.."
python scripts\10_keyboard_conveyor_demo.py
if errorlevel 1 pause
