@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0trace_pilot\simulator\start.ps1" -Open
if errorlevel 1 pause
