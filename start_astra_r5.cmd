@echo off
rem One-command launcher for the ASTRA R1-R5 desktop workstation.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_astra_r5.ps1" %*
