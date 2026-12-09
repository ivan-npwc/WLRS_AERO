@echo off
rem WLRS AERO labelling: correct the walrus outlines of chosen frames by hand.
rem   WLRS_LABEL.bat                 - the data folder chosen last time in the viewer, else
rem                                    D:\WLRS\CompositionSurveys (labelling folder <data folder>\Labeling)
rem   WLRS_LABEL.bat E:\other\folder
rem Frames get into the labelling folder with the "To labelling" button of WLRS_AERO.bat.
rem (keep this file ASCII-only: cmd misreads UTF-8 text in .bat files)
chcp 65001 >nul
title WLRS AERO labelling
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\app\launcher.ps1" -Server labeling\label_server.py %*
pause
