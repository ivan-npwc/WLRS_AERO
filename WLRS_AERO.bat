@echo off
rem WLRS AERO: aerial walrus viewer and prediction. Start by double click.
rem   WLRS_AERO.bat                 - the data folder chosen last time in the viewer
rem                                   (Day list: Choose data folder...), else D:\WLRS\CompositionSurveys
rem   WLRS_AERO.bat E:\other\folder
rem First start: the browser shows an "Install components" button.
rem (keep this file ASCII-only: cmd misreads UTF-8 text in .bat files)
chcp 65001 >nul
title WLRS AERO
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0app\launcher.ps1" %*
pause
