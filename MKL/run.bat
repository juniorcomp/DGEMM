@echo off
setlocal
rem Configure oneAPI with setvars.bat before calling this script.
set MKL_INTERFACE_LAYER=LP64
set MKL_THREADING_LAYER=INTEL
set "PATH=%CMPLR_ROOT%\bin;%MKLROOT%\bin;%PATH%"
"%~dp0program.exe"

echo.
