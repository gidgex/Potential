@echo off
REM ===================================================================
REM  Build Superconductor Crystal Lab into a single Windows .exe
REM  Output:  dist\SuperconductorCrystalLab.exe
REM ===================================================================
echo Building SuperconductorCrystalLab.exe ...
python -m PyInstaller --noconfirm --onefile --windowed ^
  --name SuperconductorCrystalLab ^
  --collect-data matplotlib ^
  --exclude-module PyQt5 --exclude-module PyQt6 ^
  --exclude-module PySide2 --exclude-module PySide6 ^
  --exclude-module IPython --exclude-module pytest ^
  main.py
echo.
echo Done.  The executable is in the dist\ folder.
pause
