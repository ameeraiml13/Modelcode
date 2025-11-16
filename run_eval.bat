@echo off
REM -- change paths below if needed --
set PY=python
set SCRIPT=try1.py
set XLSX="D:\GaanaSampradaya\Modelcode\FolkDatasetUpdated.xlsx"
set OUTCSV="translation_accuracy_clean.csv"

echo Running evaluation...
%PY% %SCRIPT% eval --xlsx %XLSX% --out %OUTCSV%
echo Done. Saved: %OUTCSV%
pause
