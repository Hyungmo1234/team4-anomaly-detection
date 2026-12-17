@echo off
REM Run the whole HGST undersampling experiment from the committed code.
REM 00 (download + preprocessing) runs only when data\hgst is missing.
cd /d %~dp0
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
for /f %%s in ('git rev-parse HEAD') do set SHA=%%s
echo %SHA%> logs\run_sha.txt
if not exist ..\..\data\hgst\2025_Q4_HGST.csv.gz python 00_prepare_hgst.py > logs\run_00.log 2>&1
for %%H in (7 14 30) do (
  python -u 01_round1_matched_1to1.py --horizon %%H > logs\run_01_h%%H.log 2>&1
  python -u 02_round2_easyensemble.py --horizon %%H > logs\run_02_h%%H.log 2>&1
  python -u 03_validate_saved_model.py --model models\round1_lgbm_h%%H.joblib --data ..\..\data\hgst\2025_Q4_HGST.csv.gz > logs\run_03_h%%H.log 2>&1
  python -u 04_precursor_analysis.py --horizon %%H > logs\run_04_h%%H.log 2>&1
)
python 05_compare_horizons.py > logs\run_05.log 2>&1
python -u 06_model_selection.py --horizons 7 14 30 > logs\run_06.log 2>&1
echo done> logs\done.txt
