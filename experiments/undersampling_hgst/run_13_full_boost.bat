@echo off
REM 13/14: (A) full-data HistGB/XGBoost H=7/14/30, (B) four ensembles. Run from this folder after git pull.
REM Optional: pass --run-gb as the first argument to also train classic GradientBoosting (H=7 only, slow).
cd /d %~dp0
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
python -c "import xgboost, lightgbm, sklearn" 2>nul || python -m pip install xgboost lightgbm scikit-learn joblib
echo [A] full-data boosting
python -u 13_full_data_boosting.py --horizons 7 14 30 --models histgb xgb %1 > logs\run_13_full_boost.log 2>&1
type logs\run_13_full_boost.log
echo [B] ensembles
python -u 14_ensembles.py --ensembles 1 2 3 4 > logs\run_14_ensembles.log 2>&1
type logs\run_14_ensembles.log
echo done
