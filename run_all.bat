@echo off
REM Darb: run the whole project on this computer (Anaconda Prompt)
cd /d %~dp0
python data_preprocessing.py --raw data\raw --out data\processed || goto :error
python train.py --data data\processed --out results --epochs 30 || goto :error
streamlit run app.py
goto :eof
:error
echo Something failed. Check the error message above.
pause
