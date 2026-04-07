@echo off
cd /d %~dp0
python -m pip install -r Requirements.txt
python api.py
pause
