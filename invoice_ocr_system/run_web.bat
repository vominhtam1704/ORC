@echo off
REM Script để chạy web app trên Windows

cd /d "%~dp0"
streamlit run web_app.py --server.port 8501 --server.address localhost

pause

