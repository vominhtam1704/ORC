#!/bin/bash
# Script để chạy web app

cd "$(dirname "$0")"
streamlit run web_app.py --server.port 8501 --server.address localhost

