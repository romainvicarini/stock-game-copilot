@echo off
cd /d "%~dp0"
title Tableau de bord jeu boursier
start "" http://localhost:8501
.venv\Scripts\streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false
