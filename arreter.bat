@echo off
rem Arrête l agent et le tableau de bord du jeu boursier
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { ($_.CommandLine -like '*jeu_bourse*agent.py*') -or ($_.CommandLine -like '*streamlit*jeu_bourse*app.py*') -or ($_.CommandLine -like '*streamlit*run app.py*') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
echo Agent et tableau de bord arretes.
timeout /t 3
