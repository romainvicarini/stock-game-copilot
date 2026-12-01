import pathlib, sys, os
root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root)); os.chdir(root)
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(str(root / "app.py"), default_timeout=300).run()
print("exceptions (avant collage):", [e.value for e in at.exception])
txt = ("Votre portefeuille 97 293,48 €\nVotre classement 1010 / 1091\nPerformance en cours -2,71%\n"
       "1 TraderAlpha 108 692,44 +8,69%\n2 Joueur42 107 699,35 +7,70%\n3 BlueChips 107 682,64 +7,68% +11\n4 Levier59 107 681,33 +7,68% -1\nbla bla\n")
at.text_area(key="cap_txt").set_value(txt).run()
print("exceptions (après collage):", [e.value for e in at.exception])
print([w.value for w in at.sidebar.warning], [m.value for m in at.sidebar.markdown][:3])
print("rang/capital/n préremplis:", at.session_state["cap_rank"], at.session_state["cap_capital"], at.session_state["cap_n"])
