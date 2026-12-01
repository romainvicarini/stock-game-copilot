import pathlib, sys, random
root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root)); import os; os.chdir(root)
import ranking as R
from engine import load_state, build_surface
random.seed(1)
rows = "".join(f"{k} Joueur{k} {108692.44 - k*35.5:,.2f} +{(108692.44-k*35.5)/1000-100:.2f}%\n".replace(",", " ").replace(".", ",", 1) if False else
               f"{k} Joueur{k} " + f"{108692.44 - k*35.5:,.2f}".replace(",", " ").replace(".", ",") + " +1,00%\n" for k in range(1, 101))
c = R.parse_capture("Votre portefeuille 97 293,48 €\nVotre classement 1010 / 1091\nPerformance en cours -2,71%\n" + rows)
print(c.n_lines_read, len(c.rows), c.warnings)
S = load_state()
S["snapshots"].append(R.build_snapshot("2026-10-06 16:30", c, c.my_rank, c.my_capital, c.total_players, c.my_perf))
fm, surf = build_surface({"snapshots": [S["snapshots"][-1]], "params": S["params"]}, 8.0, 97293.0)
print("fit ok n=", fm.n, "err", round(fm.fit_err, 4))
