import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import ranking as R

NB = "\u00a0"; NN = "\u202f"
HEAD = "Votre portefeuille 97 293,48 €\nVotre classement 1010 / 1091\nPerformance en cours -2,71%\n"
TAB = ("Classement\tJoueur\tValorisation\tGains (%)\tProgression\n"
       "1\tTraderAlpha\t108 692,44 €\t+8,69%\t\n2\tJoueur42\t107 699,35 €\t+7,70%\t\n"
       "3\tBlueChips\t107 682,64 €\t+7,68%\t+11\n4\tLevier59\t107 681,33 €\t+7,68%\t-1\n")
SPC = ("1 TraderAlpha 108 692,44 +8,69%\n2 Joueur42 107 699,35 +7,70%\n"
       "3 BlueChips 107 682,64 +7,68% +11\n4 Levier59 107 681,33 +7,68% -1\n")

def check(c, label):
    p = c.podium()
    assert [x["capital"] for x in p] == [108692.44, 107699.35, 107682.64], label
    assert [x["pseudo"] for x in p] == ["TraderAlpha", "Joueur42", "BlueChips"], label
    assert (c.my_rank, c.total_players, c.my_capital, c.my_perf) == (1010, 1091, 97293.48, -2.71), label
    assert c.n_lines_read == 4 and c.mode == "site" and not c.warnings, (label, c.warnings)
    assert c.rows[3]["capital"] == 107681.33 and c.rows[3]["gain"] == 7.68, label

check(R.parse_capture(HEAD + TAB), "tabs")
check(R.parse_capture(HEAD + SPC), "espaces")
check(R.parse_capture(HEAD.replace(" ", NB) + SPC.replace(" 1", NN + "1")), "insécables")
check(R.parse_capture("Votre portefeuille 97 293,48 € Votre classement 1010 / 1091 Performance en cours -2,71%\n" + SPC), "collé")
check(R.parse_capture(HEAD + SPC.replace(" ", "   ") ), "espaces multiples")
c = R.parse_capture(HEAD + SPC + SPC + TAB); assert c.n_lines_read == 12 and len(c.rows) == 4 and not c.warnings; c.n_lines_read = 4; check(c, "multi-pages")

# pseudo avec chiffres/espaces/majuscules ; ligne illisible signalée sans bloquer
c = R.parse_capture(HEAD + "1 Big Boss 77 108 692,44 +8,69%\n2\tXENA 2000\t107 699,35\t+7,70%\t\nblabla\n9 Cassé\n")
assert c.rows[0]["pseudo"] == "Big Boss 77" and c.rows[0]["capital"] == 108692.44, c.rows
assert c.rows[1]["pseudo"] == "XENA 2000", c.rows
assert c.n_lines_read == 2 and any("2 ligne(s) illisible" in w for w in c.warnings), c.warnings

# ancien format
c = R.parse_capture("1;108692.44\n2;107699,35\n3;107682.64\n333;100610.25")
assert c.mode == "legacy" and c.n_lines_read == 4 and c.rows[0]["capital"] == 108692.44 and c.rows[3]["rang"] == 333

# sans en-tête : avertissement
c = R.parse_capture(SPC)
assert c.my_rank is None and any("En-tête absent" in w for w in c.warnings)

# snapshot + compat anciennes captures
c = R.parse_capture(HEAD + SPC)
s = R.build_snapshot("2026-10-06 16:30", c, c.my_rank, c.my_capital, c.total_players, c.my_perf)
assert s["ranks"] == [1, 2, 3, 4, 1010] and s["n_players"] == 1091 and s["my_rank"] == 1010 and s["values"][-1] == 97293.48
old = {"ts": "2026-10-05 17:34", "ranks": [1, 2, 3, 333], "values": [107408.47, 106396.63, 106229.06, 100610.25],
       "n_players": 1081, "my_rank": 333}
rows, me, (rk, n), prev = R.podium_table([old, s], my_now=97000)
assert (rk, n) == (1010, 1091) and me == 97293.48 and len(rows) == 3
assert abs(rows[0]["écart €"] - (108692.44 - 97293.48)) < 1e-6
assert abs(rows[0]["Δ capital"] - (108692.44 - 107408.47)) < 1e-6 and rows[0]["Δ écart €"] is None  # ancien : pas de mon capital
rows, *_ = R.podium_table([old], my_now=97000)
assert rows[0]["capital"] == 107408.47 and rows[0]["Δ capital"] is None
h = R.history_frame([old, s]); assert h[0]["moi"] is None and h[1]["moi"] == 97293.48 and h[0]["2e"] == 106396.63
print("OK")
