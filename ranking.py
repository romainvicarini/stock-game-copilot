"""Lecture d'un collage de la page « Classements » du site du jeu (en-tête + tableau) et utilitaires « Podium & moi ».

Format reconnu : « Votre portefeuille 97 293,48 € », « Votre classement 1010 / 1091 », « Performance en cours -2,71% »,
puis des lignes « rang  pseudo  valorisation  gain %  [progression] » (tabulations ou espaces multiples).
Repli : l'ancien format « rang;capital », une ligne par point.
Aucune dépendance en dehors de la bibliothèque standard.
"""
import re
from dataclasses import dataclass, field

_SPACES = dict.fromkeys(map(ord, "      "), " ")
_SIGN = r"[+\-−–]"
_NUM = r"\d{1,3}(?: \d{3})+(?:,\d+)?|\d+(?:,\d+)?"          # « 108 692,44 » ou « 97293,48 »

RE_PORTFOLIO = re.compile(rf"Votre\s+portefeuille\s*:?\s*({_SIGN}?\s*(?:{_NUM}))\s*€?", re.I)
RE_RANK = re.compile(r"Votre\s+classement\s*:?\s*(\d+)\s*/\s*(\d+)", re.I)
RE_PERF = re.compile(rf"Performance\s+en\s+cours\s*:?\s*({_SIGN}?\s*\d+(?:,\d+)?)\s*%", re.I)
RE_ROW = re.compile(rf"^(\d{{1,6}})\s+(.+?)\s+({_NUM})\s*€?\s+({_SIGN}?\d+(?:,\d+)?)\s*%(?:\s+\S{{1,6}})?$")
RE_LEGACY = re.compile(r"^(\d{1,6})\s*;\s*(\d[\d \.]*(?:,\d+)?)$")
MAX_PLAUSIBLE = 1_000_000.0                                 # un capital de joueur dépasse très rarement 1 M€ (départ : 100 k€)
RE_TABLE_HEAD = re.compile(r"^(classement|joueur|valorisation|gains?|progression|rang|pseudo|[\s()%/]|\|)+$", re.I)


def fr_number(s):
    """'-2,71%' / '97 293,48 €' / '+8,69%' -> float ; lève ValueError si illisible."""
    t = str(s).translate(_SPACES).replace("−", "-").replace("–", "-")
    t = t.replace("€", "").replace("%", "").replace(" ", "")
    if "," in t:
        t = t.replace(".", "").replace(",", ".")
    return float(t)


@dataclass
class Capture:
    mode: str = "vide"                     # "site" | "legacy" | "vide"
    rows: list = field(default_factory=list)   # [{"rang", "pseudo", "capital", "gain"}] triées, dédoublonnées
    my_capital: float = None
    my_rank: int = None
    total_players: int = None
    my_perf: float = None                  # en %, ex. -2.71
    warnings: list = field(default_factory=list)
    n_lines_read: int = 0

    def podium(self):
        by = {r["rang"]: r for r in self.rows}
        return [by.get(k) for k in (1, 2, 3)]


def parse_capture(text: str) -> Capture:
    cap = Capture()
    text = (text or "").translate(_SPACES)
    m = RE_PORTFOLIO.search(text)
    if m:
        try:
            cap.my_capital = fr_number(m.group(1))
        except ValueError:
            cap.warnings.append(f"Portefeuille illisible : « {m.group(1)} ».")
    m = RE_RANK.search(text)
    if m:
        cap.my_rank, cap.total_players = int(m.group(1)), int(m.group(2))
    m = RE_PERF.search(text)
    if m:
        try:
            cap.my_perf = fr_number(m.group(1))
        except ValueError:
            cap.warnings.append(f"Performance illisible : « {m.group(1)} ».")

    site_rows, legacy_rows, bad = [], [], []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or RE_PORTFOLIO.search(line) or RE_RANK.search(line) or RE_PERF.search(line):
            continue
        if RE_TABLE_HEAD.match(re.sub(r"\s+", " ", line)):
            continue
        row = _site_row(raw)
        if row:
            site_rows.append(row)
        elif RE_LEGACY.match(line):
            r, v = RE_LEGACY.match(line).groups()
            try:
                legacy_rows.append({"rang": int(r), "pseudo": None, "capital": fr_number(v) if "," in v else float(v.replace(" ", "")),
                                    "gain": None})
            except ValueError:
                bad.append(line)
        else:
            bad.append(line)

    # le format du site prime ; l'ancien format n'est utilisé que si le collage ne ressemble pas au site
    if site_rows:
        cap.mode, rows = "site", site_rows
        if legacy_rows:
            bad.extend(f"{r['rang']};{r['capital']}" for r in legacy_rows)
    elif legacy_rows:
        cap.mode, rows = "legacy", legacy_rows
    else:
        rows = []
    cap.n_lines_read = len(rows)
    if bad:
        shown = " | ".join(b[:60] for b in bad[:5]) + (f" … (+{len(bad) - 5})" if len(bad) > 5 else "")
        cap.warnings.append(f"{len(bad)} ligne(s) illisible(s), ignorée(s) : {shown}")

    seen = {}
    for r in rows:
        if r["rang"] in seen:
            if abs(seen[r["rang"]]["capital"] - r["capital"]) > 0.005:
                cap.warnings.append(f"Rang {r['rang']} en double avec deux capitaux différents "
                                    f"({seen[r['rang']]['capital']:,.2f} / {r['capital']:,.2f}) : le premier est conservé.")
            continue
        seen[r["rang"]] = r
    cap.rows = [seen[k] for k in sorted(seen)]

    vals = [r["capital"] for r in cap.rows]
    for a, b, ra, rb in zip(vals, vals[1:], cap.rows, cap.rows[1:]):
        if b > a + 0.005:
            cap.warnings.append(f"Capital non décroissant entre les rangs {ra['rang']} et {rb['rang']} : à vérifier.")
            break
    if cap.rows and cap.rows[0]["rang"] != 1:
        cap.warnings.append(f"Le rang 1 est absent (le plus haut collé est {cap.rows[0]['rang']}) : "
                            "le « 1er » ne sera pas fiable.")
    elif cap.rows and not all(k in seen for k in (1, 2, 3)):
        cap.warnings.append("Le podium est incomplet (rangs 1, 2 et 3 attendus).")
    if cap.total_players and cap.rows and cap.rows[-1]["rang"] > cap.total_players:
        cap.warnings.append(f"Rang {cap.rows[-1]['rang']} supérieur au nombre de joueurs ({cap.total_players}).")
    if cap.mode == "site" and cap.my_capital is None:
        cap.warnings.append("En-tête absent : saisis ton capital, ton rang et le nombre de joueurs à la main.")
    return cap


def _site_row(raw):
    """Une ligne du tableau -> dict, ou None. Les tabulations donnent les colonnes exactes ; sinon expression régulière."""
    if "\t" in raw:
        cols = [c.strip() for c in raw.split("\t")]
        cols = [c for c in cols if c != ""] if len(cols) < 4 else cols
        if len(cols) >= 4 and re.fullmatch(r"\d{1,6}", cols[0]) and cols[1]:
            try:
                return {"rang": int(cols[0]), "pseudo": cols[1], "capital": fr_number(cols[2]), "gain": fr_number(cols[3])}
            except ValueError:
                pass
    m = RE_ROW.match(re.sub(r"\s+", " ", raw.replace("	", "  ")).strip())
    if not m:
        return None
    rang, pseudo, cap_s, gain_s = m.groups()
    # pseudo se terminant par des nombres (« Big Boss 77 108 692,44 ») : la regex absorbe trop de chiffres dans le
    # capital ; on rend les groupes de milliers au pseudo tant que le capital dépasse MAX_PLAUSIBLE
    parts = cap_s.split(" ")
    while len(parts) > 1 and fr_number(" ".join(parts)) > MAX_PLAUSIBLE:
        pseudo, parts = pseudo + " " + parts[0], parts[1:]
    try:
        return {"rang": int(rang), "pseudo": pseudo.strip(), "capital": fr_number(" ".join(parts)), "gain": fr_number(gain_s)}
    except ValueError:
        return None


# ---------------------------------------------------------------- enregistrement / relecture (compatibilité ascendante)
def build_snapshot(ts, cap: Capture, my_rank, my_capital, total_players, my_perf=None):
    """Snapshot au format existant (ts, ranks, values, n_players, my_rank) + champs optionnels pseudos/gains/…"""
    rows = list(cap.rows)
    ranks = [r["rang"] for r in rows]
    values = [r["capital"] for r in rows]
    pseudos = [r["pseudo"] for r in rows]
    gains = [r["gain"] for r in rows]
    if my_rank and my_capital and my_rank not in ranks:       # mon point sert aussi à caler le peloton, comme avant
        i = sum(1 for k in ranks if k < my_rank)
        ranks.insert(i, int(my_rank)); values.insert(i, float(my_capital))
        pseudos.insert(i, "(moi)"); gains.insert(i, my_perf)
    by = {r["rang"]: r for r in rows}
    return {"ts": ts, "ranks": ranks, "values": values, "n_players": int(total_players), "my_rank": int(my_rank) if my_rank else None,
            "pseudos": pseudos, "gains": gains,
            "top3": [{"rang": k, "pseudo": by[k]["pseudo"], "capital": by[k]["capital"]} for k in (1, 2, 3) if k in by],
            "my_capital": float(my_capital) if my_capital else None, "my_perf": my_perf,
            "total_players": int(total_players), "n_lines": cap.n_lines_read}


def snap_podium(s):
    """Capital et pseudo des rangs 1..3 d'un snapshot, ancien ou nouveau format (None si inconnu)."""
    out = {}
    for t in s.get("top3") or []:
        out[t["rang"]] = (t["capital"], t.get("pseudo"))
    for k in (1, 2, 3):
        if k not in out and k in s["ranks"]:
            out[k] = (s["values"][s["ranks"].index(k)], None)
    return {k: out.get(k, (None, None)) for k in (1, 2, 3)}


def podium_table(snaps, my_now=None):
    """Lignes « Podium & moi » pour la dernière capture, avec l'évolution depuis la précédente.
    Capital personnel = celui du site à la capture ; à défaut (ancienne capture) `my_now`."""
    cur = snaps[-1]
    prev = snaps[-2] if len(snaps) > 1 else None
    me = cur.get("my_capital") or my_now
    me_prev = (prev.get("my_capital") if prev else None)
    pc, pp = snap_podium(cur), (snap_podium(prev) if prev else {})
    rows = []
    for k, lab in ((1, "1er"), (2, "2e"), (3, "3e")):
        cap, pseudo = pc[k]
        if cap is None:
            continue
        gap = cap - me if me else None
        gap_pct = cap / me - 1 if me else None
        d_cap = d_gap = None
        pcap = pp.get(k, (None, None))[0] if prev else None
        if pcap is not None:
            d_cap = cap - pcap
            if me_prev and gap is not None:
                d_gap = gap - (pcap - me_prev)
        rows.append({"place": lab, "pseudo": pseudo, "capital": cap, "écart €": gap, "écart %": gap_pct,
                     "Δ capital": d_cap, "Δ écart €": d_gap})
    return rows, me, (cur.get("my_rank"), cur.get("total_players") or cur.get("n_players")), prev


def history_frame(snaps):
    """Série temporelle 1er/2e/3e/moi (liste de dicts) ; les anciennes captures donnent ce qu'elles contiennent."""
    out = []
    for s in snaps:
        p = snap_podium(s)
        out.append({"ts": s["ts"], "1er": p[1][0], "2e": p[2][0], "3e": p[3][0], "moi": s.get("my_capital")})
    return out
