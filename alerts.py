"""Alertes de PERTE et de DÉSYNCHRONISATION (en plus de l'alerte de gain de P(1er) de l'agent).

Chaque alerte contient : le chiffre, la cause probable, et la question « on agit ou pas ? ».
Seuils : paramètres de state.json (barre latérale du tableau de bord). Aucun ordre n'est transmis.

Formules :
  perte journalière  = P&L du jour / (capital − P&L du jour)
  position           : r_i ≤ −X %  OU  z_i = r_i / σ_i ≤ −N   (σ_i = écart-type des rendements quotidiens, 120 j)
  grappe             : moyenne pondérée (par la valeur de mes lignes) des rendements des lignes de la grappe ≤ −Y %
  désynchronisation  : écart de capital agent − site = écart de liquidités + écart de quantités × cours
                       + écart de cours (décalage d'horodatage) + résidu ; alerte si le résidu dépasse le seuil.
"""
import datetime as dt

import numpy as np
import pandas as pd

from risk import CLUSTER


def _pct(x):
    return f"{x:+.1%}".replace(".", ",")


def _eur(x, d=0):
    return f"{x:+,.{d}f} €".replace(",", " ")


def reconcile(S, q, my_value, now=None):
    """Rapproche l'état de l'agent du dernier relevé saisi à la main depuis le site. None si aucun relevé."""
    site = S.get("site_check")
    if not site:
        return None
    now = now or dt.datetime.now()
    age_h = (now - pd.Timestamp(site["ts"]).to_pydatetime()).total_seconds() / 3600
    ag = {h["ticker"]: h for h in S["holdings"]}
    st = {p["ticker"]: p for p in site["positions"]}
    qty_rows, price_eff, qty_eff = [], 0.0, 0.0
    for t in sorted(set(ag) | set(st)):
        qa = float(ag[t]["qty"]) if t in ag else 0.0
        qs = float(st[t]["qty"]) if t in st else 0.0
        px_site = float(st[t]["cours"]) if t in st else np.nan
        px_ag = float(q.at[t, "last"]) if t in q.index else np.nan
        if abs(qa - qs) > 1e-9:
            qty_rows.append({"ticker": t, "agent": qa, "site": qs})
            qty_eff += (qa - qs) * (px_ag if px_ag == px_ag else px_site)
        if t in st and px_ag == px_ag and qs:
            price_eff += qs * (px_ag - px_site)      # mêmes quantités, cours plus récent côté agent
    cash_diff = float(S["cash"]) - float(site["cash"])
    gap = my_value - float(site["capital"])
    return {"gap": gap, "cash_diff": cash_diff, "qty_rows": qty_rows, "qty_eff": qty_eff, "price_eff": price_eff,
            "residual": gap - cash_diff - qty_eff - price_eff, "age_h": age_h, "site": site}


def explain_gap(rc) -> str:
    """Explication chiffrée de l'écart agent/site."""
    parts = []
    if rc["qty_rows"]:
        parts.append("quantités différentes : " + ", ".join(
            f"{r['ticker']} agent {r['agent']:.0f} vs site {r['site']:.0f} ({_eur(r['agent'] - r['site'], 0)} titres)"
            for r in rc["qty_rows"]) + f" → {_eur(rc['qty_eff'])}")
    parts += [f"liquidités {_eur(rc['cash_diff'], 2)}", f"décalage de cours {_eur(rc['price_eff'])}",
              f"résidu inexpliqué {_eur(rc['residual'])}"]
    return f"écart agent − site {_eur(rc['gap'])} = " + " ; ".join(parts)


def evaluate(S, mc, pnl_day, my_value, stale_quotes=(), rc=None, now=None):
    """Alertes déclenchées. mc = research.market_context(...). Retourne [{kind,key,title,figure,ticker?}]."""
    P = S["params"]
    now = now or dt.datetime.now()
    out = []
    # 1. perte journalière du portefeuille
    base = my_value - pnl_day
    day = pnl_day / base if base else 0.0
    if day <= -P["alert_day_loss_pct"] / 100:
        out.append({"kind": "perte_jour", "key": f"day:{now.date()}:{int(abs(day) // 0.01)}",   # +1 alerte par point de %
                    "title": f"Perte du jour {_pct(day)} ({_eur(pnl_day)})",
                    "figure": f"Portefeuille {_pct(day)} aujourd'hui = {_eur(pnl_day)} "
                              f"(seuil −{P['alert_day_loss_pct']:.1f} %)."})
    # 2. perte d'une position
    for p in mc["positions"]:
        r, z = p["ret"], p["z_total"]
        if r != r:
            continue
        if r <= -P["alert_pos_pct"] / 100 or (z == z and z <= -P["alert_pos_sigma"]):
            fig = f"{p['nom']} {_pct(r)}" + (f" ({z:+.1f} σ)" if z == z else "")
            if p["expl_sox"] == p["expl_sox"]:
                fig += f", dont {_pct(p['expl_sox'])} expliqué par le secteur (β·SOX)"
            out.append({"kind": "perte_position", "key": f"pos:{p['ticker']}:{now.date()}:{int(abs(r) // 0.02)}",
                        "title": f"{p['nom']} {_pct(r)} aujourd'hui", "figure": fig, "ticker": p["ticker"]})
    # 3. mouvement groupé de la grappe semi-conducteurs / stockage (pondéré par mes lignes)
    hs = {h["ticker"]: h for h in S["holdings"]}
    cl = [(p, hs[p["ticker"]]) for p in mc["positions"]
          if p["ticker"] in CLUSTER and p["ticker"] in hs and p["ret"] == p["ret"] and p["last"] == p["last"]]
    if len(cl) >= 2:
        wts = np.array([h["qty"] * p["last"] for p, h in cl])
        rets = np.array([p["ret"] for p, _ in cl])
        wr = float((wts * rets).sum() / wts.sum())
        if wr <= -P["alert_cluster_pct"] / 100 and (rets < 0).sum() >= 2:
            out.append({"kind": "grappe", "key": f"cluster:{now.date()}:{int(abs(wr) // 0.02)}",
                        "title": f"Grappe semis/stockage {_pct(wr)}",
                        "figure": f"Grappe ({wts.sum() / my_value:.0%} du capital) {_pct(wr)} : "
                                  + ", ".join(f"{p['nom']} {_pct(p['ret'])}" for p, _ in cl)})
    # 4. données : cours live absents, désynchronisation avec le site, relevé périmé
    if stale_quotes:
        out.append({"kind": "cours", "key": f"stale:{now:%Y%m%d%H}", "title": "Cours live indisponibles",
                    "figure": f"Pas de cours en direct pour {', '.join(stale_quotes)} : valorisation sur la clôture "
                              "de la veille, capital et P(1er) faux."})
    if rc:
        if rc["qty_rows"]:
            out.append({"kind": "desync", "key": "desync:qty:" + "|".join(f"{r['ticker']}{r['agent']:.0f}/{r['site']:.0f}"
                                                                          for r in rc["qty_rows"]),
                        "title": "Désynchronisation positions agent / site", "figure": explain_gap(rc)})
        elif abs(rc["residual"]) > P["alert_desync_eur"] and rc["age_h"] < 24:
            out.append({"kind": "desync", "key": f"desync:res:{int(rc['residual'] // 250)}",
                        "title": f"Écart de capital agent/site {_eur(rc['gap'])}", "figure": explain_gap(rc)})
        if (now.weekday() < 5 and dt.time(9, 15) <= now.time() <= dt.time(17, 30)
                and rc["age_h"] > P["alert_site_stale_h"]):
            out.append({"kind": "site_perime", "key": f"sitestale:{now.date()}:{now.hour // 3}", "title": "Relevé du site périmé",
                        "figure": f"Dernier rapprochement avec le site il y a {rc['age_h']:.0f} h : saisis capital, "
                                  "liquidités et positions (barre latérale → Rapprochement avec le site)."})
    # 5. classement périmé : l'écart au 1er/3e, P(1er) et le rang espéré dépendent de la dernière capture saisie
    snap_age = (now - pd.Timestamp(S["snapshots"][-1]["ts"]).to_pydatetime()).total_seconds() / 3600
    if now.weekday() < 5 and dt.time(9, 15) <= now.time() <= dt.time(17, 30) and snap_age > P["alert_site_stale_h"] + 2:
        out.append({"kind": "classement_perime", "key": f"snapstale:{now.date()}:{now.hour // 4}",
                    "title": "Classement périmé",
                    "figure": f"Dernière capture du classement il y a {snap_age:.0f} h : le 1er et le 3e ont bougé, donc "
                              "l'écart au 1er, P(1er), P(top 3) et le rang espéré sont calculés sur un classement périmé."})
    return out


CAUSE_DATA = {"classement_perime": "capture du classement non rafraîchie (barre latérale → Nouvelle capture)",
              "desync": "ordre saisi mais non exécuté sur le site, ou relevé du site décalé dans le temps",
              "cours": "source de cours en échec (Boursorama/Yahoo)", "site_perime": "rapprochement non refait"}


def compose(alert, why: dict, verdict: dict | None) -> str:
    """Corps de notification : chiffre · cause probable · on agit ou pas ?"""
    if alert["kind"] in CAUSE_DATA:
        cause = "problème de données, pas de marché : " + CAUSE_DATA[alert["kind"]]
    elif alert.get("ticker"):
        cause = why.get(alert["ticker"], "non établi")
    else:
        cause = " | ".join(list(why.values())[:2]) or "non établi"      # `why` = pires lignes d'abord (why_short)
    act = verdict["titre"] if verdict else "analyse indisponible, ouvre l'onglet Décision"
    if alert["kind"] in CAUSE_DATA:
        act = "Corrige d'abord les données (onglet Portefeuille / barre latérale), ne décide rien avant."
    return f"{alert['figure']}\nCause probable : {cause}\nOn agit ou pas ? {act}"
