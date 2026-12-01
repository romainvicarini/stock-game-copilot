"""Analyse de marché en continu, en langage clair (pour comprendre ce qui se passe, pas pour sur-trader) :
  contexte (indices, secteur semi-conducteurs, VIX, EUR/USD) · positions (variation du jour, mouvement
  « normal » ou « anormal » mesuré en écarts-types de leur volatilité habituelle) · gains en € · actualités
  par position · agenda des prochaines 24 h · état du tournoi et décision du moment.
Produit cache/market.json + cache/market.md (lus par le tableau de bord et l'agent)."""
import datetime as dt
import json
import pathlib

import numpy as np
import pandas as pd
import yfinance as yf

import intel
from advisor import load_catalysts
from data import live_quotes
from universe import region

ROOT = pathlib.Path(__file__).parent
OUT_JSON = ROOT / "cache" / "market.json"
OUT_MD = ROOT / "cache" / "market.md"
CONTEXT = {"^FCHI": "CAC 40", "^GSPC": "S&P 500", "^NDX": "Nasdaq-100", "SOXX": "Semi-conducteurs US (SOXX)",
           "^VIX": "VIX (indice de peur)", "EURUSD=X": "EUR/USD"}
SECTOR = ["NVDA", "AMD", "MU", "AMAT", "LRCX", "KLAC", "INTC", "MRVL", "TXN", "QCOM", "NXPI", "MCHP", "STMPA.PA",
          "SOI.PA", "STX", "WDC", "TER"]


def _prev_close(tickers):
    df = yf.download(tickers, period="10d", interval="1d", progress=False, auto_adjust=False, threads=True)["Close"]
    if isinstance(df, pd.Series):
        df = df.to_frame(tickers[0])
    df = df[df.index < pd.Timestamp.today().normalize()]
    return {t: float(df[t].dropna().iloc[-1]) for t in df.columns if df[t].notna().any()}


def _pct(x):
    return f"{x:+.1%}".replace(".", ",")


def _eur(x):
    return f"{x:+,.0f} €".replace(",", " ")


JOURS = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]


def snapshot(S, inst, d=None, names=None):
    names = names or {}
    held = [h["ticker"] for h in S["holdings"]]
    tick = list(dict.fromkeys(held + list(CONTEXT) + SECTOR))
    q = live_quotes(tick)
    pc = _prev_close(tick)
    fx = float(q.at["EURUSD=X", "last"]) if "EURUSD=X" in q.index else 1.17
    ret = {t: float(q.at[t, "last"]) / pc[t] - 1 for t in tick if t in q.index and t in pc and pc[t]}
    now = dt.datetime.now()
    out = {"ts": now.isoformat(timespec="seconds"), "context": {}, "positions": [], "alerts": []}
    for t, lab in CONTEXT.items():
        if t in q.index:
            out["context"][lab] = {"last": float(q.at[t, "last"]), "ret": ret.get(t)}
    sect = [ret[t] for t in SECTOR if t in ret and t not in held]
    sector_ret = float(np.median(sect)) if sect else np.nan
    out["sector_ret"] = sector_ret
    pnl_day = pnl_tot = 0.0
    for h in S["holdings"]:
        t = h["ticker"]
        if t not in q.index:
            continue
        last = float(q.at[t, "last"])
        conv = 1.0     # convention plateforme : $ comptés tels quels en « € »
        r = ret.get(t, np.nan)
        sd = float(inst.at[t, "sig"]) / np.sqrt(252) if t in inst.index else np.nan
        z = r / sd if sd and r == r else np.nan
        bought_today = str(h.get("achat", ""))[:10] == now.strftime("%Y-%m-%d")
        ref = h["pru"] if bought_today else pc.get(t, last)      # acheté aujourd'hui : gain depuis l'achat
        day_eur = h["qty"] * (last - ref) / conv
        tot_eur = h["qty"] * (last - h["pru"]) / conv
        pnl_day += day_eur
        pnl_tot += tot_eur
        out["positions"].append({"ticker": t, "nom": names.get(t, t), "last": last, "ret": r, "z": z,
                                 "jour €": day_eur, "total €": tot_eur, "src": q.at[t, "src"]})
        if z == z and abs(z) >= 2.5:
            out["alerts"].append(f"{names.get(t, t)} {_pct(r)} aujourd'hui : mouvement inhabituel ({z:+.1f} σ)")
    if sector_ret == sector_ret and abs(sector_ret) >= 0.03:
        out["alerts"].append(f"Secteur semi-conducteurs {_pct(sector_ret)} : journée de forte amplitude")
    out["pnl_day"], out["pnl_tot"] = pnl_day, pnl_tot

    # actualités par position (titres signalés d'abord)
    it = intel.load()
    news = {}
    for p in out["positions"]:
        key = intel.search_name(p["nom"]).lower()
        items = [n for n in it.get("news", []) if key and key in n["q"].lower()]
        items.sort(key=lambda n: not n["flags"])
        news[p["nom"]] = items[:4]
    out["news"] = news
    # agenda 24 h
    ag = []
    for m in it.get("macro", []):
        te = pd.Timestamp(m["date"]).to_pydatetime()
        if now - dt.timedelta(hours=1) <= te <= now + dt.timedelta(hours=24):
            ag.append(f"{JOURS[te.weekday()]} {te:%d/%m %H:%M} — {m['pays']} {m['evenement']} ({m['impact']})")
    cat = load_catalysts()
    for r in cat.itertuples():
        if now.date() <= r.date.date() <= (now + dt.timedelta(days=1)).date() and r.ticker != "MACRO":
            ag.append(f"{JOURS[r.date.weekday()]} {r.date:%d/%m} {r.heure} — {r.evenement}")
    for t, txt in intel.events_in_window(it).items():
        if t in held:
            ag.append(f"{txt} — {names.get(t, t)} (une de tes positions)")
    out["agenda"] = ag
    if d is not None:
        out["tournoi"] = {"capital": d["my_value"], "p1": d["p1_now"], "p3": d["p3_now"],
                          "seuil_sortie": d["exit_capital"], "act": d["act"], "ready": d.get("ready", False)}
    out["text"] = render(out)
    out["short"] = short_text(out)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, default=str), encoding="utf-8")
    OUT_MD.write_text(out["text"], encoding="utf-8")
    return out


def decision_line(max_age_min=30):
    """Décision chiffrée issue de l'analyse de fond (cache/analysis.json). Jamais un « CONSERVER » sans comparaison."""
    f = ROOT / "cache" / "analysis.json"
    try:
        a = json.loads(f.read_text(encoding="utf-8"))
        age = (dt.datetime.now() - dt.datetime.fromisoformat(a["ts"])).total_seconds() / 60
        if age <= max_age_min:
            return a["verdict"]["titre"]
        return f"analyse de fond vieille de {age:.0f} min : ouvre l'onglet 🎯 Décision pour la comparaison chiffrée"
    except Exception:
        return "non évaluée (analyse de fond indisponible) : ouvre l'onglet 🎯 Décision"


def _tone(ctx):
    sp = (ctx.get("S&P 500") or {}).get("ret")
    nd = (ctx.get("Nasdaq-100") or {}).get("ret")
    cac = (ctx.get("CAC 40") or {}).get("ret")
    vix = (ctx.get("VIX (indice de peur)") or {}).get("last")
    parts = []
    us = nd if nd is not None else sp
    if us is not None:
        parts.append("Wall Street " + ("en nette hausse" if us > 0.01 else "en nette baisse" if us < -0.01 else "calme")
                     + f" (Nasdaq {_pct(us)})")
    if cac is not None:
        parts.append(f"Paris {'en hausse' if cac > 0.005 else 'en baisse' if cac < -0.005 else 'stable'} (CAC {_pct(cac)})")
    if vix is not None:
        parts.append("climat " + ("très calme" if vix < 14 else "normal" if vix < 20 else "nerveux" if vix < 30
                                  else "de panique") + f" (VIX {vix:.1f})")
    return " · ".join(parts)


def render(o):
    L = [f"### Point marché — {dt.datetime.fromisoformat(o['ts']):%d/%m/%Y %H:%M}", "",
         "**Contexte :** " + _tone(o["context"])]
    if o["sector_ret"] == o["sector_ret"]:
        L.append(f"**Ton secteur (semi-conducteurs / stockage) :** {_pct(o['sector_ret'])} aujourd'hui "
                 "(médiane des valeurs du secteur).")
    L += ["", "| Position | Cours | Jour | Mouvement | Gain du jour | Gain depuis l'achat |", "|---|---|---|---|---|---|"]
    for p in o["positions"]:
        z = p["z"]
        lab = "—" if z != z else ("⚠️ inhabituel" if abs(z) >= 2.5 else "fort" if abs(z) >= 1.5 else "normal")
        L.append(f"| {p['nom']} | {p['last']:.2f} | {_pct(p['ret']) if p['ret'] == p['ret'] else '—'} | {lab}"
                 f"{f' ({z:+.1f} σ)' if z == z else ''} | {_eur(p['jour €'])} | {_eur(p['total €'])} |")
    L.append(f"\n**Total :** {_eur(o['pnl_day'])} aujourd'hui · {_eur(o['pnl_tot'])} depuis tes achats.")
    if "tournoi" in o:
        t = o["tournoi"]
        dist = t["seuil_sortie"] - t["capital"] if t["seuil_sortie"] == t["seuil_sortie"] else np.nan
        L.append(f"**Tournoi :** capital {t['capital']:,.0f} € · P(1er) {t['p1']:.1%} · P(top 3) {t['p3']:.1%}".replace(",", " ")
                 + (f" · il manque {dist:,.0f} € pour atteindre le seuil « tout vendre » ({t['seuil_sortie']:,.0f} €)".replace(",", " ")
                    if dist == dist and dist > 0 else ""))
        L.append("**Décision (comparaison chiffrée des options, onglet 🎯) :** " + decision_line()
                 + (" · ➡️ le moteur de réallocation propose aussi un ordre" if t["act"] else ""))
    if o["alerts"]:
        L += ["", "**⚠️ À noter :**"] + [f"- {a}" for a in o["alerts"]]
    L += ["", "**Agenda des prochaines 24 h :**"] + ([f"- {a}" for a in o["agenda"]] or ["- rien d'important"])
    L += ["", "**Actualités sur tes positions** (🚩 = mots-clés importants) :"]
    for nom, items in o["news"].items():
        if items:
            L.append(f"- **{nom}**")
            L += [f"  - {'🚩 ' if n['flags'] else ''}[{n['titre']}]({n['lien']})" for n in items]
    L += ["", "_Lecture : « σ » compare le mouvement du jour à l'amplitude habituelle de l'action. ±1 σ arrive "
              "environ 1 jour sur 3 ; au-delà de ±2,5 σ, c'est inhabituel et souvent lié à une nouvelle._"]
    return "\n".join(L)


def short_text(o):
    s = [_tone(o["context"])]
    s += [f"{p['nom']} {_pct(p['ret'])}" for p in o["positions"] if p["ret"] == p["ret"]]
    s.append(f"Jour {_eur(o['pnl_day'])} · total {_eur(o['pnl_tot'])}")
    if "tournoi" in o:
        s.append("Décision : " + decision_line() + (" (+ ordre du moteur de réallocation)" if o["tournoi"]["act"] else ""))
    return "\n".join(s)


if __name__ == "__main__":
    from engine import load_state, platform_names, quick_run
    S = load_state()
    d, fm, surf, inst, corr3, q = quick_run(S)
    o = snapshot(S, inst, d, platform_names())
    print(o["text"])
    print("\n--- notification ---\n" + o["short"])
