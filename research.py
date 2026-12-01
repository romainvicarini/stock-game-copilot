"""Analyse de fond : cause du mouvement, contexte, calendrier, risque réel, décision chiffrée.

Principes :
  * aucune affirmation de mémoire sur l'actualité : seules des données téléchargées maintenant (cours Yahoo, titres
    Google News datés et sourcés) sont affichées ; ce qui n'est pas établi est écrit « non établi » ;
  * attribution du mouvement du jour : r_i = β_i · r_SOX + ε_i  (β par régression sur 120 séances),
    z_ε = ε_i / σ_ε  (σ_ε = écart-type du résidu quotidien). |z_ε| < 1 : mouvement expliqué par le secteur ;
  * jamais d'ordre transmis : la sortie est une recommandation que l'utilisateur exécute (ou non) à la main.
Sorties : cache/analysis.json + cache/analysis.md.
"""
import datetime as dt
import json
import pathlib
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import intel
import risk
from advisor import load_catalysts
from data import _session, yahoo_chart

ROOT = pathlib.Path(__file__).parent
OUT_JSON = ROOT / "cache" / "analysis.json"
OUT_MD = ROOT / "cache" / "analysis.md"

INDEX_CTX = {"^GSPC": "S&P 500", "^NDX": "Nasdaq-100", "^SOX": "Semi-conducteurs (SOX)", "SOXX": "ETF semis SOXX",
             "SMH": "ETF semis SMH", "^VIX": "VIX", "^TNX": "Taux US 10 ans (%)", "DX-Y.NYB": "Dollar (DXY)",
             "EURUSD=X": "EUR/USD", "^FCHI": "CAC 40", "CL=F": "Pétrole WTI"}
PEERS = ["SNDK", "MU", "NVDA", "AMD", "AMAT", "LRCX", "KLAC", "AVGO", "TSM", "INTC", "NTAP", "DELL"]
GROUPS = {"Stockage (HDD/NAND)": ["STX", "WDC", "SNDK", "NTAP"], "Mémoire DRAM": ["MU"],
          "Équipement / test": ["TER", "AMAT", "LRCX", "KLAC"], "IA / puces": ["NVDA", "AMD", "AVGO", "TSM", "INTC"]}
# thèmes repérés dans les TITRES (comptage brut, pas une inférence causale)
THEMES = {"analystes (notes / objectifs)": r"downgrade|upgrade|price target|analyst|rating|initiat|dégrad|objectif de cours",
          "résultats / prévisions": r"earnings|results|guidance|outlook|forecast|quarter|revenue|résultats|prévision",
          "export / géopolitique": r"export|tariff|ban\b|china|chine|sanction|restriction|taiwan|doj|antitrust",
          "capex IA / demande": r"capex|hyperscal|data ?center|ai spending|ai demand|ai storage|demande",
          "stockage / offre": r"storage|hard drive|hdd|nand|toshiba|kioxia|sandisk|supply|shortage|scarcity|stockage",
          "taux / macro": r"\bfed\b|rate|inflation|cpi|yield|treasury|recession|jobs|payroll|taux"}
NOT_ESTABLISHED = "non établi"


# ------------------------------------------------------------------------------ données
def yahoo_daily(t: str, rng="1y"):
    """Clôtures + volumes quotidiens (API chart), séance en cours EXCLUE. None si échec."""
    try:
        res = _session.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{t}",
                           params={"interval": "1d", "range": rng}, timeout=10).json()["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        df = pd.DataFrame({"c": q["close"], "v": q["volume"]},
                          index=pd.to_datetime(res["timestamp"], unit="s").normalize()).dropna(subset=["c"])
        return df[df.index < pd.Timestamp(dt.date.today())]
    except Exception:
        return None


def _pct(x):
    return "n/d" if x is None or x != x else f"{x:+.1%}".replace(".", ",")


def _horizon(d_, qq, n):
    if d_ is None or len(d_) <= n or not qq:
        return None
    return qq["last"] / float(d_["c"].iloc[-n]) - 1


# ------------------------------------------------------------------------------ contexte & attribution
def market_context(S, q_live=None, names=None):
    names = names or {}
    held = [h["ticker"] for h in S["holdings"]]
    tick = list(dict.fromkeys(list(INDEX_CTX) + held + PEERS))
    with ThreadPoolExecutor(12) as ex:
        quotes = dict(zip(tick, ex.map(yahoo_chart, tick)))
        daily = dict(zip(tick, ex.map(yahoo_daily, tick)))
    ret = {t: quotes[t]["last"] / quotes[t]["prev"] - 1 for t in tick if quotes.get(t) and quotes[t].get("prev")}
    ctx = {lab: {"last": quotes[t]["last"] if quotes.get(t) else None, "ret": ret.get(t),
                 "ret5": _horizon(daily.get(t), quotes.get(t), 5), "ret20": _horizon(daily.get(t), quotes.get(t), 20)}
           for t, lab in INDEX_CTX.items()}
    sox = daily.get("^SOX")
    rs = np.log(sox["c"]).diff().dropna().iloc[-120:] if sox is not None else None
    poss = []
    for t in held:
        d_ = daily.get(t)
        last = float(q_live.at[t, "last"]) if q_live is not None and t in q_live.index else \
            (quotes[t]["last"] if quotes.get(t) else np.nan)
        r_day = ret.get(t, np.nan)
        row = {"ticker": t, "nom": names.get(t, t), "last": last, "ret": r_day, "beta": np.nan, "expl_sox": np.nan,
               "resid": np.nan, "z_resid": np.nan, "z_total": np.nan,
               "ret5": _horizon(d_, quotes.get(t), 5), "ret20": _horizon(d_, quotes.get(t), 20)}
        if d_ is not None and len(d_) > 40:
            rt = np.log(d_["c"]).diff().dropna().iloc[-120:]
            row["z_total"] = r_day / float(rt.std()) if r_day == r_day else np.nan
            if rs is not None and "^SOX" in ret and r_day == r_day:
                j = pd.concat([rt, rs], axis=1, join="inner").dropna()
                j.columns = ["i", "m"]
                if len(j) > 40:
                    b = float(np.cov(j["i"], j["m"])[0, 1] / j["m"].var())
                    eps = j["i"] - b * j["m"]
                    row.update(beta=b, expl_sox=b * ret["^SOX"], resid=r_day - b * ret["^SOX"],
                               z_resid=(r_day - b * ret["^SOX"]) / float(eps.std()))
        poss.append(row)
    grp = {}
    for g, ts in GROUPS.items():
        rr = {t: ret[t] for t in ts if t in ret}
        if rr:
            grp[g] = {"ret": float(np.median(list(rr.values()))), "titres": rr}
    return {"ctx": ctx, "positions": poss, "groups": grp, "ret": ret,
            "tickers_ko": [t for t in tick if not quotes.get(t)]}


def headlines(names, hours=40, per=8):
    """Titres récents (Google News, anglais) par valeur + thèmes comptés. {nom: {items, themes}}."""
    qs = {n: f'"{intel.search_name(n)}" stock' for n in names}
    qs["_secteur"] = "storage stocks hard drive semiconductor selloff"
    with ThreadPoolExecutor(6) as ex:
        res = dict(zip(qs, ex.map(lambda k: intel.news(qs[k], hours=hours, n=per * 2, lang="en"), qs)))
    out = {}
    for k, items in res.items():
        items = [i for i in items if i.get("age_h") is None or i["age_h"] <= hours][:per]
        th = {lab: sum(bool(re.search(rx, i["titre"], re.I)) for i in items) for lab, rx in THEMES.items()}
        out[k] = {"items": items, "themes": {a: b for a, b in th.items() if b}}
    return out


def explain(p, grp, sox_ret):
    """Verdict sectoriel / spécifique d'une position (règle explicite, avec ses chiffres)."""
    if p["ret"] != p["ret"]:
        return f"{p['nom']} : cours indisponible ({NOT_ESTABLISHED})"
    parts = [f"{p['nom']} {_pct(p['ret'])}"]
    if p["beta"] == p["beta"] and sox_ret is not None:
        parts.append(f"SOX {_pct(sox_ret)} × β {p['beta']:.2f} explique {_pct(p['expl_sox'])}, résidu {_pct(p['resid'])} "
                     f"({p['z_resid']:+.1f} σ résiduel)")
        parts.append("SECTORIEL (le secteur explique l'essentiel)" if abs(p["z_resid"]) < 1 else
                     "SPÉCIFIQUE (bien au-delà du secteur)" if abs(p["z_resid"]) >= 1.5 else "mixte : secteur + spécifique")
    for g, v in grp.items():
        if p["ticker"] in v["titres"] and len(v["titres"]) > 1:
            autres = ", ".join(f"{t} {_pct(r)}" for t, r in v["titres"].items() if t != p["ticker"])
            parts.append(f"groupe {g} : médiane {_pct(v['ret'])} (autres : {autres})")
    return " · ".join(parts)


# ------------------------------------------------------------------------------ calendrier
def calendar(it, held, now=None):
    """Catalyseurs d'ici la fin du jeu, avec leur statut tel que saisi (catalysts.csv, colonne source)."""
    now = now or dt.datetime.now()
    cat = load_catalysts()
    rows = [{"date": r.date.strftime("%Y-%m-%d"), "heure": r.heure, "ticker": r.ticker, "evenement": r.evenement,
             "statut": r.statut, "source": r.source} for r in cat[cat["dans_fenetre"]].itertuples()]
    for t, txt in intel.events_in_window(it).items():
        if t in held or t in PEERS:
            rows.append({"date": f"{dt.date.today().year}-{txt[3:5]}-{txt[:2]}", "heure": "", "ticker": t, "evenement": txt,
                         "statut": "Yahoo (à confirmer)", "source": "yfinance calendar"})
    for m in it.get("macro", []):
        te = pd.Timestamp(m["date"]).to_pydatetime()
        if te >= now - dt.timedelta(hours=1):
            rows.append({"date": te.strftime("%Y-%m-%d"), "heure": te.strftime("%H:%M"), "ticker": "MACRO",
                         "evenement": f"{m['pays']} {m['evenement']} ({m['impact']})", "statut": "ForexFactory",
                         "source": "faireconomy.media"})
    return pd.DataFrame(rows).drop_duplicates(["date", "ticker", "evenement"]).sort_values(["date", "heure"]).to_dict("records")


# ------------------------------------------------------------------------------ assemblage
def day_pnl(S, poss, now):
    """Σ qty · (cours − clôture veille) ; ligne achetée aujourd'hui : référence = prix de revient."""
    tot = 0.0
    for h in S["holdings"]:
        p = next((x for x in poss if x["ticker"] == h["ticker"]), None)
        if not p or p["last"] != p["last"] or p["ret"] != p["ret"]:
            continue
        ref = h["pru"] if str(h.get("achat", ""))[:10] == now.strftime("%Y-%m-%d") else p["last"] / (1 + p["ret"])
        tot += h["qty"] * (p["last"] - ref)
    return tot


def build(S, d, inst, corr3, surf, names=None, q_live=None, news=True):
    """Analyse complète. d = engine.decide(...)."""
    names = names or {}
    now = dt.datetime.now()
    it = intel.load()
    held = [h["ticker"] for h in S["holdings"]]
    mc = market_context(S, q_live, names)
    pnl_day = day_pnl(S, mc["positions"], now)
    w = {t: float(v) / d["my_value"] for t, v in zip(d["holdings"]["ticker"], d["holdings"]["valeur €"]) if v == v}
    rk = risk.portfolio_risk(w, d["my_value"], d["tau"], pnl_day=pnl_day)
    dec = risk.decision_table(S, d, inst, corr3, surf, extra=risk.engine_options(S, d, corr3, surf))
    sox_ret = mc["ret"].get("^SOX")
    why = {p["ticker"]: explain(p, mc["groups"], sox_ret) for p in mc["positions"]}
    worst = sorted((p for p in mc["positions"] if p["ret"] == p["ret"]), key=lambda p: p["ret"])
    why_short = {p["ticker"]: why[p["ticker"]].split(" · groupe")[0] for p in worst}     # pires lignes d'abord
    out = {"ts": now.isoformat(timespec="seconds"), "capital": d["my_value"], "pnl_day": pnl_day,
           "context": mc["ctx"], "groups": mc["groups"], "positions": mc["positions"], "why": why, "why_short": why_short,
           "risk": _ser(rk), "headlines": headlines([names.get(t, t) for t in held]) if news else {},
           "calendar": calendar(it, held, now), "tickers_ko": mc["tickers_ko"],
           "stale_quotes": d.get("stale_quotes", []),
           "decision": {"act": dec["act"], "threshold": dec["threshold"], "flips": dec["flips"],
                        "table": dec["table"].to_dict("records")}}
    out["verdict"] = verdict(dec)
    out["text"] = render(out)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, default=str, indent=1), encoding="utf-8")
    OUT_MD.write_text(out["text"], encoding="utf-8")
    out["_dec"], out["_rk"] = dec, rk          # objets riches pour l'application (non sérialisés)
    return out


def _ser(rk):
    return {k: (v.to_dict() if isinstance(v, (pd.Series, pd.DataFrame)) else v) for k, v in rk.items()}


def verdict(dec) -> dict:
    """Réponse à « est-ce qu'on fait quelque chose ? » : décision + justification chiffrée."""
    base, best, thr = dec["base"], dec["best"], dec["threshold"]
    if best is None:
        return {"oui": False, "titre": "NON : aucune alternative évaluée", "coherence": [], "gain": 0.0}
    gain = float(best["P(1er)"] - base["P(1er)"])
    coh = []
    if base["investi"] < 0.9:
        coh.append(f"{1 - base['investi']:.0%} du capital dort en liquidités (volatilité nulle) alors qu'il faut "
                   "rattraper l'écart : cela réduit mécaniquement la variance, donc P(1er).")
    coh.append(f"La meilleure option {'AUGMENTE' if best['sig'] > base['sig'] else 'RÉDUIT'} la volatilité "
               f"({base['sig']:.0%} → {best['sig']:.0%}) : "
               + ("cohérent avec un tournoi où seul le rang compte (payoff convexe)." if best["sig"] > base["sig"]
                  else "à contre-courant de la logique de rattrapage ; vérifier la table."))
    if dec["act"]:
        titre = (f"OUI : {best['option']}. P(1er) {base['P(1er)']:.2%} → {best['P(1er)']:.2%} ({gain * 100:+.2f} pt), "
                 f"P(top 3) {base['P(top 3)']:.2%} → {best['P(top 3)']:.2%}")
    else:
        titre = (f"NON : conserver. La meilleure alternative ({best['option']}) ne gagne que {gain * 100:+.2f} pt de "
                 f"P(1er) (seuil d'action {thr * 100:.2f} pt)")
    return {"oui": bool(dec["act"]), "titre": titre, "coherence": coh, "gain": gain}


def render(o):
    L = [f"### Analyse de fond — {dt.datetime.fromisoformat(o['ts']):%d/%m/%Y %H:%M}", ""]
    L.append("**Contexte :** " + " · ".join(
        f"{k} {v['last']:.2f} ({_pct(v['ret'])})" if k in ("VIX", "Taux US 10 ans (%)") else f"{k} {_pct(v['ret'])}"
        for k, v in o["context"].items() if v["ret"] is not None))
    L += ["", "**Cause du mouvement (r = β·r_SOX + ε) :**"] + [f"- {v}" for v in o["why"].values()]
    L += ["", "**Titres récents (Google News, datés ; la cause n'est pas déduite automatiquement) :**"]
    for k, v in o["headlines"].items():
        if v["items"]:
            L.append(f"- *{'secteur' if k == '_secteur' else k}*" + (f" — thèmes comptés : {v['themes']}" if v["themes"] else ""))
            L += [f"  - [{i['titre']}]({i['lien']}) — {i.get('source', '')}"
                  + (f" ({i['age_h']:.0f} h)" if i.get("age_h") is not None else "") for i in v["items"][:4]]
    r = o["risk"]
    if r.get("ok"):
        L += ["", f"**Risque réel** : σ ann. {r['sig_ann']:.0%} · VaR 95 % ({r['n_days']} séances) {r['var95']:,.0f} € · "
                  f"VaR 99 % {r['var99']:,.0f} € · bootstrap p1 {r['boot_p1']:,.0f} € · stress ρ=1 {r['stress_rho1']:,.0f} € · "
                  f"corrélation 60 j moyenne {r['corr60_moy']:.2f} · grappe semis/stockage {r['w_cluster']:.0%} du capital, "
                  f"{r['contrib_cluster']:.0%} du risque".replace(",", " ")]
    v = o["verdict"]
    L += ["", f"**DÉCISION : {v['titre']}**"] + [f"- {c}" for c in v["coherence"]]
    return "\n".join(L)
