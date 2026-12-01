"""Collecte d'informations (jamais sur le site du jeu) :
  * volatilité implicite des options US (échéance ≥ fin du jeu)  -> vol prévisionnelle « vue par le marché »,
    qui intègre déjà les résultats et événements à venir ;
  * dates de résultats des actions US (Yahoo) ;
  * calendrier macro de la semaine (faireconomy / ForexFactory, JSON public) ;
  * actualités marché, sociétés et politique (Google News RSS) avec repérage de mots-clés à risque.
Résultats mis en cache dans cache/intel.json (lu par engine/agent/app).
"""
import datetime as dt
import json
import math
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import feedparser
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = pathlib.Path(__file__).parent
CACHE = ROOT / "cache"
INTEL = CACHE / "intel.json"
GAME_END = dt.datetime(2026, 10, 16, 17, 30)
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/140.0 Safari/537.36"}

MACRO_QUERIES = ["Bourse de Paris CAC 40", "Wall Street Nasdaq", "Fed taux Powell", "BCE Lagarde taux",
                 "budget France gouvernement Assemblée", "Trump droits de douane", "Chine Taïwan semi-conducteurs",
                 "pétrole OPEP", "bitcoin cours"]
RISK_WORDS = ["avertissement", "warning", "abaisse", "relève", "plonge", "s'envole", "chute", "bondit", "enquête",
              "opa", "rachat", "fusion", "acquisition", "faillite", "suspension", "dégrad", "upgrade", "downgrade",
              "augmentation de capital", "guidance", "prévisions", "sanction", "plainte", "démission", "censure",
              "plunge", "soar", "surge", "tumble", "slump", "jump", "cut", "raise", "beat", "miss", "lawsuit",
              "probe", "acquire", "merger", "outlook", "forecast", "tariff", "ban", "export"]


# ------------------------------------------------------------------ volatilité implicite
def _bs(S, K, T, sig, call, r=0.04):
    if sig <= 0 or T <= 0:
        return max(0.0, (S - K) if call else (K - S))
    d1 = (math.log(S / K) + (r + sig * sig / 2) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    if call:
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def _inv(price, S, K, T, call):
    intrinsic = max(0.0, (S - K) if call else (K - S))
    if not price or price <= intrinsic + 1e-6:
        return np.nan
    try:
        return brentq(lambda s: _bs(S, K, T, s, call) - price, 0.01, 8.0)
    except ValueError:
        return np.nan


def atm_iv(ticker: str, horizon: dt.date = GAME_END.date()):
    """Vol implicite ATM (calls+puts, 2 strikes les plus proches) de la 1re échéance ≥ horizon.
    Mid bid/ask si le marché US est ouvert, sinon dernier prix (marqué 'stale', moins fiable)."""
    try:
        tk = yf.Ticker(ticker)
        exps = [e for e in tk.options if e >= horizon.isoformat()]
        if not exps:
            return None
        e = exps[0]
        ch = tk.option_chain(e)
        S = float(tk.fast_info["last_price"])
        expiry = dt.datetime.combine(dt.date.fromisoformat(e), dt.time(22, 0))   # 16:00 New York = 22:00 Paris
        T = max((expiry - dt.datetime.now()).total_seconds() / (365 * 86400), 1 / 365)
        ivs, stale = [], False
        for df, call in ((ch.calls, True), (ch.puts, False)):
            near = df.iloc[(df["strike"] - S).abs().argsort()[:2]]
            for _, o in near.iterrows():
                if o["bid"] > 0 and o["ask"] > 0:
                    p = (o["bid"] + o["ask"]) / 2
                else:
                    p, stale = o["lastPrice"], True
                ivs.append(_inv(p, S, float(o["strike"]), T, call))
        ivs = np.array(ivs, float)
        if not np.isfinite(ivs).any():
            return None
        iv = float(np.nanmedian(ivs))
        if not (0.05 < iv < 6):
            return None
        return {"iv": iv, "expiry": e, "T_years": T, "S": S, "stale": stale}
    except Exception:
        return None


def us_earnings(ticker: str):
    try:
        d = yf.Ticker(ticker).calendar.get("Earnings Date") or []
        return [x.isoformat() for x in d]
    except Exception:
        return []


# ------------------------------------------------------------------ macro & news
def macro_calendar():
    try:
        js = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", headers=UA, timeout=15).json()
    except Exception:
        return []
    out = []
    for e in js:
        if e.get("impact") in ("High", "Medium") and e.get("country") in ("USD", "EUR", "All"):
            t = pd.Timestamp(e["date"]).tz_convert("Europe/Paris")
            out.append({"date": t.strftime("%Y-%m-%d %H:%M"), "pays": e["country"], "impact": e["impact"],
                        "evenement": e["title"], "prevision": e.get("forecast", ""), "precedent": e.get("previous", "")})
    return out


def search_name(nom: str) -> str:
    """Nom plateforme -> requête d'actualités lisible (« WESTERN DIGITAL COR » -> « Western Digital »)."""
    drop = {"INC", "INC.", "CORP", "CORP.", "COR", "CORPORATION", "CO", "CO.", "PLC", "SA", "SE", "LTD", "GROUP",
            "TECHNOLOGY", "TECHNOLOGIES", "SILICON", "HOLDINGS", "HOLDING", "INTL", "COMPANY", "A", "B", "C"}
    words = [w for w in nom.replace(",", " ").split() if w.upper() not in drop]
    return " ".join(words).title() or nom.title()


def news(query: str, hours=48, n=15, lang="fr"):
    loc = "hl=fr&gl=FR&ceid=FR:fr" if lang == "fr" else "hl=en-US&gl=US&ceid=US:en"
    url = (f"https://news.google.com/rss/search?q={requests.utils.quote(query)}+when:{max(1, hours // 24)}d&{loc}")
    try:
        feed = feedparser.parse(requests.get(url, headers=UA, timeout=10).content)
    except Exception:
        return []
    out = []
    now = dt.datetime.now(dt.timezone.utc)
    for e in feed.entries[:n]:
        flags = [w for w in RISK_WORDS if w in e.title.lower()]
        try:
            age = (now - pd.Timestamp(e.get("published", "")).tz_convert("UTC").to_pydatetime()).total_seconds() / 3600
        except Exception:
            age = None
        out.append({"q": query, "date": e.get("published", ""), "titre": e.title, "lien": e.link, "flags": flags,
                    "source": (e.get("source") or {}).get("title", ""), "age_h": age})
    return out


# ------------------------------------------------------------------ orchestration
def load():
    if INTEL.exists():
        return json.loads(INTEL.read_text(encoding="utf-8"))
    return {}


def refresh(us_tickers=(), news_names=(), iv_tickers=(), workers=12):
    t0 = time.time()
    out = load()
    with ThreadPoolExecutor(workers) as ex:
        if iv_tickers:
            ivs = dict(zip(iv_tickers, ex.map(atm_iv, iv_tickers)))
            out["iv"] = {k: v for k, v in ivs.items() if v}
            out["iv_ts"] = dt.datetime.now().isoformat(timespec="minutes")
        if us_tickers:
            out["earnings_us"] = dict(zip(us_tickers, ex.map(us_earnings, us_tickers)))
        fr = [(q, "fr") for q in MACRO_QUERIES] + [(f'"{n}" bourse', "fr") for n in news_names]
        en = [(f'"{n}" stock', "en") for n in news_names] + [("semiconductor stocks", "en"), ("stock market today", "en")]
        out["news"] = [x for lst in ex.map(lambda a: news(a[0], lang=a[1]), fr + en) for x in lst]
    out["macro"] = macro_calendar()
    out["ts"] = dt.datetime.now().isoformat(timespec="minutes")
    out["secs"] = round(time.time() - t0, 1)
    INTEL.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def events_in_window(intel: dict, start: dt.date | None = None):
    """{ticker: 'JJ/MM résultats (US)'} pour les résultats US tombant avant la fin du jeu."""
    start = start or dt.date.today()
    ev = {}
    for t, ds in (intel.get("earnings_us") or {}).items():
        for d in ds:
            d = dt.date.fromisoformat(d)
            if start <= d <= GAME_END.date():
                ev[t] = f"{d:%d/%m} résultats (US)"
    return ev


if __name__ == "__main__":
    from universe import US
    o = refresh(us_tickers=US, news_names=["Soitec", "Eutelsat"], iv_tickers=["RIOT", "NBIS", "MSTR", "TSLA"])
    print("secs", o["secs"])
    print("IV:", {k: (round(v["iv"], 2), v["stale"]) for k, v in o.get("iv", {}).items()})
    print("Résultats US dans la fenêtre:", events_in_window(o))
    print("Macro:", *[f"{m['date']} {m['pays']} {m['impact']} {m['evenement']}" for m in o["macro"]], sep="\n  ")
    print("News signalées:", *[f"{x['titre']} {x['flags']}" for x in o["news"] if x["flags"]][:10], sep="\n  ")
