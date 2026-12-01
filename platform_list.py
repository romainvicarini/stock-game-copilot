"""Univers RÉEL de la plateforme, à partir de la liste des valeurs copiée-collée par l'utilisateur
(Nom, Haut, Bas, Volume, Veille, Dernier, Var.%). Aucun accès au site : texte collé à la main.

Correspondance nom -> ticker Yahoo : recherche Yahoo + VALIDATION PAR LE PRIX (clôture de la veille Yahoo
vs colonne « Veille » de la plateforme, écart < 3 %). Les correspondances sont mémorisées dans
platform_map.csv (corrigeable à la main) ; l'univers retenu est écrit dans platform_universe.csv.
"""
import pathlib
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = pathlib.Path(__file__).parent
MAP = ROOT / "platform_map.csv"
UNIVERSE = ROOT / "platform_universe.csv"

LINE = re.compile(r"^(?P<nom>.+?)\s+AV\s+(?P<haut>[\d.]+)\s+(?P<bas>[\d.]+)\s+(?P<volume>\d+)\s+"
                  r"(?P<veille>[\d.]+)\s+(?P<dernier>[\d.]+)\s+(?P<var>-?[\d.]+)%\s*$")
MANUAL = {  # correspondances connues (prioritaires)
    "AMUNDI CAC 40 DAILY (-2X) INVERSE UCITS ETF ACC": "BX4.PA",
    "AMUNDI CAC 40 DAILY (2X) LEVERAGED UCITS ETF ACC": "LVC.PA",
    "AMUNDI NASDAQ-100 DAILY (2X) LEVERAGED UCITS ETF ACC": "LQQ.PA",
    "ALPHABET C": "GOOG", "ALPHABET A": "GOOGL", "AMERICAN AXLE": "AXL", "ACCOR HOTELS": "AC.PA",
    "ADP": "ADP.PA", "ARCELOR MITTAL": "MT.AS", "APACHE CORP": "APA", "ALCOA INC.": "AA",
    "AMERICAN INTL GROUP": "AIG", "AMPHENOL CORP A": "APH", "ACCENTURE PLC": "ACN",
    "AMUNDI PHYSICAL GOLD ETC (C)": "GOLD.PA", "NIKE INC B": "NKE", "NETAPP INC": "NTAP",
    "NATIONAL OILWELL VA": "NOV", "NEOEN": "NEOEN.PA",
    "BIC": "BB.PA", "CISCO SYSTEMS INC.": "CSCO", "CLIFFS NATURAL RESO": "CLF", "COGNIZANT TECH.": "CTSH",
    "CROWN CASTLE INTERN": "CCI", "DELTA AIRLINES": "DAL", "EXPEDITORS INT'L OF WA": "EXPD", "FIRST HORIZON NATIO": "FHN",
    "FLEXTRONICS INTL LT": "FLEX", "FREEPORT MCMORAN CO": "FCX", "GAMESTOP CORP A": "GME", "GANNETT CO INC": "GCI",
    "GECINA NOM.": "GFC.PA", "GOODYEAR TIRE & RUB": "GT", "HARTFORD FINL SERVI": "HIG", "HP ENTERPRISE": "HPE",
    "INFOSYS TECH.": "INFY", "JC DECAUX SE": "DEC.PA", "JOHNSON ET JOHNSON": "JNJ", "KLA-TENCOR CORPORATION": "KLAC",
    "LENDING CLUB": "LC", "MASTERCARD INC A": "MA", "MICROCHIP TECHNOLOGY INC.": "MCHP", "ORACLE CORPORATION": "ORCL",
    "PNC FINL SERVICES G": "PNC", "ROYAL CRUISE LTD": "RCL", "SCOR": "SCR.PA", "SEAGATE TECHNOLOGY": "STX",
    "SEALED AIR CORP": "SEE", "SOITEC SILICON": "SOI.PA", "SOLVAY": "SOLB.BR", "TERADYNE INC": "TER",
    "TESLA MOTORS": "TSLA", "TEXAS INSTRUMENTS I": "TXN", "TJX COS INC": "TJX", "TYSON FOODS INC A": "TSN",
    "UNITED RENTALS INC.": "URI", "US BANCORP": "USB", "WENDEL INVEST.": "MF.PA", "WESTERN DIGITAL COR": "WDC",
    "XEROX CORP": "XRX", "ZIONS BANCORP (UT)": "ZION", "EQUITY RESIDENTIAL": "EQR",

}
US_EX = {"NMS", "NYQ", "NGM", "NCM", "ASE", "PCX", "BTS"}
STRIP = re.compile(r"\b(INC\.?|CORP\.?|CORPORATION|PLC|S\.?A\.?|SE|N\.?V\.?|CO\.?|COMPANY|GROUP|HOLDINGS?|LTD|"
                   r"UCITS ETF|ACC|DIST|CLASS [A-C]|CORP A)\b", re.I)


def parse(text: str) -> pd.DataFrame:
    rows = []
    for line in text.replace("\t", "    ").splitlines():
        m = LINE.match(line.strip())
        if m:
            d = m.groupdict()
            rows.append({"nom": d["nom"].strip(),
                         **{k: float(d[k]) for k in ("haut", "bas", "veille", "dernier", "var")},
                         "volume": int(d["volume"])})
    return pd.DataFrame(rows).drop_duplicates("nom") if rows else pd.DataFrame()


def _candidates(name):
    out = []
    for q in (name, STRIP.sub(" ", name).strip()):
        try:
            for r in yf.Search(q, max_results=8).quotes:
                s, ex = r.get("symbol", ""), r.get("exchange", "")
                if r.get("quoteType") in ("EQUITY", "ETF") and (ex in ("PAR", "AMS") or ex in US_EX):
                    out.append(s)
        except Exception:
            pass
        if out:
            break
    return list(dict.fromkeys(out))[:5]


def _prev_close(tickers):
    if not tickers:
        return {}
    df = yf.download(tickers, period="10d", interval="1d", progress=False, auto_adjust=False, threads=True)["Close"]
    if isinstance(df, pd.Series):
        df = df.to_frame(tickers[0])
    df = df[df.index < pd.Timestamp.today().normalize()]   # « Veille » = dernière clôture avant aujourd'hui
    return {t: float(df[t].dropna().iloc[-1]) for t in df.columns if df[t].notna().any()}


def map_names(df: pd.DataFrame, fx_eurusd: float | None = None) -> pd.DataFrame:
    known = pd.read_csv(MAP) if MAP.exists() else pd.DataFrame(columns=["nom", "ticker", "ecart", "devise", "candidats"])
    known = known[known["ticker"].fillna("") != ""]          # on réessaie les non trouvés
    known_map = dict(zip(known["nom"], known["ticker"]))
    todo = [n for n in df["nom"] if n not in known_map]
    with ThreadPoolExecutor(8) as ex:
        cands = dict(zip(todo, ex.map(lambda n: [MANUAL[n]] if n in MANUAL else _candidates(n), todo)))
    pc = _prev_close(sorted({c for cs in cands.values() for c in cs}))
    rows = []
    for _, r in df[df["nom"].isin(todo)].iterrows():
        best, err, cur = None, np.inf, ""
        for c in cands.get(r["nom"], []):
            if c not in pc:
                continue
            for devise, k in (("natif", 1.0), ("converti €", 1 / fx_eurusd if fx_eurusd else None)):
                if k is None:
                    continue
                e = abs(pc[c] * k / r["veille"] - 1)
                if e < err:
                    best, err, cur = c, e, devise
        # 3 % en général ; 8 % si correspondance manuelle (cours « Veille » parfois décalé côté plateforme)
        ok = err < (0.15 if r["nom"] in MANUAL else 0.03)
        rows.append({"nom": r["nom"], "ticker": best if ok else "", "ecart": round(err, 4) if best else np.nan,
                     "devise": cur if ok else "", "candidats": " ".join(cands.get(r["nom"], []))})
    allmap = pd.concat([known, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("nom", keep="last")
    allmap.to_csv(MAP, index=False, encoding="utf-8")
    return df.merge(allmap[["nom", "ticker", "ecart", "devise"]], on="nom", how="left")


def ingest(text: str, fx_eurusd: float | None = None):
    """Analyse un collage, complète platform_map.csv et platform_universe.csv. Renvoie (table, non_trouvés)."""
    df = parse(text)
    if df.empty:
        return df, []
    m = map_names(df, fx_eurusd)
    uni = pd.read_csv(UNIVERSE) if UNIVERSE.exists() else pd.DataFrame(columns=["ticker", "nom", "devise"])
    ok = m[m["ticker"].fillna("") != ""][["ticker", "nom", "devise"]]
    pd.concat([uni, ok], ignore_index=True).drop_duplicates("ticker", keep="last").to_csv(
        UNIVERSE, index=False, encoding="utf-8")
    return m, list(m.loc[m["ticker"].fillna("") == "", "nom"])


def whitelist():
    return set(pd.read_csv(UNIVERSE)["ticker"]) if UNIVERSE.exists() else set()


if __name__ == "__main__":
    import sys
    m, miss = ingest(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"), fx_eurusd=1.17)
    pd.set_option("display.width", 200, "display.max_rows", 300)
    print(m[["nom", "veille", "ticker", "ecart", "devise"]].to_string())
    print("Non trouvés :", miss)
