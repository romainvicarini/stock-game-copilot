"""Couche données : historique (Yahoo, cache disque) + temps réel (Boursorama)."""
import datetime as dt
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import yfinance as yf

from universe import INDICES, all_tickers, bourso_symbol

ROOT = pathlib.Path(__file__).parent
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/140.0 Safari/537.36"}
_session = requests.Session()
_session.headers.update(UA)


def history(tickers=None, period="5y", refresh_hours=6.0) -> pd.DataFrame:
    """OHLCV quotidien ajusté, colonnes MultiIndex (champ, ticker). Cache disque."""
    tickers = tickers or (all_tickers() + INDICES)
    f = CACHE / f"hist_{period}.pkl"
    if f.exists() and (time.time() - f.stat().st_mtime) < refresh_hours * 3600:
        return pd.read_pickle(f)  # cache local écrit par ce programme uniquement
    df = yf.download(tickers, period=period, interval="1d", auto_adjust=True,
                     progress=False, threads=True)
    df = df.dropna(how="all", axis=1)
    df.to_pickle(f)
    return df


def history_with(extra, period="5y", refresh_hours=6.0) -> pd.DataFrame:
    """Historique de base + titres supplémentaires (univers réel de la plateforme), cache séparé."""
    base = history(period=period, refresh_hours=refresh_hours)
    have = set(base.columns.get_level_values(1))
    f = CACHE / f"hist_extra_{period}.pkl"
    ext = pd.read_pickle(f) if f.exists() else None   # cache local écrit par ce programme uniquement
    stale = ext is None or (time.time() - f.stat().st_mtime) > refresh_hours * 3600
    have_ext = set(ext.columns.get_level_values(1)) if ext is not None else set()
    missing = sorted(set(extra) - have - (set() if stale else have_ext))
    if missing or stale:
        want = sorted(set(extra) - have)
        if want:
            ext = yf.download(want, period=period, interval="1d", auto_adjust=True, progress=False,
                              threads=True).dropna(how="all", axis=1)
            if not isinstance(ext.columns, pd.MultiIndex):   # un seul ticker
                ext.columns = pd.MultiIndex.from_product([ext.columns, want])
            ext.to_pickle(f)
    if ext is None or ext.empty:
        return base
    return pd.concat([base, ext], axis=1).sort_index(axis=1)


def _parse_bourso_minute(code: int) -> dt.datetime:
    # AAMMJJ + minutes depuis minuit (heure de Paris) : 2610050863 -> 2026-10-05 14:23
    s = str(code)
    return dt.datetime.strptime(s[:6], "%y%m%d") + dt.timedelta(minutes=int(s[6:]))


def _bourso_raw(sym: str):
    r = _session.get("https://www.boursorama.com/bourse/action/graph/ws/UpdateCharts",
                     params={"symbol": sym, "period": -1}, timeout=6)
    return r.json()["d"][0]


def bourso_quote(sym: str):
    """Dernier cours temps réel Boursorama + OHLC du jour. None si échec."""
    try:
        d = _bourso_raw(sym)
        qt = d.get("qt") or []
        return {"last": float(qt[-1]["c"] if qt else d["c"]), "open": d["o"], "high": d["h"],
                "low": d["l"], "volume": d["v"],
                "ts": _parse_bourso_minute(qt[-1]["d"]) if qt else None}
    except Exception:
        return None


def bourso_intraday(sym: str) -> pd.DataFrame:
    """Barres 1 minute du jour (Boursorama)."""
    try:
        df = pd.DataFrame(_bourso_raw(sym)["qt"])
        df["ts"] = df["d"].map(_parse_bourso_minute)
        return df.set_index("ts")[["o", "h", "l", "c", "v"]]
    except Exception:
        return pd.DataFrame()


def yahoo_chart(t: str):
    """Dernier cours + clôture de la veille via l'API chart de Yahoo (sans 'crumb' : plus fiable que yfinance
    qui échoue par intermittence sur SSL/cookie). None si échec."""
    for host in ("query1", "query2"):
        try:
            r = _session.get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{t}",
                             params={"interval": "1m", "range": "1d"}, timeout=8)
            m = r.json()["chart"]["result"][0]["meta"]
            ts = pd.Timestamp(m["regularMarketTime"], unit="s", tz="UTC").tz_convert("Europe/Paris").tz_localize(None)
            return {"last": float(m["regularMarketPrice"]), "prev": float(m["chartPreviousClose"]),
                    "ts": ts.to_pydatetime(), "src": "yahoo chart"}
        except Exception:
            continue
    return None


def live_quotes(tickers, max_workers=16) -> pd.DataFrame:
    """Cours temps réel (Boursorama), repli Yahoo chart, puis yfinance (différé ~15 min)."""
    out = {}
    with ThreadPoolExecutor(max_workers) as ex:
        futs = {t: ex.submit(bourso_quote, s) for t in tickers if (s := bourso_symbol(t))}
        for t, fu in futs.items():
            if q := fu.result():
                q["src"] = "bourso RT"
                out[t] = q
        for t, fu in {t: ex.submit(yahoo_chart, t) for t in tickers if t not in out}.items():
            if q := fu.result():
                out[t] = q
    missing = [t for t in tickers if t not in out]
    if missing:
        try:
            y = yf.download(missing, period="1d", interval="1m", progress=False,
                            group_by="ticker", threads=True)
            for t in missing:
                try:
                    s = y[t]["Close"].dropna()
                    ts = s.index[-1].tz_convert("Europe/Paris").tz_localize(None)
                    out[t] = {"last": float(s.iloc[-1]), "ts": ts, "src": "yahoo 15'"}
                except Exception:
                    pass
        except Exception:
            pass
    return pd.DataFrame(out).T


if __name__ == "__main__":
    t0 = time.time()
    h = history()
    print("history", h.shape, h.index[0], h.index[-1], round(time.time() - t0, 1), "s")
    t0 = time.time()
    print(live_quotes(["MC.PA", "LVC.PA", "LQQ.PA", "BX4.PA", "^FCHI", "ASML.AS", "SAP.DE"]),
          round(time.time() - t0, 1), "s")
