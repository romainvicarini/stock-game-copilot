"""Risque réel du portefeuille + comparaison chiffrée des options de décision (tournoi).

Tout est calculé à partir de formules explicites (affichées dans l'onglet Décision) :
  * covariance : Σ = D R D, avec D = vols quotidiennes EWMA (λ = 0,94) et R = corrélations 60 j *réalisées* ;
  * σ_p² = wᵀ Σ w  (w = poids en % du capital, liquidités = 0) ;
  * VaR_α(τ) = V · q_α(t₅) · σ_p √τ, t₅ normalisée à variance 1 (μ = 0) ;
  * VaR historique : bootstrap par blocs (3 j) des rendements quotidiens du portefeuille actuel sur 250 j ;
  * contribution au risque de la ligne i : RC_i = w_i (Σw)_i / σ_p² (somme = 100 %) ;
  * options : P(1er), P(top 3), rang espéré, risque de ruine sur le MÊME tirage Monte-Carlo du peloton.
Aucune espérance de rendement n'est supposée (μ = 0) : c'est une hypothèse, pas un fait.
"""
import numpy as np
import pandas as pd
from scipy import stats

from advisor import portfolio_stats, search_portfolios
from data import history_with
from platform_list import whitelist
from tournament import TRADING_DAYS

# Grappe « semi-conducteurs / stockage / matériel IA » : valeurs qui bougent ensemble sur les mêmes nouvelles
CLUSTER = {"STX", "WDC", "SNDK", "MU", "TER", "NVDA", "AMD", "AMAT", "LRCX", "KLAC", "INTC", "MRVL", "TXN", "QCOM",
           "NXPI", "MCHP", "ON", "ARM", "SMCI", "AVGO", "TSM", "DELL", "HPE", "ANET", "NTAP", "SOI.PA", "STMPA.PA",
           "ASML.AS", "IFX.DE"}
RUIN_LEVEL = 90_000.0       # « ruine » = capital final < 90 000 € (perte de plus de 10 % du capital initial)
NU = 5.0                    # degrés de liberté Student-t (queues épaisses), comme tournament.py


def returns_panel(tickers, days=250) -> pd.DataFrame:
    """Rendements log quotidiens (clôtures Yahoo). Tickers absents de l'historique : listés dans .attrs['missing']."""
    wl = whitelist()
    c = history_with(wl, refresh_hours=12)["Close"].astype(float)
    have = [t for t in tickers if t in c.columns]
    r = np.log(c[have]).diff().iloc[-days:]
    r.attrs["missing"] = [t for t in tickers if t not in c.columns]
    return r


def _ewma_vol(r: pd.DataFrame, lam=0.94) -> pd.Series:
    w = lam ** np.arange(len(r))[::-1]
    w = w / w.sum()
    return pd.Series(np.sqrt((r.fillna(0) ** 2).mul(w, axis=0).sum()), index=r.columns)


def portfolio_risk(weights: dict, my_value: float, tau: float, pnl_day: float = 0.0, seed=7) -> dict:
    """Risque du portefeuille actuel. weights = {ticker: poids en fraction du capital} (reste = cash)."""
    w = pd.Series({t: x for t, x in weights.items() if abs(x) > 1e-9}, dtype=float)
    r = returns_panel(list(w.index))
    out = {"missing": r.attrs.get("missing", []), "tau": tau, "n_days": int(max(round(tau), 1))}
    w = w[[t for t in w.index if t in r.columns]]
    if w.empty:
        return {**out, "ok": False}
    r = r[w.index].dropna(how="all").fillna(0.0)
    sd_ew = _ewma_vol(r)
    C60 = r.iloc[-60:].corr().fillna(0).to_numpy(copy=True)
    C250 = r.corr().fillna(0).to_numpy(copy=True)
    for C in (C60, C250):
        np.fill_diagonal(C, 1.0)
    wv = w.to_numpy()
    cov = C60 * np.outer(sd_ew, sd_ew)                       # covariance quotidienne
    var_d = float(wv @ cov @ wv)
    sig_d = float(np.sqrt(var_d))
    n, sig_tau = out["n_days"], sig_d * np.sqrt(tau)
    tq = lambda a: stats.t.ppf(a, NU) * np.sqrt((NU - 2) / NU)   # quantile t5 normalisé
    var95, var99 = (-tq(a) * sig_tau * my_value for a in (0.05, 0.01))
    # bootstrap par blocs sur les rendements du portefeuille actuel (centrés : μ = 0)
    pr = r.to_numpy() @ wv
    pr = pr - pr.mean()
    rng = np.random.default_rng(seed)
    blk, B = 3, 20000
    starts = rng.integers(0, len(pr) - blk, (B, int(np.ceil(n / blk))))
    sums = np.stack([pr[starts + k] for k in range(blk)], axis=2).reshape(B, -1)[:, :n].sum(1)
    h5, h1 = (float(np.quantile(sums, q) * my_value) for q in (0.05, 0.01))

    def avg_off(C):
        k = len(C)
        return float((C.sum() - k) / (k * (k - 1))) if k > 1 else np.nan

    rc = pd.Series(wv * (cov @ wv) / var_d if var_d > 0 else np.zeros_like(wv), index=w.index)
    cl = [t for t in w.index if t in CLUSTER]
    z_day = (pnl_day / my_value) / sig_d if sig_d > 0 else np.nan
    out.update({
        "ok": True, "w": w, "sig_d": sig_d, "sig_ann": sig_d * np.sqrt(TRADING_DAYS), "sig_tau": sig_tau,
        "var95": float(var95), "var99": float(var99), "boot_p5": h5, "boot_p1": h1,
        "stress_rho1": float(-(2.326 * w * sd_ew * np.sqrt(tau)).sum() * my_value),   # corrélation 1, 99 % par ligne
        "corr60_moy": avg_off(C60), "corr250_moy": avg_off(C250),
        "corr60": pd.DataFrame(C60, index=w.index, columns=w.index),
        "vol_ann_ligne": pd.Series(sd_ew.to_numpy() * np.sqrt(TRADING_DAYS), index=w.index),
        "contrib": rc, "cluster": cl, "w_cluster": float(w[cl].sum()) if cl else 0.0,
        "contrib_cluster": float(rc[cl].sum()) if cl else 0.0,
        "hhi": float((w ** 2).sum() / max(w.sum() ** 2, 1e-12)),
        "z_day": z_day, "p_day": float(stats.t.cdf(z_day * np.sqrt(NU / (NU - 2)), NU)) if z_day == z_day else np.nan,
    })
    return out


# ------------------------------------------------------------------------------ options de décision
def _turnover_cost(w_from: dict, w_to: dict, fee_rate: float) -> float:
    return fee_rate * sum(abs(w_to.get(t, 0.0) - w_from.get(t, 0.0)) for t in set(w_from) | set(w_to))


def option_specs(w_cur: dict, d: dict, extra: dict) -> dict:
    """Portefeuilles cibles à comparer {nom: {ticker: poids}} (reste = cash)."""
    opts = {"Conserver": dict(w_cur)}
    if "STX" in w_cur:
        opts["Alléger Seagate de moitié"] = {**w_cur, "STX": w_cur["STX"] * 0.5}
        opts["Couper Seagate"] = {t: x for t, x in w_cur.items() if t != "STX"}
    if "STX" in w_cur and "WDC" in w_cur:
        opts["Alléger Seagate + WDC de moitié"] = {**w_cur, "STX": w_cur["STX"] * 0.5, "WDC": w_cur["WDC"] * 0.5}
        opts["Couper Seagate + WDC"] = {t: x for t, x in w_cur.items() if t not in ("STX", "WDC")}
    tot = sum(w_cur.values())
    if 0 < tot < 0.95:
        opts["Déployer les liquidités au prorata des lignes"] = {t: x * 0.97 / tot for t, x in w_cur.items()}
    opts["Plus défensif : toutes les lignes ÷ 2"] = {t: x * 0.5 for t, x in w_cur.items()}
    ideas = d.get("cash_ideas") or []
    if ideas and tot < 0.95:
        i = ideas[0]
        opts[f"Liquidités → {i['nom plateforme']} (idée décorrélée)"] = {**w_cur, i["ticker"]: 0.97 - tot}
    opts.update(extra)
    return opts


def spec_stats(opts: dict, w_cur: dict, inst, corr3, tau, fee_rate) -> pd.DataFrame:
    rows = []
    for name, w in opts.items():
        sig, rho, drag = portfolio_stats(w, inst, corr3, tau)
        rows.append({"option": name, "sig": sig, "rho": rho, "drag": drag,
                     "cost": _turnover_cost(w_cur, w, fee_rate), "poids": w, "investi": sum(w.values())})
    return pd.DataFrame(rows)


def eval_specs(draw: dict, V: float, specs: pd.DataFrame, tau: float, ruin=RUIN_LEVEL) -> pd.DataFrame:
    """Sur le tirage du peloton `draw` : P(1er), P(top 3), rang espéré (sous-échantillon), ruine, quantiles."""
    M, eu, Wfs = draw["M"], draw["eu"], draw.get("Wf_s")
    res = []
    for s in specs.itertuples():
        sd = s.sig / np.sqrt(TRADING_DAYS) * np.sqrt(tau)
        xu = sd * (s.rho * M + np.sqrt(1 - s.rho ** 2) * eu) - s.drag
        Wu = V * (1 - s.cost) * (1 + np.maximum(xu, -0.99))
        row = {"option": s.option, "P(1er)": float((Wu > draw["best"]).mean()),
               "P(top 3)": float((Wu > draw["third"]).mean()), "P(ruine)": float((Wu < ruin).mean()),
               "capital p5": float(np.quantile(Wu, 0.05)), "capital médian": float(np.median(Wu)),
               "capital p95": float(np.quantile(Wu, 0.95)), "rang espéré": np.nan, "rang médian": np.nan}
        if Wfs is not None:
            k2, N = Wfs.shape
            asc = Wfs[:, ::-1]
            rk = np.fromiter((1 + N - np.searchsorted(asc[k], Wu[k], side="right") for k in range(k2)), float, k2)
            row["rang espéré"], row["rang médian"] = float(rk.mean()), float(np.median(rk))
        res.append(row)
    return pd.DataFrame(res)


def decision_table(S, d, inst, corr3, surf, extra: dict | None = None) -> dict:
    """Comparaison chiffrée de toutes les options + verdict « on agit ou pas ? »."""
    V, tau = d["my_value"], d["tau"]
    h = d["holdings"]
    w_cur = {t: float(v) / V for t, v in zip(h["ticker"], h["valeur €"]) if v == v}
    specs = spec_stats(option_specs(w_cur, d, extra or {}), w_cur, inst, corr3, tau, S["params"]["fee_rate"])
    tab = specs.drop(columns=["poids"]).merge(eval_specs(surf.draw, V, specs, tau), on="option")
    base = tab.loc[tab["option"] == "Conserver"].iloc[0]
    # seuil d'action : +10 % relatif ET ≥ 0,3 point de P(1er) (tirage commun : bruit Monte-Carlo ≈ 0,1 pt)
    thr = max(0.003, 0.10 * base["P(1er)"])
    cand = tab[tab["option"] != "Conserver"].sort_values("P(1er)", ascending=False)
    best = cand.iloc[0] if len(cand) else None
    act = bool(best is not None and best["P(1er)"] - base["P(1er)"] >= thr)
    # capitaux auxquels le classement des options change (mêmes poids, capital différent)
    flips, prev = [], None
    for v in np.arange(88_000, 106_001, 1000, dtype=float):
        e = eval_specs(surf.draw, v, specs, tau)
        b = e.loc[e["P(1er)"].idxmax(), "option"]
        if prev is not None and b != prev:
            flips.append((float(v), prev, b))
        prev = b
    return {"table": tab, "base": base, "best": best, "act": act, "threshold": thr, "w_cur": w_cur,
            "flips": flips, "specs": specs}


def catchup(V: float, leader: float, sig_ann: float, tau: float) -> dict:
    """Rattrapage vs leader FIGÉ (borne optimiste : le leader bouge aussi) :
       g = ln(L/V), σ_τ = σ √(τ/252), z = g/σ_τ, P ≈ 1 − Φ(z)  (brownien sans dérive)."""
    g = float(np.log(leader / V))
    s = sig_ann * np.sqrt(tau / TRADING_DAYS)
    z = g / s if s > 0 else np.inf
    return {"g": g, "sig_tau": s, "z": z, "p_atteindre": float(1 - stats.norm.cdf(z))}


def engine_options(S, d, corr3, surf) -> dict:
    """Options issues du moteur de recherche combinatoire : sa cible globale, et la meilleure cible SANS Seagate/WDC."""
    P, extra = S["params"], {}
    b = d.get("best")
    if b is not None:
        extra[f"Cible du moteur : {b['portefeuille']}"] = {t: w for t, w in zip(b["lignes"], b["poids"]) if t != "CASH"}
    held = list(d["holdings"]["ticker"])
    drop = [t for t in ("STX", "WDC") if t in held]
    if drop:
        ok = d["inst_ok"].drop(index=[t for t in drop if t in d["inst_ok"].index])
        regs = ("Paris", "US", "Europe", "ETF levier") if (whitelist() and P.get("platform_only", True))             else tuple(P["regions"]) or ("Paris",)
        r = search_portfolios(ok, corr3, surf, fee_rate=P["fee_rate"], etf_capped=P["etf_capped"], regions=regs,
                              current=[t for t in held if t not in drop], top=1)
        if len(r):
            extra[f"Rotation hors Seagate/WDC : {r.iloc[0]['portefeuille']}"] = {
                t: w for t, w in zip(r.iloc[0]["lignes"], r.iloc[0]["poids"]) if t != "CASH"}
    return extra
