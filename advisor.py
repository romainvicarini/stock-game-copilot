"""Moteur de propositions : vol prévisionnelle + sauts d'événements + corrélation au peloton,
recherche combinatoire des portefeuilles (lignes de 25 %) qui maximisent P(1er).

Hypothèses (affichées dans le tableau de bord) :
  * Espérance de rendement nulle pour tous les titres (aucun signal directionnel validé, cf. backtest).
  * Vol prévisionnelle = 0.5*EWMA(lambda=0.94) + 0.3*vol 60j + 0.2*vol 250j (annualisées).
  * Saut d'événement (résultats) : J = écart-type du rendement le jour de réaction,
    estimé sur l'historique quand les dates sont connues, sinon 3.5 x vol quotidienne.
  * Facteur commun du peloton F = 0.5*CAC 40 + 0.5*Nasdaq-100 (via LQQ/2, synchrone avec Paris).
  * Corrélations estimées sur rendements 3 jours glissants (atténue l'asynchronisme Paris/US).
"""
import datetime as dt
import itertools
import pathlib

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from data import history
from tournament import (TRADING_DAYS, Behavior, Snapshot, draw_field, evaluate, fit_field,
                        letf_drag)
from universe import LEV_ETF, region

ROOT = pathlib.Path(__file__).parent
GAME_END = dt.datetime(2026, 10, 16, 17, 30)
HOLIDAYS = set()  # aucun jour férié Euronext entre le 05/10 et le 16/10/2026
STOCK_VOL_CALIB = 0.88  # cf. backtest_results.md (σ(z) 0,84 ; RMS 12 mois 0,93)

# Jours de réaction passés connus (pour estimer la taille des sauts de résultats)
PAST_EVENT_DAYS = {
    "MC.PA": ["2025-10-15", "2025-07-25", "2025-04-15", "2025-01-29", "2024-10-16",
              "2024-07-24", "2024-04-17", "2024-01-26", "2023-10-11"],
    "ASML.AS": ["2026-07-15", "2026-04-15", "2026-01-28", "2025-10-15", "2025-07-16",
                "2025-04-16", "2025-01-29", "2024-10-15", "2024-07-17", "2024-04-17"],
    "RI.PA": ["2025-10-16", "2025-08-28", "2025-04-24", "2025-01-30", "2024-10-17",
              "2024-08-29", "2024-04-25"],
}


def sessions_left(now: dt.datetime | None = None) -> float:
    """Séances restantes jusqu'à la clôture du 16/10, fraction de la séance en cours incluse."""
    now = now or dt.datetime.now()
    days = [d for d in pd.bdate_range(now.date(), GAME_END.date()) if d.date() not in HOLIDAYS]
    tau = 0.0
    for d in days:
        o = dt.datetime.combine(d.date(), dt.time(9, 0))
        c = dt.datetime.combine(d.date(), dt.time(17, 30))
        if now <= o:
            tau += 1
        elif now < c:
            # variance intrajournalière ~ proportionnelle au temps restant ; la nuit ≈ 20 % d'une séance
            tau += (c - now).total_seconds() / (c - o).total_seconds() * 0.8 + 0.2
    return max(tau, 1e-3)


def load_catalysts(start=None, end=GAME_END):
    df = pd.read_csv(ROOT / "catalysts.csv", parse_dates=["date"])
    start = pd.Timestamp((start or dt.datetime.now()).date())
    df["dans_fenetre"] = (df["date"] >= start) & (df["date"] <= pd.Timestamp(end.date()))
    return df.sort_values("date")


def instrument_table(h: pd.DataFrame, tau: float, catalysts: pd.DataFrame, extra_events=None, iv=None):
    """extra_events : {ticker: texte} (résultats US détectés automatiquement) ;
    iv : {ticker: {"iv", "T_years"}} vol implicite des options (prioritaire sur l'historique : elle intègre
    déjà les événements). On applique 0,9 x IV (prime de variance : l'IV surestime en moyenne la vol réalisée)."""
    c = h["Close"].astype(float)
    r = np.log(c).diff()
    r = r.loc[:, r.iloc[-250:].notna().sum() > 150]
    ew = np.sqrt((r.fillna(0) ** 2).ewm(alpha=0.06).mean().iloc[-1] * TRADING_DAYS)
    v60 = r.iloc[-60:].std() * np.sqrt(TRADING_DAYS)
    v250 = r.iloc[-250:].std() * np.sqrt(TRADING_DAYS)
    sig = 0.5 * ew + 0.3 * v60 + 0.2 * v250
    # calibration empirique (backtest.py) : vol des paniers d'actions surestimée ~12 %, ETF bien calibrés
    sig = sig * pd.Series([1.0 if (t in LEV_ETF or t.startswith("^")) else STOCK_VOL_CALIB for t in sig.index],
                          index=sig.index)
    F = 0.5 * r["^FCHI"] + 0.25 * r["LQQ.PA"]
    r3 = r.rolling(3, min_periods=2).sum().iloc[-250:]
    F3 = F.rolling(3, min_periods=2).sum().iloc[-250:]
    rho = r3.corrwith(F3)
    turnover = (c * h["Volume"]).iloc[-20:].median()
    ev = catalysts[catalysts["dans_fenetre"] & (catalysts["ticker"] != "MACRO")]
    J = pd.Series(0.0, index=sig.index)
    ev_txt = pd.Series("", index=sig.index)
    for _, e in ev.iterrows():
        t = e["ticker"]
        if t not in sig.index:
            continue
        dsd = sig[t] / np.sqrt(TRADING_DAYS)
        days = [d for d in PAST_EVENT_DAYS.get(t, []) if pd.Timestamp(d) in r.index]
        if len(days) >= 4:
            rr = r[t].loc[pd.to_datetime(days)]
            J[t] = np.sqrt(max((rr ** 2).mean() - dsd ** 2, 0.0))
        else:
            J[t] = 3.5 * dsd
        ev_txt[t] = f"{e['date']:%d/%m} {e['evenement']}"
    for t, txt in (extra_events or {}).items():
        if t in sig.index and not ev_txt[t]:
            J[t] = 3.5 * sig[t] / np.sqrt(TRADING_DAYS)
            ev_txt[t] = txt
    vol_src = pd.Series("hist", index=sig.index)
    for t, d in (iv or {}).items():
        if t not in sig.index or d.get("stale"):   # IV calculée sur des prix d'options de la veille : ignorée
            continue
        var_iv = (0.9 * d["iv"]) ** 2 * d["T_years"]          # variance jusqu'à l'échéance (temps calendaire)
        var_hist = sig[t] ** 2 * tau / TRADING_DAYS
        if var_iv > var_hist:
            J[t] = np.sqrt(var_iv - var_hist)                  # surplus = événements anticipés par le marché
        else:
            sig[t], J[t] = np.sqrt(var_iv * TRADING_DAYS / tau), 0.0
        vol_src[t] = "IV options"
    sig_eff = np.sqrt(sig ** 2 + J ** 2 * TRADING_DAYS / tau)
    df = pd.DataFrame({"sig": sig, "sig_ewma": ew, "sig60": v60, "J_event": J, "sig_eff": sig_eff,
                       "rho_field": rho, "turnover": turnover, "event": ev_txt, "vol_src": vol_src})
    df["region"] = [region(t) for t in df.index]
    df["lev"] = [LEV_ETF[t][1] if t in LEV_ETF else 1.0 for t in df.index]
    df["drag"] = [letf_drag(LEV_ETF[t][1], sig.get(LEV_ETF[t][2], sig[t] / 2), tau)
                  if t in LEV_ETF else 0.0 for t in df.index]
    cf = c.ffill()
    df["last"] = cf.iloc[-1].reindex(df.index)
    df["ret_5j"] = (cf.iloc[-1] / cf.iloc[-6] - 1).reindex(df.index)
    df["ret_20j"] = (cf.iloc[-1] / cf.iloc[-21] - 1).reindex(df.index)
    corr3 = r3.corr()
    return df.drop(index=[i for i in df.index if i.startswith("^")]), corr3


class P1Surface:
    """P(1er), P(top3) interpolés sur une grille (sig, rho, coût) — un seul tirage du peloton."""

    def __init__(self, snap, fm, tau, my_value, beh=Behavior(), n_sims=20000):
        self.sg = np.r_[np.linspace(0.02, 0.6, 25), np.linspace(0.65, 2.0, 15)]
        self.rg = np.linspace(-0.95, 0.95, 15)
        self.cg = np.array([0.0, 0.015, 0.04])
        S, R, C = np.meshgrid(self.sg, self.rg, self.cg, indexing="ij")
        self.draw = draw_field(snap, fm, tau, beh, n_sims=n_sims)
        e = evaluate(self.draw, my_value, S.ravel(), R.ravel(), cost=C.ravel())
        shp = S.shape
        self.f1 = RegularGridInterpolator((self.sg, self.rg, self.cg), e["p1"].reshape(shp))
        self.f3 = RegularGridInterpolator((self.sg, self.rg, self.cg), e["p3"].reshape(shp))
        self.tau, self.my_value = tau, my_value

    def __call__(self, sig, rho, cost):
        pts = np.c_[np.clip(sig, self.sg[0], self.sg[-1]), np.clip(rho, self.rg[0], self.rg[-1]),
                    np.clip(cost, self.cg[0], self.cg[-1])]
        return self.f1(pts), self.f3(pts)


def search_portfolios(inst, corr3, surf: P1Surface, fee_rate=0.001, etf_capped=True,
                      regions=("Paris", "ETF levier"), min_turnover=1e6, pool_size=30,
                      n_lines=4, current=None, top=15, locked=()):
    """Énumère les portefeuilles de n_lines tranches de 1/n_lines et classe par P(1er).
    Une tranche peut être du CASH (répétable) : le moteur peut donc décider seul de RÉDUIRE le risque
    quand il est devant. ETF répétables s'ils ne sont pas plafonnés. `locked` = lignes qu'on ne peut pas
    encore vendre (délai de détention) : elles sont imposées dans le portefeuille cible."""
    elig = inst[inst["region"].isin(regions) & (inst["turnover"] > min_turnover)].dropna(
        subset=["sig_eff", "rho_field"])
    stocks = elig[elig["region"] != "ETF levier"].sort_values("sig_eff", ascending=False).head(pool_size)
    etfs = elig[elig["region"] == "ETF levier"]
    locked = [t for t in locked if t in inst.index]
    pool = list(dict.fromkeys(list(stocks.index) + list(etfs.index) + locked)) + ["CASH"]
    tau = surf.tau
    w = 1.0 / n_lines
    real = pool[:-1]
    sd = np.r_[(inst["sig"] / np.sqrt(TRADING_DAYS)).reindex(real).values, 0.0]
    Cm = np.eye(len(pool))
    Cm[:-1, :-1] = corr3.reindex(index=real, columns=real).fillna(0).to_numpy(copy=True)
    np.fill_diagonal(Cm, 1.0)
    Cov = Cm * np.outer(sd, sd)                       # covariance quotidienne
    rhoF = np.r_[inst["rho_field"].reindex(real).values, 0.0]
    J2 = np.r_[inst["J_event"].reindex(real).values ** 2, 0.0]
    drag = np.r_[inst["drag"].reindex(real).values, 0.0]
    repeatable = np.array([p == "CASH" or (p in LEV_ETF and not etf_capped) for p in pool])
    combos = np.array(list(itertools.combinations_with_replacement(range(len(pool)), n_lines)))
    srt = np.sort(combos, axis=1)
    dup = (srt[:, 1:] == srt[:, :-1]) & ~repeatable[srt[:, 1:]]
    combos = combos[~dup.any(1)]
    for t in locked:
        combos = combos[(combos == pool.index(t)).any(1)]
    var_d = Cov[combos[:, :, None], combos[:, None, :]].sum((1, 2)) * w * w
    var_tau = var_d * tau + J2[combos].sum(1) * w * w
    sig_eff = np.sqrt(var_tau * TRADING_DAYS / tau)
    # rho_p = cov(P, F)/(sd_P sd_F) = sum w_i sd_i rho_i / sd_P   (sauts supposés idiosyncratiques)
    rho_p = (sd[combos] * rhoF[combos]).sum(1) * w / np.sqrt(np.maximum(var_tau, 1e-12) / tau)
    n_new = np.full(len(combos), n_lines)
    if current:
        cur_set = set(current)
        is_new = np.array([p not in cur_set and p != "CASH" for p in pool])
        n_new = is_new[combos].sum(1)
    else:
        n_new = (combos != len(pool) - 1).sum(1)
    # frais : achat des nouvelles tranches (+ vente des anciennes si on tourne le portefeuille)
    cost = fee_rate * (n_new / n_lines) * (2 if current else 1) + drag[combos].sum(1) * w
    p1, p3 = surf(sig_eff, rho_p, cost)
    order = np.argsort(-p1)
    rows, seen = [], set()
    for i in order:
        key = tuple(sorted(pool[j] for j in combos[i]))
        if key in seen:
            continue
        seen.add(key)
        lines = pd.Series(key).value_counts()
        rows.append({
            "portefeuille": " + ".join(f"{int(n * 100 / n_lines)}% {t}" for t, n in lines.items()),
            "sig_eff": sig_eff[i], "rho_peloton": rho_p[i], "cout": cost[i],
            "P1": p1[i], "P3": p3[i], "lignes": list(lines.index), "poids": [n / n_lines for n in lines.values],
            "evenements": "; ".join(sorted({inst.at[t, "event"] for t in lines.index
                                            if t != "CASH" and inst.at[t, "event"]})),
        })
        if len(rows) >= top:
            break
    return pd.DataFrame(rows)


def portfolio_stats(weights: dict, inst, corr3, tau):
    """(sig_eff annualisée, rho au peloton, décote) d'un portefeuille {ticker: poids}; le reste = cash."""
    w = pd.Series({t: x for t, x in weights.items() if t in inst.index and abs(x) > 1e-9}, dtype=float)
    if w.empty:
        return 0.0, 0.0, 0.0
    sd = inst["sig"].reindex(w.index) / np.sqrt(TRADING_DAYS)
    C = corr3.reindex(index=w.index, columns=w.index).fillna(0).to_numpy(copy=True)
    np.fill_diagonal(C, 1.0)
    var_d = float(w.values @ (C * np.outer(sd, sd)) @ w.values)
    var_tau = var_d * tau + float((w ** 2 * inst["J_event"].reindex(w.index) ** 2).sum())
    sig_eff = np.sqrt(var_tau * TRADING_DAYS / tau)
    rho = float((w * sd * inst["rho_field"].reindex(w.index)).sum() / np.sqrt(var_tau / tau)) if var_tau > 0 else 0.0
    drag = float((w * inst["drag"].reindex(w.index)).sum())
    return sig_eff, rho, drag


def single_benchmarks(inst, surf, fee_rate=0.001):
    """P(1er) des positions simples de référence (100 % d'un ETF, 100 % cash)."""
    rows = []
    for t in LEV_ETF:
        if t in inst.index:
            rows.append({"portefeuille": f"100% {t}", "sig_eff": inst.at[t, "sig_eff"],
                         "rho_peloton": inst.at[t, "rho_field"], "cout": fee_rate + inst.at[t, "drag"]})
    df = pd.DataFrame(rows)
    p1, p3 = surf(df["sig_eff"].values, df["rho_peloton"].values, df["cout"].values)
    df["P1"], df["P3"] = p1, p3
    return pd.concat([pd.DataFrame([{"portefeuille": "100% cash", "sig_eff": 0.0, "rho_peloton": 0.0,
                                     "cout": 0.0, "P1": 0.0, "P3": 0.0}]), df], ignore_index=True)


if __name__ == "__main__":
    import time
    t0 = time.time()
    tau = sessions_left()
    snap = Snapshot(ranks=[1, 2, 3, 10, 27], values=[108406, 106808, 106508, 105310, 104027],
                    n_players=150, sessions_elapsed=10)
    fm = fit_field(snap)
    h = history()
    cat = load_catalysts()
    inst, corr3 = instrument_table(h, tau, cat)
    print(f"tau={tau:.2f} séances ; données {time.time() - t0:.1f}s")
    print(inst.loc[inst["J_event"] > 0, ["sig", "J_event", "sig_eff", "event"]])
    surf = P1Surface(snap, fm, tau, 100_000)
    print(f"surface {time.time() - t0:.1f}s")
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print(single_benchmarks(inst, surf).round(3))
    for label, regs, capped in [("Paris+ETF, ETF plafonnés 25%", ("Paris", "ETF levier"), True),
                                ("Paris+ETF, ETF NON plafonnés", ("Paris", "ETF levier"), False),
                                ("Paris+Europe+ETF", ("Paris", "Europe", "ETF levier"), True),
                                ("+ US autorisées", ("Paris", "Europe", "US", "ETF levier"), True)]:
        t1 = time.time()
        res = search_portfolios(inst, corr3, surf, regions=regs, etf_capped=capped)
        print(f"\n=== {label} ({time.time() - t1:.1f}s)")
        print(res.drop(columns=["lignes", "poids"]).head(8).round(3).to_string())
