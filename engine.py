"""Logique de décision partagée par le tableau de bord (app.py) et l'agent continu (agent.py).
Aucun ordre n'est transmis : la sortie est une liste d'ordres à passer à la main."""
import datetime as dt
import json
import pathlib

import numpy as np
import pandas as pd

from advisor import (GAME_END, P1Surface, instrument_table, load_catalysts, portfolio_stats,
                     search_portfolios, sessions_left)
from data import history, history_with, live_quotes
from intel import events_in_window, load as load_intel
from platform_list import whitelist
from tournament import Behavior, Snapshot, evaluate, fit_field
from universe import LEV_ETF, region

ROOT = pathlib.Path(__file__).parent
STATE = ROOT / "state.json"
GAME_START = dt.date(2026, 9, 21)
TOTAL_SESSIONS = len(pd.bdate_range(GAME_START, GAME_END.date()))

DEFAULT_STATE = {
    "cash": 100000.0,
    "holdings": [],  # {"ticker": "SOI.PA", "qty": 100, "pru": 50.0, "achat": "2026-10-05 15:10"}
    "capital_override": None,
    "snapshots": [{"ts": "2026-10-05 09:00", "ranks": [1, 2, 3, 10, 27],
                   "values": [108406, 106808, 106508, 105310, 104027], "n_players": 150, "my_rank": None}],
    "params": {"fee_rate": 0.0012, "etf_capped": True, "regions": ["Paris", "US", "ETF levier"],
               "exclude": "", "rho_field": 0.6, "leader_mult": 1.0, "gamble_frac": 0.05,
               "refresh_s": 60, "min_hold_min": 0, "ntfy_topic": "", "alert_gain_p1": 0.01,
               "platform_only": True,
               # alertes de PERTE (en plus de l'alerte de gain de P(1er)) ; tout est paramétrable dans la barre latérale
               "alert_day_loss_pct": 2.0,     # perte journalière du portefeuille (% du capital)
               "alert_pos_sigma": 2.0,        # perte d'une position en nombre de σ (vol quotidienne)
               "alert_pos_pct": 4.0,          # ... OU perte d'une position en %
               "alert_cluster_pct": 3.0,      # mouvement groupé semi-conducteurs/stockage (% pondéré, baisse)
               "alert_desync_eur": 500.0,     # écart de capital agent/site non expliqué par les cours (€)
               "alert_site_stale_h": 6.0},    # capture du site plus vieille que N heures : rappel
    # dernier relevé saisi À LA MAIN depuis le site du jeu (l'agent ne s'y connecte jamais)
    "site_check": None,
}


def load_state():
    if STATE.exists():
        s = json.loads(STATE.read_text(encoding="utf-8"))
        for k, v in DEFAULT_STATE.items():
            s.setdefault(k, v)
        for k, v in DEFAULT_STATE["params"].items():
            s["params"].setdefault(k, v)
        return s
    return json.loads(json.dumps(DEFAULT_STATE))


def save_state(s):
    STATE.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")


def platform_names():
    """{ticker: nom exact affiché sur la plateforme}."""
    f = ROOT / "platform_universe.csv"
    if not f.exists():
        return {}
    u = pd.read_csv(f)
    return dict(zip(u["ticker"], u["nom"]))


TRADES = ROOT / "transactions.csv"


CAPITAL0 = 100_000.0
TRADE_COLS = ["horodatage", "ordre", "ticker", "nom", "quantité", "prix", "devise", "eurusd", "montant €", "frais €"]


def load_trades() -> pd.DataFrame:
    if not TRADES.exists():
        return pd.DataFrame(columns=TRADE_COLS)
    df = pd.read_csv(TRADES)
    if "eurusd" not in df.columns:   # anciennes lignes : taux déduit du montant € enregistré
        df["eurusd"] = np.where(df["devise"] == "USD", df["prix"] * df["quantité"] / df["montant €"], 1.0)
    return df[TRADE_COLS]


def rebuild_from_trades(S, df: pd.DataFrame | None = None):
    """L'historique des ordres est la RÉFÉRENCE : positions (PRU pondéré, frais inclus comme sur la plateforme)
    et liquidités sont recalculées à partir de lui. Permet de corriger / supprimer un ordre a posteriori."""
    df = load_trades() if df is None else df.copy()
    df = df.dropna(subset=["ticker", "quantité", "prix"])
    df = df[df["quantité"] > 0].copy()
    names = platform_names()
    fee_rate = S["params"]["fee_rate"]
    cash, hold, rows = CAPITAL0, {}, []
    for _, r in df.sort_values("horodatage").iterrows():
        t = str(r["ticker"]).strip().upper()
        us = region(t) == "US"
        fx = float(r["eurusd"]) if us and pd.notna(r.get("eurusd")) and r["eurusd"] > 0 else (1.17 if us else 1.0)
        q, p = float(r["quantité"]), float(r["prix"])
        eur = q * p          # convention plateforme : prix US en $ comptés tels quels en « € » (pas de change)
        fee = eur * fee_rate
        side = str(r["ordre"]).upper()
        if side == "ACHAT":
            h = hold.setdefault(t, {"ticker": t, "qty": 0.0, "pru": 0.0, "achat": ""})
            cost_ccy = p * (1 + fee_rate)            # prix de revient frais inclus (comme la plateforme)
            h["pru"] = (h["pru"] * h["qty"] + cost_ccy * q) / (h["qty"] + q)
            h["qty"] += q
            h["achat"] = str(r["horodatage"])[:16]
            cash -= eur + fee
        else:
            if t in hold:
                hold[t]["qty"] -= q
                if hold[t]["qty"] <= 1e-9:
                    del hold[t]
            cash += eur - fee
        rows.append({"horodatage": str(r["horodatage"]), "ordre": side, "ticker": t, "nom": names.get(t, r.get("nom", "")),
                     "quantité": q, "prix": p, "devise": "USD" if us else "EUR", "eurusd": round(fx, 5),
                     "montant €": round(eur, 2), "frais €": round(fee, 2)})
    S["holdings"] = list(hold.values())
    S["cash"] = cash
    S["capital_override"] = None
    save_state(S)
    pd.DataFrame(rows, columns=TRADE_COLS).to_csv(TRADES, index=False, encoding="utf-8")


def record_trade(S, side, ticker, qty, price, fx, ts=None):
    """Enregistre un ordre EXÉCUTÉ par l'utilisateur sur la plateforme (prix dans la devise de cotation)."""
    ts = ts or dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df = load_trades()
    new = pd.DataFrame([{"horodatage": ts, "ordre": side, "ticker": ticker, "nom": platform_names().get(ticker, ""),
                         "quantité": float(qty), "prix": float(price),
                         "devise": "USD" if region(ticker) == "US" else "EUR", "eurusd": fx,
                         "montant €": 0.0, "frais €": 0.0}])
    rebuild_from_trades(S, pd.concat([df, new], ignore_index=True))


def build_inst(tau):
    intel = load_intel()
    wl = whitelist()
    h = history_with(wl, refresh_hours=12) if wl else history(refresh_hours=12)
    return instrument_table(h, tau, load_catalysts(), extra_events=events_in_window(intel), iv=intel.get("iv"))


def build_surface(S, tau, my_value):
    snap = S["snapshots"][-1]
    P = S["params"]
    elapsed = max(TOTAL_SESSIONS - sessions_left(pd.Timestamp(snap["ts"]).to_pydatetime()), 0.5)
    sn = Snapshot(list(snap["ranks"]), list(snap["values"]), int(snap["n_players"]), elapsed)
    fm = fit_field(sn)
    beh = Behavior(rho_field=P["rho_field"], leader_mult=P["leader_mult"], gamble_frac=P["gamble_frac"])
    return fm, P1Surface(sn, fm, tau, my_value, beh)


def valuation(S, inst, q):
    """Positions valorisées en € au dernier cours (temps réel si dispo)."""
    fx = float(q.at["EURUSD=X", "last"]) if "EURUSD=X" in q.index else 1.0
    h = pd.DataFrame(S["holdings"], columns=["ticker", "qty", "pru", "achat"])

    def px(t):
        if t in q.index:
            return float(q.at[t, "last"])
        return float(inst.at[t, "last"]) if t in inst.index else np.nan

    h["cours"] = [px(t) for t in h["ticker"]]
    # source du cours : jamais de repli silencieux sur la clôture de la veille
    h["src"] = [q.at[t, "src"] if t in q.index else "clôture veille (pas de cours live)" for t in h["ticker"]]
    h["stale"] = [t not in q.index for t in h["ticker"]]
    # convention de la plateforme (vérifiée sur capture 05/10) : cours US en $ comptés 1 pour 1 en « € »
    h["valeur €"] = [p * n for t, p, n in zip(h["ticker"], h["cours"], h["qty"])]
    my_value = float(S["capital_override"] or (S["cash"] + h["valeur €"].sum()))
    weights = {t: v / my_value for t, v in zip(h["ticker"], h["valeur €"])}
    return h, my_value, weights, fx, px


def locked_lines(S, now=None):
    """Lignes achetées depuis moins que le délai minimal de détention (non vendables)."""
    now = now or dt.datetime.now()
    m = S["params"].get("min_hold_min", 0) or 0
    out = []
    for x in S["holdings"]:
        a = x.get("achat")
        if m and a and (now - pd.Timestamp(a).to_pydatetime()).total_seconds() < m * 60:
            out.append(x["ticker"])
    return out


def cash_ideas(S, inst_ok, corr3, held, n=3, min_cash=300.0):
    """Paris spéculatifs pour les liquidités résiduelles : valeurs de la plateforme très volatiles, NON détenues,
    peu corrélées à mes lignes (on ne double pas le pari existant). Score = vol × (1 − corrélation positive)."""
    cash = float(S["cash"])
    fee = S["params"]["fee_rate"]
    if cash < min_cash:
        return []
    c = inst_ok[~inst_ok.index.isin(held) & ~inst_ok.index.isin(list(LEV_ETF)) & (inst_ok["last"] >= 5)].copy()   # < 5 : vol gonflée par le pas de cotation
    cols = [h for h in held if h in corr3.columns]
    idx = c.index.intersection(corr3.index)
    c["corr_moi"] = corr3.loc[idx, cols].mean(axis=1).reindex(c.index) if cols else 0.0
    c = c.dropna(subset=["corr_moi", "sig"])
    c["score"] = c["sig"] * (1 - c["corr_moi"].clip(lower=0))
    nm = platform_names()
    out = []
    for t, r in c.sort_values("score", ascending=False).head(n).iterrows():
        qty = int(np.floor(cash * 0.995 / (1 + fee) / r["last"]))
        if qty < 1:
            continue
        out.append({"ticker": t, "nom plateforme": nm.get(t, t), "cours": float(r["last"]),
                    "devise": "USD" if region(t) == "US" else "EUR", "vol": float(r["sig"]),
                    "corr_moi": float(r["corr_moi"]), "ret_20j": float(r.get("ret_20j", np.nan)),
                    "quantité": qty, "montant": qty * float(r["last"]),
                    "limite conseillée": round(float(r["last"]) * 1.003, 3)})
    return out


def decide(S, inst, corr3, surf, q, top=12):
    """Recommandation complète : stats actuelles, meilleur portefeuille, ordres, politique de risque."""
    P = S["params"]
    tau = surf.tau
    excl = set(P["exclude"].upper().split())
    inst_ok = inst.drop(index=[t for t in excl if t in inst.index])
    # titres < 3 $/€ exclus : vol mesurée gonflée par le pas de cotation (bruit de microstructure)
    inst_ok = inst_ok[(inst_ok["last"] >= 3) | inst_ok.index.isin(list(LEV_ETF))]
    wl = whitelist()
    regions = tuple(P["regions"]) or ("Paris",)
    if wl and P.get("platform_only", True):   # univers réel de la plateforme : la liste fait foi
        inst_ok = inst_ok[inst_ok.index.isin(wl)]
        regions = ("Paris", "US", "Europe", "ETF levier")
    h, my_value, weights, fx, px = valuation(S, inst, q)
    sig_now, rho_now, drag_now = portfolio_stats(weights, inst, corr3, tau)
    invested = sig_now > 0.021
    p1_now, p3_now = surf(np.array([max(sig_now, 0.021)]), np.array([rho_now if invested else 0.0]),
                          np.array([drag_now]))
    locked = locked_lines(S)
    cur = list(h["ticker"]) or None
    res = search_portfolios(inst_ok, corr3, surf, fee_rate=P["fee_rate"], etf_capped=P["etf_capped"],
                            regions=regions, current=cur, top=top, locked=locked)
    orders = []
    best = res.iloc[0] if len(res) else None
    now = dt.datetime.now()
    # Stabilité : on garde la cible précédente tant qu'une nouvelle ne la bat pas d'au moins 0,5 point de P(1er)
    # (évite d'alterner entre paniers quasi équivalents au gré des cours).
    last_f = ROOT / "cache" / "last_target.json"
    if best is not None:
        try:
            prev = json.loads(last_f.read_text(encoding="utf-8"))
            pw = {t: w for t, w in zip(prev["lignes"], prev["poids"]) if t != "CASH"}
            if all(t in inst_ok.index for t in pw) and set(prev["lignes"]) != set(best["lignes"]):
                ps, pr, pdg = portfolio_stats(pw, inst, corr3, tau)
                pp1, pp3 = surf(np.array([max(ps, 0.021)]), np.array([pr]), np.array([pdg + P["fee_rate"]]))
                if best["P1"] - pp1[0] < 0.005:
                    best = pd.Series({**best.to_dict(), "lignes": prev["lignes"], "poids": prev["poids"],
                                      "portefeuille": prev["portefeuille"], "sig_eff": ps, "rho_peloton": pr,
                                      "P1": float(pp1[0]), "P3": float(pp3[0])})
        except Exception:
            pass
        last_f.write_text(json.dumps({"lignes": list(best["lignes"]), "poids": [float(x) for x in best["poids"]],
                                      "portefeuille": best["portefeuille"]}), encoding="utf-8")
    if best is not None:
        tgt = {t: wt for t, wt in zip(best["lignes"], best["poids"]) if t != "CASH"}
        missing = [t for t in tgt if t not in q.index]
        if missing:  # cours temps réel des titres cibles (sinon on calculerait sur la clôture de la veille)
            q = pd.concat([q, live_quotes(missing)])
        for t in sorted(set(tgt) | set(h["ticker"])):
            p = float(q.at[t, "last"]) if t in q.index else px(t)
            qts = pd.Timestamp(q.at[t, "ts"]).to_pydatetime().replace(tzinfo=None) if t in q.index and pd.notna(q.at[t, "ts"]) else None
            us = region(t) == "US"
            mkt_open = (dt.time(15, 30) <= now.time() <= dt.time(22, 0)) if us else (dt.time(9, 0) <= now.time() <= dt.time(17, 30))
            fresh = qts is not None and (now - qts).total_seconds() < 25 * 60 and mkt_open and now.weekday() < 5
            statut = "OK" if fresh else ("ATTENDRE ouverture US 15:30" if us and not mkt_open else
                                         "ATTENDRE ouverture Paris 9:00" if not mkt_open else "COURS PÉRIMÉ : recharger")
            pe = p                     # convention plateforme : pas de conversion $ -> €
            cur_q = float(h.loc[h["ticker"] == t, "qty"].sum())
            tgt_q = np.floor(tgt.get(t, 0) * my_value * (1 - P["fee_rate"]) * 0.995 / pe) if pe == pe else 0
            dq = tgt_q - cur_q
            # ligne déjà détenue et conservée : pas d'ajustement pour un écart < 3 % du capital (frais pour du bruit)
            if cur_q > 0 and t in tgt and abs(dq) * pe < (0.015 if dq > 0 else 0.03) * my_value:
                continue   # compléments d'achat < 1,5 % et allègements < 3 % du capital : ignorés (bruit)
            if abs(dq) >= 1:
                orders.append({"statut": statut, "émis le": now.strftime("%d/%m/%Y %H:%M"),
                               "valable jusqu'à": (now + dt.timedelta(minutes=15)).strftime("%H:%M"),
                               "cours relevé à": qts.strftime("%d/%m %H:%M") if qts else "clôture veille",
                               "ordre": "ACHAT" if dq > 0 else "VENTE",
                               "nom plateforme": platform_names().get(t, t), "ticker": t, "quantité": int(abs(dq)),
                               "cours": p, "devise": "USD" if region(t) == "US" else "EUR",
                               "limite conseillée": round(p * (1.003 if dq > 0 else 0.997), 3),
                               "montant €": abs(dq) * pe, "poids cible": tgt.get(t, 0),
                               "événement": inst.at[t, "event"] if t in inst.index else ""})
        orders.sort(key=lambda o: o["ordre"] != "VENTE")
    # politique de risque : vol optimale pour MON capital actuel
    sg = np.linspace(0.02, 1.5, 40)
    e = evaluate(surf.draw, my_value, sg, float(np.clip(rho_now, -0.9, 0.9)) if invested else 0.4)
    sig_opt = float(sg[int(np.argmax(e["p1"]))])
    # plan de sortie : capital à partir duquel la vol optimale s'effondre (=> vendre, passer en cash)
    vg = np.arange(100_000, 140_001, 1000, dtype=float)
    V, SG = np.meshgrid(vg, sg, indexing="ij")
    ev = evaluate(surf.draw, V.ravel(), SG.ravel(), 0.45)["p1"].reshape(V.shape)
    sig_opt_v = sg[ev.argmax(1)]
    lim = np.where(sig_opt_v <= 0.3)[0]
    exit_capital = float(vg[lim[0]]) if len(lim) else np.nan
    gain = float(best["P1"] - p1_now[0]) if best is not None else 0.0
    act = bool(best is not None and orders and gain >= max(P.get("alert_gain_p1", 0.01), 0.2 * p1_now[0]))
    ready = bool(orders) and all(o["statut"] == "OK" for o in orders)
    return {"tau": tau, "my_value": my_value, "holdings": h, "fx": fx, "sig_now": sig_now, "rho_now": rho_now,
            "p1_now": float(p1_now[0]), "p3_now": float(p3_now[0]), "res": res, "best": best,
            "orders": orders if act else [], "orders_all": orders, "act": act, "ready": ready, "gain": gain,
            "sig_opt": sig_opt, "locked": locked, "inst_ok": inst_ok, "exit_capital": exit_capital,
            "stale_quotes": [t for t, st in zip(h["ticker"], h["stale"]) if st],
            "cash_ideas": cash_ideas(S, inst_ok, corr3, list(h["ticker"]))}


def quick_run(S=None):
    """Exécution complète hors Streamlit (agent, tests)."""
    S = S or load_state()
    tau = sessions_left()
    inst, corr3 = build_inst(tau)
    watch = sorted({x["ticker"] for x in S["holdings"]} | set(LEV_ETF) | {"^FCHI", "EURUSD=X"})
    q = live_quotes(watch)
    _, my_value, *_ = valuation(S, inst, q)
    fm, surf = build_surface(S, tau, round(my_value, -2))
    return decide(S, inst, corr3, surf, q), fm, surf, inst, corr3, q


if __name__ == "__main__":
    import time
    t0 = time.time()
    d, fm, *_ = quick_run()
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print(f"{time.time() - t0:.1f}s  capital {d['my_value']:.0f}  P1 actuel {d['p1_now']:.1%}  vol opt {d['sig_opt']:.0%}")
    print(d["res"].drop(columns=["lignes", "poids"]).head(10).round(3).to_string())
    print(pd.DataFrame(d["orders_all"]).to_string())
