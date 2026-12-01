"""Tableau de bord du jeu boursier — lancer avec :  .venv\\Scripts\\streamlit run app.py
Aucun ordre n'est jamais envoyé : le système calcule, l'utilisateur exécute à la main.
Les décisions viennent d'engine.py (les mêmes que celles notifiées par agent.py).
"""
import datetime as dt
import json
import pathlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

import alerts
import intel
import ranking
import research
import risk
from advisor import GAME_END, load_catalysts, sessions_left, single_benchmarks
from data import bourso_intraday, live_quotes
from engine import (build_inst, build_surface, decide, load_state, load_trades, platform_names, rebuild_from_trades,
                    record_trade, save_state, valuation)
from tournament import evaluate
from universe import LEV_ETF, bourso_symbol

ROOT = pathlib.Path(__file__).parent

st.set_page_config(page_title="Jeu Boursier Agent", layout="wide", page_icon=str(ROOT / "icon_256.png"))
S = load_state()
P = S["params"]

# ---------------------------------------------------------------- barre latérale (entrées)
with st.sidebar:
    st.header("État du jeu")
    snap0 = S["snapshots"][-1]
    st.caption(f"Dernière capture du classement : {snap0['ts']}")
    def _save_capture():
        """Enregistre la capture collée ; appelé avant le rerun, ce qui permet de vider le champ ensuite."""
        ss = st.session_state
        c = ranking.parse_capture(ss.get("cap_txt", ""))
        if not c.rows:
            return
        rk, cp = int(ss["cap_rank"]) or None, float(ss["cap_capital"]) or None
        n = int(ss["cap_n"]) or int(snap0["n_players"])
        S["snapshots"].append(ranking.build_snapshot(ss["cap_ts"], c, rk, cp, n, c.my_perf))
        if cp and rk:   # le relevé du site (rapprochement) suit l'en-tête de la page Classements ; liquidités/positions gardées
            sc = S.get("site_check") or {"cash": 0.0, "positions": []}
            S["site_check"] = {**sc, "ts": ss["cap_ts"], "capital": cp, "rang": rk, "n_joueurs": n}
        save_state(S)
        ss["cap_txt"] = ""
        ss["cap_flash"] = f"Capture enregistrée : {len(c.rows)} lignes, rang {rk}/{n}."

    with st.expander("➕ Nouvelle capture du classement"):
        st.caption("Copie tout le contenu de la page « Classements » du site (en-tête + tableau, une ou plusieurs pages) "
                   "et colle-le ici. Ancien format « rang;capital » (une ligne par point) aussi accepté.")
        if st.session_state.get("cap_flash"):
            st.success(st.session_state.pop("cap_flash"))
        st.session_state.setdefault("cap_ts", dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
        st.text_input("Horodatage", key="cap_ts")
        txt = st.text_area("Texte copié depuis la page Classements", height=180, key="cap_txt")
        cap = ranking.parse_capture(txt)
        if txt.strip():
            if cap.rows:
                pod = cap.podium()
                st.markdown(f"**Aperçu** ({'format du site' if cap.mode == 'site' else 'ancien format rang;capital'}) · "
                            f"{cap.n_lines_read} ligne(s) lue(s), {len(cap.rows)} rang(s) distincts")
                for lab, r in zip(("1er", "2e", "3e"), pod):
                    st.write(f"{lab} : " + (f"{r['capital']:,.2f} € {('— ' + r['pseudo']) if r['pseudo'] else ''}"
                                            .replace(",", " ") if r else "—"))
                st.write(f"Moi : rang {cap.my_rank or '?'} / {cap.total_players or '?'} · capital "
                         + (f"{cap.my_capital:,.2f} €".replace(",", " ") if cap.my_capital else "?")
                         + (f" · perf. {cap.my_perf:+.2f} %" if cap.my_perf is not None else ""))
            else:
                st.error("Aucune ligne de classement reconnue.")
            for w in cap.warnings:
                st.warning(w)
        # champs manuels, pré-remplis avec ce qui a été détecté (clé liée à la détection pour se remettre à jour)
        _sig = f"{cap.my_rank}_{cap.my_capital}_{cap.total_players}"
        if st.session_state.get("cap_sig") != _sig:
            st.session_state.update(cap_sig=_sig, cap_rank=int(cap.my_rank or 0), cap_capital=float(cap.my_capital or 0.0),
                                    cap_n=int(cap.total_players or 0))
        st.number_input("Mon rang (0 = inconnu)", 0, 100000, key="cap_rank")
        st.number_input("Mon capital (€, 0 = inconnu)", 0.0, 1e8, step=10.0, key="cap_capital")
        st.number_input("Nombre total de joueurs classés (0 = garder la dernière valeur)", 0, 100000, key="cap_n")
        st.button("Enregistrer la capture", on_click=_save_capture, disabled=not cap.rows)
    sc0 = S.get("site_check") or {"ts": "", "capital": 0.0, "cash": 0.0, "rang": 0, "n_joueurs": 0, "positions": []}
    with st.expander("🔗 Rapprochement avec le site du jeu"):
        st.caption("Recopie ce que le SITE affiche (l'agent n'y accède jamais) : l'agent explique alors chaque écart "
                   "de capital (ordre non exécuté, quantités, décalage de cours) et alerte en cas de désynchronisation.")
        sc_ts = st.text_input("Horodatage du relevé", sc0["ts"] or dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
        sc_cap = st.number_input("Portefeuille affiché par le site (€)", 0.0, 1e7, float(sc0["capital"]), 10.0)
        sc_cash = st.number_input("Liquidités affichées par le site (€)", 0.0, 1e7, float(sc0["cash"]), 10.0)
        sc_rank = st.number_input("Mon classement sur le site", 0, 100000, int(sc0.get("rang") or 0))
        sc_txt = st.text_area("ticker;quantité;prix de revient;cours (une ligne par position)",
                              "\n".join(f"{p['ticker']};{p['qty']:g};{p['pru']};{p['cours']}" for p in sc0["positions"]))
        if st.button("Enregistrer le relevé du site"):
            S["site_check"] = {"ts": sc_ts, "capital": sc_cap, "cash": sc_cash, "rang": int(sc_rank),
                               "n_joueurs": sc0.get("n_joueurs", 0),
                               "positions": [{"ticker": a[0].strip().upper(), "qty": float(a[1]), "pru": float(a[2]),
                                              "cours": float(a[3])}
                                             for a in (l.split(";") for l in sc_txt.strip().splitlines())
                                             if len(a) >= 4]}
            save_state(S)
            st.rerun()
    with st.expander("📋 Coller la liste des valeurs de la plateforme"):
        from platform_list import ingest, whitelist
        st.caption(f"Univers connu : {len(whitelist())} valeurs. Colle une ou plusieurs pages (toutes lettres) "
                   "telles quelles ; les doublons sont ignorés.")
        paste = st.text_area("Collage", height=150, key="paste_list")
        if st.button("Analyser la liste") and paste.strip():
            with st.spinner("Correspondance des noms (recherche + validation par le prix)…"):
                m, miss = ingest(paste, fx_eurusd=None)
            st.success(f"{len(m) - len(miss)} valeurs reconnues sur {len(m)}.")
            if miss:
                st.warning("Non reconnues (à corriger dans platform_map.csv si importantes) : " + ", ".join(miss))
            st.cache_data.clear()
        P["platform_only"] = st.checkbox("Ne proposer que des valeurs de la liste", P.get("platform_only", True))
    st.subheader("Paramètres plateforme")
    P["fee_rate"] = st.number_input("Frais par ordre (% du montant)", 0.0, 2.0, P["fee_rate"] * 100, 0.05) / 100
    P["min_hold_min"] = st.number_input("Délai minimal entre achat et vente (minutes)", 0, 10000,
                                        int(P["min_hold_min"]), 5)
    P["etf_capped"] = st.checkbox("Les ETF à levier comptent dans la limite 25 %", P["etf_capped"])
    P["regions"] = st.multiselect("Marchés éligibles", ["Paris", "US", "Europe", "ETF levier"], P["regions"])
    P["exclude"] = st.text_area("Tickers absents de la plateforme (séparés par des espaces)", P["exclude"])
    st.subheader("Hypothèses sur le peloton")
    P["rho_field"] = st.slider("Corrélation des joueurs au marché", 0.0, 0.95, P["rho_field"], 0.05)
    P["leader_mult"] = st.slider("Risque futur du top 3 (1 = inchangé, 0.3 = ils sécurisent)", 0.1, 2.0,
                                 P["leader_mult"], 0.1)
    P["gamble_frac"] = st.slider("Part des poursuivants qui passent 'tout levier'", 0.0, 0.5, P["gamble_frac"], 0.01)
    st.subheader("Alertes")
    P["alert_gain_p1"] = st.number_input("Seuil d'alerte : gain de P(1er) (points de %)", 0.1, 10.0,
                                         P["alert_gain_p1"] * 100, 0.1) / 100
    st.caption("Alertes de PERTE (en plus du gain de P(1er)) :")
    P["alert_day_loss_pct"] = st.number_input("Perte du jour du portefeuille (% du capital)", 0.2, 20.0,
                                              float(P["alert_day_loss_pct"]), 0.1)
    P["alert_pos_sigma"] = st.number_input("Perte d'une position (nombre de σ)", 0.5, 6.0, float(P["alert_pos_sigma"]), 0.1)
    P["alert_pos_pct"] = st.number_input("... ou perte d'une position (%)", 0.5, 30.0, float(P["alert_pos_pct"]), 0.5)
    P["alert_cluster_pct"] = st.number_input("Mouvement groupé semis/stockage (% pondéré, baisse)", 0.5, 20.0,
                                             float(P["alert_cluster_pct"]), 0.5)
    P["alert_desync_eur"] = st.number_input("Écart agent/site non expliqué (€)", 10.0, 10000.0,
                                            float(P["alert_desync_eur"]), 50.0)
    P["alert_site_stale_h"] = st.number_input("Rappel si relevé du site plus vieux que (h)", 1.0, 48.0,
                                              float(P["alert_site_stale_h"]), 1.0)
    P["ntfy_topic"] = st.text_input("Sujet ntfy.sh (notifications téléphone, vide = désactivé)", P["ntfy_topic"])
    if P["ntfy_topic"] and st.button("📱 Envoyer une notification de test au téléphone"):
        import requests
        try:
            requests.post(f"https://ntfy.sh/{P['ntfy_topic']}", timeout=10,
                          data=f"Test du {dt.datetime.now():%d/%m %H:%M:%S} : les alertes arriveront ici.".encode("utf-8"),
                          headers={"Title": "Jeu Boursier Agent".encode("utf-8")})
            st.success("Envoyée : elle doit apparaître sur le téléphone dans quelques secondes.")
        except Exception as ex:
            st.error(f"Échec : {ex}")
    P["refresh_s"] = st.select_slider("Rafraîchissement (s, 0 = manuel)", [15, 30, 60, 120, 300, 0], P["refresh_s"])
    if st.button("💾 Sauver les paramètres"):
        save_state(S)
        st.cache_resource.clear()
        st.rerun()

if P["refresh_s"]:
    st_autorefresh(interval=P["refresh_s"] * 1000, key="ar")

# ---------------------------------------------------------------- calculs (mis en cache)
now = dt.datetime.now()
tau = sessions_left(now)
snap = S["snapshots"][-1]


@st.cache_data(ttl=900, show_spinner="Statistiques des instruments…")
def _inst(tau_r, intel_ts):
    return build_inst(tau_r)


@st.cache_resource(ttl=1800, show_spinner="Monte-Carlo du classement…")
def _surface(snap_json, params_json, tau_r, my_value_r):
    s = json.loads(snap_json)
    return build_surface({"snapshots": [s], "params": json.loads(params_json)}, tau_r, my_value_r)


@st.cache_data(ttl=20, show_spinner=False)
def _live(tickers):
    return live_quotes(list(tickers))


it = intel.load()
inst, corr3 = _inst(round(tau, 1), it.get("ts"))
watch = sorted({x["ticker"] for x in S["holdings"]} | set(LEV_ETF) | {"^FCHI", "EURUSD=X"})
q = _live(tuple(watch))
_, my_value0, *_ = valuation(S, inst, q)
fm, surf = _surface(json.dumps(snap), json.dumps({k: P[k] for k in ("rho_field", "leader_mult", "gamble_frac")}),
                    round(tau, 1), round(my_value0, -3))
d = decide(S, inst, corr3, surf, q)
my_value, fx = d["my_value"], d["fx"]
inst_ok = d["inst_ok"]


@st.cache_data(ttl=120, show_spinner="Contexte de marché (cours, secteur, β)…")
def _mkt(holdings_json, names_json):
    return research.market_context({"holdings": json.loads(holdings_json)}, None, json.loads(names_json))


@st.cache_data(ttl=600, show_spinner="Titres récents…")
def _heads(names):
    return research.headlines(list(names))


# analyse de fond (comparaison des options) : recalculée si le capital (±500 €) ou la position change, ou toutes les 10 min
_dk = (round(my_value, -3), tuple((h["ticker"], h["qty"]) for h in S["holdings"]), now.strftime("%H%M")[:-1], round(tau, 1))
if st.session_state.get("dec_key") != _dk:
    with st.spinner("Comparaison chiffrée des options (Monte-Carlo du classement)…"):
        st.session_state["dec"] = risk.decision_table(S, d, inst, corr3, surf, extra=risk.engine_options(S, d, corr3, surf))
        _w = {t: float(v) / my_value for t, v in zip(d["holdings"]["ticker"], d["holdings"]["valeur €"]) if v == v}
        _mc0 = _mkt(json.dumps(S["holdings"]), json.dumps(platform_names()))
        _pnl = research.day_pnl(S, _mc0["positions"], now)
        st.session_state["rk"] = risk.portfolio_risk(_w, my_value, tau, pnl_day=_pnl)
        st.session_state["pnl_day"] = _pnl
        st.session_state["dec_key"] = _dk
dec, rk, pnl_day = st.session_state["dec"], st.session_state["rk"], st.session_state["pnl_day"]
verdict = research.verdict(dec)
rc = alerts.reconcile(S, q, my_value, now)

# ---------------------------------------------------------------- en-tête
fmt = lambda x: f"{x:,.0f} €".replace(",", " ")
leader, third = snap["values"][0], snap["values"][min(2, len(snap["values"]) - 1)]
c = st.columns(7)
c[0].metric("Mon capital", fmt(my_value), f"{my_value / 1e5 - 1:+.2%}")
c[1].metric("Écart au 1er", fmt(leader - my_value), f"{leader / my_value - 1:+.2%} à faire", delta_color="off")
c[2].metric("Écart au 3e", fmt(third - my_value), f"{third / my_value - 1:+.2%}", delta_color="off")
c[3].metric("Séances restantes", f"{tau:.2f}", f"fin {GAME_END:%d/%m %H:%M}", delta_color="off")
c[4].metric("Vol. portefeuille / optimale", f"{d['sig_now']:.0%} / {d['sig_opt']:.0%}",
            f"ρ peloton {d['rho_now']:+.2f}", delta_color="off")
c[5].metric("P(1er) actuelle", f"{d['p1_now']:.1%}")
c[6].metric("P(top 3) actuelle", f"{d['p3_now']:.1%}")

# --- Podium & moi : dernière capture du site, évolution depuis la précédente
_pod, _me, (_rk, _np), _prev = ranking.podium_table(S["snapshots"], my_now=my_value)
with st.container(border=True):
    st.markdown(f"**🏆 Podium & moi** · capture du {snap['ts']}"
                + (f" (précédente : {_prev['ts']})" if _prev else ""))
    pc = st.columns(5)
    for col, r in zip(pc[:3], _pod):
        col.metric(f"{r['place']}" + (f" · {r['pseudo']}" if r["pseudo"] else ""), fmt(r["capital"]),
                   None if r["Δ capital"] is None else f"{r['Δ capital']:+,.0f} € vs capture préc.".replace(",", " "),
                   delta_color="off")
    pc[3].metric("Mon capital" + ("" if snap.get("my_capital") else " (live)"), fmt(_me) if _me else "n/d",
                 None if not (_prev and _prev.get("my_capital") and _me)
                 else f"{_me - _prev['my_capital']:+,.0f} € vs capture préc.".replace(",", " "), delta_color="off")
    pc[4].metric("Mon rang", f"{_rk} / {_np}" if _rk else f"n/d / {_np}",
                 None if not (_prev and _prev.get("my_rank") and _rk) else f"{_prev['my_rank'] - _rk:+d} place(s)",
                 delta_color="normal")
    if _pod and _me:
        st.dataframe(pd.DataFrame([{"": r["place"], "écart à rattraper (€)": r["écart €"], "écart (%)": r["écart %"],
                                    "évolution de l'écart (€)": r["Δ écart €"]} for r in _pod]).style.format(
            {"écart à rattraper (€)": "{:,.0f}", "écart (%)": "{:+.2%}", "évolution de l'écart (€)": "{:+,.0f}"},
            na_rep="—"), hide_index=True, width="stretch")
        st.caption("Écart = capital du joueur − mon capital (positif : il est devant). Évolution de l'écart : variation depuis la "
                   "capture précédente (négatif : je me rapproche). « — » : la capture précédente n'avait pas mon capital.")
stt = ROOT / "cache" / "agent_status.json"
if stt.exists():
    a = json.loads(stt.read_text(encoding="utf-8"))
    age = (now - dt.datetime.fromisoformat(a["ts"])).total_seconds() / 60
    st.caption(("🟢" if age < 6 else "🔴") + f" Agent : dernier cycle il y a {age:.0f} min · "
               f"renseignements {it.get('ts', '—')} · vol implicite {it.get('iv_ts', '—')}")
else:
    st.caption("🔴 Agent non lancé (start_agent.bat) — le tableau de bord fonctionne quand même.")

# --- garde-fous de DONNÉES : jamais de repli silencieux
_snap_age = (now - pd.Timestamp(snap["ts"]).to_pydatetime()).total_seconds() / 3600
if d["stale_quotes"]:
    st.error(f"⚠️ Pas de cours live pour {', '.join(d['stale_quotes'])} : valorisation sur la clôture de la veille. "
             "Capital, P(1er) et décision sont FAUX tant que ce n'est pas corrigé.")
if _snap_age > 8:
    st.warning(f"⚠️ Classement saisi il y a {_snap_age:.0f} h ({snap['ts']}) : 1er = {fmt(leader)}, 3e = {fmt(third)} "
               "sont périmés. L'écart au 1er, P(1er), P(top 3) et le rang espéré en dépendent : refais une capture "
               "(barre latérale).")
if rc:
    _ok = not rc["qty_rows"] and abs(rc["residual"]) <= P["alert_desync_eur"]
    with st.expander(("✅ " if _ok else "🚨 ") + f"Rapprochement avec le site ({rc['site']['ts']}, il y a {rc['age_h']:.1f} h) : "
                     f"agent {fmt(my_value)} vs site {fmt(rc['site']['capital'])} ({rc['gap']:+,.0f} €)".replace(",", " "),
                     expanded=not _ok):
        st.write(alerts.explain_gap(rc))
        st.caption("Les cours US du site sont différés (~15 min) alors que l'agent utilise le dernier cours disponible : "
                   "l'écart « décalage de cours » est normal. Un écart de quantités ou un résidu ne l'est pas.")
else:
    st.info("Aucun relevé du site saisi : impossible de vérifier la synchronisation (barre latérale → Rapprochement).")

tab_live, *tabs = st.tabs(["📊 Analyse en direct", "🎯 Décision", "💼 Portefeuille", "📡 Marché & scanner", "🏁 Classement & risque",
                "📰 Renseignements", "🧪 Backtests", "📒 Journal", "✅ À vérifier"])

# ---------------------------------------------------------------- Analyse en direct
with tab_live:
    import market

    mf = ROOT / "cache" / "market.md"
    age = (now - dt.datetime.fromtimestamp(mf.stat().st_mtime)).total_seconds() / 60 if mf.exists() else 1e9
    if st.button("🔄 Actualiser l'analyse maintenant") or age > 12:
        with st.spinner("Analyse du marché…"):
            market.snapshot(S, inst, d, platform_names())
        age = 0
    st.caption(f"Analyse mise à jour il y a {age:.0f} min (automatiquement toutes les 10 min par l'agent). "
               "Elle explique ce qui se passe ; elle ne pousse pas à trader : la décision reste celle de l'onglet 🎯.")
    st.markdown(mf.read_text(encoding="utf-8") if mf.exists() else "Pas encore d'analyse.")

    st.markdown("---\n### 🔬 Analyse de fond : pourquoi ça bouge ?")
    mc = _mkt(json.dumps(S["holdings"]), json.dumps(platform_names()))
    st.markdown("**Contexte de marché** (Yahoo, jour · 5 j · 20 j)")
    st.dataframe(pd.DataFrame([{"indicateur": k, "dernier": v["last"], "jour": v["ret"], "5 j": v["ret5"], "20 j": v["ret20"]}
                               for k, v in mc["ctx"].items()]).style.format(
        {"dernier": "{:,.2f}", "jour": "{:+.1%}", "5 j": "{:+.1%}", "20 j": "{:+.1%}"}, na_rep="n/d"),
        hide_index=True, width="stretch")
    st.markdown("**Mouvement du jour : sectoriel ou spécifique ?**  r = β·r_SOX + ε ; |z_ε| < 1 : le secteur explique l'essentiel")
    st.dataframe(pd.DataFrame(mc["positions"])[["nom", "last", "ret", "beta", "expl_sox", "resid", "z_resid", "z_total", "ret5",
                                                "ret20"]].rename(columns={
        "last": "cours", "ret": "jour", "expl_sox": "expliqué par SOX", "resid": "résidu ε", "z_resid": "z résiduel",
        "z_total": "z total", "ret5": "5 j", "ret20": "20 j"}).style.format(
        {"cours": "{:,.2f}", "jour": "{:+.1%}", "beta": "{:.2f}", "expliqué par SOX": "{:+.1%}", "résidu ε": "{:+.1%}",
         "z résiduel": "{:+.1f}", "z total": "{:+.1f}", "5 j": "{:+.1%}", "20 j": "{:+.1%}"}, na_rep="n/d"),
        hide_index=True, width="stretch")
    st.markdown("\n".join(f"- {research.explain(p, mc['groups'], mc['ret'].get('^SOX'))}" for p in mc["positions"]))
    st.markdown("**Groupes** (médiane du jour) : " + " · ".join(
        f"{g} {v['ret']:+.1%} ({', '.join(f'{t} {r:+.1%}' for t, r in v['titres'].items())})" for g, v in mc["groups"].items()))
    st.markdown("**Titres récents** (Google News, datés ; l'agent ne déduit PAS la cause : lis-les)")
    hd = _heads(tuple(platform_names().get(h["ticker"], h["ticker"]) for h in S["holdings"]))
    for k, v in hd.items():
        if v["items"]:
            st.markdown(f"*{'secteur' if k == '_secteur' else k}*" + (f" — thèmes comptés dans les titres : {v['themes']}"
                                                                  if v["themes"] else ""))
            for i in v["items"][:5]:
                st.markdown(f"  - [{i['titre']}]({i['lien']}) — {i.get('source', '')}"
                            + (f" · il y a {i['age_h']:.0f} h" if i.get("age_h") is not None else ""))
    st.markdown("**Calendrier des catalyseurs jusqu'au 16/10** (statut tel que saisi dans `catalysts.csv`, source indiquée)")
    st.dataframe(pd.DataFrame(research.calendar(it, [h["ticker"] for h in S["holdings"]], now)), hide_index=True, width="stretch")
    if mc["tickers_ko"]:
        st.warning("Cours indisponibles pour : " + ", ".join(mc["tickers_ko"]) + " (non établi, rien n'est estimé).")

# ---------------------------------------------------------------- Décision
with tabs[0]:
    res, best = d["res"], d["best"]
    # ---- 1. LA réponse : on fait quelque chose, oui ou non ? (jamais un « CONSERVER » sans comparaison chiffrée)
    (st.success if verdict["oui"] else st.info)(f"## Est-ce qu'on fait quelque chose ?  \n**{verdict['titre']}**")
    st.caption("Recommandation seulement : aucun ordre n'est passé, c'est toi qui décides. Valeurs calculées à "
               f"{now:%H:%M:%S} sur {fmt(len(surf.draw['best']))[:-2]} tirages du classement final (mêmes tirages pour toutes les "
               "options, donc comparaisons nettes).")
    tb = dec["table"].copy()
    tb["Δ P(1er) vs conserver"] = tb["P(1er)"] - float(dec["base"]["P(1er)"])
    show = tb[["option", "investi", "sig", "cost", "P(1er)", "Δ P(1er) vs conserver", "P(top 3)", "rang espéré", "rang médian",
               "P(ruine)", "capital p5", "capital médian", "capital p95"]].rename(columns={"sig": "vol", "cost": "frais"})
    st.dataframe(show.style.format({"investi": "{:.0%}", "vol": "{:.0%}", "frais": "{:.2%}", "P(1er)": "{:.2%}",
                                    "Δ P(1er) vs conserver": "{:+.2%}", "P(top 3)": "{:.2%}", "rang espéré": "{:.0f}",
                                    "rang médian": "{:.0f}", "P(ruine)": "{:.1%}", "capital p5": "{:,.0f}",
                                    "capital médian": "{:,.0f}", "capital p95": "{:,.0f}"})
                 .highlight_max(subset=["P(1er)"], color="#1f6f43"), hide_index=True, width="stretch")
    st.caption("P(ruine) = P(capital final < 90 000 €), soit −10 % du capital initial. Le rang espéré vient d'un peloton calé "
               "sur la DERNIÈRE capture du classement : s'il est incohérent avec ton rang réel sur le site "
               f"({(S.get('site_check') or {}).get('rang', 'n/d')}), c'est que la capture est périmée (voir bandeau).")
    lead_now = snap["values"][0]
    cu = risk.catchup(my_value, lead_now, float(dec["base"]["sig"]), tau)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Raisonnement propre à un tournoi**")
        st.markdown(f"- Seul le **rang** compte, pas le rendement moyen : l'espérance est supposée nulle (aucun signal validé), "
                    f"donc tout se joue sur la **variance** et le **payoff convexe** (1er ≫ 2e ≫ …).\n"
                    f"- Rattrapage : il faut **{lead_now / my_value - 1:+.1%}** en {tau:.1f} séances. Avec ma vol actuelle "
                    f"{dec['base']['sig']:.0%} : σ_τ = σ√(τ/252) = {cu['sig_tau']:.1%}, z = ln(L/V)/σ_τ = {cu['z']:.2f}, "
                    f"P(atteindre le leader **figé**) ≈ 1−Φ(z) = **{cu['p_atteindre']:.0%}**. C'est une borne haute : "
                    f"le leader bouge aussi, d'où P(1er) réelle = {dec['base']['P(1er)']:.2%}.\n"
                    f"- Stratégie actuelle : {dec['base']['investi']:.0%} investi, vol {dec['base']['sig']:.0%}, "
                    f"{rk.get('w_cluster', 0):.0%} du capital dans une seule grappe corrélée. "
                    + " ".join(verdict["coherence"]))
    with c2:
        st.markdown("**Ce qui ferait changer la décision**")
        fl = dec["flips"]
        if fl:
            st.markdown("- **Capital** : le classement des options change " + "; ".join(
                f"vers **{b}** à {fmt(v)}" for v, a, b in fl))
        else:
            st.markdown("- **Capital** : entre 88 000 € et 106 000 € l'option la mieux classée ne change pas "
                        "(les poids restent ceux d'aujourd'hui).")
        shock = rk.get("w_cluster", 0) * my_value * 0.05
        st.markdown(f"- **Choc de grappe** : −5 % sur la grappe coûte ≈ {fmt(shock)} (capital ≈ {fmt(my_value - shock)}) ; "
                    "l'agent recalcule alors la table et alerte.")
        cal = [r for r in research.calendar(it, [h["ticker"] for h in S["holdings"]], now)
               if r["ticker"] != "MACRO" or "CPI" in r["evenement"] or "FOMC" in r["evenement"] or "TSMC" in r["evenement"]]
        st.markdown("- **Événements** (statut tel que saisi, à re-vérifier avant d'agir) :  \n" + "  \n".join(
            f"  · {r['date']} {r['heure']} — {r['ticker']} {r['evenement']} *[{r['statut']}]*" for r in cal[:8]))
    with st.expander("🧮 Formules et hypothèses"):
        st.markdown(r"""
**Peloton** (`tournament.py`) : $r_i = m + s_i\sqrt{T_p} z_i$, $\log s_i\sim\mathcal N(\mu,\delta^2)$, calé sur la dernière capture ;
futur $x_i = s_i'\sqrt{\tau}(\rho M+\sqrt{1-\rho^2}\varepsilon_i)$, Student-t(5). **Moi** : $W_u = V(1-c)\,(1 + \sigma_u\sqrt{\tau/252}\,(\rho_u M + \sqrt{1-\rho_u^2}\,\varepsilon_u) - \text{drag})$, avec $c$ = frais $\times\sum|\Delta w|$.

$$P(1^{er}) = \Pr\big(W_u > \max_i W_i\big),\quad P(\text{top 3}) = \Pr(W_u > W_{(3)}),\quad \mathbb E[\text{rang}] = 1 + \mathbb E\big[\#\{i: W_i > W_u\}\big]$$

**Vol du portefeuille** : $\sigma_p^2 = w^\top\Sigma w$ avec $\Sigma$ issue des rendements à 3 jours (moteur) ; **risque réel** : voir ci-dessous
(corrélations 60 j réalisées, pas le curseur). **Hypothèses** : espérance de rendement nulle ; prix d'exécution = dernier cours ± frais 0,12 % ;
pas de slippage ; le peloton se comporte comme calibré (curseurs de la barre latérale). **Seuil d'action** : gain de P(1er) ≥ max(0,3 pt ; 10 % relatif).
""")
    st.markdown("**Risque réel du portefeuille** (rendements quotidiens réels, corrélations 60 j mesurées)")
    if rk.get("ok"):
        r1, r2, r3_, r4 = st.columns(4)
        r1.metric("Vol annualisée (réelle)", f"{rk['sig_ann']:.0%}", f"moteur {d['sig_now']:.0%}", delta_color="off")
        r2.metric(f"VaR 95 % ({rk['n_days']} séances)", fmt(rk["var95"]), f"VaR 99 % {fmt(rk['var99'])}", delta_color="off")
        r3_.metric("Pire cas bootstrap p1 / stress ρ=1", fmt(rk["boot_p1"]), fmt(rk["stress_rho1"]), delta_color="off")
        r4.metric("Grappe semis/stockage", f"{rk['w_cluster']:.0%} du capital", f"{rk['contrib_cluster']:.0%} du risque",
                  delta_color="off")
        st.caption(f"Corrélation moyenne entre lignes : 60 j {rk['corr60_moy']:.2f} · 250 j {rk['corr250_moy']:.2f} (le curseur « "
                   f"corrélation des joueurs » = {P['rho_field']:.2f} concerne le peloton, pas mon portefeuille). "
                   f"Journée : {fmt(pnl_day)} = {rk['z_day']:+.1f} σ du **portefeuille** (probabilité de faire pire ≈ {rk['p_day']:.0%}) ; "
                   "chaque ligne seule paraît « normale » mais elles bougent ensemble.")
        cc = pd.DataFrame({"poids": rk["w"], "vol ann. (EWMA)": rk["vol_ann_ligne"], "part du risque": rk["contrib"]})
        st.dataframe(cc.style.format({"poids": "{:.1%}", "vol ann. (EWMA)": "{:.0%}", "part du risque": "{:.0%}"}),
                     width="stretch")
        st.dataframe(rk["corr60"].style.format("{:+.2f}"), width="stretch")
    if rk.get("missing"):
        st.warning("Historique indisponible pour : " + ", ".join(rk["missing"]))
    st.divider()
    if best is not None:
        if d["orders_all"]:
            if d["ready"]:
                st.error(f"🟢 **ORDRES EXÉCUTABLES** — calculés le {now:%d/%m/%Y à %H:%M:%S}, valables jusqu'à "
                         f"{now + dt.timedelta(minutes=15):%H:%M}. Passé ce délai : recharger la page.")
            else:
                st.warning(f"⏸️ **NE RIEN EXÉCUTER** ({now:%d/%m/%Y %H:%M:%S}) : au moins un cours n'est pas frais "
                           "(voir colonne « statut »). Ordres donnés à titre de préparation.")
        if d["act"]:
            _nm = platform_names()
            _lisible = " + ".join(f"{int(w * 100)} % {_nm.get(t, t)}" for t, w in zip(best["lignes"], best["poids"]))
            st.success(f"**DÉCISION : passer à {_lisible}** — P(1er) {d['p1_now']:.1%} → **{best['P1']:.1%}** "
                       f"(top 3 : {best['P3']:.1%}) · vol effective {best['sig_eff']:.0%} · ρ peloton {best['rho_peloton']:+.2f}")
        else:
            st.info(f"Moteur de réallocation (4 lignes de 25 %) : aucune cible ne dépasse le seuil d'action "
                    f"(meilleure : {best['portefeuille']}, {d['gain']:+.1%} de P(1er)). Ce n'est PAS la conclusion globale : "
                    "elle est en tête de l'onglet, avec la comparaison chiffrée des options.")
        if d["exit_capital"] == d["exit_capital"]:
            st.markdown(f"**📤 Plan de sortie (classement actuel)** : si ton capital atteint **{d['exit_capital']:,.0f} €**, "
                        "la stratégie optimale devient *tout vendre et rester en cash* (l'agent enverra « VENDRE »). "
                        "**Pas de stop-loss** : si ça baisse, garder le risque maximal. Seuil recalculé à chaque capture "
                        "du classement (il monte si le leader monte).".replace(",", " "))
        if d["locked"]:
            st.warning(f"Lignes encore bloquées par le délai de détention : {', '.join(d['locked'])}")
        if d["cash_ideas"]:
            st.markdown(f"### 🎲 Liquidités restantes : {S['cash']:,.0f} € — idées très risquées (hors de tes lignes actuelles)"
                        .replace(",", " "))
            st.caption("Valeurs de la plateforme les plus volatiles, non détenues et peu corrélées à ton portefeuille "
                       "(semis/stockage). C'est un ticket de loterie : ~1 % du capital, il ne change P(1er) que marginalement.")
            st.dataframe(pd.DataFrame([{"valeur": i["nom plateforme"], "code": i["ticker"], "cours": i["cours"],
                                        "devise": i["devise"], "vol annuelle": i["vol"], "corr. à mes lignes": i["corr_moi"],
                                        "perf 20 j": i["ret_20j"], "quantité": i["quantité"], "limite": i["limite conseillée"]}
                                       for i in d["cash_ideas"]]).style.format(
                {"vol annuelle": "{:.0%}", "corr. à mes lignes": "{:+.2f}", "perf 20 j": "{:+.1%}", "cours": "{:.2f}"}),
                hide_index=True, width="stretch")
        if d["orders_all"]:
            st.markdown("### Ordres à passer sur la plateforme (ventes d'abord)")
            st.caption("Cherche le **nom exact** dans l'onglet Cotations de la plateforme. Une fois l'ordre exécuté là-bas, "
                       "corrige si besoin la quantité et le prix réellement obtenus, puis clique **✅ J'ai exécuté** : "
                       "l'agent l'enregistre avec l'heure et en tient compte au cycle suivant.")
            for i, o in enumerate(d["orders_all"]):
                with st.container(border=True):
                    c1, c2, c3, c4 = st.columns([3.2, 1.3, 1.6, 1.6])
                    feu = "🟢" if o["statut"] == "OK" else "⏸️"
                    valid = o["valable jusqu'à"]
                    c1.markdown(f"{feu} **{o['ordre']} — {o['nom plateforme']}**  \n"
                                f"<small>code {o['ticker']} · cours {o['cours']:.2f} {o['devise']} relevé à "
                                f"{o['cours relevé à']} · émis {o['émis le']} · valable jusqu'à {valid}"
                                f"{' · ' + o['statut'] if o['statut'] != 'OK' else ''}"
                                f"{'<br>⏱️ Action US : la plateforme exécute l’ordre 15 min après (cotation différée) — valide ici une fois exécuté (onglet Ordres de la plateforme).' if o['devise'] == 'USD' else ''}"
                                f"</small>", unsafe_allow_html=True)
                    qx = c2.number_input("Quantité", 0, 10_000_000, int(o["quantité"]), key=f"q{i}_{o['ticker']}")
                    px_ = c3.number_input(f"Prix obtenu ({o['devise']})", 0.0, 1e7, float(o["limite conseillée"]),
                                          format="%.3f", key=f"p{i}_{o['ticker']}")
                    c4.write("")
                    if c4.button("✅ J'ai exécuté", key=f"ok{i}_{o['ticker']}", type="primary"):
                        record_trade(S, o["ordre"], o["ticker"], qx, px_, fx)
                        st.toast(f"Enregistré : {o['ordre']} {qx} {o['nom plateforme']} à {px_} "
                                 f"({dt.datetime.now():%d/%m %H:%M:%S})")
                        st.cache_data.clear()
                        st.rerun()
            st.caption("Quantités arrondies à l'unité inférieure avec 0,5 % de marge sous 25 %. Prix = limite conseillée "
                       f"(dernier cours ± 0,3 %). Actions US : la plateforme compte le cours en $ tel quel en « € » (pas de conversion).")
    st.markdown("**Meilleurs portefeuilles (tranches de 25 %, CASH possible)**, classés par P(1er)")
    st.dataframe(res.drop(columns=["lignes", "poids"]).style.format(
        {"sig_eff": "{:.0%}", "rho_peloton": "{:+.2f}", "cout": "{:.2%}", "P1": "{:.1%}", "P3": "{:.1%}"}),
        hide_index=True, width="stretch")
    st.markdown("**Références simples**")
    st.dataframe(single_benchmarks(inst_ok, surf, P["fee_rate"]).style.format(
        {"sig_eff": "{:.0%}", "rho_peloton": "{:+.2f}", "cout": "{:.2%}", "P1": "{:.1%}", "P3": "{:.1%}"}),
        hide_index=True, width="stretch")
    with st.expander("Comment lire / hypothèses"):
        st.markdown(r"""
* **Espérance de rendement supposée nulle** : aucun signal directionnel n'a passé le backtest (onglet 🧪).
  Leviers : **variance**, **corrélation au peloton**, **réduction du risque une fois devant** (tranches CASH).
* `sig_eff` = vol annualisée équivalente sur l'horizon restant, sauts inclus : $\sigma_{eff}^2 = \sigma^2 + J^2 \cdot 252/\tau$.
  Pour les actions US, σ vient de la **vol implicite des options** (×0,9) quand elle est disponible.
* `rho_peloton` = corrélation au facteur commun F = ½ CAC 40 + ½ Nasdaq-100.
* `cout` = frais (paramètre) + décote de volatilité des ETF à levier $(L^2-L)\sigma^2\tau/2$.
* Une **DÉCISION** n'est émise que si le gain de P(1er) dépasse le seuil d'alerte (évite de payer des frais pour du bruit).
""")

# ---------------------------------------------------------------- Portefeuille
with tabs[1]:
    names = platform_names()
    h2 = d["holdings"].copy()
    st.subheader("Mes positions")
    k1, k2, k3 = st.columns(3)
    k1.metric("Liquidités", fmt(S["cash"]))
    k2.metric("Valeur des positions", fmt(float(h2["valeur €"].sum()) if len(h2) else 0.0))
    k3.metric("Capital total", fmt(my_value))
    if len(h2):
        h2.insert(0, "nom plateforme", [names.get(t, t) for t in h2["ticker"]])
        h2["poids"] = h2["valeur €"] / my_value
        h2["+/- value %"] = h2["cours"] / h2["pru"].replace(0, np.nan) - 1
        h2["alerte"] = np.where(h2["poids"] > 0.25, "⚠️ >25 %", "")
        st.dataframe(h2.rename(columns={"qty": "quantité", "pru": "prix de revient", "achat": "dernier achat"})
                     .style.format({"cours": "{:.3f}", "valeur €": "{:,.0f}", "poids": "{:.1%}",
                                    "+/- value %": "{:+.2%}", "prix de revient": "{:.3f}"}),
                     hide_index=True, width="stretch")
    st.caption("Positions et liquidités sont calculées à partir de l'historique des ordres ci-dessous "
               "(frais 0,12 % par ordre inclus dans le prix de revient, comme sur la plateforme).")

    st.subheader("Déclarer un ordre exécuté")
    with st.form("trade_form", clear_on_submit=True):
        f1, f2, f3, f4 = st.columns([1, 3, 1.3, 1.5])
        side = f1.selectbox("Sens", ["ACHAT", "VENTE"])
        opts = sorted(names, key=lambda t: names[t])
        tk = f2.selectbox("Valeur (nom plateforme)", opts, format_func=lambda t: f"{names[t]}  ({t})")
        qn = f3.number_input("Quantité", 0, 10_000_000, 0)
        pr = f4.number_input("Prix obtenu (devise de cotation)", 0.0, 1e7, 0.0, format="%.3f")
        if st.form_submit_button("✅ Enregistrer cet ordre") and qn > 0 and pr > 0:
            record_trade(S, side, tk, qn, pr, fx)
            st.cache_data.clear()
            st.rerun()

    st.subheader("✏️ Historique de mes ordres — modifiable")
    st.caption("Corrige directement une quantité, un prix ou une heure ; pour supprimer un ordre, coche sa ligne "
               "puis touche Suppr (ou l'icône poubelle). Clique ensuite sur « Enregistrer les corrections » : "
               "positions et liquidités sont recalculées.")
    tr = load_trades()
    ed = st.data_editor(tr, num_rows="dynamic", width="stretch", key="trades_ed",
                        column_config={
                            "ordre": st.column_config.SelectboxColumn("ordre", options=["ACHAT", "VENTE"]),
                            "ticker": st.column_config.SelectboxColumn("ticker", options=sorted(names)),
                            "devise": st.column_config.SelectboxColumn("devise", options=["EUR", "USD"]),
                            "nom": st.column_config.TextColumn("nom", disabled=True),
                            "montant €": st.column_config.NumberColumn("montant €", disabled=True, format="%.2f"),
                            "frais €": st.column_config.NumberColumn("frais €", disabled=True, format="%.2f"),
                            "eurusd": st.column_config.NumberColumn("EUR/USD", format="%.4f"),
                            "horodatage": st.column_config.TextColumn("horodatage (AAAA-MM-JJ HH:MM:SS)")})
    c1, c2 = st.columns([1, 3])
    if c1.button("💾 Enregistrer les corrections", type="primary"):
        ed = ed.copy()
        ed["horodatage"] = ed["horodatage"].fillna(now.strftime("%Y-%m-%d %H:%M:%S"))
        ed["eurusd"] = ed["eurusd"].fillna(fx)
        rebuild_from_trades(S, ed)
        st.cache_data.clear()
        st.rerun()
    ov = c2.number_input("Si le capital affiché par la plateforme diffère, saisis-le ici (0 = calcul automatique)",
                         0.0, 1e7, float(S["capital_override"] or 0.0), 100.0)
    if (ov or None) != S["capital_override"] and st.button("Utiliser ce capital"):
        S["capital_override"] = ov or None
        save_state(S)
        st.rerun()

# ---------------------------------------------------------------- Marché & scanner
with tabs[2]:
    st.dataframe(q, width="stretch")
    opts = [t for t in watch if bourso_symbol(t)] + \
           [t for t in inst_ok.sort_values("sig_eff", ascending=False).index[:60] if bourso_symbol(t)]
    sel = st.selectbox("Graphique intraday (Boursorama temps réel, Paris)", list(dict.fromkeys(opts)))
    if sel:
        idf = bourso_intraday(bourso_symbol(sel))
        if len(idf):
            fig = go.Figure(go.Candlestick(x=idf.index, open=idf.o, high=idf.h, low=idf.l, close=idf.c))
            fig.update_layout(height=360, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                              title=f"{sel} — 1 min")
            st.plotly_chart(fig, width="stretch")
    st.markdown("**Scanner : univers éligible trié par volatilité effective**")
    cols = ["region", "last", "sig", "sig_eff", "vol_src", "J_event", "rho_field", "ret_5j", "ret_20j", "turnover", "event"]
    st.dataframe(inst_ok[inst_ok["region"].isin(P["regions"] or ["Paris"])].sort_values("sig_eff", ascending=False)[cols]
                 .style.format({"last": "{:.2f}", "sig": "{:.0%}", "sig_eff": "{:.0%}", "J_event": "{:.1%}",
                                "rho_field": "{:+.2f}", "ret_5j": "{:+.1%}", "ret_20j": "{:+.1%}", "turnover": "{:,.0f}"}),
                 width="stretch", height=460)

# ---------------------------------------------------------------- Classement & risque
with tabs[3]:
    col1, col2 = st.columns(2)
    sg = np.linspace(0.02, 1.5, 40)
    with col1:
        st.markdown("**Courbe de risque : P(1er) selon la vol de mon portefeuille**")
        fig = go.Figure()
        for rho in (-0.5, 0.0, 0.4, 0.8):
            p1, _ = surf(sg, np.full_like(sg, rho), np.zeros_like(sg))
            fig.add_trace(go.Scatter(x=sg, y=p1, name=f"ρ peloton {rho:+.1f}"))
        fig.add_vline(x=d["sig_now"], line_dash="dot", annotation_text="actuel")
        fig.update_layout(height=380, xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                          xaxis_title="vol annualisée", yaxis_title="P(1er)", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with col2:
        st.markdown("**Table de politique : vol optimale selon MON capital (peloton actuel)**")
        rho_pol = float(np.clip(d["rho_now"], -0.9, 0.9)) if d["sig_now"] > 0.05 else 0.4
        rows = []
        for v in np.array([95, 100, 104, 108, 112, 116, 120, 125, 130]) * 1e3:
            e = evaluate(surf.draw, v, sg, rho_pol)
            i = int(np.argmax(e["p1"]))
            rows.append({"mon capital": v, "vol optimale": sg[i], "P(1er) optimale": e["p1"][i],
                         "P(1er) si vol 15 %": np.interp(0.15, sg, e["p1"]), "P(1er) si vol max": e["p1"][-1]})
        st.dataframe(pd.DataFrame(rows).style.format({"mon capital": "{:,.0f}", "vol optimale": "{:.0%}",
                                                      "P(1er) optimale": "{:.1%}", "P(1er) si vol 15 %": "{:.1%}",
                                                      "P(1er) si vol max": "{:.1%}"}), hide_index=True, width="stretch")
        st.caption("Tant que la vol optimale reste au maximum, il faut maximiser la variance ; le capital où elle "
                   "chute est le seuil de sécurisation (l'agent alerte « RÉDUIRE LE RISQUE »).")
    qv = fm.ann_vol_quantiles()
    st.write(f"**Peloton calibré** : N = {fm.n}, rendement moyen passé {fm.m:+.2%}, vol des joueurs p10 {qv['p10']:.0%} · "
             f"médiane {qv['p50']:.0%} · p90 {qv['p90']:.0%} · p99 {qv['p99']:.0%} (erreur {fm.fit_err:.2%}) · leader final "
             f"simulé : médiane {fmt(np.median(surf.draw['best']))}, p90 {fmt(np.quantile(surf.draw['best'], 0.9))}")
    _hist = pd.DataFrame(ranking.history_frame(S["snapshots"]))
    _hist["mon rang"] = [s.get("my_rank") for s in S["snapshots"]]
    _hist["joueurs"] = [s.get("total_players") or s.get("n_players") for s in S["snapshots"]]
    _hist["ts"] = pd.to_datetime(_hist["ts"], errors="coerce")
    fig = go.Figure()
    for col_, lab_ in (("1er", "1er"), ("2e", "2e"), ("3e", "3e"), ("moi", "Moi")):
        _h = _hist.dropna(subset=[col_])
        fig.add_trace(go.Scatter(x=_h["ts"], y=_h[col_], name=lab_, mode="lines+markers",
                                 line=dict(width=4 if col_ == "moi" else 2)))
    fig.update_layout(height=340, yaxis_title="capital (€)", margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified")
    st.markdown("**Historique des captures : capital du 1er, 2e, 3e et le mien**")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(_hist.sort_values("ts", ascending=False), hide_index=True, width="stretch")

# ---------------------------------------------------------------- Renseignements
with tabs[4]:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Agenda sociétés (catalysts.csv)**")
        st.dataframe(load_catalysts(), hide_index=True, width="stretch")
        st.markdown("**Résultats US avant la fin du jeu (Yahoo)**")
        st.write(intel.events_in_window(it) or "—")
    with c2:
        st.markdown("**Macro de la semaine (impact moyen/fort)**")
        st.dataframe(pd.DataFrame(it.get("macro", [])), hide_index=True, width="stretch")
        st.markdown("**Vol implicite des options US (échéance ≥ 16/10)**")
        ivd = pd.DataFrame(it.get("iv", {})).T
        if len(ivd):
            st.dataframe(ivd.sort_values("iv", ascending=False), width="stretch", height=260)
    st.markdown("**Actualités (marché, politique, positions)** — 🚩 = mots-clés à risque")
    for n in sorted(it.get("news", []), key=lambda x: not x["flags"])[:60]:
        st.markdown(f"- {'🚩 ' if n['flags'] else ''}[{n['titre']}]({n['lien']}) · _{n['q']}_")

with tabs[5]:
    bt = ROOT / "backtest_results.md"
    st.markdown(bt.read_text(encoding="utf-8") if bt.exists() else "Lancer `python backtest.py`.")

with tabs[6]:
    j = ROOT / "journal.csv"
    if j.exists():
        st.dataframe(pd.read_csv(j).tail(200).iloc[::-1], hide_index=True, width="stretch")
    lg = ROOT / "cache" / "agent.log"
    if lg.exists():
        st.code("\n".join(lg.read_text(encoding="utf-8").splitlines()[-40:]))

with tabs[7]:
    ck = ROOT / "CHECKLIST.md"
    st.markdown(ck.read_text(encoding="utf-8") if ck.exists() else "")

st.caption(f"Mis à jour {now:%H:%M:%S} · Paris : Boursorama temps réel ; US/autres : Yahoo · EUR/USD {fx:.4f} · "
           "aucun ordre n'est transmis à la plateforme, aucun accès au site du jeu.")
