"""Agent d'analyse continu — tourne sur CE PC, ne se connecte JAMAIS au site du jeu, ne passe AUCUN ordre.

Rôle : surveiller marché + portefeuille + calendrier + actualités, recalculer la stratégie en continu et
NOTIFIER les décisions (notification Windows ; téléphone via ntfy.sh si un sujet est configuré) avec
l'ordre exact à passer à la main sur la plateforme.

Lancer :  .venv\\Scripts\\python agent.py      (ou double-clic sur start_agent.bat)
Rythme : toutes les 2 min de 9:00 à 22:00 (Paris + Wall Street), veille la nuit et le week-end.
"""
import datetime as dt
import json
import pathlib
import subprocess
import time
import traceback

import numpy as np
import pandas as pd
import requests

import alerts
import intel
import research
from advisor import GAME_END, load_catalysts, sessions_left
from data import history, live_quotes
import market
from engine import build_inst, build_surface, decide, load_state, platform_names, valuation
from platform_list import whitelist
from universe import LEV_ETF, US

ROOT = pathlib.Path(__file__).parent
LOG = ROOT / "cache" / "agent.log"
STATUS = ROOT / "cache" / "agent_status.json"
JOURNAL = ROOT / "journal.csv"
CYCLE_S = 120
ALERT_S = 240   # alertes de perte / désynchronisation évaluées toutes les 4 min en séance
DIGESTS = [(9, 15), (12, 0), (15, 45), (17, 40), (22, 5)]   # ouverture Paris, midi, ouverture US, clôture Paris/US
_sent = {}  # clé d'alerte -> datetime (anti-doublons)


def log(msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _ps_escape(s):
    return s.replace("'", "''").replace("\n", " · ")


def notify(title, body, key=None, every_min=45, topic=""):
    """Notification Windows (+ ntfy.sh si configuré). key : anti-doublon pendant every_min minutes."""
    now = dt.datetime.now()
    if key and key in _sent and (now - _sent[key]).total_seconds() < every_min * 60:
        return
    if key:
        _sent[key] = now
    log(f"ALERTE {title} | {body}")
    ps = ("[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
          "$x=[Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
          "$t=$x.GetElementsByTagName('text');"
          f"$t.Item(0).AppendChild($x.CreateTextNode('{_ps_escape(title)}'))>$null;"
          f"$t.Item(1).AppendChild($x.CreateTextNode('{_ps_escape(body[:250])}'))>$null;"
          "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
          "'{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe').Show("
          "[Windows.UI.Notifications.ToastNotification]::new($x))")
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], timeout=20, capture_output=True,
                       creationflags=0x08000000)   # CREATE_NO_WINDOW : pas de fenêtre qui clignote
    except Exception as e:
        log(f"toast KO {e}")
    if topic:
        try:
            requests.post(f"https://ntfy.sh/{topic}", data=body.encode("utf-8"),
                          headers={"Title": title.encode("utf-8"), "Priority": "high"}, timeout=10)
        except Exception as e:
            log(f"ntfy KO {e}")


def fmt_orders(orders):
    return "\n".join(f"[{o['statut']}] {o['ordre']} {o['quantité']} {o.get('nom plateforme', o['ticker'])} "
                     f"limite {o['limite conseillée']} "
                     f"{o['devise']} (émis {o['émis le']}, valable jusqu'à {o["valable jusqu'à"]})" for o in orders)


def _recent(key, every_min):
    """True si l'alerte `key` a déjà été envoyée il y a moins de every_min minutes."""
    return key in _sent and (dt.datetime.now() - _sent[key]).total_seconds() < every_min * 60


def morning_brief(S, d, it):
    """Brief écrit (cache/brief_AAAAMMJJ.md) : situation, plan, agenda, actualités signalées."""
    lines = [f"# Brief du {dt.date.today():%d/%m/%Y}", "",
             f"Capital {d['my_value']:,.0f} € · séances restantes {d['tau']:.1f} · P(1er) actuelle {d['p1_now']:.1%} "
             f"· vol actuelle {d['sig_now']:.0%} · vol optimale {d['sig_opt']:.0%}", ""]
    if d["best"] is not None:
        lines += [f"**Portefeuille cible** : {d['best']['portefeuille']} — P(1er) {d['best']['P1']:.1%}", ""]
    if d["orders_all"]:
        lines += ["**Ordres** :", "```", fmt_orders(d["orders_all"]), "```", ""]
    cat = load_catalysts()
    lines += ["**Agenda (sociétés)** :"] + [f"- {r.date:%d/%m} {r.heure} {r.ticker} {r.evenement}"
                                            for r in cat[cat["dans_fenetre"]].itertuples()]
    lines += ["", "**Macro (impact moyen/fort)** :"] + [f"- {m['date']} {m['pays']} {m['impact']} {m['evenement']}"
                                                       for m in it.get("macro", [])]
    lines += ["", "**Résultats US avant la fin du jeu** :"] + [f"- {t} {v}" for t, v in intel.events_in_window(it).items()]
    lines += ["", "**Actualités signalées** :"] + [f"- {n['titre']} ({', '.join(n['flags'])})"
                                                  for n in it.get("news", []) if n["flags"]][:20]
    f = ROOT / "cache" / f"brief_{dt.date.today():%Y%m%d}.md"
    f.write_text("\n".join(lines), encoding="utf-8")
    return f


def main():
    import os
    (ROOT / "cache" / "agent.pid").write_text(str(os.getpid()))   # lu par launcher.py (évite les doublons)
    log("Agent démarré (aucun accès au site du jeu, aucun ordre transmis).")
    inst = corr3 = surf = None
    last_inst = last_intel = last_surf = last_mkt = last_alert = last_deep = dt.datetime.min
    surf_key = ana = None
    done_today = set()
    while True:
        now = dt.datetime.now()
        try:
            if now > GAME_END + dt.timedelta(minutes=10):
                log("Jeu terminé. Arrêt de l'agent.")
                return
            S = load_state()
            P = S["params"]
            topic = P.get("ntfy_topic", "")
            weekday = now.weekday() < 5
            mkt_open = weekday and dt.time(9, 0) <= now.time() <= dt.time(22, 0)
            # --- veille : mise à jour de l'historique le matin
            if weekday and dt.time(7, 30) <= now.time() < dt.time(9, 0) and f"hist{now.date()}" not in done_today:
                history(refresh_hours=0.01)
                done_today.add(f"hist{now.date()}")
            if not (mkt_open or (weekday and now.time() >= dt.time(8, 30))):
                time.sleep(600)
                continue
            tau = sessions_left(now)
            # --- collecte d'informations (toutes les 30 min, + juste après l'ouverture US)
            us_open_refresh = now.time() >= dt.time(15, 40) and f"iv{now.date()}" not in done_today
            if (now - last_intel).total_seconds() > 1800 or us_open_refresh:
                if inst is None:
                    inst, corr3 = build_inst(tau)
                wl = whitelist()
                us_inst = inst[(inst["region"] == "US") & (inst.index.isin(wl) if wl else True)]
                us_pool = list(us_inst.sort_values("sig", ascending=False).index[:45])
                held = [x["ticker"] for x in S["holdings"]]
                pn = platform_names()
                names = [intel.search_name(pn.get(t, t)) for t in held] or ["CAC 40"]
                intel.refresh(us_tickers=US if f"earn{now.date()}" not in done_today else (),
                              news_names=names, iv_tickers=list(dict.fromkeys(us_pool + [t for t in held if t in US])))
                done_today.add(f"earn{now.date()}")
                if us_open_refresh:
                    done_today.add(f"iv{now.date()}")
                last_intel, last_inst = now, dt.datetime.min
            if inst is None or (now - last_inst).total_seconds() > 900:
                inst, corr3 = build_inst(tau)
                last_inst = now
            watch = sorted({x["ticker"] for x in S["holdings"]} | set(LEV_ETF) | {"^FCHI", "EURUSD=X"})
            q = live_quotes(watch)
            _, my_value, *_ = valuation(S, inst, q)
            key = (json.dumps(S["snapshots"][-1]), json.dumps(P, sort_keys=True), round(my_value, -3))
            if surf is None or key != surf_key or (now - last_surf).total_seconds() > 1800:
                _, surf = build_surface(S, tau, round(my_value, -2))
                surf_key, last_surf = key, now
            d = decide(S, inst, corr3, surf, q)

            # --- 1. décision de réallocation
            if d["act"]:
                b = d["best"]
                head = "EXÉCUTER" if d["ready"] else "PRÉPARER (NE PAS EXÉCUTER)"
                plan = (f"\nPlan de sortie : si capital ≥ {d['exit_capital']:,.0f} € → tout vendre (cash). "
                        "Pas de stop-loss. L'agent préviendra." if d["exit_capital"] == d["exit_capital"] else "")
                notify(f"{now:%d/%m %H:%M} {head} : P(1er) {d['p1_now']:.1%} → {b['P1']:.1%}",
                       fmt_orders(d["orders"]) + plan, key=f"rebal:{d['ready']}:" + "|".join(sorted(b["lignes"])), topic=topic)
            # --- 1b. liquidités résiduelles : idée spéculative (1 rappel par jour, séance ouverte)
            if d["cash_ideas"] and mkt_open and f"cash{now.date()}" not in done_today:
                done_today.add(f"cash{now.date()}")
                i = d["cash_ideas"][0]
                notify(f"{now:%d/%m %H:%M} Liquidités {S['cash']:,.0f} € : idée risquée",
                       f"ACHAT {i['quantité']} {i['nom plateforme']} ({i['ticker']}) ≈ {i['cours']:.2f} {i['devise']}, "
                       f"limite {i['limite conseillée']} · vol {i['vol']:.0%} · corrélation à tes lignes {i['corr_moi']:+.2f}",
                       topic=topic)
            # --- 2. politique de risque
            if d["sig_now"] > 0.05 and d["sig_opt"] < 0.7 * d["sig_now"]:
                notify(f"{now:%d/%m %H:%M} VENDRE / RÉDUIRE LE RISQUE",
                       f"Capital {d['my_value']:,.0f} € : vol actuelle {d['sig_now']:.0%}, vol optimale {d['sig_opt']:.0%}. "
                       + (fmt_orders(d["orders_all"]) or "Voir l'onglet Décision."), key="derisk", every_min=30, topic=topic)
            # --- 3. alertes de PERTE (jour, position, grappe) et de DONNÉES (désynchro site, cours absents, classement
            #        périmé) + analyse de fond à chaque alerte, en cas de forte baisse, et au moins toutes les 30 min
            if mkt_open and (now - last_alert).total_seconds() > ALERT_S:
                last_alert = now
                pn = platform_names()
                mc = research.market_context(S, q, pn)
                pnl_day = research.day_pnl(S, mc["positions"], now)
                rc = alerts.reconcile(S, q, my_value, now)
                al = alerts.evaluate(S, mc, pnl_day, my_value, d["stale_quotes"], rc, now)
                new = [a for a in al if not _recent(a["key"], 600)]
                big_drop = pnl_day / my_value <= -P["alert_day_loss_pct"] / 200      # dès la moitié du seuil : on analyse
                if new or big_drop or (now - last_deep).total_seconds() > 1800:
                    try:
                        ana = research.build(S, d, inst, corr3, surf, names=pn, q_live=q)
                        last_deep = now
                    except Exception:
                        log("ERREUR analyse de fond :\n" + traceback.format_exc())
                for a in new:
                    notify(f"⚠️ {a['title']}", alerts.compose(a, (ana or {}).get("why_short", {}), (ana or {}).get("verdict")),
                           key=a["key"], every_min=600, topic=topic)
            # --- 4. agenda macro (impact fort dans les 30 min)
            it = intel.load()
            for m in it.get("macro", []):
                if m["impact"] == "High":
                    t_ev = pd.Timestamp(m["date"]).to_pydatetime()
                    if 0 <= (t_ev - now).total_seconds() <= 1800:
                        notify(f"Macro dans {int((t_ev - now).total_seconds() // 60)} min", f"{m['pays']} {m['evenement']}",
                               key=f"macro:{m['date']}{m['evenement']}", every_min=600, topic=topic)
            # --- 5. actualités signalées sur les positions
            held_names = {x["ticker"].split(".")[0].lower() for x in S["holdings"]}
            for n in it.get("news", []):
                if n["flags"] and any(h in n["q"].lower() for h in held_names):
                    notify("Actualité sur une position", n["titre"], key="news:" + n["titre"][:80], every_min=10_000,
                           topic=topic)
            # --- 6. rappels de capture du classement + brief du matin
            for hh, label in ((dt.time(9, 10), "matin"), (dt.time(17, 40), "soir")):
                k = f"snap{label}{now.date()}"
                if weekday and now.time() >= hh and k not in done_today:
                    done_today.add(k)
                    notify(f"Capture du classement ({label})",
                           "Colle la page Classements dans la barre latérale du tableau de bord.", topic=topic)
            if weekday and now.time() >= dt.time(8, 45) and f"brief{now.date()}" not in done_today:
                done_today.add(f"brief{now.date()}")
                f = morning_brief(S, d, it)
                notify("Brief prêt", f"{f.name} — cible : "
                       f"{d['best']['portefeuille'] if d['best'] is not None else '-'}", topic=topic)
            # --- 7. analyse de marché continue (toutes les 10 min) + points marché à heures fixes
            if (now - last_mkt).total_seconds() > 600:
                mk = market.snapshot(S, inst, d, platform_names())
                last_mkt = now
                for a in mk["alerts"]:
                    notify("⚠️ Mouvement inhabituel", a, key=f"mk:{now.date()}:{a[:40]}", every_min=10_000, topic=topic)
                for hh, mm in DIGESTS:
                    k = f"digest{hh}{mm}{now.date()}"
                    if weekday and now.time() >= dt.time(hh, mm) and k not in done_today:
                        done_today.add(k)
                        if (now - dt.datetime.combine(now.date(), dt.time(hh, mm))).total_seconds() < 1800:
                            if ana is None or (now - last_deep).total_seconds() > 1500:
                                try:
                                    ana = research.build(S, d, inst, corr3, surf, names=platform_names(), q_live=q)
                                    last_deep = now
                                except Exception:
                                    log("ERREUR analyse de fond :\n" + traceback.format_exc())
                            body = mk["short"]
                            if ana:
                                r = ana["risk"]
                                body += ("\n" + "\n".join(list(ana["why_short"].values())[:2])
                                         + (f"\nRisque : σ {r['sig_ann']:.0%}, VaR95 ({r['n_days']} séances) {r['var95']:,.0f} €, "
                                            f"grappe {r['w_cluster']:.0%} du capital" if r.get("ok") else ""))   # la décision est déjà dans mk["short"]
                            notify(f"📊 Point marché {hh:02d}h{mm:02d}", body, topic=topic)
            # --- journal & statut (lus par le tableau de bord)
            row = pd.DataFrame([{"ts": now.strftime("%Y-%m-%d %H:%M"), "capital": round(d["my_value"]),
                                 "p1_now": round(d["p1_now"], 4), "sig_now": round(d["sig_now"], 3),
                                 "sig_opt": d["sig_opt"],
                                 "cible": d["best"]["portefeuille"] if d["best"] is not None else "",
                                 "p1_cible": round(float(d["best"]["P1"]), 4) if d["best"] is not None else np.nan,
                                 "action": d["act"]}])
            row.to_csv(JOURNAL, mode="a", header=not JOURNAL.exists(), index=False, encoding="utf-8")
            STATUS.write_text(json.dumps({"ts": now.isoformat(timespec="seconds"), "capital": d["my_value"],
                                          "p1_now": d["p1_now"], "act": d["act"], "orders": d["orders"],
                                          "intel_ts": it.get("ts"), "iv_ts": it.get("iv_ts"),
                                          "analysis_ts": ana["ts"] if ana else None,
                                          "decision": ana["verdict"]["titre"] if ana else None},
                                         ensure_ascii=False, default=str), encoding="utf-8")
        except Exception:
            log("ERREUR cycle :\n" + traceback.format_exc())
        time.sleep(CYCLE_S)


if __name__ == "__main__":
    main()
