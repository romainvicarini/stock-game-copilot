"""Moteur de tournoi : calibrage du peloton + Monte-Carlo du classement final.

Modèle (rendements simples, horizons en séances) :
  Passé (Tp séances écoulées) :  r_i = m + s_i * sqrt(Tp) * z_i,   log s_i ~ N(mu, sd^2)
    -> (m, mu, sd) calibrés pour que les statistiques d'ordre simulées collent
       aux points observés du classement (rang 1, 2, 3, 10, 27...).
  Futur (tau séances restantes) :
       x_i = s_i' * sqrt(tau) * (rho * M + sqrt(1-rho^2) * e_i)
    M = facteur commun du peloton (marché), e_i idiosyncratique, variance 1
    (Student-t normalisée : queues épaisses).
    s_i' = s_i * comportement (le leader peut sécuriser, des poursuivants peuvent "tout miser").
  Nous : x_u = sig_u * sqrt(tau) * (rho_u * M + sqrt(1-rho_u^2) * e_u) - frais - décote levier.
  P(1er) = P( W_u (1+x_u) > max_i W_i (1+x_i) ).

Conditionnement au rang : on trie une population passée simulée ; le k-ième simulé
donne la volatilité plausible du k-ième réel (les leaders sont, en moyenne, ceux qui
ont pris le plus de risque — biais de sélection).
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

TRADING_DAYS = 252


@dataclass
class Snapshot:
    ranks: list            # ex [1, 2, 3, 10, 27]
    values: list           # capitaux (€) correspondants
    n_players: int = 150   # nb de joueurs classés (hypothèse)
    sessions_elapsed: float = 10.0
    capital0: float = 100_000.0

    @property
    def returns(self):
        return np.array(self.values, float) / self.capital0 - 1.0


@dataclass
class FieldModel:
    m: float
    mu: float
    sd: float
    n: int
    tp: float
    fit_err: float = 0.0

    def ann_vol_quantiles(self):
        q = np.exp(self.mu + self.sd * np.array([-1.28, 0, 1.28, 2.33]))
        return dict(zip(["p10", "p50", "p90", "p99"], q * np.sqrt(TRADING_DAYS)))


@dataclass
class Behavior:
    rho_field: float = 0.6        # corrélation de chaque joueur au facteur commun
    leader_mult: float = 1.0      # multiplicateur de vol du top-k (0.5 = ils sécurisent)
    leader_k: int = 3
    gamble_frac: float = 0.05     # fraction des autres qui passent en "tout levier"
    gamble_vol_ann: float = 0.40  # vol annualisée de ces joueurs
    nu: float = 5.0               # queues épaisses (Student-t)


def _tdraw(rng, nu, size):
    """Student-t normalisée à variance 1 (nu=None -> normale)."""
    if nu is None or nu > 100:
        return rng.standard_normal(size)
    return rng.standard_t(nu, size) * np.sqrt((nu - 2) / nu)


def fit_field(snap: Snapshot, n_sims=400, seed=0) -> FieldModel:
    rng = np.random.default_rng(seed)
    n = snap.n_players
    z = rng.standard_normal((n_sims, n))       # nombres aléatoires communs
    u = rng.standard_normal((n_sims, n))
    obs = snap.returns
    idx = np.array(snap.ranks) - 1

    def order_stats(p):
        m, mu, lsd = p
        s = np.exp(mu + np.exp(lsd) * u)
        r = m + s * np.sqrt(snap.sessions_elapsed) * z
        return -np.sort(-r, axis=1)[:, idx].mean(0)

    def loss(p):
        return np.sum((order_stats(p) - obs) ** 2) * 1e4

    best = None
    for x0 in ([0.02, np.log(0.004), np.log(0.6)], [0.0, np.log(0.008), np.log(0.9)],
               [0.03, np.log(0.003), np.log(0.4)]):
        res = minimize(loss, x0, method="Nelder-Mead",
                       options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res
    m, mu, lsd = best.x
    return FieldModel(m=m, mu=mu, sd=float(np.exp(lsd)), n=n, tp=snap.sessions_elapsed,
                      fit_err=float(np.sqrt(best.fun / 1e4 / len(obs))))


def simulate(snap: Snapshot, fm: FieldModel, my_value: float, sig_ann, rho_u, tau: float,
             beh: Behavior = Behavior(), cost: float = 0.0, drag=0.0,
             n_sims=20000, seed=1, my_mu: float = 0.0):
    """P(1er), P(top3)... pour une grille de stratégies (sig_ann, rho_u) — vectorisé."""
    rng = np.random.default_rng(seed)
    sig_ann = np.atleast_1d(np.asarray(sig_ann, float))
    rho_u = np.broadcast_to(np.atleast_1d(np.asarray(rho_u, float)), sig_ann.shape)
    drag = np.broadcast_to(np.atleast_1d(np.asarray(drag, float)), sig_ann.shape)
    n_oth, K = fm.n, n_sims
    # population passée -> volatilité conditionnelle au rang
    s = np.exp(fm.mu + fm.sd * rng.standard_normal((K, n_oth)))
    past = fm.m + s * np.sqrt(fm.tp) * rng.standard_normal((K, n_oth))
    order = np.argsort(-past, axis=1)
    s_sorted = np.take_along_axis(s, order, 1)
    cur = np.take_along_axis(past, order, 1)
    # capitaux actuels : points observés + interpolation ; simulés au-delà du dernier rang observé
    ranks, obs_r = np.array(snap.ranks), snap.returns
    k_last = ranks.max()
    cur[:, :k_last] = np.interp(np.arange(1, k_last + 1), ranks, obs_r)[None, :]
    cur[:, k_last:] = np.minimum(cur[:, k_last:], obs_r[-1])
    W = snap.capital0 * (1 + cur)
    # comportement futur
    s_f = s_sorted.copy()
    s_f[:, :beh.leader_k] *= beh.leader_mult
    gam = rng.random((K, n_oth)) < beh.gamble_frac
    gam[:, :beh.leader_k] = False
    s_f = np.where(gam, np.maximum(s_f, beh.gamble_vol_ann / np.sqrt(TRADING_DAYS)), s_f)
    M = _tdraw(rng, beh.nu, (K, 1))
    e = _tdraw(rng, beh.nu, (K, n_oth))
    x = s_f * np.sqrt(tau) * (beh.rho_field * M + np.sqrt(1 - beh.rho_field ** 2) * e)
    Wf = W * (1 + np.maximum(x, -0.99))
    best_oth = Wf.max(1)
    third_oth = -np.partition(-Wf, 2, axis=1)[:, 2]
    eu = _tdraw(rng, beh.nu, (K, 1))
    sd_u = sig_ann[None, :] / np.sqrt(TRADING_DAYS) * np.sqrt(tau)
    xu = my_mu * tau + sd_u * (rho_u[None, :] * M + np.sqrt(1 - rho_u[None, :] ** 2) * eu) - drag[None, :]
    Wu = my_value * (1 - cost) * (1 + np.maximum(xu, -0.99))
    return {
        "p1": (Wu > best_oth[:, None]).mean(0),
        "p3": (Wu > third_oth[:, None]).mean(0),
        "leader_final_med": float(np.median(best_oth)),
        "leader_final_p90": float(np.quantile(best_oth, 0.9)),
        "third_final_med": float(np.median(third_oth)),
        "my_med": np.median(Wu, 0),
        "my_p90": np.quantile(Wu, 0.9, axis=0),
    }


def draw_field(snap: Snapshot, fm: FieldModel, tau: float, beh: Behavior = Behavior(),
               n_sims=20000, seed=1, n_rank=1500):
    """Tire une fois le peloton (passé conditionnel au rang + futur). Réutilisable pour
    évaluer beaucoup de stratégies avec les mêmes nombres aléatoires (comparaisons nettes)."""
    rng = np.random.default_rng(seed)
    K, n_oth = n_sims, fm.n
    s = np.exp(fm.mu + fm.sd * rng.standard_normal((K, n_oth)))
    past = fm.m + s * np.sqrt(fm.tp) * rng.standard_normal((K, n_oth))
    order = np.argsort(-past, axis=1)
    s_sorted = np.take_along_axis(s, order, 1)
    cur = np.take_along_axis(past, order, 1)
    del s, past, order
    ranks, obs_r = np.array(snap.ranks), snap.returns
    k_last = ranks.max()
    cur[:, :k_last] = np.interp(np.arange(1, k_last + 1), ranks, obs_r)[None, :]
    cur[:, k_last:] = np.minimum(cur[:, k_last:], obs_r[-1])
    s_sorted[:, :beh.leader_k] *= beh.leader_mult
    gam = rng.random((K, n_oth)) < beh.gamble_frac
    gam[:, :beh.leader_k] = False
    s_sorted = np.where(gam, np.maximum(s_sorted, beh.gamble_vol_ann / np.sqrt(TRADING_DAYS)), s_sorted)
    M = _tdraw(rng, beh.nu, (K, 1))
    x = s_sorted * np.sqrt(tau) * (beh.rho_field * M + np.sqrt(1 - beh.rho_field ** 2)
                                   * _tdraw(rng, beh.nu, (K, n_oth)))
    Wf = snap.capital0 * (1 + cur) * (1 + np.maximum(x, -0.99))
    part = -np.partition(-Wf, 2, axis=1)
    top3 = -np.sort(-part[:, :3], axis=1)
    # sous-échantillon du champ complet, trié décroissant : sert au rang espéré (risk.eval_specs)
    wf_s = -np.sort(-Wf[:n_rank], axis=1)
    return {"best": top3[:, 0], "second": top3[:, 1], "third": top3[:, 2], "M": M[:, 0],
            "eu": _tdraw(rng, beh.nu, K), "tau": tau, "nu": beh.nu, "Wf_s": wf_s}


def evaluate(draw, my_value, sig_ann, rho_u, drag=0.0, cost=0.0, my_mu=0.0, chunk=200):
    """P(1er)/P(top3)/médiane pour une liste de stratégies, sur un tirage de peloton fixé.
    my_value, drag, cost peuvent être scalaires ou vecteurs de même taille que sig_ann."""
    sig_ann = np.atleast_1d(np.asarray(sig_ann, float))
    S = sig_ann.size
    b = lambda v: np.broadcast_to(np.atleast_1d(np.asarray(v, float)), (S,))
    rho_u, drag, cost, my_value, my_mu = b(rho_u), b(drag), b(cost), b(my_value), b(my_mu)
    M, eu, tau = draw["M"][:, None], draw["eu"][:, None], draw["tau"]
    p1 = np.empty(S); p3 = np.empty(S); med = np.empty(S); p90 = np.empty(S); p10 = np.empty(S)
    for a in range(0, S, chunk):
        sl = slice(a, a + chunk)
        sd = sig_ann[sl] / np.sqrt(TRADING_DAYS) * np.sqrt(tau)
        xu = my_mu[sl] * tau + sd * (rho_u[sl] * M + np.sqrt(1 - rho_u[sl] ** 2) * eu) - drag[sl]
        Wu = my_value[sl] * (1 - cost[sl]) * (1 + np.maximum(xu, -0.99))
        p1[sl] = (Wu > draw["best"][:, None]).mean(0)
        p3[sl] = (Wu > draw["third"][:, None]).mean(0)
        q = np.quantile(Wu, [0.1, 0.5, 0.9], axis=0)
        p10[sl], med[sl], p90[sl] = q
    return {"p1": p1, "p3": p3, "med": med, "p10": p10, "p90": p90}


def policy_table(snap, fm, tau, beh=Behavior(), rho_u=0.3, values=None, sig_grid=None, n_sims=10000):
    """Vol optimale (au sens P(1er)) en fonction de MON capital, peloton actuel fixé."""
    values = np.array([95e3, 100e3, 104e3, 108e3, 112e3, 116e3, 120e3, 125e3]) if values is None else values
    sig_grid = np.linspace(0.02, 1.2, 40) if sig_grid is None else sig_grid
    d = draw_field(snap, fm, tau, beh, n_sims=n_sims)
    rows = []
    for v in values:
        e = evaluate(d, v, sig_grid, rho_u)
        i = int(np.argmax(e["p1"]))
        rows.append({"capital": v, "sig_opt": sig_grid[i], "p1_opt": e["p1"][i],
                     "p1_low": e["p1"][0], "p1_max_sig": e["p1"][-1]})
    return rows


def letf_drag(L, sig_under_ann, tau):
    """Décote de volatilité d'un ETF à levier quotidien L sur tau séances :
       E[log V_T/V_0] = L*mu*T - L^2 s^2 T/2  vs  L*(mu*T - s^2 T/2)  ->  écart (L^2-L) s^2 T/2."""
    return (L * L - L) * sig_under_ann ** 2 * tau / TRADING_DAYS / 2


def risk_curve(snap, fm, my_value, tau, rho_u=0.3, beh=Behavior(), cost=0.002, sig_grid=None, n_sims=20000):
    sig_grid = np.linspace(0.05, 1.2, 24) if sig_grid is None else np.asarray(sig_grid)
    return sig_grid, simulate(snap, fm, my_value, sig_grid, rho_u, tau, beh, cost=cost, n_sims=n_sims)


if __name__ == "__main__":
    snap = Snapshot(ranks=[1, 2, 3, 10, 27], values=[108406, 106808, 106508, 105310, 104027],
                    n_players=150, sessions_elapsed=10)
    for n in (100, 150, 250, 400):
        snap.n_players = n
        fm = fit_field(snap)
        print(f"N={n}: m={fm.m:+.2%} sd(log)={fm.sd:.2f} err={fm.fit_err:.3%} "
              f"vols ann={ {k: round(v, 3) for k, v in fm.ann_vol_quantiles().items()} }")
    snap.n_players = 150
    fm = fit_field(snap)
    tau = 9.4
    for beh_name, beh in [("base", Behavior()), ("leaders sécurisent", Behavior(leader_mult=0.4)),
                          ("peloton agressif", Behavior(gamble_frac=0.15, gamble_vol_ann=0.6))]:
        for rho in (-0.6, 0.0, 0.6, 0.9):
            g, o = risk_curve(snap, fm, 100_000, tau, rho_u=rho, beh=beh)
            print(f"\n[{beh_name}] rho_u={rho:+.1f} leader final méd={o['leader_final_med']:.0f} p90={o['leader_final_p90']:.0f}")
            print("  sig  " + " ".join(f"{x:5.2f}" for x in g[::2]))
            print("  P1%  " + " ".join(f"{100 * x:5.1f}" for x in o["p1"][::2]))
            print("  P3%  " + " ".join(f"{100 * x:5.1f}" for x in o["p3"][::2]))
