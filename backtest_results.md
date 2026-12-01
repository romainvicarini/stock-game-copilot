# Résultats des backtests

Période : 04/10/2022 → 16/09/2026, une décision toutes les 5 séances, horizon 10 séances, 108 décisions (≈ 54 périodes indépendantes).

## A. Thèse « variance » : panier des 4 actions Paris les plus volatiles (choisies ex ante)

| Stratégie (10 séances) | moyenne | écart-type | P(R ≥ +6.5 %) | P(R ≥ +8.4 %) | P(R ≥ +12 %) | P(R ≤ −8 %) |
|---|---|---|---|---|---|---|
| Panier top-4 vol | -0.67% | 9.78% | 21.3% | 17.6% | 11.1% | 21.3% |
| 4 titres au hasard | +0.75% | 4.37% | 6.5% | 5.6% | 1.9% | 0.9% |
| Univers équipondéré | +0.40% | 3.27% | 4.6% | 0.0% | 0.0% | 0.9% |
| LVC (100 %) | +1.18% | 6.01% | 16.7% | 12.0% | 4.6% | 2.8% |
| LQQ (100 %) | +1.92% | 7.46% | 28.7% | 15.7% | 5.6% | 8.3% |
| BX4 (100 %) | -1.04% | 5.85% | 10.2% | 1.9% | 0.9% | 12.0% |
| ^FCHI (CAC) | +0.62% | 2.96% | 2.8% | 0.0% | 0.0% | 0.9% |

* **Calibration du modèle de vol du panier** : RMS réalisé / prédit = **0.50** sur toute la période, **0.93** sur les 12 derniers mois (1 = parfait) ; écart-type de z = R/σ_prédit : 0.84 ; kurtosis excédentaire de z : 0.6 ; part des |z| > 2 : 2.8% (4,6 % sous loi normale).
* **Dérive** : rendement moyen du panier top-vol -0.67% par 10 séances, IC 95 % [-3.12% ; +1.32%] (univers : +0.40% [-0.31% ; +1.13%]). Biais du survivant : la vraie dérive est probablement plus basse.
* Derniers paniers choisis : 26/08/26 SOI WLN OVH VLA | 02/09/26 SOI OVH WLN VLA | 09/09/26 SOI OVH WLN VLA | 16/09/26 SOI OVH WLN UBI

## B. Signaux directionnels (horizon 10 séances, univers Paris, hors échantillon)

| Signal (rang en t → rang du rendement t→t+10) | IC moyen | t-stat | % périodes IC>0 | n |
|---|---|---|---|---|
| mom5 | +0.001 | +0.03 | 53% | 83 |
| mom20 | -0.008 | -0.44 | 48% | 83 |
| mom60 | -0.008 | -0.41 | 48% | 83 |
| mom120_skip5 | +0.019 | +1.06 | 54% | 83 |
| vol60 | -0.034 | -1.06 | 45% | 55 |
| dist_hi250 | +0.034 | +1.52 | 57% | 83 |
| volu_ratio | -0.004 | -0.22 | 47% | 55 |

**LightGBM walk-forward** (réentraîné tous les 60 jours, purge de 10 séances, 7 variables) : IC moyen hors échantillon **-0.006** (t = -0.29, n = 32) ; excès de rendement du top-4 prédit vs univers : **-2.52%** par 10 séances, IC 95 % [-7.24% ; +0.73%].

## Conclusions (générées à partir des chiffres ci-dessus)

* **Vol des paniers : prévisible mais surestimée d'environ 20%.** Mesures robustes : σ(z) = 0.84, σ robuste (MAD) = 0.80, RMS 12 mois = 0.93. Le RMS sur toute la période (0.50) est dominé par quelques périodes de restructuration (Atos, Emeis : σ prédit énorme) et n'est pas représentatif. → Le moteur applique un facteur 0,88 à la vol des actions (ETF : 1,00, calibration vérifiée à ±5 %). Le panier top-vol réalise malgré tout la plus forte dispersion de toutes les options testées.
* Signaux simples significatifs (|t| > 2) : 0 sur 7. Avec 7 tests, 0 ou 1 faux positif est attendu par hasard.
* LightGBM : **pas de signal exploitable démontré** ; non utilisé pour classer les propositions.
* Ordre de grandeur : même un IC de 0,03 vaut quelques dixièmes de % sur 10 séances, contre un écart-type de 8–10 % pour un panier très volatil. En tournoi, la variance domine largement l'espérance.