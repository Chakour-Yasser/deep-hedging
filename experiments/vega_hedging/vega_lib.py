"""Couverture à deux instruments : perpétuel + une seconde option (plus longue), sur trajectoires réelles.

Épisode : on vend un call à 28 jours (strike K1), on couvre chaque jour avec le perpétuel (position p1) et
un call plus long réellement coté (position p2, strike K2, échéance T2). Tout est normalisé par S0.
"""
import os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "robust_hedging"))
from robust_lib import (load_market, CACHE, CURS, HORIZON_D, T, MONEY, cvar_np, bs_delta_t, bs_call_t, SQRT2,
                     make_net, pooled_calibration, sample_params, simulate)

VCACHE = os.path.join(CACHE, "vega")
FEE = 0.0003                                   # frais Deribit sur option : 0,03 % du sous-jacent...
FEE_CAP = 0.125                                # ... plafonnés à 12,5 % du prix de l'option
PERP_COST = 0.0005


def phi(x):
    return torch.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)


def greeks(S, K, tau, sig):
    """Delta, gamma, vega (par unité de vol) d'un call Black-Scholes, r = 0. Tenseurs."""
    sd = torch.clamp(sig * torch.sqrt(torch.clamp(torch.as_tensor(tau), min=1e-8)), min=1e-6)
    d1 = torch.log(S / K) / sd + 0.5 * sd
    delta = 0.5 * (1 + torch.erf(d1 / SQRT2))
    gamma = phi(d1) / (S * sd)
    vega = S * phi(d1) * sd / sig
    return delta, gamma, vega


def build_episodes(mkt, hedge_df, start, end, money=MONEY):
    """Épisodes réels quotidiens (28 pas) avec la seconde option. Renvoie (ep, meta)."""
    n = HORIZON_D
    parts, metas = [], []
    for _, h in hedge_df[(hedge_df.start >= pd.Timestamp(start, tz="UTC")) &
                         (hedge_df.start <= pd.Timestamp(end, tz="UTC"))].iterrows():
        df = mkt[h.cur]
        i0 = df.index.get_indexer([h.start])[0]
        grid = i0 + 24 * np.arange(n + 1)
        if i0 < 0 or grid[-1] >= len(df):
            continue
        iv2 = h.iv2[24 * np.arange(n + 1)]
        age2 = h.age2[24 * np.arange(n + 1)]
        if np.isnan(iv2).any():
            continue
        S = df["S"].to_numpy()[grid]; S0 = S[0]
        v = df["v"].to_numpy()[grid]; C = df["C"].to_numpy()[grid]
        settle = df["settle"].to_numpy()[grid[-1]]
        settle = S[-1] if np.isnan(settle) else settle
        tau2 = np.array([(h.expiry2 - (h.start + pd.Timedelta(days=k))).total_seconds() / (365 * 86400)
                         for k in range(n + 1)])
        for m in money:
            parts.append(dict(S=S / S0, v=v, fund=np.diff(C), frate=df["frate"].to_numpy()[grid][:-1],
                              K=m, payoff=max(settle / S0 - m, 0.0), K2=h.K2 / S0, tau2=tau2, iv2=iv2))
            metas.append(dict(cur=h.cur, start=h.start, money=m, year=h.start.year, age_max=np.nanmax(age2),
                              name2=h.name))
    ep = {k: torch.tensor(np.array([p[k] for p in parts]), dtype=torch.float32) for k in parts[0]}
    ep["prem"] = bs_call_t(torch.ones_like(ep["K"]), ep["K"], T, ep["v"][:, 0])
    ep["n"], ep["dt"] = n, 1 / 365
    return ep, pd.DataFrame(metas)


def state_at(ep, k, p1, p2):
    S, K, K2 = ep["S"][:, k], ep["K"], ep["K2"]
    tau1 = T - k * ep["dt"]
    sig1 = torch.sqrt(ep["v"][:, k])
    sig2 = ep["iv2"][:, k]
    tau2 = ep["tau2"][:, k]
    d1, g1, v1 = greeks(S, K, torch.full_like(S, tau1), sig1)
    d2, g2, v2 = greeks(S, K2, tau2, sig2)
    H = bs_call_t(S, K2, tau2, sig2 ** 2)
    return dict(k=k, n=ep["n"], S=S, K=K, K2=K2, tau1=tau1, tau2=tau2, sig1=sig1, sig2=sig2, frate=ep["frate"][:, min(k, ep["n"] - 1)],
                p1=p1, p2=p2, delta1=d1, gamma1=g1, vega1=v1, delta2=d2, gamma2=g2, vega2=v2, H=H)


def opt_cost(qty, st, spread_vol):
    """Coût d'un trade de qty options : frais Deribit + demi-spread (en points de vol) x vega."""
    fee = torch.minimum(FEE * st["S"], FEE_CAP * st["H"])
    return torch.abs(qty) * (fee + spread_vol * st["vega2"])


def hedge_pnl2(policy, ep, perp_cost=PERP_COST, spread_vol=0.005, keep_path=False):
    """P&L du vendeur couvert avec perpétuel + seconde option. L'option est revendue à la fin."""
    m = ep["S"].shape[0]
    cash = ep["prem"].clone()
    p1, p2 = torch.zeros(m), torch.zeros(m)
    path = []
    for k in range(ep["n"]):
        st = state_at(ep, k, p1, p2)
        d1, d2 = policy(st)
        t1, t2 = d1 - p1, d2 - p2
        S = st["S"]
        cash = cash - t1 * S - perp_cost * torch.abs(t1) * S - d1 * S * ep["fund"][:, k]
        cash = cash - t2 * st["H"] - opt_cost(t2, st, spread_vol)
        p1, p2 = d1, d2
        if keep_path:
            path.append(torch.stack([d1, d2], 1))
    st = state_at(ep, ep["n"], p1, p2)
    cash = cash + p1 * st["S"] + p2 * st["H"] - opt_cost(p2, st, spread_vol)
    pnl = cash - ep["payoff"]
    return (pnl, torch.stack(path, 1)) if keep_path else pnl


# ------------------------------------------------------------------ stratégies classiques
def delta_only(st):
    return st["delta1"], torch.zeros_like(st["S"])


def ratio_hedge(kind="gamma", static=False, band=0.0, cap=3.0):
    """Delta-gamma ou delta-vega. static : nombre d'options fixé au premier pas. band : on ne retraite
    l'option que si l'écart à la cible dépasse `band` (en nombre d'options, relatif au notionnel)."""
    memo = {}

    def f(st):
        num = st["gamma1"] if kind == "gamma" else st["vega1"]
        den = st["gamma2"] if kind == "gamma" else st["vega2"]
        target = torch.clamp(num / torch.clamp(den, min=1e-8), 0.0, cap)
        if static:
            if st["k"] == 0:
                memo["n2"] = target
            n2 = memo["n2"]
        elif band > 0:
            n2 = torch.where(torch.abs(target - st["p2"]) > band, target, st["p2"]) if st["k"] > 0 else target
        else:
            n2 = target
        return st["delta1"] - n2 * st["delta2"], n2
    return f


CLASSICS = {"delta": delta_only}
for kind in ("gamma", "vega"):
    CLASSICS[f"delta-{kind}"] = ratio_hedge(kind)
    CLASSICS[f"delta-{kind} statique"] = ratio_hedge(kind, static=True)
    for b in (0.05, 0.1, 0.2, 0.4):
        CLASSICS[f"delta-{kind} bande {b}"] = ratio_hedge(kind, band=b)
