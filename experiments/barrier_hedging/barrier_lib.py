"""Couverture d'un call up-and-out vendu, sur trajectoires réelles BTC/ETH.

Barrière surveillée chaque heure sur le perpétuel réel ; couverture tous les `step_h` heures au perpétuel,
éventuellement complétée par un call spread statique K-H acheté au départ. Tout est normalisé par S0.
"""
import os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "robust_hedging"))
from robust_lib import (load_market, HORIZON_D, T, SQRT2, cvar_np, make_net, bs_call_t, bs_delta_t,
                     pooled_calibration, sample_params, block_boot_diff)

PERP_COST = 0.0005
OPT_FEE, OPT_FEE_CAP = 0.0003, 0.125
STRIKES = (0.95, 1.0, 1.05)
BARRIERS = (1.15, 1.25)
BGK = 0.5826


def Phi(x):
    return 0.5 * (1 + torch.erf(x / SQRT2))


def uo_call(S, K, H, tau, sig):
    """Call up-and-out (K < H), monitoring continu, r = 0 (Reiner-Rubinstein, forme de Haug)."""
    sd = torch.clamp(sig * torch.sqrt(torch.clamp(torch.as_tensor(tau, dtype=S.dtype), min=1e-8)), min=1e-6)
    mu = -0.5                                          # (b - sigma^2/2) / sigma^2 avec b = 0
    x1 = torch.log(S / K) / sd + (1 + mu) * sd
    x2 = torch.log(S / H) / sd + (1 + mu) * sd
    y1 = torch.log(H ** 2 / (S * K)) / sd + (1 + mu) * sd
    y2 = torch.log(H / S) / sd + (1 + mu) * sd
    A = S * Phi(x1) - K * Phi(x1 - sd)
    B = S * Phi(x2) - K * Phi(x2 - sd)
    C = S * (H / S) ** (2 * (mu + 1)) * Phi(-y1) - K * (H / S) ** (2 * mu) * Phi(-y1 + sd)
    D = S * (H / S) ** (2 * (mu + 1)) * Phi(-y2) - K * (H / S) ** (2 * mu) * Phi(-y2 + sd)
    return torch.where(S >= H, torch.zeros_like(S), torch.clamp(A - B + C - D, min=0.0))


def uo_delta(S, K, H, tau, sig, h=1e-3):
    return (uo_call(S * (1 + h), K, H, tau, sig) - uo_call(S * (1 - h), K, H, tau, sig)) / (2 * h * S)


def bgk_barrier(H, sig, monitor_dt):
    """Barrière continue équivalente à une surveillance discrète de pas monitor_dt (Broadie-Glasserman-Kou)."""
    return H * torch.exp(BGK * sig * np.sqrt(monitor_dt))


# ------------------------------------------------------------------ épisodes réels
def real_barrier_episodes(mkt, step_h, start, end, strikes=STRIKES, barriers=BARRIERS, curs=("BTC", "ETH")):
    n = HORIZON_D * 24 // step_h
    parts, metas = [], []
    for cur in curs:
        df = mkt[cur]
        Sh = df["S"].to_numpy()
        starts = pd.date_range(pd.Timestamp(start, tz="UTC") + pd.Timedelta(hours=8), pd.Timestamp(end, tz="UTC"), freq="D")
        pos0 = df.index.get_indexer(starts)
        ok = (pos0 >= 0) & (pos0 + HORIZON_D * 24 < len(df))
        pos0, starts = pos0[ok], starts[ok]
        hours = pos0[:, None] + np.arange(HORIZON_D * 24 + 1)[None, :]
        Sp = Sh[hours] / Sh[pos0][:, None]                              # trajectoire horaire normalisée
        runmax = np.maximum.accumulate(Sp[:, 1:], axis=1)               # max depuis le départ (heures 1..)
        grid = step_h * np.arange(n + 1)
        S = Sp[:, grid]
        v = df["v"].to_numpy()[pos0[:, None] + grid[None, :]]
        C = df["C"].to_numpy()[pos0[:, None] + grid[None, :]]
        fr = df["frate"].to_numpy()[pos0[:, None] + grid[None, :]][:, :n]
        settle = df["settle"].to_numpy()[pos0 + HORIZON_D * 24] / Sh[pos0]
        settle = np.where(np.isnan(settle), Sp[:, -1], settle)
        for K in strikes:
            for H in barriers:
                # vivant au pas k si le max horaire sur (0, k*step_h] est resté sous H
                alive = np.ones_like(S)
                alive[:, 1:] = (runmax[:, grid[1:] - 1] < H).astype(float)
                alive_T = (runmax[:, -1] < H) & (settle < H)
                parts.append(dict(S=S, v=v, fund=np.diff(C, axis=1), frate=fr, alive=alive,
                                  K=np.full(len(S), K), H=np.full(len(S), H),
                                  payoff=np.where(alive_T, np.maximum(settle - K, 0.0), 0.0),
                                  vanilla_K=np.maximum(settle - K, 0.0), vanilla_H=np.maximum(settle - H, 0.0)))
                metas.append(pd.DataFrame({"cur": cur, "start": starts, "K": K, "H": H, "year": starts.year,
                                           "knocked": ~alive_T}))
    ep = {k: torch.tensor(np.concatenate([p[k] for p in parts]), dtype=torch.float32) for k in parts[0]}
    ep["n"], ep["dt"], ep["monitor_dt"] = n, step_h / (24 * 365), 1 / (24 * 365)
    finalize(ep)
    return ep, pd.concat(metas, ignore_index=True)


def finalize(ep):
    """Primes au départ (DVOL) : barrière vendue, et call spread K-H pour les stratégies statiques."""
    sig0 = torch.sqrt(ep["v"][:, 0]); one = torch.ones_like(sig0)
    Hc = bgk_barrier(ep["H"], sig0, ep["monitor_dt"])
    ep["prem"] = uo_call(one, ep["K"], Hc, T, sig0)
    cK, cH = bs_call_t(one, ep["K"], T, sig0 ** 2), bs_call_t(one, ep["H"], T, sig0 ** 2)
    fee = lambda c: torch.minimum(OPT_FEE * one, OPT_FEE_CAP * c)
    ep["spread_price"] = cK - cH
    ep["spread_cost"] = fee(cK) + fee(cH)                                # frais Deribit sur les deux jambes


# ------------------------------------------------------------------ moteur de P&L
def hedge_pnl_b(policy, ep, cost=PERP_COST, spread_qty=0.0, keep_path=False, opt_spread_vol=0.005):
    """P&L du vendeur du call up-and-out.

    policy(st) -> position au perpétuel. spread_qty (0 ou 1, ou tenseur) : call spread K-H acheté au départ
    (prix Black-Scholes au DVOL + frais + demi-spread opt_spread_vol x vega), tenu jusqu'à l'échéance."""
    S, n, dt = ep["S"], ep["n"], ep["dt"]
    m = S.shape[0]
    q = torch.as_tensor(spread_qty, dtype=torch.float32) * torch.ones(m)
    sig0 = torch.sqrt(ep["v"][:, 0]); one = torch.ones_like(sig0)
    vega = lambda K: one * torch.exp(-0.5 * ((torch.log(one / K) + 0.5 * sig0 ** 2 * T) / (sig0 * np.sqrt(T))) ** 2) \
        / np.sqrt(2 * np.pi) * np.sqrt(T)
    opt_cost = q * (ep["spread_cost"] + opt_spread_vol * (vega(ep["K"]) + vega(ep["H"])))
    cash = ep["prem"] - q * ep["spread_price"] - opt_cost
    pos = torch.zeros(m)
    path = []
    for k in range(n):
        tau = T - k * dt
        sig = torch.sqrt(ep["v"][:, k])
        st = dict(k=k, n=n, S=S[:, k], K=ep["K"], H=ep["H"], tau=tau, sig=sig, v=ep["v"][:, k], pos=pos,
                  alive=ep["alive"][:, k], frate=ep["frate"][:, k], q=q, monitor_dt=ep["monitor_dt"])
        d = policy(st)
        tr = d - pos
        cash = cash - tr * S[:, k] - cost * torch.abs(tr) * S[:, k] - d * S[:, k] * ep["fund"][:, k]
        pos = d
        if keep_path:
            path.append(d)
    pnl = cash + pos * S[:, -1] - ep["payoff"] + q * (ep["vanilla_K"] - ep["vanilla_H"])
    return (pnl, torch.stack(path, 1)) if keep_path else pnl


# ------------------------------------------------------------------ stratégies classiques
def spread_delta(st):
    tau = st["tau"]
    return bs_delta_t(torch.log(st["S"] / st["K"]), tau, st["v"]) - bs_delta_t(torch.log(st["S"] / st["H"]), tau, st["v"])


def barrier_delta(shift=0.0):
    """Delta de la formule up-and-out (barrière corrigée BGK), barrière décalée de `shift` pour le calcul
    (astuce de desk : lisser le delta près de la barrière). Zéro après knock-out. Si un call spread est
    détenu, on retire son delta."""
    def f(st):
        Hc = bgk_barrier(st["H"], st["sig"], st["monitor_dt"]) * (1 + shift)
        d = uo_delta(st["S"], st["K"], Hc, st["tau"], st["sig"]) * st["alive"]
        return d - st["q"] * spread_delta(st)
    return f


def vanilla_delta(st):
    return bs_delta_t(torch.log(st["S"] / st["K"]), st["tau"], st["v"]) * st["alive"] - st["q"] * spread_delta(st)


def no_hedge(st):
    return torch.zeros_like(st["S"])


SHIFTS = (0.0, 0.02, 0.05, 0.1, 0.2)


def classics():
    """(nom, politique, quantité de call spread)"""
    out = [("sans couverture", no_hedge, 0.0), ("delta vanille", vanilla_delta, 0.0),
           ("call spread seul", no_hedge, 1.0)]
    for s in SHIFTS:
        out.append((f"delta barrière, décalage {s:.0%}", barrier_delta(s), 0.0))
        out.append((f"call spread + delta barrière, décalage {s:.0%}", barrier_delta(s), 1.0))
    return out
