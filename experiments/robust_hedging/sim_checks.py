"""Mondes synthétiques où l'on connaît la réponse : le réseau doit coller au delta quand le delta est optimal."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from robust_lib import *

def gbm_world(vol, n, dt, m=40_000, seed=123):
    """Black-Scholes pur : vol constante, pas de saut, pas de funding. Le delta y est optimal (à coût nul)."""
    rng = np.random.default_rng(seed)
    p = dict(kappa=np.full(m, 1.0), theta=np.full(m, vol ** 2), xi=np.zeros(m), rho=np.zeros(m),
             c=np.ones(m), v0=np.full(m, vol ** 2), mu=np.zeros(m), lam=np.zeros(m), f=np.zeros(m))
    return simulate(p, n, dt, rng)

def compare_in_bs(net, step_h, cost, vols=(0.3, 0.6, 1.0)):
    n, dt = HORIZON_D * 24 // step_h, step_h / (24 * 365)
    rows = []
    for vol in vols:
        ep = gbm_world(vol, n, dt)
        with torch.no_grad():
            pd_, path_d = hedge_pnl(delta_policy, ep, cost, keep_path=True)
            pn_, path_n = hedge_pnl(net, ep, cost, keep_path=True)
        rows.append(dict(vol=vol, cvar_delta=cvar_np(pd_.numpy()) * 100, cvar_net=cvar_np(pn_.numpy()) * 100,
                         ratio=cvar_np(pn_.numpy()) / cvar_np(pd_.numpy()),
                         ecart_position_moyen=float((path_n - path_d).abs().mean())))
    return pd.DataFrame(rows)
