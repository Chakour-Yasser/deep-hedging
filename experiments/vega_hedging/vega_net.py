"""Deep hedger à deux instruments (perpétuel + option longue), ancré sur le delta-vega statique."""
import os, sys, pickle, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "robust_hedging"))
from vega_lib import *
from robust_lib import mirror_episodes, cvar_np, sample_params, simulate, pooled_calibration
from run_methods import M3P  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "results")


class VegaHedger(torch.nn.Module):
    """(p1, p2) = ancre delta-vega statique + corrections apprises (dernière couche nulle)."""
    def __init__(self, hidden=48):
        super().__init__()
        self.net = make_net(9, hidden, 2, zero_last=True)

    def forward(self, st):
        if st["k"] == 0:                                    # le nombre d'options de l'ancre est fixé au départ
            self.n2 = torch.clamp(st["vega1"] / torch.clamp(st["vega2"], min=1e-8), 0.0, 3.0)
        a2 = self.n2
        a1 = st["delta1"] - a2 * st["delta2"]
        x = torch.stack([torch.log(st["S"] / st["K"]), torch.full_like(st["S"], st["tau1"] / T), st["sig1"],
                         st["sig2"], torch.log(st["S"] / st["K2"]), st["tau2"] * 4, st["p1"] - a1, st["p2"] - a2,
                         st["frate"]], 1)
        c = self.net(x)
        self.last_corr = c
        return a1 + c[:, 0], a2 + c[:, 1]


def anchor_policy():
    return ratio_hedge("vega", static=True)


def sim_vega(cal, m, rng, prior=M3P):
    """Trajectoires Heston randomisées + une option longue : vol implicite amortie (structure par terme)."""
    n, dt = HORIZON_D, 1 / 365
    ep = simulate(sample_params(cal, m, rng, prior), n, dt, rng)
    v = ep["v"].numpy()
    theta = np.median(v[:, 0])
    beta = rng.uniform(0.4, 1.0, m)[:, None]                 # la vol longue bouge moins que la courte
    ratio = rng.uniform(0.85, 1.15, m)[:, None]              # niveau relatif (structure par terme, smile)
    iv2 = ratio * np.sqrt(np.maximum(theta + beta * (v - theta), 0.01))
    tau2_0 = T + rng.uniform(28, 70, m) / 365
    tau2 = tau2_0[:, None] - np.arange(n + 1)[None, :] * dt
    K2 = np.exp(rng.uniform(-0.05, 0.05, m))
    to = lambda a: torch.tensor(a, dtype=torch.float32)
    ep.update(iv2=to(iv2), tau2=to(tau2), K2=to(K2))
    return ep


def train_vega(cal, seed=0, epochs=300, batch=12_000, lr=1e-3, reg=10.0, spread_vol=0.005):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = VegaHedger()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 10)
    for _ in range(epochs):
        ep = sim_vega(cal, batch, rng)
        corr = []

        def pol(st):
            out = net(st); corr.append((net.last_corr ** 2).sum(1)); return out

        L = -hedge_pnl2(pol, ep, spread_vol=spread_vol)
        obj = L[L >= torch.quantile(L, 0.95)].mean() + reg * torch.stack(corr).mean()
        opt.zero_grad(); obj.backward(); opt.step(); sched.step()
    return net


def fine_tune_vega(net, ep, reg, epochs=150, batch=4096, lr=3e-4, seed=0, spread_vol=0.005):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    N = ep["S"].shape[0]
    for _ in range(epochs):
        idx = torch.randint(0, N, (min(batch, N),), generator=g)
        sub = {k: (v[idx] if torch.is_tensor(v) else v) for k, v in ep.items()}
        corr = []

        def pol(st):
            out = net(st); corr.append((net.last_corr ** 2).sum(1)); return out

        L = -hedge_pnl2(pol, sub, spread_vol=spread_vol)
        obj = L[L >= torch.quantile(L, 0.95)].mean() + reg * torch.stack(corr).mean()
        opt.zero_grad(); obj.backward(); opt.step()
    return net


def mirror_vega(ep):
    """Miroir des trajectoires (rendements inversés, correction d'Itô), options inchangées : le prix de
    l'option longue est recalculé sur le spot miroir par state_at."""
    out = mirror_episodes({k: v for k, v in ep.items() if k not in ("K2", "tau2", "iv2")})
    for k in ("K2", "tau2", "iv2"):
        out[k] = torch.cat([ep[k], ep[k]])
    return out


def subset(ep, mask):
    m = torch.as_tensor(np.asarray(mask))
    return {k: (v[m] if torch.is_tensor(v) else v) for k, v in ep.items()}


def run(years, start, end, seed=0, tag=""):
    mkt = load_market()
    hedge = pd.read_pickle(f"{VCACHE}/hedge_options_weekly.pkl")
    ep, meta = build_episodes(mkt, hedge, start, end)
    res = {k: np.zeros(len(meta)) for k in ("V1", "V2", "V3")}
    with torch.no_grad():
        res["delta"] = hedge_pnl2(delta_only, ep).numpy()
        res["ancre"] = hedge_pnl2(anchor_policy(), ep).numpy()
    for y in years:
        t0 = time.time()
        mask = (meta.year == y).to_numpy(); sub = subset(ep, mask)
        cal = pooled_calibration(mkt, f"{y}-01-01")
        past, _ = build_episodes(mkt, hedge, "2021-03-25", f"{y - 1}-12-03")
        months = (pd.Timestamp(f"{y}-01-01", tz="UTC") - pd.Timestamp("2021-03-25", tz="UTC")).days / 30.4
        nets = {"V1": train_vega(cal, seed, reg=10.0), "V2": train_vega(cal, seed, reg=3.0)}
        v3 = VegaHedger(); v3.load_state_dict(nets["V1"].state_dict())
        nets["V3"] = fine_tune_vega(v3, mirror_vega(past), reg=360.0 / months, seed=seed)
        with torch.no_grad():
            for k, n in nets.items():
                res[k][mask] = hedge_pnl2(n, sub).numpy()
                torch.save(n.state_dict(), f"{OUT}/{k}{tag}_s{seed}_{y}.pt")
        print(y, f"{time.time() - t0:.0f}s", {k: round(cvar_np(res[k][mask]) / cvar_np(res["ancre"][mask]), 3)
                                              for k in nets}, flush=True)
    res["meta"] = meta
    pickle.dump(res, open(f"{OUT}/VEGA{tag}_s{seed}.pkl", "wb"))


if __name__ == "__main__":
    seed = int(os.environ.get("SEED", 0))
    if os.environ.get("PHASE") == "test":
        run([2025, 2026], "2025-01-01", "2026-09-30", seed, tag="_TEST")
    else:
        run([2022, 2023, 2024], "2022-01-01", "2024-12-31", seed)
