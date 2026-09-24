"""Deep hedger pour le call up-and-out, ancré sur « call spread + delta barrière décalé de 5 % »."""
import os, sys, pickle, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "robust_hedging"))
from barrier_lib import *
from robust_lib import simulate
from run_methods import M3P

OUT = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT, exist_ok=True)
ANCHOR_SHIFT, ANCHOR_Q = 0.05, 1.0


class BarrierHedger(torch.nn.Module):
    """position = ancre (delta barrière décalé, moins le delta du call spread) + correction apprise."""
    def __init__(self, hidden=48):
        super().__init__()
        self.net = make_net(8, hidden, 1, zero_last=True)
        self.anchor = barrier_delta(ANCHOR_SHIFT)

    def forward(self, st):
        a = self.anchor(st)
        dist = torch.log(st["H"] / st["S"])
        x = torch.stack([torch.log(st["S"] / st["K"]), dist, torch.full_like(a, st["tau"] / T), st["sig"],
                         st["alive"], st["pos"] - a, a, st["frate"]], 1)
        c = self.net(x)[:, 0]
        self.last_corr = c
        return a + c


def sim_barrier(cal, m, step_h, rng, prior=M3P):
    """Heston randomisé + franchissements de barrière entre deux pas tirés par pont brownien."""
    n, dt = HORIZON_D * 24 // step_h, step_h / (24 * 365)
    p = sample_params(cal, m, rng, prior)
    ep = simulate(p, n, dt, rng)
    S = ep["S"].numpy(); v = ep["v"].numpy()
    K = np.exp(rng.uniform(np.log(0.93), np.log(1.07), m)); H = rng.uniform(1.12, 1.30, m)
    var = np.maximum(p["c"][:, None] * v[:, :-1], 1e-4) * dt
    lo, hi = np.log(H[:, None] / S[:, :-1]), np.log(H[:, None] / S[:, 1:])
    p_cross = np.where((lo > 0) & (hi > 0), np.exp(-2 * lo * hi / var), 1.0)
    crossed = rng.random(p_cross.shape) < p_cross
    alive = np.ones_like(S)
    alive[:, 1:] = np.cumprod(~crossed, axis=1)
    to = lambda a: torch.tensor(a, dtype=torch.float32)
    ST = S[:, -1]
    ep.update(K=to(K), H=to(H), alive=to(alive),
              payoff=to(alive[:, -1] * np.maximum(ST - K, 0.0)),
              vanilla_K=to(np.maximum(ST - K, 0.0)), vanilla_H=to(np.maximum(ST - H, 0.0)),
              monitor_dt=1 / (24 * 365))
    finalize(ep)
    return ep


def train_barrier(cal, step_h, seed=0, epochs=None, batch=None, lr=1e-3, reg=10.0):
    epochs = epochs or (300 if step_h == 24 else 200)
    batch = batch or (16_000 if step_h == 24 else 12_000)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = BarrierHedger()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 10)
    for _ in range(epochs):
        ep = sim_barrier(cal, batch, step_h, rng)
        corr = []

        def pol(st):
            out = net(st); corr.append(net.last_corr ** 2); return out

        L = -hedge_pnl_b(pol, ep, spread_qty=ANCHOR_Q)
        obj = L[L >= torch.quantile(L, 0.95)].mean() + reg * torch.stack(corr).mean()
        opt.zero_grad(); obj.backward(); opt.step(); sched.step()
    return net


def subset(ep, mask):
    m = torch.as_tensor(np.asarray(mask))
    return {k: (v[m] if torch.is_tensor(v) else v) for k, v in ep.items()}


LAMBDAS = {"B10": 10.0, "B3": 3.0, "B1": 1.0}
LOW = {"B03": 0.3, "B01": 0.1}
ALL_LAMBDAS = {**LAMBDAS, **LOW}


def run(years, start, end, seed=0, tag="", lambdas=LAMBDAS):
    mkt = load_market()
    res = {}
    for sh in (24, 4):
        ep, meta = real_barrier_episodes(mkt, sh, start, end)
        r = {"meta": meta}
        with torch.no_grad():
            r["ancre"] = hedge_pnl_b(barrier_delta(ANCHOR_SHIFT), ep, spread_qty=ANCHOR_Q).numpy()
            r["delta barrière"] = hedge_pnl_b(barrier_delta(0.0), ep).numpy()
            r["delta barrière décalé"] = hedge_pnl_b(barrier_delta(ANCHOR_SHIFT), ep).numpy()
            r["call spread seul"] = hedge_pnl_b(no_hedge, ep, spread_qty=1.0).numpy()
            r["sans couverture"] = hedge_pnl_b(no_hedge, ep).numpy()
        for k in lambdas:
            r[k] = np.zeros(len(meta))
        for y in years:
            t0 = time.time()
            mask = (meta.year == y).to_numpy(); sub = subset(ep, mask)
            cal = pooled_calibration(mkt, f"{y}-01-01")
            for k, lam in lambdas.items():
                net = train_barrier(cal, sh, seed, reg=lam)
                with torch.no_grad():
                    r[k][mask] = hedge_pnl_b(net, sub, spread_qty=ANCHOR_Q).numpy()
                torch.save(net.state_dict(), f"{OUT}/{k}{tag}_s{seed}_{sh}h_{y}.pt")
            print(f"{sh}h {y} {time.time() - t0:.0f}s",
                  {k: round(cvar_np(r[k][mask]) / cvar_np(r["ancre"][mask]), 3) for k in lambdas}, flush=True)
        res[sh] = r
    pickle.dump(res, open(f"{OUT}/BARRIER{tag}_s{seed}.pkl", "wb"))
    return res


if __name__ == "__main__":
    seed = int(os.environ.get("SEED", 0))
    if os.environ.get("PHASE") == "test":
        lam = {os.environ["CHOSEN"]: ALL_LAMBDAS[os.environ["CHOSEN"]]}
        run([2025, 2026], "2025-01-01", "2026-09-30", seed, tag="_TEST", lambdas=lam)
    elif os.environ.get("PHASE") == "low":
        run([2022, 2023, 2024], "2022-01-01", "2024-12-31", seed, tag="_low", lambdas=LOW)
    else:
        run([2022, 2023, 2024], "2022-01-01", "2024-12-31", seed)
