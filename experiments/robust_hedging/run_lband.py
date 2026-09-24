"""Réseau à bande apprise : LB1 (simulation), LB2 (+ ajustement réel miroir, lambda adaptatif), LB3 (+ ajustement, lambda 10)."""
import sys, os, pickle, time, copy
sys.path.insert(0, os.path.dirname(__file__))
from robust_lib import *
from run_methods import M3P, REGIMES, EPOCHS, BATCH, OUT

def run(years, start, end, seed=0, tag=""):
    mkt = load_market()
    res = {k: {} for k in ("LB1", "LB2", "LB3")}
    res["b_moyen"] = {}
    for reg, (sh, cost) in REGIMES.items():
        ep, meta = real_episodes(mkt, sh, start, end)
        for k in ("LB1", "LB2", "LB3"):
            res[k][reg] = np.zeros(len(meta))
        res["meta_" + reg] = meta
        for y in years:
            t0 = time.time()
            mask = (meta["year"] == y).to_numpy(); sub = subset(ep, mask)
            cal = pooled_calibration(mkt, f"{y}-01-01")
            kw = dict(use_funding=True, mode="lband", cost=cost)
            net = train(cal, M3P, sh, seed=seed, epochs=EPOCHS[sh], batch=BATCH[sh], net_kw=kw, reg=10.0,
                        cost=cost, mkt=mkt, end=f"{y}-01-01")
            past, _ = past_real_episodes(mkt, sh, y)
            months = (pd.Timestamp(f"{y}-01-01", tz="UTC") - pd.Timestamp("2021-03-25", tz="UTC")).days / 30.4
            nets = {"LB1": net}
            for k, lam in (("LB2", 360.0 / months), ("LB3", 10.0)):
                n2 = Hedger(**kw); n2.load_state_dict(net.state_dict())
                fine_tune_real(n2, mirror_episodes(past), cost, seed=seed, reg=lam)
                nets[k] = n2
            with torch.no_grad():
                for k, n in nets.items():
                    pnl, _ = hedge_pnl(n, sub, cost, keep_path=True)
                    res[k][reg][mask] = pnl.numpy()
                    torch.save(n.state_dict(), f"{OUT}/{k}{tag}_s{seed}_{reg}_{y}.pt")
                    res["b_moyen"][(k, reg, y)] = float(n.last_b.mean())
            print(f"{reg} {y} {time.time() - t0:.0f}s  b moyen " +
                  " ".join(f"{k}={res['b_moyen'][(k, reg, y)]:.4f}" for k in nets), flush=True)
    pickle.dump(res, open(f"{OUT}/LBAND{tag}_s{seed}.pkl", "wb"))

if __name__ == "__main__":
    seed = int(os.environ.get("SEED", 0))
    if os.environ.get("PHASE") == "test":
        run([2025, 2026], "2025-01-01", "2026-09-30", seed, tag="_TEST")
    else:
        run([2022, 2023, 2024], "2022-01-01", "2024-12-31", seed)
