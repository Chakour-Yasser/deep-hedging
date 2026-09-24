"""Test final de V4 (lambda = 1) : 3 seeds, walk-forward 2025 et 2026, ensemble."""
import pickle
from vega_net import *

class Ens(torch.nn.Module):
    def __init__(self, nets):
        super().__init__(); self.nets = torch.nn.ModuleList(nets)
    def forward(self, st):
        outs = [n(st) for n in self.nets]
        return torch.stack([o[0] for o in outs]).mean(0), torch.stack([o[1] for o in outs]).mean(0)

if __name__ == "__main__":
    mkt = load_market(); hedge = pd.read_pickle(f"{VCACHE}/hedge_options_weekly.pkl")
    ep, meta = build_episodes(mkt, hedge, "2025-01-01", "2026-09-30")
    res = {"meta": meta}
    with torch.no_grad():
        for sv in (0.0025, 0.005, 0.01):
            res[("delta", sv)] = hedge_pnl2(delta_only, ep, spread_vol=sv).numpy()
            res[("ancre", sv)] = hedge_pnl2(anchor_policy(), ep, spread_vol=sv).numpy()
            res[("vega dynamique", sv)] = hedge_pnl2(ratio_hedge("vega"), ep, spread_vol=sv).numpy()
    nets = {}
    for y in (2025, 2026):
        cal = pooled_calibration(mkt, f"{y}-01-01")
        nets[y] = []
        for s in (0, 1, 2):
            n = train_vega(cal, s, reg=1.0)
            torch.save(n.state_dict(), f"{OUT}/V4_TEST_s{s}_{y}.pt")
            nets[y].append(n.eval())
        print(y, "entraîné", flush=True)
    for sv in (0.0025, 0.005, 0.01):
        p = np.zeros(len(meta))
        for y in (2025, 2026):
            m = (meta.year == y).to_numpy()
            with torch.no_grad():
                p[m] = hedge_pnl2(Ens(nets[y]), subset(ep, m), spread_vol=sv).numpy()
        res[("V4", sv)] = p
    pickle.dump(res, open(f"{OUT}/VEGA_TEST.pkl", "wb"))
