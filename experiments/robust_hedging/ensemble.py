"""Évalue un ensemble (moyenne des positions de plusieurs seeds) à partir des réseaux sauvegardés."""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(__file__))
from robust_lib import *
from run_methods import METHODS, REGIMES, OUT


class Ensemble(torch.nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)

    def forward(self, st):
        return torch.stack([n(st) for n in self.nets]).mean(0)


def load_net(method, seed, reg_name, year, band=0.0, prefix=None):
    spec = METHODS[method]
    net = Hedger(**{**spec["net_kw"], "band": band})
    net.load_state_dict(torch.load(f"{OUT}/{prefix or method}_s{seed}_{reg_name}_{year}.pt"))
    return net.eval()


def eval_ensemble(method, seeds, years, start, end, tag, bands=None, prefix=None):
    mkt = load_market()
    res = {}
    for reg_name, (sh, cost) in REGIMES.items():
        ep, meta = real_episodes(mkt, sh, start, end)
        pnl = np.zeros(len(meta))
        for y in years:
            b = (bands or {}).get((reg_name, y), 0.0)
            ens = Ensemble([load_net(method, s, reg_name, y, b, prefix) for s in seeds])
            mask = (meta["year"] == y).to_numpy()
            with torch.no_grad():
                pnl[mask] = hedge_pnl(ens, subset(ep, mask), cost).numpy()
        res[reg_name] = pnl
    pickle.dump(res, open(f"{OUT}/{tag}.pkl", "wb"))
    return res


if __name__ == "__main__":
    eval_ensemble("M5b_reg3", [0, 1, 2], [2022, 2023, 2024], "2022-01-01", "2024-12-31", "E_M5b_reg3_ens3_s")
