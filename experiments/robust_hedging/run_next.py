"""Étape suivante : ancre classique walk-forward (N1), + ajustement fin réel (N2), delta + ajustement fin (N3)."""
import sys, os, pickle, time, json
sys.path.insert(0, os.path.dirname(__file__))
from robust_lib import *
from run_methods import M3P, REGIMES, EPOCHS, BATCH, OUT

def run(which, years, start, end, seed=0, tag=""):
    mkt = load_market()
    res = {k: {} for k in which}
    res["classique_wf"], res["delta"], res["choix"] = {}, {}, {}
    for reg, (sh, cost) in REGIMES.items():
        ep, meta = real_episodes(mkt, sh, start, end)
        for k in which + ["classique_wf", "delta"]:
            res[k][reg] = np.zeros(len(meta))
        res["meta_" + reg] = meta
        with torch.no_grad():
            res["delta"][reg] = hedge_pnl(delta_policy, ep, cost).numpy()
        for y in years:
            t0 = time.time()
            mask = (meta["year"] == y).to_numpy(); sub = subset(ep, mask)
            spec, _ = choose_classical_walkforward(mkt, sh, cost, y)
            res["choix"][(reg, y)] = spec
            with torch.no_grad():
                res["classique_wf"][reg][mask] = hedge_pnl(classical_policy(spec, cost), sub, cost).numpy()
            past, _ = past_real_episodes(mkt, sh, y)
            cal = pooled_calibration(mkt, f"{y}-01-01")
            if "N1" in which or "N2" in which:
                kw = dict(use_funding=True, anchor=spec, cost=cost)
                net = train(cal, M3P, sh, seed=seed, epochs=EPOCHS[sh], batch=BATCH[sh], net_kw=kw, reg=10.0,
                            cost=cost, mkt=mkt, end=f"{y}-01-01")
                with torch.no_grad():
                    res["N1"][reg][mask] = hedge_pnl(net, sub, cost).numpy()
                torch.save(net.state_dict(), f"{OUT}/N1{tag}_s{seed}_{reg}_{y}.pt")
                if "N2" in which:
                    fine_tune_real(net, past, cost, seed=seed)
                    with torch.no_grad():
                        res["N2"][reg][mask] = hedge_pnl(net, sub, cost).numpy()
                    torch.save(net.state_dict(), f"{OUT}/N2{tag}_s{seed}_{reg}_{y}.pt")
            if "N3" in which:
                net = Hedger(use_funding=True)
                src = f"{OUT}/M5c_reg10_s{seed}_{reg}_{y}.pt" if y <= 2024 else f"{OUT}/TEST_M5c_reg10_s{seed}_{reg}_{y}.pt"
                net.load_state_dict(torch.load(src))
                fine_tune_real(net, past, cost, seed=seed)
                with torch.no_grad():
                    res["N3"][reg][mask] = hedge_pnl(net, sub, cost).numpy()
                torch.save(net.state_dict(), f"{OUT}/N3{tag}_s{seed}_{reg}_{y}.pt")
            if "N4" in which:
                net = Hedger(use_funding=True)
                src = f"{OUT}/M5c_reg10_s{seed}_{reg}_{y}.pt" if y <= 2024 else f"{OUT}/TEST_M5c_reg10_s{seed}_{reg}_{y}.pt"
                net.load_state_dict(torch.load(src))
                fine_tune_early_stop(net, mkt, sh, cost, y, seed=seed)
                res.setdefault("epochs_N4", {})[(reg, y)] = net.fine_tune_epochs
                with torch.no_grad():
                    res["N4"][reg][mask] = hedge_pnl(net, sub, cost).numpy()
                torch.save(net.state_dict(), f"{OUT}/N4{tag}_s{seed}_{reg}_{y}.pt")
            for key, rg in (("N5", 10.0), ("N6", 30.0)):
                if key in which:
                    net = Hedger(use_funding=True)
                    src = f"{OUT}/M5c_reg10_s{seed}_{reg}_{y}.pt" if y <= 2024 else f"{OUT}/TEST_M5c_reg10_s{seed}_{reg}_{y}.pt"
                    net.load_state_dict(torch.load(src))
                    fine_tune_real(net, mirror_episodes(past), cost, seed=seed, reg=rg)
                    with torch.no_grad():
                        res[key][reg][mask] = hedge_pnl(net, sub, cost).numpy()
                    torch.save(net.state_dict(), f"{OUT}/{key}{tag}_s{seed}_{reg}_{y}.pt")
            if "N7" in which:
                months = (pd.Timestamp(f"{y}-01-01", tz="UTC") - pd.Timestamp("2021-03-25", tz="UTC")).days / 30.4
                lam_y = 360.0 / months                       # a priori de poids fixe, données de poids croissant
                res.setdefault("lambda_N7", {})[(reg, y)] = lam_y
                net = Hedger(use_funding=True)
                src = f"{OUT}/M5c_reg10_s{seed}_{reg}_{y}.pt" if y <= 2024 else f"{OUT}/TEST_M5c_reg10_s{seed}_{reg}_{y}.pt"
                net.load_state_dict(torch.load(src))
                fine_tune_real(net, mirror_episodes(past), cost, seed=seed, reg=lam_y)
                with torch.no_grad():
                    res["N7"][reg][mask] = hedge_pnl(net, sub, cost).numpy()
                torch.save(net.state_dict(), f"{OUT}/N7{tag}_s{seed}_{reg}_{y}.pt")
            print(f"{which} {reg} {y} choix={spec} {time.time() - t0:.0f}s", flush=True)
    pickle.dump(res, open(f"{OUT}/NEXT_{'_'.join(which)}{tag}_s{seed}.pkl", "wb"))

if __name__ == "__main__":
    which = sys.argv[1].split(",")
    seed = int(os.environ.get("SEED", 0))
    if os.environ.get("PHASE") == "test":
        run(which, [2025, 2026], "2025-01-01", "2026-09-30", seed, tag="_TEST")
    else:
        run(which, [2022, 2023, 2024], "2022-01-01", "2024-12-31", seed)
