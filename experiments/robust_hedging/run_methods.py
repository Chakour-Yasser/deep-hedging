"""Compare les méthodes candidates sur la validation 2022-2024 (walk-forward annuel)."""
import sys, pickle, time, os
sys.path.insert(0, os.path.dirname(__file__))
from robust_lib import *

OUT = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT, exist_ok=True)

REGIMES = {"A_1j_5bps": (24, 0.0005), "B_4h_5bps": (4, 0.0005), "C_4h_30bps": (4, 0.003)}
EPOCHS = {24: 300, 4: 200}
BATCH = {24: 16_000, 4: 12_000}

BASE_DR = dict(dr=True, rho_range=(-0.7, 0.5), c_range=(0.5, 1.1))
METHODS = {
    "M0_calibre":        dict(prior=dict(dr=False), net_kw={}),
    "M1_DR":             dict(prior=BASE_DR, net_kw={}),
    "M2_DR_sauts_drift": dict(prior={**BASE_DR, "jumps": True, "mu_sd": 0.5}, net_kw={}),
    "M3_M2_funding":     dict(prior={**BASE_DR, "jumps": True, "mu_sd": 0.5, "funding": True},
                              net_kw=dict(use_funding=True)),
    "M4_M3_gated":       dict(prior={**BASE_DR, "jumps": True, "mu_sd": 0.5, "funding": True},
                              net_kw=dict(use_funding=True, mode="gated")),
    "M5_M3_reg":         dict(prior={**BASE_DR, "jumps": True, "mu_sd": 0.5, "funding": True},
                              net_kw=dict(use_funding=True), reg=1.0),
    "M6_M3_cvarnorm":    dict(prior={**BASE_DR, "jumps": True, "mu_sd": 0.5, "funding": True},
                              net_kw=dict(use_funding=True), loss="cvar_norm"),
}
M3P = {**BASE_DR, "jumps": True, "mu_sd": 0.5, "funding": True}
FHS = dict(gen="fhs", vscale=(0.4, 1.6))
LONG = {24: 400, 4: 350}
GATED = dict(use_funding=True, mode="gated")
METHODS.update({
    "M7_heston_gated_tilt": dict(prior=M3P, net_kw=GATED, reg_tilt=1.0, epochs=LONG),
    "M8_FHS_gated":         dict(prior=FHS, net_kw=GATED, epochs=LONG),
    "M9_FHS_gated_tilt":    dict(prior=FHS, net_kw=GATED, reg_tilt=1.0, epochs=LONG),
    "M10_mix_gated_tilt":   dict(prior={**M3P, **FHS, "gen": "mix"}, net_kw=GATED, reg_tilt=1.0, epochs=LONG),
    "M11_FHS_mirror_gated_tilt": dict(prior={**FHS, "mirror": 0.5}, net_kw=GATED, reg_tilt=1.0, epochs=LONG),
})
STRUCT = dict(use_funding=True, mode="struct")
METHODS.update({
    "S1_struct_heston": dict(prior=M3P, net_kw=STRUCT, epochs=LONG),
    "S2_struct_FHS":    dict(prior=FHS, net_kw=STRUCT, epochs=LONG),
    "S3_struct_mix":    dict(prior={**M3P, **FHS, "gen": "mix"}, net_kw=STRUCT, epochs=LONG),
})

RES = dict(use_funding=True)
METHODS.update({
    "M5b_reg3":  dict(prior=M3P, net_kw=RES, reg=3.0),
    "M5c_reg10": dict(prior=M3P, net_kw=RES, reg=10.0),
    "M5d_reg3_FHSmix": dict(prior={**M3P, **FHS, "gen": "mix"}, net_kw=RES, reg=3.0),
})

METHODS["M12_reg3_bandanchor"] = dict(prior=M3P, net_kw=RES, reg=3.0, anchor_band=True)

def evaluate(method, years, start="2022-01-01", end="2024-12-31", seed=0, tag=None):
    spec = METHODS[method] if isinstance(method, str) else method
    name = tag or method
    path = f"{OUT}/{name}_s{seed}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    mkt = load_market()
    eps = {sh: real_episodes(mkt, sh, start, end) for sh in (24, 4)}
    res = {}
    t0 = time.time()
    for reg_name, (sh, cost) in REGIMES.items():
        ep, meta = eps[sh]
        pnl = np.zeros(len(meta))
        for y in years:
            cal = pooled_calibration(mkt, f"{y}-01-01")
            net_kw = dict(spec["net_kw"])
            if spec.get("anchor_band"):
                net_kw["band"] = choose_band_in_sim(cal, spec["prior"], sh, cost, mkt, f"{y}-01-01")
                print(f"    {y} {reg_name}: bande d'ancrage choisie en simulation = {net_kw['band']}", flush=True)
            net = train(cal, spec["prior"], sh, seed=seed, epochs=spec.get("epochs", EPOCHS)[sh],
                        batch=BATCH[sh], net_kw=net_kw, loss=spec.get("loss", "cvar"),
                        reg=spec.get("reg", 0.0), cost=cost, mkt=mkt, end=f"{y}-01-01",
                        reg_tilt=spec.get("reg_tilt", 0.0))
            mask = (meta["year"] == y).to_numpy()
            with torch.no_grad():
                pnl[mask] = hedge_pnl(net, subset(ep, mask), cost).numpy()
            torch.save(net.state_dict(), f"{OUT}/{name}_s{seed}_{reg_name}_{y}.pt")
        res[reg_name] = pnl
        print(f"  {name} {reg_name} done {time.time() - t0:.0f}s", flush=True)
    res["meta"] = {sh: eps[sh][1] for sh in (24, 4)}
    pickle.dump(res, open(path, "wb"))
    return res

def benchmarks(start="2022-01-01", end="2024-12-31", tag="bench_val"):
    path = f"{OUT}/{tag}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    mkt = load_market()
    out = {}
    for reg_name, (sh, cost) in REGIMES.items():
        ep, meta = real_episodes(mkt, sh, start, end)
        with torch.no_grad():
            out[reg_name] = {"delta": hedge_pnl(delta_policy, ep, cost).numpy()}
            for b in (0.005, 0.01, 0.015, 0.02, 0.03, 0.05):
                out[reg_name][f"bande {b}"] = hedge_pnl(band_policy(b), ep, cost).numpy()
        out[reg_name]["meta"] = meta
    pickle.dump(out, open(path, "wb"))
    return out

if __name__ == "__main__":
    benchmarks()
    seed = int(os.environ.get("SEED", 0))
    for m in sys.argv[1:] or METHODS:
        print(m, seed, flush=True)
        evaluate(m, [2022, 2023, 2024], seed=seed)
