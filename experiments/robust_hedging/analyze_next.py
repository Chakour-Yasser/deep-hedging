"""Compare N1-N3 (et M5c) au classique walk-forward et au delta, case par case."""
import sys, os, pickle, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from robust_lib import cvar_np, block_boot_diff

OUT = os.path.join(os.path.dirname(__file__), "results")
REGS = ["A_1j_5bps", "B_4h_5bps", "C_4h_30bps"]

def load(phase="val"):
    tag = "_TEST" if phase == "test" else ""
    runs = {}
    for f in glob.glob(f"{OUT}/NEXT_*{tag}_s*.pkl"):
        if phase == "val" and "_TEST" in f:
            continue
        runs[os.path.basename(f)] = pickle.load(open(f, "rb"))
    base = next(iter(runs.values()))
    table = {"meta": {r: base["meta_" + r] for r in REGS}, "pnl": {}}
    for k in ("classique_wf", "delta"):
        table["pnl"][k] = base[k]
    for name, r in runs.items():
        seed = name.split("_s")[-1][:-4]
        for k in r:
            if k.startswith("N"):
                table["pnl"][f"{k}_s{seed}"] = r[k]
    return table, base["choix"]

def summary(table, ref="classique_wf"):
    rows = []
    for m, p in table["pnl"].items():
        cells = []
        for reg in REGS:
            meta = table["meta"][reg]
            for _, g in meta.groupby(["cur", "year"]):
                i = g.index.to_numpy()
                cells.append(cvar_np(p[reg][i]) / cvar_np(table["pnl"][ref][reg][i]))
        rows.append(dict(methode=m, pire_case=max(cells), moyenne=np.mean(cells),
                         **{f"global {reg}": cvar_np(p[reg]) / cvar_np(table["pnl"][ref][reg]) for reg in REGS}))
    return pd.DataFrame(rows).set_index("methode").sort_values("pire_case").round(3)

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    t, choix = load(sys.argv[1] if len(sys.argv) > 1 else "val")
    print("choix classiques :", choix)
    print("vs classique walk-forward :"); print(summary(t))
    print("vs delta :"); print(summary(t, "delta"))
