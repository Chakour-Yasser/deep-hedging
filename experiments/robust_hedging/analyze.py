"""Score de robustesse : ratio CVaR réseau / meilleur classique, par case actif x année x régime."""
import sys, os, pickle, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from robust_lib import cvar_np

OUT = os.path.join(os.path.dirname(__file__), "results")
REGS = ["A_1j_5bps", "B_4h_5bps", "C_4h_30bps"]

def best_classical(bench):
    """Pour chaque régime, la stratégie classique (delta ou bande) de plus faible CVaR sur la validation."""
    return {reg: min((k for k in bench[reg] if k != "meta"), key=lambda k: cvar_np(bench[reg][k])) for reg in REGS}

def cells(pnl_net, bench, reg, REF):
    meta = bench[reg]["meta"]
    rows = []
    for (cur, y), g in meta.groupby(["cur", "year"]):
        i = g.index.to_numpy()
        rows.append(dict(regime=reg, cur=cur, year=y,
                         ratio_delta=cvar_np(pnl_net[i]) / cvar_np(bench[reg]["delta"][i]),
                         ratio_ref=cvar_np(pnl_net[i]) / cvar_np(bench[reg][REF[reg]][i])))
    return rows

def summarize(files, bench_file="bench_val.pkl"):
    bench = pickle.load(open(f"{OUT}/{bench_file}", "rb"))
    REF = best_classical(pickle.load(open(f"{OUT}/bench_val.pkl", "rb")))
    table = []
    for f in files:
        res = pickle.load(open(f, "rb"))
        name = os.path.basename(f)[:-4]
        rows = []
        for reg in REGS:
            rows += cells(res[reg], bench, reg, REF)
        df = pd.DataFrame(rows)
        glob_ratio = {reg: cvar_np(res[reg]) / cvar_np(bench[reg][REF[reg]]) for reg in REGS}
        table.append(dict(methode=name, pire_case=df.ratio_ref.max(), moyenne_cases=df.ratio_ref.mean(),
                          **{f"global {r}": v for r, v in glob_ratio.items()}))
    return pd.DataFrame(table).set_index("methode").round(3)

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    bench = pickle.load(open(f"{OUT}/bench_val.pkl", "rb"))
    print("benchmarks (CVaR 95 % en % du spot, validation 2022-2024) :")
    print("meilleur classique :", best_classical(bench))
    print(pd.DataFrame({reg: {k: round(cvar_np(v) * 100, 3) for k, v in bench[reg].items() if k != "meta"}
                        for reg in REGS}))
    files = sorted(f for f in glob.glob(f"{OUT}/*_s*.pkl"))
    print(summarize(files))
