"""Données de la seconde option (instrument de couverture de vega/gamma), depuis l'historique Deribit.

Pour chaque départ hebdomadaire t (08:00 UTC) : on choisit le call réellement listé à t, d'échéance la plus
proche au-delà de t + 56 jours, de strike le plus proche du spot. On télécharge ses trades sur la fenêtre
de l'épisode et on en tire une vol implicite horaire (celle du dernier trade, via son prix mark).
"""
import os, sys, json, time, urllib.request, urllib.parse
import numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "robust_hedging"))
from robust_lib import CACHE, CURS, HORIZON_D, load_market

HIST = "https://history.deribit.com/api/v2/public/"
VCACHE = os.path.join(CACHE, "vega")
os.makedirs(VCACHE, exist_ok=True)
MIN_LIFE_D = 56


def api(method, **params):
    url = HIST + method + "?" + urllib.parse.urlencode(params)
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)["result"]
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 * (attempt + 1))


def instruments(cur):
    path = os.path.join(VCACHE, f"{cur}_instruments.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)
    d = api("get_instruments", currency=cur, kind="option", expired="true", include_old="true")
    df = pd.DataFrame([dict(name=x["instrument_name"], K=x["strike"], type=x["option_type"],
                            expiry=pd.to_datetime(x["expiration_timestamp"], unit="ms", utc=True),
                            created=pd.to_datetime(x["creation_timestamp"], unit="ms", utc=True)) for x in d])
    df = df[df["type"] == "call"].reset_index(drop=True)
    df.to_pickle(path)
    return df


def trades(name, t0, t1):
    """Tous les trades de l'instrument sur [t0, t1] (pagination), mis en cache."""
    path = os.path.join(VCACHE, f"tr_{name}_{int(t0.timestamp())}.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)
    out, start, end = [], int(t0.timestamp() * 1000), int(t1.timestamp() * 1000)
    while True:
        r = api("get_last_trades_by_instrument_and_time", instrument_name=name, start_timestamp=start,
                end_timestamp=end, count=1000, sorting="asc", include_old="true")
        out += [(x["timestamp"], x["mark_price"], x["index_price"]) for x in r["trades"]]
        if not r["has_more"] or not r["trades"]:
            break
        start = r["trades"][-1]["timestamp"] + 1
    df = pd.DataFrame(out, columns=["ts", "mark", "index"])
    df.to_pickle(path)
    return df


def bs_call(S, K, tau, sig):
    sd = sig * np.sqrt(tau)
    d1 = (np.log(S / K) + 0.5 * sd ** 2) / sd
    return S * norm.cdf(d1) - K * norm.cdf(d1 - sd)


def implied_vol(price, S, K, tau):
    intrinsic = max(S - K, 0.0)
    if price <= intrinsic + 1e-9 or price >= S:
        return np.nan
    try:
        return brentq(lambda s: bs_call(S, K, tau, s) - price, 0.01, 6.0)
    except ValueError:
        return np.nan


def hourly_iv(tr, K, expiry, hours):
    """Vol implicite du dernier trade connu à chaque heure, et son ancienneté en heures."""
    if tr.empty:
        return np.full(len(hours), np.nan), np.full(len(hours), np.inf)
    ts = pd.to_datetime(tr["ts"], unit="ms", utc=True)
    tau = ((expiry - ts).dt.total_seconds() / (365 * 86400)).to_numpy()
    usd = (tr["mark"] * tr["index"]).to_numpy()
    iv = np.array([implied_vol(p, s, K, t) for p, s, t in zip(usd, tr["index"].to_numpy(), tau)])
    ok = ~np.isnan(iv)
    ts, iv = ts[ok].reset_index(drop=True), iv[ok]
    # une valeur par heure : la médiane des trades de l'heure, puis report en avant
    s = pd.Series(iv, index=ts.dt.floor("h")).groupby(level=0).median()
    full = s.reindex(hours, method="ffill")
    last = pd.Series(s.index, index=s.index).reindex(hours, method="ffill")
    age = ((hours - pd.DatetimeIndex(last)).total_seconds() / 3600).to_numpy()
    return full.to_numpy(), np.where(np.isnan(age), np.inf, age)


def build(step_days=7, start="2021-04-02", end="2026-08-27"):
    mkt = load_market()
    rows = []
    for cur in CURS:
        inst = instruments(cur)
        perp = mkt[cur]["S"]
        for t in pd.date_range(pd.Timestamp(start, tz="UTC") + pd.Timedelta(hours=8), pd.Timestamp(end, tz="UTC"),
                               freq=f"{step_days}D"):
            if t not in perp.index:
                continue
            S0 = perp[t]
            cand = inst[(inst["created"] <= t) & (inst["expiry"] >= t + pd.Timedelta(days=MIN_LIFE_D))]
            if cand.empty:
                continue
            e2 = cand["expiry"].min()
            c2 = cand[cand["expiry"] == e2]
            row = c2.iloc[(c2["K"] - S0).abs().argmin()]
            hours = pd.date_range(t, t + pd.Timedelta(days=HORIZON_D), freq="h")
            tr = trades(row["name"], t - pd.Timedelta(hours=24), hours[-1])
            iv, age = hourly_iv(tr, row["K"], e2, hours)
            rows.append(dict(cur=cur, start=t, S0=S0, name=row["name"], K2=row["K"], expiry2=e2,
                             iv2=iv.astype(np.float32), age2=age.astype(np.float32), n_trades=len(tr)))
            print(cur, t.date(), row["name"], len(tr), "trades", f"âge max {np.nanmax(age):.0f} h", flush=True)
    df = pd.DataFrame(rows)
    df.to_pickle(os.path.join(VCACHE, "hedge_options_weekly.pkl"))
    return df


if __name__ == "__main__":
    build()
