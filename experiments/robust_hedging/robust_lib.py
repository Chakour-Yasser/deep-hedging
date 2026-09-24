"""Bibliothèque d'expériences : robustesse du deep hedger sur BTC/ETH (Deribit)."""
import sys, os, time
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO + "/src")
from deephedge.hedgers import make_net          # noqa: E402

CACHE = REPO + "/data/deribit"
CURS = ["BTC", "ETH"]
HORIZON_D = 28
T = HORIZON_D / 365
COST = 0.0005
MONEY = np.array([0.9, 0.95, 1.0, 1.05, 1.1])
SQRT2 = float(np.sqrt(2.0))
torch.set_num_threads(int(os.environ.get("NT", max(1, os.cpu_count() - 1))))


# ------------------------------------------------------------------ données
def load_market():
    out = {}
    for cur in CURS:
        p = pd.read_pickle(f"{CACHE}/{cur}_perp_1h.pkl")
        d = pd.read_pickle(f"{CACHE}/{cur}_dvol_1h.pkl")
        f = pd.read_pickle(f"{CACHE}/{cur}_funding_1h.pkl")
        dl = pd.read_pickle(f"{CACHE}/{cur}_delivery.pkl")
        idx = pd.date_range(p.index[0], p.index[-1], freq="h")
        df = pd.DataFrame({"S": p, "v": (d / 100) ** 2, "f": f}).reindex(idx).ffill()
        df["f"] = df["f"].fillna(0.0)
        df["C"] = df["f"].cumsum()                                    # funding cumulé
        df["frate"] = df["f"].rolling(24, min_periods=1).sum() * 365  # funding annualisé, 24 h glissantes
        df["settle"] = dl.reindex(idx)
        out[cur] = df
    return out


def real_episodes(mkt, step_h, start_from, start_to, money=MONEY):
    """Épisodes réels : départ chaque jour à 08:00, 28 jours, rebalancement toutes les step_h heures.

    Renvoie un dict de tenseurs (E, ...) et un DataFrame de métadonnées. Tout est normalisé par S0.
    """
    n = HORIZON_D * 24 // step_h
    parts, metas = [], []
    for cur in CURS:
        df = mkt[cur]
        ts = df.index
        starts = pd.date_range(pd.Timestamp(start_from, tz="UTC") + pd.Timedelta(hours=8),
                               pd.Timestamp(start_to, tz="UTC"), freq="D")
        pos0 = ts.get_indexer(starts)
        ok = (pos0 >= 0) & (pos0 + n * step_h < len(ts))
        pos0, starts = pos0[ok], starts[ok]
        grid = pos0[:, None] + step_h * np.arange(n + 1)[None, :]
        S = df["S"].to_numpy()[grid]
        v = df["v"].to_numpy()[grid]
        C = df["C"].to_numpy()[grid]
        fr = df["frate"].to_numpy()[grid][:, :n]
        settle = df["settle"].to_numpy()[grid[:, -1]]
        settle = np.where(np.isnan(settle), S[:, -1], settle)
        S0 = S[:, :1]
        for k in money:
            parts.append(dict(S=S / S0, v=v, fund=np.diff(C, axis=1), frate=fr,
                              K=np.full(len(S), k), payoff=np.maximum(settle / S0[:, 0] - k, 0.0)))
            metas.append(pd.DataFrame({"cur": cur, "start": starts, "money": k,
                                       "year": starts.year, "vol0": np.sqrt(v[:, 0])}))
    ep = {key: torch.tensor(np.concatenate([p[key] for p in parts]), dtype=torch.float32)
          for key in parts[0]}
    ep["prem"] = bs_call_t(torch.ones_like(ep["K"]), ep["K"], T, ep["v"][:, 0])
    ep["n"], ep["dt"] = n, step_h / (24 * 365)
    return ep, pd.concat(metas, ignore_index=True)


def subset(ep, mask):
    m = torch.as_tensor(np.asarray(mask))
    out = {k: (v[m] if torch.is_tensor(v) else v) for k, v in ep.items()}
    return out


# ------------------------------------------------------------------ Black-Scholes (r = 0)
def bs_delta_t(logm, tau, v):
    sd = torch.sqrt(torch.clamp(v * tau, min=1e-10))
    return 0.5 * (1 + torch.erf((logm / sd + 0.5 * sd) / SQRT2))


def bs_call_t(S, K, tau, v):
    sd = torch.sqrt(torch.clamp(v * tau, min=1e-10))
    d1 = (torch.log(S / K) + 0.5 * sd ** 2) / sd
    Phi = lambda x: 0.5 * (1 + torch.erf(x / SQRT2))
    return S * Phi(d1) - K * Phi(d1 - sd)


# ------------------------------------------------------------------ moteur de P&L commun
def hedge_pnl(policy, ep, cost=COST, keep_path=False):
    """P&L du vendeur couvert (r = 0), funding payé sur la position tenue.

    policy(state) -> nouvelle position ; state contient k, S_k, v_k, frate_k, pos, K, tau, delta.
    Même fonction pour l'entraînement (trajectoires simulées) et l'évaluation (trajectoires réelles).
    """
    S, v, K, n, dt = ep["S"], ep["v"], ep["K"], ep["n"], ep["dt"]
    m = S.shape[0]
    cash = ep["prem"].clone()
    pos = torch.zeros(m)
    path = []
    for k in range(n):
        tau = T - k * dt
        st = dict(k=k, n=n, S=S[:, k], v=v[:, k], frate=ep["frate"][:, k], pos=pos, K=K, tau=tau,
                  delta=bs_delta_t(torch.log(S[:, k] / K), tau, v[:, k]))
        d = policy(st)
        tr = d - pos
        cash = cash - tr * S[:, k] - cost * torch.abs(tr) * S[:, k] - d * S[:, k] * ep["fund"][:, k]
        pos = d
        if keep_path:
            path.append(d)
    pnl = cash + pos * S[:, -1] - ep["payoff"]
    return (pnl, torch.stack(path, 1)) if keep_path else pnl


# ------------------------------------------------------------------ politiques classiques
def delta_policy(st):
    return st["delta"]


def band_policy(b):
    """Delta à bande : on ne ramène la position que jusqu'au bord de la bande [delta - b, delta + b]."""
    def f(st):
        return torch.clamp(st["pos"], st["delta"] - b, st["delta"] + b)
    return f


def bs_gamma_t(logm, tau, v, S):
    sd = torch.sqrt(torch.clamp(v * tau, min=1e-10))
    d1 = logm / sd + 0.5 * sd
    return torch.exp(-0.5 * d1 ** 2) / (np.sqrt(2 * np.pi) * S * sd)


def ww_halfwidth(st, k, cost):
    """Demi-largeur de Whalley-Wilmott : h = k (coût S Gamma^2)^(1/3), bornée à 0,1."""
    g = bs_gamma_t(torch.log(st["S"] / st["K"]), st["tau"], st["v"], st["S"])
    return torch.clamp(k * (cost * st["S"] * g ** 2) ** (1 / 3), max=0.1)


def ww_policy(k, cost):
    def f(st):
        h = ww_halfwidth(st, k, cost)
        return torch.minimum(torch.maximum(st["pos"], st["delta"] - h), st["delta"] + h)
    return f


def classical_policy(spec, cost):
    """spec = ("delta", 0) | ("bande", b) | ("ww", k)."""
    kind, x = spec
    if kind == "bande":
        return band_policy(x)
    if kind == "ww":
        return ww_policy(x, cost)
    return delta_policy


CLASSICAL_GRID = [("delta", 0)] + [("bande", b) for b in (0.0025, 0.005, 0.01, 0.015, 0.02, 0.03)] \
    + [("ww", k) for k in (0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.24, 0.32, 0.48)]


def past_real_episodes(mkt, step_h, year):
    """Épisodes réels entièrement terminés avant le 1er janvier de `year` (aucune fuite)."""
    return real_episodes(mkt, step_h, "2021-03-25", f"{year - 1}-12-03")


def choose_classical_walkforward(mkt, step_h, cost, year):
    ep, _ = past_real_episodes(mkt, step_h, year)
    with torch.no_grad():
        scores = {spec: cvar_np(hedge_pnl(classical_policy(spec, cost), ep, cost).numpy()) for spec in CLASSICAL_GRID}
    return min(scores, key=scores.get), scores


# ------------------------------------------------------------------ réseau
class Hedger(torch.nn.Module):
    """position = delta BS(vol implicite) + correction apprise.

    features : log(S/K), tau/T, pos - delta, sqrt(v), [frate]
    mode "residual" : correction = net(x), dernière couche nulle -> part exactement du delta.
    mode "gated"    : position = delta + g * (pos - delta) + h, g = sigmoïde (bande apprise).
    cap : borne |correction| par cap * tanh(. / cap) (garde-fou).
    """
    S_MIN, S_MAX, B_MAX = 0.7, 1.2, 0.05
    B_MAX_L = 0.1

    def __init__(self, use_funding=False, mode="residual", hidden=32, cap=None, band=0.0, anchor=None, cost=COST):
        super().__init__()
        self.use_funding, self.mode, self.cap, self.band = use_funding, mode, cap, band
        self.anchor = tuple(anchor) if anchor is not None else None
        self.anchor_cost = cost
        d_in = (5 if use_funding else 4) + (1 if mode == "lband" else 0)
        self.net = make_net(d_in, hidden, 2 if mode in ("gated", "struct", "lband") else 1, zero_last=True)
        if mode == "lband":
            self.b_off = -3.0                             # b ~ 0,005 au départ : près du delta, gradient non saturé
        if mode == "gated":
            with torch.no_grad():
                self.net[-1].bias[0] = -4.0                       # g ~ 0.02 : on part du delta
        if mode == "struct":
            # sortie nulle -> s = 1 exactement et b ~ 0 : on part du delta pur
            p = (1 - self.S_MIN) / (self.S_MAX - self.S_MIN)
            self.s_off = float(np.log(p / (1 - p)))
            self.b_off = -6.0

    def features(self, st):
        cols = [torch.log(st["S"] / st["K"]), torch.full_like(st["S"], st["tau"] / T),
                st["pos"] - st["delta"], torch.sqrt(st["v"])]
        if self.use_funding:
            cols.append(st["frate"])
        if self.mode == "lband":                          # échelle de Whalley-Wilmott, en entrée
            cols.append(ww_halfwidth(st, 1.0, self.anchor_cost))
        return torch.stack(cols, 1)

    def forward(self, st):
        out = self.net(self.features(st))
        if self.mode == "lband":
            # bande apprise autour du delta, puis petite correction pénalisée
            b = self.B_MAX_L * torch.sigmoid(out[:, 1] + self.b_off)
            base = torch.minimum(torch.maximum(st["pos"], st["delta"] - b), st["delta"] + b)
            corr = out[:, 0]
            self.last_corr, self.last_tilt, self.last_b = corr, corr, b
            return base + corr
        if self.mode == "struct":
            s = self.S_MIN + (self.S_MAX - self.S_MIN) * torch.sigmoid(out[:, 0] + self.s_off)
            b = self.B_MAX * torch.sigmoid(out[:, 1] + self.b_off)
            d_adj = bs_delta_t(torch.log(st["S"] / st["K"]), st["tau"], st["v"] * s ** 2)
            pos = torch.minimum(torch.maximum(st["pos"], d_adj - b), d_adj + b)
            self.last_corr, self.last_tilt = pos - st["delta"], d_adj - st["delta"]
            self.last_s, self.last_b = s, b
            return pos
        if self.mode == "gated":
            g = torch.sigmoid(out[:, 0])
            h = out[:, 1]
            corr = g * (st["pos"] - st["delta"]) + h
            self.last_tilt = h
        else:
            corr = out[:, 0]
            self.last_tilt = corr
        if self.cap is not None:
            corr = self.cap * torch.tanh(corr / self.cap)
        self.last_corr = corr
        if self.anchor is not None and self.anchor[0] != "delta":   # ancre = stratégie classique, puis correction
            return classical_policy(self.anchor, self.anchor_cost)(st) + corr
        if self.band > 0:                   # ancre = delta à bande de demi-largeur fixe, puis correction
            anchor = torch.minimum(torch.maximum(st["pos"], st["delta"] - self.band), st["delta"] + self.band)
            return anchor + corr
        return st["delta"] + corr


# ------------------------------------------------------------------ calibration et simulation
def daily_series(mkt, cur, end):
    df = mkt[cur]
    df = df[(df.index < pd.Timestamp(end, tz="UTC")) & (df.index.hour == 8)]
    return df["S"].to_numpy(), df["v"].to_numpy(), df["frate"].to_numpy()


def calibrate(mkt, cur, end):
    S, v, fr = daily_series(mkt, cur, end)
    dt = 1 / 365
    r = np.diff(np.log(S))
    dv = np.diff(v)
    b, a = np.polyfit(v[:-1], dv, 1)
    kappa, theta = -b / dt, -a / b
    e = (dv - a - b * v[:-1]) / np.sqrt(v[:-1])
    return dict(kappa=kappa, theta=theta, xi=e.std() / np.sqrt(dt), rho=np.corrcoef(r, e)[0, 1],
                c=(r ** 2).mean() / dt / v.mean(), v_hist=v, f_hist=fr, r_hist=r)


def pooled_calibration(mkt, end):
    """Une calibration par actif, et l'union des historiques de v et de funding."""
    cal = {cur: calibrate(mkt, cur, end) for cur in CURS}
    return cal


def sample_params(cal, m, rng, prior):
    """Tire les paramètres par trajectoire.

    prior["dr"] = False : paramètres calibrés fixes (un actif tiré au hasard par trajectoire).
    prior["dr"] = True  : randomisation de domaine autour des calibrations.
    """
    which = rng.integers(0, len(CURS), m)
    get = lambda key: np.array([cal[CURS[i]][key] for i in which])
    v0 = np.concatenate([rng.choice(cal[c]["v_hist"], m) for c in CURS])[np.arange(m) + m * which]
    p = dict(kappa=get("kappa"), theta=get("theta"), xi=get("xi"), rho=get("rho"), c=get("c"),
             v0=v0, mu=np.zeros(m), lam=np.zeros(m), f=np.zeros(m))
    if prior.get("dr"):
        p["kappa"] *= np.exp(rng.uniform(np.log(0.5), np.log(2.0), m))
        p["xi"] *= rng.uniform(0.6, 1.4, m)
        p["theta"] = np.concatenate([rng.choice(cal[c]["v_hist"], m) for c in CURS])[np.arange(m) + m * which]
        p["rho"] = rng.uniform(*prior.get("rho_range", (-0.7, 0.5)), m)
        p["c"] = rng.uniform(*prior.get("c_range", (0.5, 1.1)), m)
        p["mu"] = rng.normal(0.0, prior.get("mu_sd", 0.0), m)
    if prior.get("jumps"):
        p["lam"] = rng.uniform(0, prior.get("lam_max", 12.0), m)            # sauts par an
    if prior.get("funding"):
        fh = np.concatenate([cal[c]["f_hist"] for c in CURS])
        p["f"] = rng.choice(fh[~np.isnan(fh)], m)
    return p


def simulate(p, n, dt, rng, jump_sd=0.04):
    """Heston (Euler full truncation) + sauts de Merton + funding constant par trajectoire.

    Le spot a la variance c*w, l'état observé est v = w (variance implicite). Renvoie un épisode.
    """
    m = len(p["v0"])
    S = np.empty((m, n + 1)); w = np.empty((m, n + 1))
    S[:, 0], w[:, 0] = 1.0, p["v0"]
    mj = -0.5 * jump_sd ** 2
    comp = p["lam"] * (np.exp(mj + 0.5 * jump_sd ** 2) - 1)                # = 0 : sauts de moyenne nulle
    sq = np.sqrt(1 - p["rho"] ** 2)
    for k in range(n):
        z1 = rng.standard_normal(m)
        z2 = p["rho"] * z1 + sq * rng.standard_normal(m)
        wk = np.maximum(w[:, k], 0.0)
        # la part diffusive porte c*w moins la variance des sauts, pour garder la variance totale c*w
        var_s = np.maximum(p["c"] * wk - p["lam"] * jump_sd ** 2, 0.2 * p["c"] * wk)
        nj = rng.poisson(p["lam"] * dt)
        J = nj * mj + np.sqrt(nj) * jump_sd * rng.standard_normal(m)
        S[:, k + 1] = S[:, k] * np.exp((p["mu"] - comp - 0.5 * var_s) * dt + np.sqrt(var_s * dt) * z1 + J)
        w[:, k + 1] = np.maximum(w[:, k] + p["kappa"] * (p["theta"] - wk) * dt
                                 + p["xi"] * np.sqrt(wk * dt) * z2, 1e-4)
    to = lambda a: torch.tensor(a, dtype=torch.float32)
    K = to(np.exp(rng.uniform(np.log(0.85), np.log(1.15), m)))
    Sv = to(S)
    ep = dict(S=Sv, v=to(w), K=K, payoff=torch.clamp(Sv[:, -1] - K, min=0.0),
              fund=to(np.repeat((p["f"] * dt)[:, None], n, 1)), frate=to(np.repeat(p["f"][:, None], n, 1)),
              n=n, dt=dt)
    ep["prem"] = bs_call_t(torch.ones_like(K), K, T, ep["v"][:, 0])
    return ep


# ------------------------------------------------------------------ entraînement
def train(cal, prior, step_h, seed=0, epochs=300, batch=16_000, lr=1e-3, net_kw=None,
          loss="cvar", reg=0.0, cost=COST, verbose=False, mkt=None, end=None, reg_tilt=0.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, dt = HORIZON_D * 24 // step_h, step_h / (24 * 365)
    net = Hedger(**(net_kw or {}))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 10)
    for it in range(epochs):
        if prior.get("gen") == "fhs":
            ep = simulate_fhs(fhs_pool(mkt, end, step_h), batch, n, dt, rng,
                              block=prior.get("block"), mirror=prior.get("mirror", 0.0),
                              vscale=prior.get("vscale"))
        elif prior.get("gen") == "mix":                          # moitié Heston randomisé, moitié FHS
            e1 = simulate(sample_params(cal, batch // 2, rng, prior), n, dt, rng)
            e2 = simulate_fhs(fhs_pool(mkt, end, step_h), batch - batch // 2, n, dt, rng,
                              block=prior.get("block"), mirror=prior.get("mirror", 0.0),
                              vscale=prior.get("vscale"))
            ep = {k: (torch.cat([e1[k], e2[k]]) if torch.is_tensor(e1[k]) else e1[k]) for k in e1}
        else:
            ep = simulate(sample_params(cal, batch, rng, prior), n, dt, rng)
        corr_sq, tilt_sq = [], []

        def pol(st):
            d = net(st)
            corr_sq.append(net.last_corr ** 2)
            if reg_tilt > 0:
                tilt_sq.append(net.last_tilt ** 2)
            return d

        pnl = hedge_pnl(pol, ep, cost)
        L = -pnl
        if loss == "cvar_norm":                                   # risque par unité de prime
            L = L / ep["prem"].clamp(min=1e-3)
        q = torch.quantile(L, 0.95)
        obj = L[L >= q].mean()
        if reg > 0:
            obj = obj + reg * torch.stack(corr_sq).mean()
        if reg_tilt > 0:
            obj = obj + reg_tilt * torch.stack(tilt_sq).mean()
        opt.zero_grad(); obj.backward(); opt.step(); sched.step()
        if verbose and it % 50 == 0:
            print(it, float(obj))
    return net


# ------------------------------------------------------------------ métriques
def cvar_np(pnl, a=0.95):
    L = -np.asarray(pnl)
    return L[L >= np.quantile(L, a)].mean()


def block_boot_diff(meta, pnl_a, pnl_b, n_boot=2000, block_days=28, seed=0, a=0.95):
    """IC bootstrap par blocs de dates de départ de CVaR(a) - CVaR(b) (positif = a plus risqué)."""
    rng = np.random.default_rng(seed)
    blk = ((meta["start"] - meta["start"].min()).dt.days // block_days).to_numpy()
    groups = [np.where(blk == g)[0] for g in np.unique(blk)]
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        out.append(cvar_np(pnl_a[idx], a) - cvar_np(pnl_b[idx], a))
    return np.percentile(out, [5, 95])


# ------------------------------------------------------------------ générateur historique filtré (FHS)
_FHS_CACHE = {}

def fhs_pool(mkt, end, step_h):
    """Chocs historiques au pas step_h, antérieurs à `end` : z = rendement / sqrt(v dt) démoyenné,
    u = variation de log-variance implicite, f = funding annualisé. Tous les décalages horaires sont
    utilisés pour multiplier les échantillons ; l'ordre temporel est gardé pour le bootstrap par blocs."""
    key = (str(end), step_h)
    if key in _FHS_CACHE:
        return _FHS_CACHE[key]
    dt = step_h / (24 * 365)
    zs, us, vs, fs = [], [], [], []
    for cur in CURS:
        df = mkt[cur][mkt[cur].index < pd.Timestamp(end, tz="UTC")]
        S, v, fr = df["S"].to_numpy(), df["v"].to_numpy(), df["frate"].to_numpy()
        zc = []
        for o in range(step_h):
            s, w, f = S[o::step_h], v[o::step_h], fr[o::step_h]
            z = np.diff(np.log(s)) / np.sqrt(w[:-1] * dt)
            zc.append(z); us.append(np.diff(np.log(w))); vs.append(w[:-1]); fs.append(f[:-1])
        mean_z = np.concatenate(zc).mean()
        zs += [z - mean_z for z in zc]                                # pas de pari sur la tendance passée
    pool = dict(z=np.concatenate(zs), u=np.concatenate(us), v=np.concatenate(vs), f=np.concatenate(fs))
    _FHS_CACHE[key] = pool
    return pool


def simulate_fhs(pool, m, n, dt, rng, block=None, mirror=0.0, vscale=None):
    """Bootstrap stationnaire (blocs de longueur moyenne `block` pas) des chocs historiques joints.

    Le spot suit exp(z sqrt(v dt) - 0.5 E[z^2] v dt), la vol implicite suit ses vraies variations, le
    funding est celui de la période tirée. mirror = probabilité d'inverser le signe des chocs de prix
    d'une trajectoire (symétrise la corrélation spot-vol et le skew)."""
    N = len(pool["z"])
    block = block or max(1, int(3 * 24 / (dt * 24 * 365)))           # ~3 jours par défaut
    idx = np.empty((m, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, N - 1, m)
    for k in range(1, n):
        jump = rng.random(m) < 1.0 / block
        idx[:, k] = np.where(jump, rng.integers(0, N - 1, m), np.minimum(idx[:, k - 1] + 1, N - 1))
    z, u, f = pool["z"][idx], pool["u"][idx], pool["f"][idx]
    z = z * np.where(rng.random(m) < mirror, -1.0, 1.0)[:, None]
    ez2 = (pool["z"] ** 2).mean()
    v = np.empty((m, n + 1)); S = np.empty((m, n + 1))
    v[:, 0], S[:, 0] = pool["v"][idx[:, 0]], 1.0
    if vscale is not None:                                            # niveaux de vol hors historique
        v[:, 0] *= np.exp(rng.uniform(np.log(vscale[0]), np.log(vscale[1]), m))
    for k in range(n):
        S[:, k + 1] = S[:, k] * np.exp(z[:, k] * np.sqrt(v[:, k] * dt) - 0.5 * ez2 * v[:, k] * dt)
        v[:, k + 1] = np.clip(v[:, k] * np.exp(u[:, k]), 0.01, 9.0)
    to = lambda a: torch.tensor(a, dtype=torch.float32)
    K = to(np.exp(rng.uniform(np.log(0.85), np.log(1.15), m)))
    Sv = to(S)
    ep = dict(S=Sv, v=to(v), K=K, payoff=torch.clamp(Sv[:, -1] - K, min=0.0),
              fund=to(f * dt), frate=to(f), n=n, dt=dt)
    ep["prem"] = bs_call_t(torch.ones_like(K), K, T, ep["v"][:, 0])
    return ep


def choose_band_in_sim(cal, prior, step_h, cost, mkt, end, grid=(0.0, 0.005, 0.01, 0.015, 0.02, 0.03), m=30_000, seed=99):
    """Largeur de bande qui minimise la CVaR sur le générateur d'entraînement (données antérieures uniquement)."""
    rng = np.random.default_rng(seed)
    n, dt = HORIZON_D * 24 // step_h, step_h / (24 * 365)
    if prior.get("gen") in ("fhs", "mix"):
        ep = simulate_fhs(fhs_pool(mkt, end, step_h), m, n, dt, rng, vscale=prior.get("vscale"))
    else:
        ep = simulate(sample_params(cal, m, rng, prior), n, dt, rng)
    with torch.no_grad():
        scores = {b: cvar_np(hedge_pnl(band_policy(b) if b else delta_policy, ep, cost).numpy()) for b in grid}
    return min(scores, key=scores.get)


def fine_tune_real(net, ep, cost, epochs=150, batch=4096, lr=3e-4, reg=10.0, seed=0):
    """Ajuste un réseau déjà entraîné en simulation sur des épisodes réels passés.

    Même perte (CVaR 95 % + reg * E[correction^2]) ; taux d'apprentissage faible pour rester près
    de la solution de simulation, et la pénalité garde le réseau près de son ancre."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    N = ep["S"].shape[0]
    for _ in range(epochs):
        idx = torch.randint(0, N, (min(batch, N),), generator=g)
        sub = {k: (v[idx] if torch.is_tensor(v) else v) for k, v in ep.items()}
        corr_sq = []

        def pol(st):
            d = net(st)
            corr_sq.append(net.last_corr ** 2)
            return d

        L = -hedge_pnl(pol, sub, cost)
        obj = L[L >= torch.quantile(L, 0.95)].mean() + reg * torch.stack(corr_sq).mean()
        opt.zero_grad(); obj.backward(); opt.step()
    return net


def fine_tune_early_stop(net, mkt, step_h, cost, year, epochs=200, every=10, holdout=0.25, seed=0, **kw):
    """Ajustement fin sur le réel avec arrêt précoce sur un échantillon de contrôle chronologique.

    Épisodes passés triés par date de départ : les plus anciens servent à l'ajustement, les plus récents
    (après un trou de 28 jours, pour qu'aucun épisode ne chevauche les deux) au contrôle. On garde le
    point de CVaR de contrôle minimale, epoch 0 compris : sans preuve, le réseau reste tel quel."""
    import copy
    ep, meta = past_real_episodes(mkt, step_h, year)
    starts = meta["start"]
    cut = starts.quantile(1 - holdout)
    fit_m = (starts < cut - pd.Timedelta(days=HORIZON_D)).to_numpy()
    hold_m = (starts >= cut).to_numpy()
    ep_fit, ep_hold = subset(ep, fit_m), subset(ep, hold_m)

    def hold_score():
        with torch.no_grad():
            return cvar_np(hedge_pnl(net, ep_hold, cost).numpy())

    best, best_state, best_ep = hold_score(), copy.deepcopy(net.state_dict()), 0
    for e in range(every, epochs + 1, every):
        fine_tune_real(net, ep_fit, cost, epochs=every, seed=1000 * seed + e, **kw)
        s = hold_score()
        if s < best:
            best, best_state, best_ep = s, copy.deepcopy(net.state_dict()), e
    net.load_state_dict(best_state)
    net.fine_tune_epochs = best_ep
    return net


def mirror_episodes(ep):
    """Épisodes réels + leurs miroirs : log S'_t = -log S_t - somme des r^2 (correction d'Itô trajectoire
    par trajectoire, pour que le miroir reste sans tendance). Vol implicite, funding et strike inchangés.
    Dans l'union, tout pari directionnel a une espérance nulle."""
    logS = torch.log(ep["S"])
    r2 = torch.cat([torch.zeros_like(logS[:, :1]), torch.cumsum(torch.diff(logS, dim=1) ** 2, 1)], 1)
    Sm = torch.exp(-logS - r2)
    mir = dict(ep)
    mir["S"] = Sm
    mir["payoff"] = torch.clamp(Sm[:, -1] - ep["K"], min=0.0)
    out = {k: (torch.cat([ep[k], mir[k]]) if torch.is_tensor(ep[k]) else ep[k]) for k in ep}
    return out
