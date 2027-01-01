"""Pure scoring functions for studies/unpolled-races (SPEC.md: snapshots, scores, intervals). No I/O."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import hashlib
import math

import numpy as np

EPS = 0.01
FRESH_HOURS = 84
FRESH_FLOOR = 0.05
SUM_RANGE = (0.7, 1.3)
BUCKET_HOURS = 12
BINS = [(0.0, 0.60), (0.60, 0.80), (0.80, 0.95), (0.95, 1.0000001)]
SEED = 20261209
DRAWS = 5000


def snapshot(vote_date, k):
    """S_k = 12:00 UTC on D - k days (epoch seconds)."""
    d = date.fromisoformat(vote_date) if isinstance(vote_date, str) else vote_date
    return int((datetime(d.year, d.month, d.day, 12, tzinfo=timezone.utc) - timedelta(days=k)).timestamp())


def price_at(history, s_k):
    """(state, price, t). Latest point with t <= S_k - 12 h. state: ok / not-listed / outside-window / no-history."""
    if history is None:
        return 'no-history', None, None
    limit = s_k - BUCKET_HOURS * 3600
    points = sorted((p for p in history['data'] if p['timestamp'] <= limit), key=lambda p: p['timestamp'])
    if points:
        return 'ok', float(points[-1]['price']), int(points[-1]['timestamp'])
    first = history.get('first_point')
    if first is not None and first <= limit:
        return 'outside-window', None, None  # listed, but its last admissible point predates the stored extract
    return 'not-listed', None, None


def market_vector(race, histories, winner_id, s_k, fresh=True):
    """One race at one snapshot -> dict(probabilities, credited outcome, log loss, Brier) or dict(excluded=reason)."""
    listed = []
    for m in race['markets']:
        state, price, t = price_at(histories.get(m['market_id']), s_k)
        if state == 'outside-window':
            return {'excluded': 'price before the stored window'}
        if state != 'ok':
            continue
        if fresh and price >= FRESH_FLOOR and t < s_k - FRESH_HOURS * 3600:
            return {'excluded': 'stale market (price >= 0.05, older than 72 h beyond the latest bucket)'}
        listed.append((m, price, t))
    if not listed:
        return {'excluded': 'no listed market'}
    raw = np.array([p for _, p, _ in listed], float)
    total = float(raw.sum())
    if not SUM_RANGE[0] <= total <= SUM_RANGE[1]:
        return {'excluded': 'raw prices sum outside 0.7-1.3'}
    ids = [m['market_id'] for m, _, _ in listed]
    p = raw / total
    credited = credit(race, ids, winner_id)
    return {'ids': ids, 'labels': [m['label'] for m, _, _ in listed], 'raw': raw.tolist(), 'p': p.tolist(),
            'credited': credited, 'oldest_point_hours': (s_k - min(t for _, _, t in listed)) / 3600,
            **score(p, ids, credited)}


def credit(race, ids, winner_id):
    """The listed outcome that wins: the winner's market, else the listed 'Other' market, else None."""
    if winner_id in ids:
        return winner_id
    other = [m['market_id'] for m in race['markets'] if m['other'] and m['market_id'] in ids]
    return other[0] if other else None


def score(p, ids, credited):
    p = np.asarray(p, float)
    y = np.array([1.0 if i == credited else 0.0 for i in ids])
    p_win = float(p[ids.index(credited)]) if credited in ids else 0.0
    return {'p_win': p_win, 'logloss': -math.log(max(p_win, EPS)),
            'brier': float(np.sum((p - y) ** 2)) + (0.0 if credited in ids else 1.0)}


def closeness_bin(c):
    for i, (lo, hi) in enumerate(BINS):
        if lo <= c < hi:
            return i
    return len(BINS) - 1


def fold_of(race_id, folds=5):
    return int(hashlib.sha256(race_id.encode()).hexdigest(), 16) % folds


# ---------------------------------------------------------------- primary baseline (conditional logit)

def logit_features(shares, inc):
    return np.column_stack([np.log(np.asarray(shares, float) + 0.02), np.asarray(inc, float)])


def clogit_probs(beta, X):
    z = X @ beta
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def fit_clogit(groups):
    """groups: list of (X, winner index). Maximum likelihood for P(i) proportional to exp(X_i beta)."""
    from scipy.optimize import minimize
    usable = [(X, w) for X, w in groups if w is not None and len(X) > 1]

    def nll(beta):
        return -sum(math.log(max(clogit_probs(beta, X)[w], 1e-300)) for X, w in usable)

    fit = minimize(nll, np.zeros(2), method='BFGS')
    return {'beta': fit.x.tolist(), 'converged': bool(fit.success), 'nll': float(fit.fun), 'races': len(usable)}


# ---------------------------------------------------------------- state-clustered bootstrap

class Clusters:
    """Resample states; every statistic is a ratio of resampled totals to resampled counts."""

    def __init__(self, states, seed=SEED, draws=DRAWS):
        self.names = sorted(set(states))
        self.index = {s: i for i, s in enumerate(self.names)}
        rng = np.random.default_rng(seed)
        n = len(self.names)
        self.draws = rng.integers(0, n, size=(draws, n)) if n else np.zeros((draws, 0), int)
        # counts[d, s] = how often state s is drawn in replicate d
        self.weights = np.zeros((draws, n))
        for d in range(draws):
            np.add.at(self.weights[d], self.draws[d], 1)

    def totals(self, states, values):
        """(n_states,) sums and counts of values by state."""
        s = np.zeros(len(self.names)); c = np.zeros(len(self.names))
        for st, v in zip(states, values):
            s[self.index[st]] += v; c[self.index[st]] += 1
        return s, c

    def mean(self, states, values):
        s, c = self.totals(states, values)
        if c.sum() == 0:
            return None
        boot = (self.weights @ s) / np.where(self.weights @ c > 0, self.weights @ c, np.nan)
        return summary(float(s.sum() / c.sum()), boot, int(c.sum()), int((c > 0).sum()))

    def diff(self, a, b):
        """Mean(a) - mean(b); a and b are (states, values)."""
        sa, ca = self.totals(*a)
        sb, cb = self.totals(*b)
        if ca.sum() == 0 or cb.sum() == 0:
            return None
        ma = (self.weights @ sa) / np.where(self.weights @ ca > 0, self.weights @ ca, np.nan)
        mb = (self.weights @ sb) / np.where(self.weights @ cb > 0, self.weights @ cb, np.nan)
        return summary(float(sa.sum() / ca.sum() - sb.sum() / cb.sum()), ma - mb, int(ca.sum() + cb.sum()),
                       int(((ca + cb) > 0).sum()), n_a=int(ca.sum()), n_b=int(cb.sum()))

    def binned_did(self, rows, value, group, bin_of, min_bin=3):
        """SPEC P2: sum_b w_b (mean value | group A, b - mean value | group B, b), w_b = A races in b / A races in used
        bins; bins need min_bin races in each group. rows: dicts with 'state'."""
        used, parts = [], []
        for b in range(len(BINS)):
            a = [r for r in rows if bin_of(r) == b and group(r) == 'A']
            c = [r for r in rows if bin_of(r) == b and group(r) == 'B']
            if len(a) >= min_bin and len(c) >= min_bin:
                used.append(b)
                parts.append((self.totals([r['state'] for r in a], [value(r) for r in a]),
                              self.totals([r['state'] for r in c], [value(r) for r in c])))
        if not used:
            return {'estimate': None, 'bins_used': [], 'n_a': 0, 'n_b': 0}
        n_a = np.array([pa[1].sum() for pa, _ in parts])
        w = n_a / n_a.sum()
        est = sum(wi * (pa[0].sum() / pa[1].sum() - pb[0].sum() / pb[1].sum()) for wi, (pa, pb) in zip(w, parts))
        boot = np.zeros(self.weights.shape[0])
        valid = np.ones(self.weights.shape[0], bool)
        wa_boot = []
        means = []
        for (sa, ca), (sb, cb) in parts:
            num_a, den_a = self.weights @ sa, self.weights @ ca
            num_b, den_b = self.weights @ sb, self.weights @ cb
            valid &= (den_a > 0) & (den_b > 0)
            means.append(np.where(den_a > 0, num_a / np.where(den_a > 0, den_a, 1), 0) -
                         np.where(den_b > 0, num_b / np.where(den_b > 0, den_b, 1), 0))
            wa_boot.append(den_a)
        wa_boot = np.array(wa_boot)
        weights = wa_boot / np.where(wa_boot.sum(axis=0) > 0, wa_boot.sum(axis=0), 1)
        boot = (weights * np.array(means)).sum(axis=0)
        boot = np.where(valid, boot, np.nan)
        out = summary(float(est), boot, int(n_a.sum() + sum(pb[1].sum() for _, pb in parts)), None)
        out.update(bins_used=[f'{BINS[b][0]:.2f}-{min(BINS[b][1], 1):.2f}' for b in used], n_a=int(n_a.sum()),
                   n_b=int(sum(pb[1].sum() for _, pb in parts)), weights=[round(float(x), 4) for x in w])
        return out


def summary(est, boot, n, clusters, **extra):
    boot = np.asarray(boot, float)
    ok = boot[np.isfinite(boot)]
    lo, hi = (np.quantile(ok, [0.025, 0.975]) if len(ok) else (np.nan, np.nan))
    return {'estimate': est, 'ci95': [float(lo), float(hi)], 'n': n, 'states': clusters,
            'valid_replicates': int(len(ok)), **extra}


def race_bootstrap_mean(values, seed=SEED, draws=DRAWS):
    v = np.asarray(values, float)
    if not len(v):
        return None
    rng = np.random.default_rng(seed)
    boot = v[rng.integers(0, len(v), size=(draws, len(v)))].mean(axis=1)
    return summary(float(v.mean()), boot, len(v), None)


def verdict_p1(ci, n, minimum):
    if n < minimum:
        return f'inconclusive (n = {n} unpolled races, below the minimum of {minimum})'
    if ci['ci95'][0] > 0:
        return 'the market adds information beyond fundamentals where there are no polls'
    if ci['ci95'][1] < 0:
        return 'fundamentals beat the market where there are no polls'
    return 'inconclusive (interval spans 0)'


def verdict_p2(ci, n_a, n_b, minimum):
    if n_a < minimum or n_b < minimum:
        return (f'inconclusive (used bins hold {n_a} unpolled and {n_b} polled races; minimum {minimum} each)')
    if ci['ci95'][1] < 0:
        return "the market's edge over fundamentals is smaller where there are no polls"
    if ci['ci95'][0] > 0:
        return "the market's edge over fundamentals is larger where there are no polls"
    return 'inconclusive (interval spans 0)'


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [centre - half, centre + half]
