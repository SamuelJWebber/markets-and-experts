"""Checks added after the paper's first draft, saved to posthoc.json and close-races.csv next to this file.

None of them was in a method written down before scoring; the paper labels them as added afterwards.
1. weather: how much of Kalshi's edge is left if the conversion of NOAA's forecast into odds is refitted on 2026 data;
2. polls: the comparison of polled and unpolled races with the Wisconsin Democratic governor primary counted as
   polled, because its Wikipedia page lists polls that the automatic check missed;
3. closeRaces: how favorites priced under 80% did against their prices 30, 14, 7 and 1 days before the vote, with and
   without a recent poll, on Polymarket and on Kalshi, and how many of those races are primaries. Wisconsin counts as
   polled. close-races.csv lists the Polymarket races behind the 7-day and 1-day counts.
Run from the folder's root (about a minute):  python reports/whitepaper/posthoc_checks.py
Needs numpy and scipy.
"""
import datetime as dt
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = {'KXHIGHAUS': .57384, 'KXHIGHCHI': .76651, 'KXHIGHMIA': .68754, 'KXHIGHDEN': .65508, 'KXHIGHPHIL': .56467,
          'KXHIGHLAX': .27711}
FROZEN_SHARED = [.99307, .50001, 1.0775]  # slope on the NBM point, and the spread's constant and slope
WISCONSIN = '2026-G-WI-primary-D'


def rows_of(path):
    return json.loads(gzip.open(ROOT / path).read())


def weather():
    rows = sorted((r for r in rows_of('studies/weather-highs-2026/rows.json.gz') if r['in_primary']),
                  key=lambda r: r['date'])
    names = sorted({r['series'] for r in rows})
    city = np.array([names.index(r['series']) for r in rows])
    point, spread = (np.array([r[k] for r in rows]) for k in ('point', 'xnd'))
    win = np.array([r['win'] for r in rows])
    edges = []
    for r in rows:
        low = [float(c.split('-B')[1]) for c in r['contracts'] if '-B' in c]
        edges.append([-1e9] + [v - 1 for v in low] + [low[-1] + 1, 1e9])
    edges, every = np.array(edges), np.arange(len(rows))

    def odds(theta, i):
        mean = theta[:6][city[i]] + theta[6] * point[i]
        sd = np.maximum(.5, theta[7] + theta[8] * spread[i])
        return np.diff(norm.cdf((edges[i] - mean[:, None]) / sd[:, None]), axis=1)

    def loss(p, i):
        return -np.log(np.maximum(p[np.arange(len(i)), win[i]], .005))

    model, market = (np.array([r[k] for r in rows]) for k in 'PM')
    start = np.array([FROZEN[c] for c in names] + FROZEN_SHARED)
    worst = float(np.abs(odds(start, every) - model).max())
    assert worst < 5e-4, worst  # the stored odds are the frozen conversion

    def fit(i):
        return minimize(lambda t: loss(odds(t, i), i).mean(), start, method='Powell',
                        options=dict(maxiter=6, xtol=1e-3, ftol=1e-5)).x

    def edge(l, i):
        return {'n': len(i), 'edgePercent': 100 * (math.exp(float((l - loss(market[i], i)).mean())) - 1)}

    day = np.array([dt.date.fromisoformat(r['date']).toordinal() for r in rows])
    losses, tested, onOutcome = [], [], []
    for m in range(4, 13):
        a = dt.date(2026, m, 1).toordinal()
        b = (dt.date(2026, m + 1, 1) if m < 12 else dt.date(2027, 1, 1)).toordinal()
        train, test = every[(day < a) & (day >= a - 120)], every[(day >= a) & (day < b)]
        p = odds(fit(train), test)
        losses.append(loss(p, test))
        onOutcome.append(p[np.arange(len(test)), win[test]])
        tested.append(test)
    later = np.concatenate(tested)
    refitted = odds(fit(every), every)
    return {'frozen': edge(loss(model, every), every),
            'refittedOnAll2026': edge(loss(refitted, every), every),
            'refittedMonthlyOnPrior120Days': edge(np.concatenate(losses), later),
            'frozenOnTheSameDays': edge(loss(model[later], later), later),
            'averageProbabilityOnTheOutcome': {'market': float(market[every, win].mean()),
                                               'model': float(model[every, win].mean()),
                                               'modelRefittedOnAll2026': float(refitted[every, win].mean())},
            'averageProbabilityFromApril': {'n': len(later), 'market': float(market[later, win[later]].mean()),
                                            'model': float(model[later, win[later]].mean()),
                                            'modelRefittedMonthlyOnPrior120Days': float(np.concatenate(onOutcome).mean())}}


MIN_BIN = 3  # the study's own setting (its analysis.py, where that file is present)


def polls():
    sys.path.insert(0, str(ROOT / 'studies/unpolled-races'))
    import scoring
    if (ROOT / 'studies/unpolled-races/analysis.py').exists():
        import analysis
        assert analysis.MIN_BIN == MIN_BIN
    rows = [r for r in rows_of('studies/unpolled-races/rows.json.gz') if r['k'] == 7 and r['mode'] == 'fresh']
    assert [r['poll'] for r in rows if r['race_id'] == WISCONSIN] == ['unpolled']

    def gap(rows):
        # one state bootstrap per call with the study's own seed, as in analysis.summarise
        clusters = scoring.Clusters([r['state'] for r in rows])
        return clusters.binned_did(
            [dict(r, group='A' if r['poll'] == 'unpolled' else 'B') for r in rows
             if r['poll'] != 'unknown' and r.get('closeness') is not None],
            value=lambda r: r['logloss'], group=lambda r: r['group'],
            bin_of=lambda r: scoring.closeness_bin(r['closeness']), min_bin=MIN_BIN)
    before = gap(rows)
    after = gap([dict(r, poll='polled') if r['race_id'] == WISCONSIN else r for r in rows])
    return {'movedToPolled': WISCONSIN, 'closenessAdjustedLogLossGap': {'asClassified': before, 'wisconsinPolled': after}}


def close_races():
    poly = [r for r in rows_of('studies/unpolled-races/rows.json.gz') if r['mode'] == 'fresh']
    status = {r['race_id']: r['poll'] for r in poly}
    status[WISCONSIN] = 'polled'
    kalshi = [r for r in rows_of('studies/kalshi-races-2026/rows.json.gz') if r['mode'] == 'fresh']
    out = {}
    for platform, rows in (('polymarket', poly), ('kalshi', kalshi)):
        out[platform] = {}
        for k in (30, 14, 7, 1):
            for group in ('unpolled', 'polled'):
                got = []
                for r in rows:
                    if r['k'] != k or status.get(r['race_id']) != group:  # Kalshi races Polymarket lacks have no status
                        continue
                    p = r['p'] if isinstance(r['p'], dict) else dict(zip(r['ids'], r['p']))
                    best = max(p, key=p.get)
                    if p[best] < .8:
                        got.append((r['race_id'], p[best], best == r['credited'], 'primary' in r['stage']))
                assert len({g[0] for g in got}) == len(got)
                gaps = np.array([g[2] - g[1] for g in got])
                states = np.array([g[0].split('-')[2] for g in got])
                members = [np.flatnonzero(states == s) for s in sorted(set(states))]
                rng = np.random.default_rng(20261223)
                draws = [gaps[np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])].mean()
                         for _ in range(5000)]
                out[platform].setdefault(f'k{k}', {})[group] = {
                    'n': len(got), 'won': sum(bool(g[2]) for g in got), 'implied': float(sum(g[1] for g in got)),
                    'primaries': sum(g[3] for g in got),  # the rest are general elections (added 2026-12-31)
                    'gapPoints': 100 * float(gaps.mean()),
                    'ci95': [100 * float(q) for q in np.quantile(draws, [.025, .975])], 'states': len(members)}
    return out


def race_list():
    """The Polymarket races behind closeRaces a week and a day before the vote, one line each: close-races.csv."""
    names = {r['race_id']: (r['title'], {m['market_id']: m['label'] for m in r['markets']})
             for r in rows_of('studies/unpolled-races/inputs/races.json.gz')['races']}
    rows = sorted((r for r in rows_of('studies/unpolled-races/rows.json.gz') if r['mode'] == 'fresh' and r['k'] in (7, 1)),
                  key=lambda r: (-r['k'], r['race_id']))
    lines = ['days_before,race_id,race,vote_date,stage,polls,favorite,favorite_price,winner,favorite_won']

    def cell(s):
        return '"' + str(s).replace('"', '""') + '"'

    for r in rows:
        status = 'polled' if r['race_id'] == WISCONSIN else r['poll']
        best = max(range(len(r['p'])), key=lambda i: r['p'][i])
        if status == 'unknown' or r['p'][best] >= .8:
            continue
        title, label = names[r['race_id']]
        lines.append(','.join([str(r['k']), r['race_id'], cell(title), r['vote_date'], r['stage'], status,
                               cell(label[r['ids'][best]]), f"{r['p'][best]:.3f}", cell(label[r['credited']]),
                               str(int(r['ids'][best] == r['credited']))]))
    (HERE / 'close-races.csv').write_bytes(('\n'.join(lines) + '\n').encode('utf-8'))
    return len(lines) - 1


if __name__ == '__main__':
    out = {'note': 'Post hoc, not in any SPEC. Written by reports/whitepaper/posthoc_checks.py', 'weather': weather(),
           'polls': polls(), 'closeRaces': close_races()}
    (HERE / 'posthoc.json').write_bytes((json.dumps(out, indent=1) + '\n').encode('utf-8'))
    print(json.dumps(out, indent=1))
    print('close-races.csv rows:', race_list())
