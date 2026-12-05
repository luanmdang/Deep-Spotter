"""The paper's numbers and the analyses of Sections 4-5, read from the result files under RUNS.

Conventions: one example per exercise (K = 1) unless noted. New recall is the mean over exercises of each exercise's
recall. "One workout type at a time" pools the four (or the three upper-body) per-type evaluations. The earbud's gain is
the shift-fitted fusion minus the better of the two watch rules, paired over exercises with a 4000-sample bootstrap."""

import collections
import datetime
import glob
import json
import os
import shlex
import sys

import numpy as np

import models as M
from enroll import hm
from mmfit import Cell

GROUPS, UPPER = ('back', 'chest', 'shoulder', 'leg'), ('back', 'chest', 'shoulder')
ROTS = (0, 10, 20, 45, 90, 180)                                   # earbud rotation ranges, one encoder run each (rot<deg>)
ALL, CONF = [f'{g}_all' for g in GROUPS], [f'{g}_conf' for g in UPPER]
SETTINGS = (('one type at a time, all', ALL), ('one type at a time, confident upper', CONF),
            ('every exercise at once, all', ['all']), ('every exercise at once, confident', ['conf']))


def plan(kind, runs='runs', data='data'):
    """Print one command per evaluation (the Makefile runs them in parallel) and create their output folders."""
    py = f'{shlex.quote(sys.executable)} src/main.py'
    out = []
    if kind == 'mmfit':
        # Every rule on MM-Fit for each rotation range, and the session benchmark.
        for f in range(5):
            out += [f'{py} eval-mmfit xperson {runs}/mmfit/rot{r} 0,1,2 {runs}/mmfit_eval/rot{r}/xperson_f{f}.json --folds {f}' for r in ROTS]
            out.append(f'{py} eval-mmfit xsession {runs}/mmfit/xsession 0,1,2 {runs}/mmfit_eval/xsession/xsession_f{f}.json --folds {f}')
    else:
        ai, marks, source = f'{runs}/windows/windows_ai.npz', f'{data}/marks.json', data

        def rec(run, tag, flags, npz=ai, name=None):
            out.extend(f'{py} eval-recordings {runs}/mmfit/{run} 0,1,2 {npz} {runs}/eval/{name or run}/{tag}_f{f}.json --folds {f} {flags}'.strip()
                       for f in range(5))
        for run in ('rot45', 'rot180'):   # the two earbud encoders of Table 3, in every setting
            rec(run, 'all', '')
            rec(run, 'conf', '--confident')
            for g in GROUPS:
                rec(run, f'{g}_all', f'--workout {g}')
                if g != 'leg':
                    rec(run, f'{g}_conf', f'--workout {g} --confident')
        for r in (0, 10, 20, 90):         # the rest of the rotation curve
            for g in GROUPS:
                rec(f'rot{r}', f'{g}_all', f'--workout {g}')
        for g in UPPER:                   # estimated lists, the watch baselines, and examples from each windowing
            rec('rot45', f'{g}_est', f'--workout {g} --confident --estimated-list')
            rec('rot45', f'{g}_base', f'--workout {g} --confident --baselines')
            for arm in ('crop', 'detector'):
                rec('rot45', f'{g}_{arm}', f'--workout {g} --confident --query-npz {ai}', f'{runs}/windows/windows_{arm}.npz', 'rot45_refq')
        out += [f'{py} pairs {source} {marks} {runs}/mmfit/rot{r} {runs}/pairs/rot{r}.json' for r in ROTS]
    for cmd in out:
        os.makedirs(os.path.dirname(cmd.split(' --')[0].split()[-1]), exist_ok=True)
        print(cmd)


# ---- reading the evaluations of our recordings

def per_ex(pattern, rule, K=1):
    # Each exercise's recall under one rule (mean over the 15 encoders and the trials), and the mean MM-Fit old recall.
    files = sorted(glob.glob(pattern))
    if len(files) < 5:
        return None
    names = json.load(open(files[0]))['exercises']
    rows = [r for p in files for r in json.load(open(p))['rows'] if r['K'] == K and r['rule'] == rule]
    if not rows:
        return None
    return ({e: float(np.mean([r[e] for r in rows if e in r])) for e in names if any(e in r for r in rows)},
            float(np.mean([r['old'] for r in rows])))


def setting(ev, src, keys, rule, K=1):
    # Per-exercise recall pooled over several evaluations (e.g. one per workout type), keyed by (evaluation, exercise).
    pe, old = {}, []
    for k in keys:
        d = per_ex(f'{ev}/{src}/{k}_f*.json', rule, K)
        if d is None:
            return None
        pe.update({(k, e): v for e, v in d[0].items()})
        old.append(d[1])
    return pe, float(np.mean(old))


def new(S):
    return float(np.mean(list(S[0].values()))) * 100


def paired(A, B, seed=0):
    # Mean difference over the shared exercises, its 95% bootstrap interval, the share that improves, and the count.
    keys = sorted(set(A[0]) & set(B[0]))
    d = np.array([A[0][k] - B[0][k] for k in keys]) * 100
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(4000)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(np.mean(d > 0)), len(d)


def better_watch(S):
    # The raw or the whitened watch, whichever has the higher new recall (raw on ties).
    return 'wrist' if new(S['wrist']) >= new(S['white_wrist']) else 'white_wrist'


def fmt(g):
    return 'missing' if g is None else f'{g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}]'


def pair_means(runs, run):
    # Mean three-way recall (%) per pair and rule, separately for examples from the same and from the other person.
    try:
        rows = json.load(open(f'{runs}/pairs/{run}.json'))['rows']
    except FileNotFoundError:
        return None
    out = {}
    for pair in ('B_C', 'A_D'):
        for same in (False, True):
            R = [r for r in rows if r['pair'] == pair and r['same_person'] == same]
            out[(pair, same)] = {k: float(np.mean([r[k] for r in R])) * 100 for k in R[0] if isinstance(R[0][k], float)}
    return out, rows


def pair_gain(m):
    return m['white_F2x'] - max(m['watch'], m['white_watch'])


def numbers(runs='runs', json_path=None):
    """Print every number of Table 3 (right) and of Section 5."""
    ev, res = f'{runs}/eval', {}
    print('== Table 3 right: participant A, new recall (%) and the earbud\'s gain')
    for r in ROTS:
        for label, keys in SETTINGS:
            S = {m: setting(ev, f'rot{r}', keys, m) for m in ('wrist', 'white_wrist', 'head', 'F0x', 'white_F2x')}
            if any(v is None for v in S.values()):
                continue
            g = paired(S['white_F2x'], S[better_watch(S)])
            print(f'  rot{r:<4d} {label:36s} ' + ' '.join(f'{m} {new(v):5.1f}' for m, v in S.items())
                  + f' | gain {fmt(g)} ({g[3] * 100:.0f}% of {g[4]} exercises improve)')
            res[(f'rot{r}', label)] = {**{m: new(v) for m, v in S.items()}, 'gain': g[:3]}
    # The gain at 45 degrees minus the gain at 180, paired over the same exercises.
    for label, keys in SETTINGS[:3]:
        gains = []
        for run in ('rot45', 'rot180'):
            S = {m: setting(ev, run, keys, m) for m in ('wrist', 'white_wrist', 'white_F2x')}
            if any(v is None for v in S.values()):
                break
            w = better_watch(S)
            gains.append({k: S['white_F2x'][0][k] - S[w][0][k] for k in S['white_F2x'][0]})
        if len(gains) == 2:
            g = paired((gains[0],), (gains[1],))
            print(f'  gain at 45 minus gain at 180 ({label}): {fmt(g)} over {g[4]} exercises')

    print('\n== the pairs, example from the other person (three-way recall, %)')
    for r in ROTS:
        P = pair_means(runs, f'rot{r}')
        if P is None:
            continue
        means, rows = P
        for pair in ('B_C', 'A_D'):
            m = means[(pair, False)]
            res[(f'rot{r}', 'pair', pair)] = {**m, 'gain': pair_gain(m)}
            print(f'  rot{r:<4d} {pair:7s} watch {m["watch"]:.1f} whitened {m["white_watch"]:.1f} earbud {m["airpods"]:.1f} '
                  f'fixed {m["F0x"]:.1f} shift-fitted {m["white_F2x"]:.1f} gain {pair_gain(m):+.1f} (same person {pair_gain(means[(pair, True)]):+.1f})')
            for q in sorted({x['query'] for x in rows if x['pair'] == pair}):   # per query person, over the 15 encoders
                R = [x for x in rows if x['pair'] == pair and x['query'] == q and not x['same_person']]
                w = 'watch' if np.mean([x['watch'] for x in R]) >= np.mean([x['white_watch'] for x in R]) else 'white_watch'
                g = np.array([x['white_F2x'] - x[w] for x in R]) * 100
                print(f'      query {q}: gain {g.mean():+.1f} ({int((g > 0).sum())}/{len(g)} encoders above zero)')

    print('\n== Table 3 refined rows: relabeling on the session (one type at a time, new recall %)')
    for rule, label in (('white_F2x', 'no relabeling'), ('ada_F2x', 'pooled'), ('adak_F2x', 'exact list'), ('adwk_wrist', 'exact list, watch only')):
        for run, sub, keys in (('rot180', '180 deg, all sets', ALL), ('rot45', '45 deg, all sets', ALL), ('rot45', '45 deg, confident upper', CONF)):
            S = setting(ev, run, keys, rule)
            print(f'  {label:24s} {sub:24s} ' + ('missing' if S is None else f'{new(S):5.1f} (harmonic mean with old recall {hm(new(S) / 100, S[1]) * 100:5.1f})'))
    for rule, label, kind in (('adae_F2x', 'list estimated by EM', 'est'),):
        S = setting(ev, 'rot45', [f'{g}_{kind}' for g in UPPER], rule)
        print(f'  {label:24s} 45 deg, confident upper  ' + ('missing' if S is None else f'{new(S):5.1f}'))
    for run in ('rot180', 'rot45'):   # the earbud's gain once each exercise's reference is relabeled with the list
        for label, keys in (SETTINGS[0], SETTINGS[2]):
            for K in (1, 3):
                A, B = setting(ev, run, keys, 'adak_F2x', K), setting(ev, run, keys, 'adwk_wrist', K)
                if A and B:
                    print(f'  list relabeling, both devices minus watch only, {run} {label}, K={K}: {fmt(paired(A, B))}')

    print('\n== baselines (45 degrees, confident upper): new recall, old recall and their harmonic mean (both)')
    for rule in ('wrist', 'wrist_b', 'teen_wrist', 'F0x', 'white_F2x'):
        S = setting(ev, 'rot45', [f'{g}_base' for g in UPPER] if rule in ('wrist_b', 'teen_wrist') else CONF, rule)
        print(f'  {rule:12s} ' + ('missing' if S is None else f'new {new(S):5.1f} old {S[1] * 100:5.1f} both {hm(new(S) / 100, S[1]) * 100:5.1f}'))
    S = setting(ev, 'rot45', ALL, 'gate_full')
    print('  learned gate ' + ('missing' if S is None else f'new {new(S):5.1f} (all sets)'))

    print('\n== examples from each windowing, identical AI-marked queries (45 degrees, confident upper)')
    for rule in ('wrist', 'white_F2x', 'adak_F2x'):
        vals = [setting(ev, 'rot45_refq', [f'{g}_{arm}' for g in UPPER], rule) for arm in ('crop', 'detector')] + [setting(ev, 'rot45', CONF, rule)]
        print(f'  {rule:10s} ' + ' '.join(f'{arm} ' + ('missing' if S is None else f'{new(S):5.1f}') for arm, S in zip(('crop', 'detector', 'AI'), vals)))

    if json_path:
        json.dump({' | '.join(map(str, k)): v for k, v in res.items()}, open(json_path, 'w'), indent=1)


def mmfit_tables(runs='runs'):
    """Table 3 (left): harmonic mean of new and old recall on MM-Fit at K = 1, and the gain at each earbud rotation range."""
    rules = ('wrist', 'white_wrist', 'head', 'F0x', 'white_F2x')

    def cell(run, proto, group):
        return Cell(sorted(glob.glob(f'{runs}/mmfit_eval/{run}/{proto}_f*.json')), 1, group)

    def gain(c):
        # The fusion's gain over the better watch rule, and the per-unit gain with its bootstrap interval.
        h = {m: c.stat(m)[1] * 100 for m in rules}
        w = max(('wrist', 'white_wrist'), key=h.get)
        return h, h['white_F2x'] - h[w], [v * 100 for v in c.ci('white_F2x', w)]

    print('| Rule | Within a workout | Two sessions | Two people |\n|---|---:|---:|---:|')
    cols = [gain(cell(*a)) for a in (('rot180', 'xperson', 'same'), ('xsession', 'xsession', 'cross'), ('rot180', 'xperson', 'cross'))]
    for m in rules:
        print(f'| {m} | ' + ' | '.join(f'{h[m]:.1f}' for h, _, _ in cols) + ' |')
    print('| gain | ' + ' | '.join(f'{g:+.1f} (per unit {u[0]:+.1f} [{u[1]:+.1f}, {u[2]:+.1f}])' for _, g, u in cols) + ' |')
    for r in ROTS:
        _, g, u = gain(cell(f'rot{r}', 'xperson', 'cross'))
        print(f'two people, earbud rotations up to {r} degrees: gain {g:+.1f} (per unit {u[0]:+.1f} [{u[1]:+.1f}, {u[2]:+.1f}])')


def spread(runs='runs', data='data'):
    """How far each recording's average earbud tilt is from the exercise's average tilt (largest angle per exercise):
    MM-Fit's earbud across people and within one person's four workouts. The AirPods within A and across A
    and E."""
    def angles(G):
        G = np.array([g / np.linalg.norm(g) for g in G])
        m = G.mean(0) / np.linalg.norm(G.mean(0))
        return np.degrees(np.arccos(np.clip(G @ m, -1, 1)))
    D = np.load(f'{data}/mmfit/mmfit_w100_h20.npz')
    cl = list(D['classes'])
    for label, ws in (('MM-Fit earbud, all workouts', None), ("MM-Fit earbud, one person's workouts 8-11", (8, 9, 10, 11))):
        mx = []
        for e in ('squats', 'lunges', 'bicep_curls', 'dumbbell_shoulder_press', 'lateral_shoulder_raises', 'tricep_extensions'):
            sel = [(D['y'] == cl.index(e)) & (D['workout'] == w) & D['head_ok'] for w in np.unique(D['workout']) if ws is None or int(w) in ws]
            mx.append(angles([D['Xh'][m][:, :, :3].mean((0, 1)) for m in sel if m.sum() > 5]).max())
        print(f'{label:42s} largest angle per exercise {min(mx):.0f}-{max(mx):.0f} degrees')
    wa, we = np.load(f'{runs}/windows/windows_ai.npz'), np.load(f'{runs}/windows/earbud_only_ai.npz')
    ex, rec, exa, reca = wa['exercise'].astype(str), wa['recording'].astype(str), we['exercise'].astype(str), we['recording'].astype(str)

    def tilts(X, r, e, names):
        return [X['head'][r == q][:, :, :3].mean((0, 1)) for q in sorted(set(r[names == e]))]
    mx = [angles(tilts(wa, rec, e, ex)).max() for e in ('shoulder_press_machine', 'lat_pulldown', 'seated_cable_row', 'high_bar_squat', 'pec_fly', 'traditional_curl')]
    print(f'{"AirPods, participant A":42s} largest angle per exercise {min(mx):.0f}-{max(mx):.0f} degrees')
    mx = [angles(tilts(wa, rec, em, ex) + tilts(we, reca, ea, exa)).max()
          for em, ea in (('lat_pulldown', 'lat_pulldown'), ('leg_extension', 'leg_extension'), ('leg_press', 'leg_press'), ('calf_raise', 'calf_raise'),
                         ('bayesian_curl', 'bayesian_curl'), ('triceps_cable_pushdown', 'triceps_pushdown'))]
    print(f'{"AirPods, A and E":42s} largest angle per exercise {min(mx):.0f}-{max(mx):.0f} degrees')


def error_analysis(runs='runs'):
    """One-example accuracy across sessions by days between example and query, for the 180 and 45 degree earbud
    encoders and for each window's average tilt alone. Then whether the side of the worn earbud matters."""
    win = np.load(f'{runs}/windows/windows_ai.npz')
    ex, rec, ses, bud, day = (win[k].astype(str) for k in ('exercise', 'recording', 'session', 'bud', 'day'))
    group = np.array([s.split('_day')[0] for s in ses])
    dnum = np.array([datetime.date.fromisoformat(d).toordinal() for d in day])
    tilt = {d: win[d][:, :, :3].mean(1) / np.linalg.norm(win[d][:, :, :3].mean(1), axis=1, keepdims=True) for d in ('wrist', 'head')}
    BINS = ((0, 3), (4, 10), (11, 60))

    def emb(run, d, f, s):
        return np.load(f'{runs}/mmfit/{run}/emb-windows_ai_f{f}_main_{d}_s{s}.npy')

    def pick(rng, cls, pool):
        # One example window per exercise: a random window of a random recording within the pool.
        demo = {}
        for e in cls:
            rs = sorted(set(rec[pool & (ex == e)]))
            idx = np.where(rec == rs[rng.integers(len(rs))])[0]
            demo[e] = idx[rng.integers(len(idx))]
        return demo

    def nearest(Z, q, demo, cls):
        # Whether each query's most similar example is of its own exercise.
        return np.array(cls)[(Z[q] @ np.stack([Z[demo[e]] for e in cls]).T).argmax(1)] == ex[q]

    def balanced(v):
        by = collections.defaultdict(list)
        for e, o in v:
            by[e].append(o)
        return np.mean([np.mean(x) for x in by.values()]) * 100
    sources = {'180 degrees': lambda d, f, s: emb('rot180', d, f, s), '45 degrees': lambda d, f, s: emb('rot45', d, f, s),
               'tilt only': lambda d, f, s: tilt[d]}
    for name, Z_ in sources.items():
        rng, hits = np.random.default_rng(0), collections.defaultdict(list)
        for f in range(5):
            for s in range(3):
                Z = {d: Z_(d, f, s) for d in ('wrist', 'head')}
                for g in GROUPS:
                    inG = group == g
                    cls = sorted(set(ex[inG]))
                    for _ in range(20):
                        demo = pick(rng, cls, inG)
                        q = np.array([i for i in np.where(inG)[0] if ses[i] != ses[demo[ex[i]]] and bud[i] in ('left', 'right')
                                      and bud[demo[ex[i]]] in ('left', 'right')])
                        if len(q) == 0:
                            continue
                        for d in ('wrist', 'head'):
                            for i, o in zip(q, nearest(Z[d], q, demo, cls)):
                                gap = abs(dnum[i] - dnum[demo[ex[i]]])
                                hits[(d, next(k for k, (lo, hi) in enumerate(BINS) if lo <= gap <= hi))].append((ex[i], o))
        for d in ('wrist', 'head'):
            print(f'{name:12s} {"watch" if d == "wrist" else "AirPods":7s} other sessions, days apart '
                  + ' | '.join(f'{lo}-{hi}: {balanced(hits[(d, b)]):5.1f}' for b, (lo, hi) in enumerate(BINS)))
    # Earbud side: examples from one earbud, queries from the same or the other one, as recorded and with the right
    # earbud's windows mirrored into the left earbud's frame.
    Mx = np.diag([-1.0, 1.0, 1.0]).astype(np.float32)
    H = win['head'].copy()
    r = bud == 'right'
    H[r] = np.concatenate([H[r][..., :3] @ Mx.T, -(H[r][..., 3:6] @ Mx.T)], -1)   # rotation rate flips like an axis, not an arrow
    for label, X in (('as recorded', None), ('right earbud mirrored', H)):
        rng, res = np.random.default_rng(0), collections.defaultdict(list)
        for f in range(5):
            for s in range(3):
                Zh = emb('rot180', 'head', f, s) if X is None else M.Trained.load(f'{runs}/mmfit/rot180/model_f{f}_main_head_s{s}.pt').embed(X)
                for g in GROUPS:
                    for side in ('left', 'right'):
                        inG = group == g
                        cls = sorted({e for e in set(ex[inG]) if np.any(inG & (ex == e) & (bud == side))})
                        if len(cls) < 3:
                            continue
                        for _ in range(20):
                            demo = pick(rng, cls, inG & (bud == side))
                            q = np.array([i for i in np.where(inG & np.isin(ex, cls) & (bud != 'left+right'))[0] if ses[i] != ses[demo[ex[i]]]])
                            if len(q) == 0:
                                continue
                            ok = nearest(Zh, q, demo, cls)
                            for match in (True, False):
                                m = (bud[q] == side) == match
                                if m.sum():
                                    res[(side, match)].append(np.mean([ok[m & (ex[q] == e)].mean() for e in cls if np.any(m & (ex[q] == e))]))
        print(f'AirPods, {label:21s} ' + ' | '.join(f'examples {side}: same earbud {np.mean(res[(side, True)]) * 100:5.1f} '
                                                   f'other {np.mean(res[(side, False)]) * 100:5.1f}' for side in ('left', 'right')))
