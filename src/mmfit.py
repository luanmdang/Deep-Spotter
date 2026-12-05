"""MM-Fit experiments: the test units (Table 3) and the encoder search with its validation scores (Table 2)."""

import json
import os

import numpy as np
import torch

import enroll as E
import models as M
from enroll import DS, FOLDS, KS, VAL_W, WG, episode, hm, load, save_json, setup

RULES = ('wrist', 'white_wrist', 'head', 'F0x', 'white_F2x')


def evaluate(m, st):
    # New- and known-exercise recall after the last addition, each averaged over exercises.
    pred = E.scores(m, E.view(st)).argmax(1)
    old = st['yq'] < st['nb']
    return [float(np.mean(E.recall(pred, st['yq'], range(st['nb'], len(st['cls']))))),
            float(np.mean(E.recall(pred[old], st['yq'][old], range(st['nb']))))]


def evaluate_run(pname, run, seeds, outj, folds):
    """Every test unit x K x 20 trials per fold and seed, the two new exercises added one after the other."""
    setup(pname)
    results, fitted = {}, {}
    for f in folds:
        MS, fitted[f], base_all, new_idx, lam, _ = E.fit_fold(run, f)
        for seed in seeds:
            Em = load(run, f, 'main', seed)
            VV = {'raw': Em, 'white': E.transform(Em, E.moments(Em, base_all), lam)}
            BS = {k: E.base_stats(V, base_all) for k, V in VV.items()}
            rng = np.random.default_rng(1000 + 10 * f + seed)
            for ws, wq in DS.P['units']:
                for K in KS:
                    for _ in range(20):
                        ed = episode(base_all, new_idx, ws, wq, K, rng, True)
                        if ed is None:
                            continue
                        rec = {}
                        for vn in ('raw', 'white'):
                            st = E.build(VV[vn], *BS[vn], base_all, ed)[-1]
                            for k, m in MS[vn].items():
                                if (k if vn == 'raw' else f'{vn}_{k}') in RULES:
                                    rec[k if vn == 'raw' else f'{vn}_{k}'] = evaluate(m, st)
                        results.setdefault(f'{f}|{ws}-{wq}|{K}', []).append(rec)
    save_json(outj, {'protocol': pname, 'results': results, 'fitted': fitted})


class Cell:
    """One K and one kind of unit ('same': examples and queries in one workout. 'cross': in two, which on xperson means
    two people): recalls averaged per unit, then over units, with bootstrap intervals of differences."""
    def __init__(self, files, K, group):
        self.U, proto = {}, None
        for p in files:
            with open(p) as fh:
                d = json.load(fh)
            proto = d['protocol']
            for key, recs in d['results'].items():
                f, u, k = key.split('|')
                ws, wq = (int(v) for v in u.split('-'))
                keep = ws == wq if group == 'same' else ws != wq and not (proto == 'xperson' and (ws, wq) in E.SAME_PERSON)
                unit_ = {m: np.mean([r[m] for r in recs], 0) for m in recs[0]}
                if int(k) == K and keep and np.isfinite(unit_['wrist'][0]):   # skip a query person who never did either new exercise
                    self.U[(int(f), ws, wq)] = unit_
        # Intervals resample query people on xperson, and units on the one-person session benchmark.
        self.cluster = (lambda k: k[2]) if proto == 'xperson' else (lambda k: k)
        self.subs = sorted({self.cluster(k) for k in self.U})

    def stat(self, m):
        # Average recalls of rule m and their harmonic mean.
        a = np.mean([u[m] for u in self.U.values()], 0)
        return a, hm(a[0], a[1])

    def ci(self, m1, m2):
        # Mean per-unit difference of two rules' harmonic means, with a 95% bootstrap interval.
        d = {s: [hm(*self.U[k][m1][:2]) - hm(*self.U[k][m2][:2]) for k in self.U if self.cluster(k) == s] for s in self.subs}
        rng = np.random.default_rng(0)
        bs = [np.mean([v for s in rng.choice(len(self.subs), len(self.subs)) for v in d[self.subs[s]]]) for _ in range(4000)]
        return (float(np.mean([v for s in self.subs for v in d[s]])), *(float(x) for x in np.percentile(bs, [2.5, 97.5])))


def validate(runs):
    """Rehearsal scores of trained runs (Table 2, stage 4): the watch alone and the best fixed weight, with examples and
    queries in one validation workout or in two."""
    setup('standard')
    out = []
    for run in runs:
        vals = []
        for f in range(len(FOLDS)):
            aux, _, _ = E.rehearsals(run, f)
            row = []
            for cross in (False, True):
                # The same rehearsals as when fitting the rules, scored with fixed weights only.
                steps = [E.build(a['E'], *E.base_stats(a['E'], a['base']), a['base'], ed)[0] for a in aux for ed in (a['xdefs'] if cross else a['defs'])]
                A = E.stack(steps)
                row += [E.aux_hm(A['np']['Sw'], A), max(E.aux_hm(E.scores({'type': 'lin', 'w': w, 'b0': 0.0}, A['np']), A) for w in WG)]
            vals.append(row)
        out.append(np.mean(vals, 0) * 100)
        print(f'{run}: watch {out[-1][0]:.1f}, best weight {out[-1][1]:.1f} in one workout, watch {out[-1][2]:.1f}, best weight {out[-1][3]:.1f} across two')
    return out


# The encoder search (Table 2, stages 1-3), on validation workouts only. Each setting trains, for five class splits and
# three seeds, encoders on six old exercises. The split's held-out pair is added from one window of one validation
# workout and queried on another ('cross') or the same one ('within'). Score: the best fixed earbud weight's harmonic mean.
SPLITS = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 0)]


def search_cfg(dev, spec):
    # A device's configuration from the template plus 'key=value' overrides, e.g. 'width=32,dil=3,rot_deg=20'.
    cfg = dict(M.DESIGN, src=dev, rot_deg=M.DESIGN_ROT[dev])
    for k, v in (kv.split('=') for kv in filter(None, spec.split(','))):
        cfg[k] = int(v) if k == 'rot_deg' else type(M.DESIGN[k])(v)
    return cfg


def search_classes(f, j):
    fold = FOLDS[f]
    drop = fold['new'] + fold['aux'][j]
    return [DS.CL.index(c) for c in DS.CL if c not in drop], [DS.CL.index(c) for c in fold['aux'][j]]


def search_embed(cfg, f, j, seed, X, cache):
    # Every MM-Fit window embedded by an encoder trained on split (f, j)'s old exercises, cached on disk.
    path = os.path.join(cache, '_'.join(f'{k}{cfg[k]}' for k in ('src', 'width', 'dil', 'rot_deg', 'tempo')) + f'_f{f}_a{j}_s{seed}.npy')
    if os.path.exists(path):
        return np.load(path)
    old, _ = search_classes(f, j)
    ymap = np.full(len(DS.CL), -1)
    ymap[old] = np.arange(len(old))
    ylab = ymap[DS.y]
    keep = DS.hok if cfg['src'] == 'head' else True
    trm = np.isin(DS.wid, DS.P['train_w']) & (ylab >= 0) & keep
    vam = np.isin(DS.wid, VAL_W) & (ylab >= 0) & (DS.off % 100 == 0) & keep
    m, _ = M.train_encoder(cfg, X[cfg['src']], np.where(trm)[0], np.where(vam)[0], ylab, len(old), seed)
    np.save(path, m.embed(X[cfg['src']]))
    return np.load(path)


def search_episodes(f, j, cross, ndraw=10):
    # Trials for split (f, j): one example of each held-out exercise, queries from another (or the same) validation workout.
    old, new = search_classes(f, j)
    rng = np.random.default_rng(7000 + 10 * f + j + (1 if cross else 0))
    eps = []
    for a in VAL_W:
        for b in [b for b in VAL_W if (a != b) == cross]:
            for _ in range(ndraw):
                sup, used = {}, []
                for c in new:
                    cand = [s for s in np.unique(DS.sid[(DS.wid == a) & (DS.y == c)]) if ((DS.sid == s) & DS.nonov).sum() >= 1]
                    if not cand:
                        break
                    s = cand[rng.integers(len(cand))]
                    used.append(s)
                    sup[c] = rng.choice(np.where((DS.sid == s) & DS.nonov)[0], 1, replace=False)
                if len(sup) == len(new):
                    eps.append((sup, np.where((DS.wid == b) & DS.nonov & ~np.isin(DS.sid, used) & np.isin(DS.y, old + new))[0]))
    return old, new, eps


def search_score(Ew, Eh, old, new, eps):
    # Mean harmonic mean over the trials for every fixed earbud weight.
    trn = np.isin(DS.wid, DS.P['train_w'])
    cls = old + new
    acc = np.zeros(len(WG))
    Pw = E.unit(np.stack([Ew[trn & (DS.y == c)].mean(0) for c in old]))
    Ph = E.unit(np.stack([Eh[trn & DS.hok & (DS.y == c)].mean(0) for c in old]))
    for sup, q in eps:
        Sw = Ew[q] @ np.concatenate([Pw, E.unit(np.stack([Ew[sup[c]].mean(0) for c in new]))]).T
        Sh = Eh[q] @ np.concatenate([Ph, E.unit(np.stack([Eh[sup[c]].mean(0) for c in new]))]).T
        yq = np.array([cls.index(v) for v in DS.y[q]])
        for wi, w in enumerate(WG):
            pred = ((1 - w) * Sw + w * Sh).argmax(1)
            rn = np.mean([np.mean(pred[yq == c] == c) for c in range(len(old), len(cls)) if (yq == c).any()])
            ro = np.mean([np.mean(pred[yq == c] == c) for c in range(len(old)) if (yq == c).any()])
            acc[wi] += hm(rn, ro)
    return acc / len(eps)


def search(out_dir, wspec, hspec):
    """Score one (watch, earbud) setting and append it to OUT_DIR/results.jsonl."""
    D = setup('standard')
    os.makedirs(os.path.join(out_dir, 'cache'), exist_ok=True)
    X = {'wrist': torch.tensor(D['Xw'], dtype=torch.float32, device=M.DEV), 'head': torch.tensor(D['Xh'], dtype=torch.float32, device=M.DEV)}
    cw, ch = search_cfg('wrist', wspec), search_cfg('head', hspec)
    eps = {(f, j, c): search_episodes(f, j, c) for f, j in SPLITS for c in (True, False)}
    per = {'cross': [], 'within': []}
    for seed in (0, 1, 2):
        for tag, c in (('cross', True), ('within', False)):
            per[tag].append(np.mean([search_score(search_embed(cw, f, j, seed, X, os.path.join(out_dir, 'cache')),
                                                  search_embed(ch, f, j, seed, X, os.path.join(out_dir, 'cache')), *eps[(f, j, c)]) for f, j in SPLITS], 0))
    row = {'wrist': wspec, 'head': hspec, 'rf_s': [M.receptive_field(cw) / 20, M.receptive_field(ch) / 20],
           **{tag: {'fused': [float(v.max()) for v in V], 'wrist': [float(v[0]) for v in V], 'head': [float(v[-1]) for v in V]} for tag, V in per.items()}}
    with open(os.path.join(out_dir, 'results.jsonl'), 'a') as fh:
        fh.write(json.dumps(row) + '\n')


def search_report(out_dir):
    # Mean and spread over the three seeds (the search keeps the smallest network within one spread of the best).
    for r in map(json.loads, open(os.path.join(out_dir, 'results.jsonl'))):
        c, w = r['cross'], r['within']
        print(f"{r['wrist'] or '-':36s} {r['head'] or '-':28s} cross {np.mean(c['fused']) * 100:5.1f} +- {np.std(c['fused']) * 100:3.1f} "
              f"(watch {np.mean(c['wrist']) * 100:5.1f}, earbud {np.mean(c['head']) * 100:5.1f}) within {np.mean(w['fused']) * 100:5.1f}")
