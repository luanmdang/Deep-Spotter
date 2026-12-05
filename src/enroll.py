"""Learning new exercises from a few examples with the watch and the earbud: MM-Fit folds and encoders, each exercise's
reference (the average embedding of its examples), whitening, relabeling, and the rules that combine the two devices."""

import glob
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import models as M

torch.set_num_threads(int(os.environ.get('NTHREADS', '1')))

WHOLE = ['squats', 'lunges', 'situps', 'pushups', 'jumping_jacks']
ARM = ['bicep_curls', 'tricep_extensions', 'dumbbell_rows', 'dumbbell_shoulder_press', 'lateral_shoulder_raises']
TEST_W, VAL_W = [0, 5, 12, 13, 20], [14, 15, 19]
TRAIN_W = [w for w in range(21) if w not in TEST_W + VAL_W]
PERSON_P = [8, 9, 10, 11]   # one person's four workouts (matched by body proportions, since MM-Fit does not say who is who)
SAME_PERSON = {(0, 5), (5, 0)}   # workouts 0 and 5 also look like one person, so this pair does not count as two people
# Fold f treats one whole-body and one arm exercise as new. Four pairs of the eight old exercises take turns playing new
# ones in the rehearsals, each with an extra encoder that never saw its pair.
FOLDS = [{'new': [WHOLE[f], ARM[f]], 'aux': [[w, a] for w, a in zip([c for c in WHOLE if c != WHOLE[f]], [c for c in ARM if c != ARM[f]])]}
         for f in range(5)]
# Test units (demonstration workout, query workout): one workout, two sessions of one person (left out of training), or two people.
PROTOCOLS = {
    'standard': {'train_w': TRAIN_W, 'units': [(w, w) for w in TEST_W]},
    'xsession': {'train_w': [w for w in TRAIN_W if w not in PERSON_P], 'units': [(a, b) for a in PERSON_P for b in PERSON_P]},
    'xperson': {'train_w': TRAIN_W, 'units': [(a, b) for a in TEST_W for b in TEST_W]},
}
KS, NDRAW_AUX = (1, 2, 3), 10                       # examples per new exercise. Rehearsals per workout and K
WG = np.round(np.arange(0, 1.0001, 0.05), 2)        # candidate earbud weights (0: the watch alone, 1: the earbud alone)
B0 = np.round(np.arange(-0.1, 0.1001, 0.005), 3)    # candidate bonuses for new exercises
TEEN_GRID = [(a, t) for a in (0.6, 0.7, 0.8, 0.9, 1.0) for t in (4, 8, 16, 32)]
WHITE_L = (0.1, 0.25, 0.5, 0.75)                     # how much uniform spread to blend in when whitening
ADA_TAU, ADA_N0 = (5, 10, 20, 40, 80, 160), (0.3, 1, 3)   # relabeling: how sharply windows are assigned, pull of the start
DS = SimpleNamespace()   # the loaded MM-Fit windows and the protocol in use


def unit(x):
    # Scale each vector to length 1. Embeddings are compared by cosine similarity.
    a = np.asarray(x)
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def hm(a, b):
    # Harmonic mean of new- and old-exercise recall: high only when both are.
    return 2 * a * b / (a + b) if a + b else 0.0


def save_json(path, value):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(value, fh, indent=2, sort_keys=True)


def setup(pname):
    # Load MM-Fit's windows with each window's exercise, workout and set. Examples and queries are non-overlapping
    # windows with complete earbud data. Known exercises are summarized from the training workouts.
    DS.npz = os.environ.get('MMFIT_NPZ', os.path.join('data', 'mmfit', 'mmfit_w100_h20.npz'))
    D = np.load(DS.npz)
    DS.P, DS.CL = PROTOCOLS[pname], [str(c) for c in D['classes']]
    DS.y, DS.wid, DS.sid, DS.off, DS.hok = (D[k] for k in ('y', 'workout', 'set_id', 'offset', 'head_ok'))
    DS.nonov = (DS.off % 100 == 0) & DS.hok
    DS.TRW = np.isin(DS.wid, DS.P['train_w'])
    return D


def episode(base_idx, new_idx, ws, wq, K, rng, one_at_a_time):
    # One trial: K examples from one set of each new exercise in workout ws, and as queries every window of workout wq
    # outside those sets. The new exercises are added together, or one after the other.
    sup, used = {}, []
    for c in new_idx:
        cand = [s for s in np.unique(DS.sid[(DS.wid == ws) & (DS.y == c)]) if ((DS.sid == s) & DS.nonov).sum() >= K]
        if not cand:
            return None
        s = cand[rng.integers(len(cand))]
        used.append(s)
        sup[c] = rng.choice(np.where((DS.sid == s) & DS.nonov)[0], K, replace=False)
    q = np.where((DS.wid == wq) & DS.nonov & ~np.isin(DS.sid, used) & np.isin(DS.y, list(base_idx) + list(new_idx)))[0]
    if len(q) == 0 or any(not np.any(DS.y[q] == c) for c in new_idx):
        return None
    return {'sup': sup, 'q': q, 'K': K, 'adds': [[c] for c in rng.permutation(new_idx)] if one_at_a_time else [list(new_idx)]}


def train(pname, wname, hname, out, seeds, wrist_from=None):
    """Per fold, both devices' main encoders (one per seed) and the four extra encoders (seed 0) that each leave out a
    pair of old exercises. wrist_from reuses another run's watch encoders."""
    D = setup(pname)
    X = {'wrist': torch.tensor(D['Xw'].astype(np.float32), device=M.DEV), 'head': torch.tensor(D['Xh'].astype(np.float32), device=M.DEV)}
    cfg = {'wrist': M.CONFIGS[wname], 'head': M.CONFIGS[hname]}
    os.makedirs(out, exist_ok=True)
    save_json(os.path.join(out, 'configs.json'), {'protocol': pname, 'names': [wname, hname], **cfg})
    for f, fold in enumerate(FOLDS):
        old = [c for c in DS.CL if c not in fold['new']]
        for name, classes, seed in [('main', old, s) for s in seeds] + [(f'aux{j}', [c for c in old if c not in p], 0) for j, p in enumerate(fold['aux'])]:
            # Each encoder learns its classes on the training workouts. The best epoch is picked on the validation ones.
            ymap = np.full(len(DS.CL), -1)
            ymap[[DS.CL.index(c) for c in classes]] = np.arange(len(classes))
            ylab = ymap[DS.y]
            trm = np.isin(DS.wid, DS.P['train_w']) & (ylab >= 0)
            vam = np.isin(DS.wid, VAL_W) & (ylab >= 0) & (DS.off % 100 == 0)
            for dev in ('wrist', 'head'):
                stem = f'f{f}_{name}_{dev}_s{seed}'
                if os.path.exists(os.path.join(out, f'model_{stem}.pt')):
                    continue
                if dev == 'wrist' and wrist_from:
                    for p in glob.glob(os.path.join(wrist_from, f'*_{stem}.*')):
                        os.symlink(os.path.realpath(p), os.path.join(out, os.path.basename(p)))
                    continue
                keep = DS.hok if dev == 'head' else True
                m, acc = M.train_encoder(cfg[dev], X[dev], np.where(trm & keep)[0], np.where(vam & keep)[0], ylab, len(classes), seed)
                np.save(os.path.join(out, f'emb_{stem}.npy'), m.embed(X[dev]))
                m.save(os.path.join(out, f'model_{stem}.pt'))
                print(f'{stem}: validation accuracy {acc:.3f}', flush=True)


def prefix(npz):
    # A window set's embeddings are saved next to the encoders as emb-<set name>_f<fold>_main_<device>_s<seed>.npy.
    return 'emb-' + os.path.basename(str(npz))[:-4]


def embed(run, npz):
    # Embed a window set with every main encoder of a run.
    win = np.load(npz)
    for p in sorted(glob.glob(os.path.join(run, 'model_f*_main_*_s*.pt'))):
        m = M.Trained.load(p)
        np.save(os.path.join(run, os.path.basename(p).replace('model', prefix(npz), 1)[:-3] + '.npy'), m.embed(win[m.cfg['src']]))


def load(run, f, name, seed, pre='emb'):
    return {d: np.load(os.path.join(run, f'{pre}_f{f}_{name}_{d}_s{seed}.npy')) for d in ('wrist', 'head')}


def base_stats(V, base_idx):
    # References of the known exercises from the training workouts, and how spread out each exercise's windows are.
    Pb, spb = {}, {}
    for d in V:
        m = DS.TRW & (DS.hok if d == 'head' else True)
        Z = [V[d][m & (DS.y == c)] for c in base_idx]
        Pb[d] = np.stack([unit(z.mean(0)) for z in Z])
        spb[d] = np.array([float(1 - (unit(z) @ p).mean()) for z, p in zip(Z, Pb[d])])
    return Pb, spb


def moments(E, base_idx):
    # For whitening: the center of the known exercises, and how windows vary around their own exercise's average.
    out = {}
    for d in E:
        m = DS.TRW & (DS.hok if d == 'head' else True)
        Z = [E[d][m & (DS.y == c)] for c in base_idx]
        mus = np.stack([z.mean(0) for z in Z])
        R = np.concatenate([z - mu for z, mu in zip(Z, mus)])
        out[d] = (mus.mean(0), R.T @ R / len(R))
    return out


def transform(E, mom, lam):
    # Whitening: center on the known exercises and rescale so that the variation within an exercise is the same in every
    # direction (lam blends in a uniform spread to keep this stable), then back to unit length.
    V = {}
    for d in E:
        mu, C = mom[d]
        Cs = (1 - lam[d]) * C + lam[d] * np.trace(C) / len(C) * np.eye(len(C))
        ev, U = np.linalg.eigh(Cs)
        ev = np.maximum(ev, max(float(np.trace(Cs) / len(Cs)) * 1e-8, 1e-12))
        V[d] = unit((E[d] - mu) @ (U * ev ** -0.5) @ U.T)
    return V


def teen(pn, Pb, a, t):
    # Nudge each new reference toward the known exercises it resembles (TEEN, Wang et al. 2023).
    s = t * pn @ Pb.T
    s = np.exp(s - s.max(1, keepdims=True))
    s /= s.sum(1, keepdims=True)
    return unit(a * pn + (1 - a) * s @ Pb)


def class_features(P, spread, is_new, K):
    # What the learned gate reads per exercise: new or known, number of examples, the spread of its examples on each
    # device, and its similarity to the nearest known exercise on each device.
    old = ~is_new
    feats = np.zeros((len(is_new), 6))
    for i in range(len(is_new)):
        feats[i, 0] = float(is_new[i])
        feats[i, 1] = np.log(K[i]) if is_new[i] else np.log(100.0)
        for j, d in enumerate(('wrist', 'head')):
            feats[i, 2 + j] = spread[d][i]
            sims = P[d][old] @ P[d][i]
            feats[i, 4 + j] = (sims if is_new[i] else sims[np.where(old)[0] != i]).max()
    return feats


def step(Pd, sp, base_idx, enrolled, K, Qw, Qh, yq):
    # Every query window scored against every reference, on each device.
    is_new = np.arange(len(base_idx) + len(enrolled)) >= len(base_idx)
    return {'Sw': Qw @ Pd['wrist'].T, 'Sh': Qh @ Pd['head'].T, 'yq': yq, 'cls': list(base_idx) + list(enrolled), 'nb': len(base_idx),
            'feats': class_features(Pd, sp, is_new, np.where(is_new, K, 1))}


def add_new(V, Pb, spb, sup, K, teen_par=None):
    # References after adding the new exercises from their examples (sup: each new exercise's example embeddings).
    Pd, sp = {}, {}
    for d in V:
        pn = unit(np.stack([s.mean(0) for s in sup[d]]))
        spn = [float(1 - (s @ pn[i]).mean()) if K > 1 else 0.0 for i, s in enumerate(sup[d])]
        if teen_par:
            pn = teen(pn, Pb[d], *teen_par[d])
        Pd[d] = np.concatenate([Pb[d], pn])
        sp[d] = np.concatenate([spb[d], spn])
    return Pd, sp


def refine(Pd, Z, w, tau, n0, active=None):
    """Relabeling with the person's own unlabeled windows Z: each window is shared among the exercises in proportion to
    exp(tau x its similarity, earbud weight w), and each reference moves to its start (weight n0) plus the windows it
    received. Three rounds. active limits this to some exercises, e.g. the session's exercise list."""
    P = Pd
    a = np.arange(len(Pd['wrist'])) if active is None else np.where(active)[0]
    for _ in range(3):
        S = tau * ((1 - w) * Z['wrist'] @ P['wrist'][a].T + w * Z['head'] @ P['head'][a].T)
        R = np.exp(S - S.max(1, keepdims=True))
        R /= R.sum(1, keepdims=True)
        P = {d: Pd[d].copy() for d in Pd}
        for d in P:
            P[d][a] = unit(n0 * Pd[d][a] + R.T @ Z[d])
    return P


def estimated_list(S, iters=20):
    # The session's exercise list guessed without labels: estimate how often each exercise occurs from the rule's scores
    # S (Saerens et al. 2002) and keep those above half the uniform share.
    L = S - S.max(1, keepdims=True)
    pi = np.full(S.shape[1], 1.0 / S.shape[1])
    for _ in range(iters):
        R = np.exp(L) * pi
        R /= R.sum(1, keepdims=True)
        pi = R.mean(0)
    return pi > 1.0 / (2 * S.shape[1])


def build(V, Pb, spb, base_idx, ed, teen_par=None, adapt=None):
    # One trial's scores after each addition of new exercises, optionally relabeled on the trial's own query windows.
    steps, enrolled = [], []
    for add in ed['adds']:
        enrolled = enrolled + list(add)
        cls = list(base_idx) + enrolled
        qq = ed['q'][np.isin(DS.y[ed['q']], cls)]
        yq = np.array([cls.index(v) for v in DS.y[qq]])
        Pd, sp = add_new(V, Pb, spb, {d: [V[d][ed['sup'][c]] for c in enrolled] for d in V}, ed['K'], teen_par)
        Z = {d: V[d][qq] for d in V}
        if adapt:
            Pd = refine(Pd, Z, **adapt)
        steps.append(step(Pd, sp, base_idx, enrolled, ed['K'], Z['wrist'], Z['head'], yq))
    return steps


def view(st, base_only=False):
    # A step's scores, or those of its known exercises only.
    c = slice(0, st['nb']) if base_only else slice(None)
    newm = (np.arange(st['nb'] if base_only else st['Sw'].shape[1]) >= st['nb']).astype(float)
    return {'Sw': st['Sw'][:, c], 'Sh': st['Sh'][:, c], 'newm': newm, 'feats': st['feats'][c]}


class Gate(nn.Module):
    # The learned gate: an earbud weight per exercise from its six features.
    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.logs = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def forward(self, f):
        return torch.sigmoid(self.net(f)).squeeze(1)


def train_gate(steps, mu, sd, epochs=60):
    # Fit the gate on the rehearsals with cross-entropy, every exercise weighted equally.
    torch.manual_seed(0)
    g = Gate()
    opt = torch.optim.Adam(g.parameters(), lr=1e-2, weight_decay=1e-3)
    T = [(torch.tensor((e['feats'] - mu) / sd, dtype=torch.float32), torch.tensor(e['Sw'], dtype=torch.float32),
          torch.tensor(e['Sh'], dtype=torch.float32), torch.tensor(e['yq'])) for e in steps]
    for ep in range(epochs):
        for i in np.random.default_rng(ep).permutation(len(T)):
            f, Sw, Sh, yq = T[i]
            w = g(f)
            wt = (1.0 / torch.bincount(yq, minlength=Sw.shape[1]).float().clamp(min=1))[yq]
            loss = (F.cross_entropy(g.logs.exp() * ((1 - w) * Sw + w * Sh), yq, reduction='none') * wt).sum() / wt.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    g.eval()
    return g


# The rules, as named in the results: wrist / head use one device. F0x mixes the devices with a fixed weight. F2x gives
# each device its own scale. White_* whiten first (white_F2x is the paper's shift-fitted rule). Wrist_b adds a bonus for
# new exercises. Teen_wrist nudges new references toward similar known ones. Gate_full lets a small network pick the
# earbud weight. All are fitted in rehearsals on MM-Fit's validation workouts, where two known exercises play new ones.
def scores(m, v):
    # The score of every query window for every exercise under rule m.
    if m['type'] == 'dev':
        return v[m['d']]
    if m['type'] == 'lin':   # a fixed earbud weight w, plus a bonus b0 for new exercises
        return (1 - m['w']) * v['Sw'] + m['w'] * v['Sh'] + m['b0'] * v['newm']
    if m['type'] == 'cal':   # each device's similarity minus 1 times its own scale
        return m['kw'] * (v['Sw'] - 1) + m['kh'] * (v['Sh'] - 1) + m['b0'] * v['newm']
    fz = (v['feats'] - m['fmu']) / m['fsd']   # the learned gate
    with torch.no_grad():
        wc = m['g'](torch.tensor(fz.reshape(-1, 6), dtype=torch.float32)).numpy().reshape(fz.shape[:-1])
    return (1 - wc) * v['Sw'] + wc * v['Sh']


def stack(steps):
    # Rehearsal steps stacked into one table, weighted so that every exercise of every rehearsal has an equal say.
    C, nb = steps[0]['Sw'].shape[1], steps[0]['nb']
    yq = np.concatenate([s['yq'] for s in steps])
    e = np.repeat(np.arange(len(steps)), [len(s['yq']) for s in steps])
    wt = np.zeros(len(yq))
    for i, s in enumerate(steps):
        w = 1.0 / np.bincount(s['yq'], minlength=C)[s['yq']]
        wt[e == i] = w / w.sum() / len(steps)
    A = {'Sw': np.concatenate([s['Sw'] for s in steps]), 'Sh': np.concatenate([s['Sh'] for s in steps]), 'newm': (np.arange(C) >= nb).astype(float)}
    T = {k: torch.tensor(v, dtype=torch.float64) for k, v in A.items()}
    T.update(y=torch.tensor(yq), wt=torch.tensor(wt))
    return {'np': A, 'T': T, 'yq': yq, 'e': e, 'ne': len(steps), 'C': C, 'nb': nb}


def aux_hm(S, A):
    # The rehearsals' average harmonic mean of new- and known-exercise recall (each recall averaged over exercises).
    C = A['C']
    key = A['e'] * C + A['yq']
    n = np.bincount(key, minlength=A['ne'] * C).reshape(-1, C)
    k = np.bincount(key, (S.argmax(1) == A['yq']).astype(float), minlength=A['ne'] * C).reshape(-1, C)
    with np.errstate(invalid='ignore'):
        r = k / n
    rn, ro = np.nanmean(r[:, A['nb']:], 1), np.nanmean(r[:, :A['nb']], 1)
    return float(np.mean(np.where(rn + ro > 0, 2 * rn * ro / np.maximum(rn + ro, 1e-12), 0.0)))


def lin_grid(A, ws, bs):
    # The earbud weight and bonus with the best rehearsal score (the first one on ties).
    pairs = [(w, b) for w in ws for b in bs]
    best = max((aux_hm(scores({'type': 'lin', 'w': w, 'b0': b}, A['np']), A), -i) for i, (w, b) in enumerate(pairs))
    w, b = pairs[-best[1]]
    return {'type': 'lin', 'w': float(w), 'b0': float(b)}


def fit_calibrated(A):
    # Both devices' scales by weighted cross-entropy on the stacked rehearsals (L-BFGS, starting from 20 each).
    th = {k: torch.tensor(float(np.log(20.0)), dtype=torch.float64, requires_grad=True) for k in ('lkw', 'lkh')}

    def loss():
        return (F.cross_entropy(scores({'type': 'cal', 'kw': th['lkw'].exp(), 'kh': th['lkh'].exp(), 'b0': 0.0}, A['T']), A['T']['y'],
                                reduction='none') * A['T']['wt']).sum()

    opt = torch.optim.LBFGS(list(th.values()), lr=1, max_iter=500, tolerance_grad=1e-10, tolerance_change=1e-12, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        L = loss()
        L.backward()
        return L

    opt.step(closure)
    return {'type': 'cal', 'kw': float(th['lkw'].detach().exp()), 'kh': float(th['lkh'].detach().exp()), 'b0': 0.0}


def fit_rules(steps, xsteps, head=False, gate=False):
    # Rules fitted on rehearsals within one workout (watch with a bonus, gate) and across two (fixed weight, scales).
    A, X = stack(steps), stack(xsteps)
    R = {'wrist': {'type': 'dev', 'd': 'Sw'}, 'wrist_b': lin_grid(A, [0.0], B0), 'F0x': lin_grid(X, WG, [0.0]), 'F2x': fit_calibrated(X)}
    if head:
        R['head'] = {'type': 'dev', 'd': 'Sh'}
    if gate:
        allf = np.concatenate([s['feats'] for s in steps])
        R['gate_full'] = {'type': 'gate1', 'g': train_gate(steps, allf.mean(0), allf.std(0) + 1e-6), 'fmu': allf.mean(0), 'fsd': allf.std(0) + 1e-6}
    return R


def rehearsals(run, f):
    # Fold f's rehearsal trials, drawn once: each extra encoder's held-out pair plays the new exercises, with examples and
    # queries in one validation workout (defs) or in two (xdefs).
    new_idx = [DS.CL.index(c) for c in FOLDS[f]['new']]
    base_all = [i for i in range(len(DS.CL)) if i not in new_idx]
    aux = []
    for j, pair in enumerate(FOLDS[f]['aux']):
        Ea = load(run, f, f'aux{j}', 0)
        held = [DS.CL.index(c) for c in pair]
        ab = [c for c in base_all if c not in held]
        rng, rngx = np.random.default_rng(100 * f + j), np.random.default_rng(10000 + 100 * f + j)
        defs = [ed for w_ in VAL_W for K in KS for _ in range(NDRAW_AUX) if (ed := episode(ab, held, w_, w_, K, rng, False))]
        xdefs = [ed for ws in VAL_W for wq in VAL_W for K in KS for _ in range(NDRAW_AUX if ws != wq else 0)
                 if (ed := episode(ab, held, ws, wq, K, rngx, False))]
        aux.append({'E': Ea, 'base': ab, 'defs': defs, 'xdefs': xdefs, 'mom': moments(Ea, ab)})
    return aux, base_all, new_idx


def fit_fold(run, f, gate=False, teen=False, adapt=()):
    """Fit every rule of fold f in rehearsals on the validation workouts. gate: also the learned gate. Teen: also TEEN.
    Adapt: relabeling variants to set up ('adw' relabels with the watch alone, 'ada' with both devices)."""
    aux, base_all, new_idx = rehearsals(run, f)

    def aux_steps(emb='raw', lam=None, teen_par=None, adapt=None, cross=False):
        # The rehearsal steps for one embedding (raw or whitened) and optional TEEN or relabeling settings.
        out = []
        for a in aux:
            V = a['E'] if emb == 'raw' else transform(a['E'], a['mom'], lam)
            Pb, spb = base_stats(V, a['base'])
            out += [build(V, Pb, spb, a['base'], ed, teen_par, adapt)[0] for ed in (a['xdefs'] if cross else a['defs'])]
        return out

    def device_hm(steps, ws=(0.0, 1.0)):
        # Rehearsal score of fixed earbud weights (by default the watch alone and the earbud alone).
        A = {'C': steps[0]['Sw'].shape[1], 'nb': steps[0]['nb'], 'ne': len(steps), 'yq': np.concatenate([s['yq'] for s in steps]),
             'e': np.repeat(np.arange(len(steps)), [len(s['yq']) for s in steps])}
        Sw, Sh = (np.concatenate([s[k] for s in steps]) for k in ('Sw', 'Sh'))
        return [aux_hm((1 - w) * Sw + w * Sh, A) for w in ws]

    # Each device's whitening strength and TEEN setting by that device's own rehearsal score.
    wl = [device_hm(aux_steps('white', {'wrist': lm, 'head': lm})) for lm in WHITE_L]
    lam = {d: WHITE_L[int(np.argmax([v[i] for v in wl]))] for i, d in enumerate(('wrist', 'head'))}
    variants = {'raw': {}, 'white': {'emb': 'white', 'lam': lam}}
    if teen:
        tl = [device_hm(aux_steps(teen_par={'wrist': p, 'head': p})) for p in TEEN_GRID]
        variants['teen'] = {'teen_par': {d: TEEN_GRID[int(np.argmax([v[i] for v in tl]))] for i, d in enumerate(('wrist', 'head'))}}
    MS = {vn: fit_rules(aux_steps(**va), aux_steps(**va, cross=True), head=vn == 'raw', gate=gate and vn == 'raw') for vn, va in variants.items()}
    # Relabeling: the embedding, sharpness and pull of the start with the best cross-workout rehearsal score. Then the
    # rules refitted on relabeled rehearsals.
    for vn in [v for v in ('adw', 'ada') if v in adapt]:
        grid = [{**variants[e], 'adapt': {'w': 0.0 if vn == 'adw' else MS[e]['F0x']['w'], 'tau': t, 'n0': n}} for e in ('raw', 'white')
                for t in ADA_TAU for n in ADA_N0]
        variants[vn] = max(grid, key=lambda va: device_hm(aux_steps(**va, cross=True), (va['adapt']['w'],))[0])
        MS[vn] = fit_rules(aux_steps(**variants[vn]), aux_steps(**variants[vn], cross=True))
    print(f'fold {f} ({"+".join(FOLDS[f]["new"])}): whitening strength {lam}', flush=True)
    # The fitted numbers, for the result files.
    fitted = {'white_lam': lam, 'adapt': {vn: {'emb': variants[vn].get('emb', 'raw'), **variants[vn]['adapt']} for vn in ('adw', 'ada') if vn in variants}}
    for vn, R in MS.items():
        fitted[vn] = {k: {'w': m['w'], 'b0': m['b0']} if m['type'] == 'lin' else {'kw': m['kw'], 'kh': m['kh'], 'head_share': m['kh'] / (m['kw'] + m['kh'])}
                      for k, m in R.items() if m['type'] in ('lin', 'cal')}
    return MS, fitted, base_all, new_idx, lam, variants


def recall(pred, yq, cols):
    # Recall of each listed class that has queries.
    return [np.mean(pred[yq == j] == j) for j in cols if (yq == j).any()]
