"""Our Apple Watch + AirPods recordings: window sets from the set marks, participant A's results (Tables 3 and 4),
and the earbud's rotation range checked on E (Table 2, stage 5)."""

import collections
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import torch

import enroll as E
import models as M
from data import FS, WIN, _resample, _rows, headphone_motion, load_marks, recording_day, sensor_logger, windows

ARMS = ('crop', 'detector', 'ai')
RULES = ['wrist', 'head', 'F0x', 'gate_full', 'white_wrist', 'white_F2x', 'ada_F2x', 'adwk_wrist', 'adak_F2x', 'adae_F2x']
BASELINES = ['wrist_b', 'teen_wrist']


def build(marks_json, source, out, participant='A'):
    """Back-to-back 5 s windows inside each recording's set under every windowing -> OUT/windows_<arm>.npz for A
    (watch and earbud) or OUT/earbud_only_<arm>.npz for E (AirPods only)."""
    data = {a: collections.defaultdict(list) for a in ARMS}
    seen = set()
    for t in [t for t in load_marks(marks_json) if t['participant'] == participant]:
        # Recordings with a span under every windowing and at least one full window in each. Exact copies only once.
        spans = {'crop': [t['crop']], 'detector': [t['detector']] if t['detector'] else [], 'ai': t['ai_spans'] or []}
        offs = {a: [w for s in spans[a] for w in windows(s, t['origin_s'], t['end_s'])] for a in ARMS}
        if t['ai_status'] == 'no_set' or not all(offs.values()):
            continue
        with zipfile.ZipFile(Path(source) / t['recording']) as z:
            key = hashlib.sha256(z.read('Headphone.csv')).hexdigest()
            if participant != 'A':
                tt, motion = headphone_motion(_rows(z, 'Headphone.csv'))
                head, day = _resample(tt, motion, int(tt[-1] * FS)).astype(np.float32), recording_day(z)
        if key in seen:
            continue
        seen.add(key)
        if participant == 'A':
            wrist, head, bud, day = sensor_logger(Path(source) / t['recording'])
        for a in ARMS:
            for w in offs[a]:
                row = {'head': head[w:w + WIN], 'exercise': t['exercise'], 'recording': t['recording'], 'session': t['session'], 'day': day, 't0': w / FS}
                if participant == 'A':
                    row.update(wrist=wrist[w:w + WIN], bud=bud, ai_status=t['ai_status'])
                for k, v in row.items():
                    data[a][k].append(v)
    Path(out).mkdir(parents=True, exist_ok=True)
    for a in ARMS:
        np.savez_compressed(Path(out) / f"{'windows' if participant == 'A' else 'earbud_only'}_{a}.npz",
                            **{k: np.array(v, np.float32) if k in ('wrist', 'head') else np.array(v) for k, v in data[a].items()})
        print(a, len(data[a]['exercise']), 'windows,', len(set(data[a]['recording'])), 'recordings,', len(set(data[a]['exercise'])), 'exercises')


def evaluate(run, seeds, npz, outj, folds=None, confident=False, workout=None, query_npz=None, baselines=False, estimated=False):
    """Each exercise added from K windows of one of its recordings next to the fold's 8 MM-Fit exercises. New recall on its
    other recordings, old recall on MM-Fit's test people. The options select recordings and the extra rules (README)."""
    E.setup('standard')

    def pick(w):
        keep = np.ones(len(w['exercise']), bool)
        if workout:
            keep &= np.isin(w['exercise'], np.unique(w['exercise'][np.char.startswith(w['session'].astype(str), workout + '_day')]))
        if confident:
            keep &= np.isin(w['ai_status'], ['ok', 'multi'])
        return keep

    # Example windows come from npz. Query windows from query_npz if given, restricted to recordings present in both.
    win = np.load(npz)
    qwin = np.load(query_npz) if query_npz else win
    keep, qkeep = pick(win), pick(qwin)
    both = set(win['recording'][keep].astype(str)) & set(qwin['recording'][qkeep].astype(str))
    idx = np.where(keep & np.isin(win['recording'].astype(str), list(both)))[0]
    qidx = np.where(qkeep & np.isin(qwin['recording'].astype(str), list(both)))[0]
    ex, recs, sess = [str(e) for e in win['exercise'][idx]], win['recording'][idx].astype(str), win['session'][idx].astype(str)
    qex, qrecs, qsess = [str(e) for e in qwin['exercise'][qidx]], qwin['recording'][qidx].astype(str), qwin['session'][qidx].astype(str)
    names = sorted(set(ex))
    rec_of = {e: sorted({r for r, x in zip(recs, ex) if x == e}) for e in names}
    session_ex = {s: {x for x, t in zip(ex, sess) if t == s} for s in set(sess)}
    acc = {}
    for f in folds if folds is not None else range(5):
        MS, _, base_all, _, lam, variants = E.fit_fold(run, f, gate=True, teen=baselines, adapt=('adw', 'ada'))
        nb = len(base_all)
        oq = np.where(np.isin(E.DS.wid, E.TEST_W) & E.DS.nonov & np.isin(E.DS.y, base_all))[0]   # old-exercise queries: MM-Fit's test people
        for seed in seeds:
            # Embeddings per variant: MM-Fit's windows (for the references and the old queries), example windows, query windows.
            Em = E.load(run, f, 'main', seed)
            Eo = {d: v[idx] for d, v in E.load(run, f, 'main', seed, pre=E.prefix(npz)).items()}
            Eq = {d: v[qidx] for d, v in E.load(run, f, 'main', seed, pre=E.prefix(query_npz or npz)).items()}
            mom = E.moments(Em, base_all)
            VV = {'raw': (Em, Eo, Eq), 'white': (E.transform(Em, mom, lam), E.transform(Eo, mom, lam), E.transform(Eq, mom, lam))}
            BS = {k: E.base_stats(v[0], base_all) for k, v in VV.items()}
            rng = np.random.default_rng(5000 + 10 * f + seed)
            for K in E.KS:
                for _ in range(30):
                    # One recording per exercise gives the examples. Every window of the other recordings is a query.
                    demo = {e: rec_of[e][rng.integers(len(rec_of[e]))] for e in names}
                    sup = {e: rng.choice(np.where(recs == demo[e])[0], min(K, (recs == demo[e]).sum()), replace=False) for e in names}
                    q = np.array([i for i in range(len(qex)) if qrecs[i] != demo[qex[i]]])
                    yq = np.concatenate([[names.index(qex[i]) + nb for i in q], [base_all.index(c) for c in E.DS.y[oq]]])
                    vns = ['raw', 'white', 'ada', 'adwk', 'adak'] + ['teen'] * baselines + ['adae'] * estimated
                    for vn in vns:
                        src = vn[:3] if vn[:4] in ('adwk', 'adak', 'adae') else vn
                        V, Vo, Vq = VV[variants[src].get('emb', 'raw')]
                        Pd, sp = E.add_new(V, *BS[variants[src].get('emb', 'raw')], {d: [Vo[d][sup[e]] for e in names] for d in V}, K,
                                           variants['teen']['teen_par'] if vn == 'teen' else None)
                        if vn == 'ada':   # relabeling on all query windows at once
                            Pd = E.refine(Pd, {d: Vq[d][q] for d in V}, **variants[vn]['adapt'])
                        Qw, Qh = (np.concatenate([Vq[d][q], V[d][oq]]) for d in ('wrist', 'head'))
                        st = E.step(Pd, sp, base_all, names, K, Qw, Qh, yq)
                        if vn[:4] in ('adwk', 'adak', 'adae'):   # relabeling per query session, with only its listed exercises
                            v0 = E.view(st)
                            for s in sorted(set(qsess[q])):
                                pos = np.where(qsess[q] == s)[0]
                                if vn == 'adae':
                                    active = E.estimated_list(E.scores(MS[src]['F2x'], dict(v0, Sw=v0['Sw'][pos], Sh=v0['Sh'][pos])))
                                else:
                                    active = np.zeros(nb + len(names), bool)
                                    active[[nb + names.index(e) for e in session_ex[s]]] = True
                                Ps = E.refine(Pd, {d: Vq[d][q[pos]] for d in V}, active=active, **variants[src]['adapt'])
                                st['Sw'][pos], st['Sh'][pos] = Vq['wrist'][q[pos]] @ Ps['wrist'].T, Vq['head'][q[pos]] @ Ps['head'].T
                        # Old recall and each exercise's new recall, per rule.
                        own = yq >= nb
                        for k, m in MS[src].items():
                            name = k if vn == 'raw' else f'{vn}_{k}'
                            if name not in RULES and not (baselines and name in BASELINES):
                                continue
                            pred = E.scores(m, E.view(st)).argmax(1)
                            r = {'old': float(np.mean(E.recall(pred[~own], yq[~own], range(nb))))}
                            for j in np.unique(yq[own]):
                                r[names[j - nb]] = float(np.mean(pred[yq == j] == j))
                            for k2, v in r.items():
                                acc.setdefault((f, seed, K, name), {}).setdefault(k2, []).append(v)
        print(f'fold {f} done', flush=True)
    rows = [{'f': f, 'seed': s, 'K': K, 'rule': rule, **{k: float(np.mean(v)) for k, v in d.items()}} for (f, s, K, rule), d in acc.items()]
    E.save_json(outj, {'exercises': names, 'rows': rows})


def validate_earbud(npz, runs):
    """Each run's earbud encoders on E's AirPods-only windows (Table 2, stage 5), one workout type at a time: each
    exercise from one window of one recording, accuracy on the other recordings (averaged over exercises), within and
    across sessions. 15 encoders x 20 trials."""
    win = np.load(npz)
    ex, rec, ses = (win[k].astype(str) for k in ('exercise', 'recording', 'session'))
    grp = np.array([x.split('_day')[0] for x in ses])
    X = torch.tensor(win['head'], device=M.DEV)
    out = []
    for run in runs:
        out.append(_earbud_accuracy(run, X, ex, rec, ses, grp))
        print(f"{run}: same session {out[-1]['within'] * 100:.1f}, other sessions {out[-1]['across'] * 100:.1f}", flush=True)
    return out


def _earbud_accuracy(run, X, ex, rec, ses, grp):
    rng = np.random.default_rng(0)
    acc = collections.defaultdict(list)
    for f, s_ in [(f, s) for f in range(5) for s in range(3)]:
        Z = M.Trained.load(f'{run}/model_f{f}_main_head_s{s_}.pt').embed(X)
        for g in sorted(set(grp)):
            inG = np.where(grp == g)[0]
            cls = sorted(set(ex[inG]))
            for _ in range(20):
                demo = {}
                for c in cls:
                    rs = sorted(set(rec[inG][ex[inG] == c]))
                    idx = np.where(rec == rs[rng.integers(len(rs))])[0]
                    demo[c] = idx[rng.integers(len(idx))]
                q = np.array([i for i in inG if rec[i] not in {rec[i] for i in demo.values()}])
                same = np.array([ses[i] == ses[demo[ex[i]]] for i in q])
                ok = np.array(cls)[(Z[q] @ np.stack([Z[demo[c]] for c in cls]).T).argmax(1)] == ex[q]
                for mk, m in (('within', same), ('across', ~same)):
                    v = [ok[m & (ex[q] == c)].mean() for c in cls if np.any(m & (ex[q] == c))]
                    acc[(g, mk)].append(float(np.mean(v)) if v else np.nan)
    return {mk: float(np.mean([np.nanmean(acc[(g, mk)]) for g in sorted(set(grp))])) for mk in ('within', 'across')}
