"""Learning from another person. Two pairs of people did the same three exercises: B and C (lunges, push-ups, squats),
and A and D (bench press, triceps pushdown, seated leg curl). Each trial takes one 5 s example of
every exercise, from the query person or from the other person, and names each window of the query person's other
recordings as one of the three."""

import itertools
import zipfile
from pathlib import Path

import numpy as np

import models as M
from data import FS, WIN, exercise_label, load_marks, markers, sensor_logger, windows
from enroll import fit_fold, load, moments, save_json, setup, transform, unit

# Each person's file names mapped to the shared exercise names (A's two triceps and leg curl
# variants count as D's single exercise). The order of the people sets the order of the trials.
PAIRS = {'B_C': {'B': {'lunges': 'lunges', 'pushups': 'pushups', 'squats': 'squats'},
                 'C': {'lunges': 'lunges', 'pushups': 'pushups', 'squats': 'squats'}},
         'A_D': {'A': {'plate_loaded_flat_bench': 'bench_press', 'triceps_cable_pushdown': 'tricep_pulldown',
                             'triceps_pushdown': 'tricep_pulldown', 'seated_hamstring': 'seated_leg_curl', 'hamstring_curl': 'seated_leg_curl'},
                    'D': {'bench_press': 'bench_press', 'tricep_pulldown': 'tricep_pulldown', 'seated_leg_curl': 'seated_leg_curl'}}}
DRAWS = 20   # random example windows per choice of example recordings


def windows_of(source, marks, person, names):
    """The person's 5 s windows per recording: inside the tapped start and end markers, or for A
    inside the AI-marked sets."""
    by_rec = {t['recording']: t for t in marks}
    out = []
    for path in sorted((source / person).rglob('*.zip')):
        rel = path.relative_to(source).as_posix()
        t = by_rec.get(rel)
        label = t['exercise'] if person == 'A' and t else exercise_label(path)
        if label not in names or (person == 'A' and (not t or not t['ai_spans'] or t['ai_status'] == 'no_set')):
            continue
        with zipfile.ZipFile(path) as z:
            if not {'WatchAccelerometerUncalibrated.csv', 'WristMotion.csv', 'Headphone.csv'} <= set(z.namelist()):
                continue
            mk = markers(z)
        wrist, head, _, _ = sensor_logger(path)
        if person == 'A':
            offs = [w for s in t['ai_spans'] for w in windows(tuple(s), t['origin_s'], len(wrist) / FS)]
        else:
            offs = windows(mk, 0.0, len(wrist) / FS) if mk else []
        if offs:
            out.append({'recording': rel, 'exercise': names[label], 'wrist': np.stack([wrist[o:o + WIN] for o in offs]),
                        'head': np.stack([head[o:o + WIN] for o in offs])})
    return out


def rules_from(fit):
    # Each rule is a weight between the devices on raw or whitened embeddings (0: watch only, 1: earbud only).
    return {'watch': ('raw', 0.0), 'airpods': ('raw', 1.0), 'F0x': ('raw', fit['raw']['F0x']['w']),
            'F2x': ('raw', fit['raw']['F2x']['head_share']), 'white_F2x': ('white', fit['white']['F2x']['head_share']),
            'white_watch': ('white', 0.0), 'white_airpods': ('white', 1.0)}


def episodes(recs, demo_person, query_person, classes, rng):
    """Trials as (example window per exercise, query recordings): every way of picking one example recording per exercise
    from the demo person, DRAWS random windows each, scored on all of the query person's other recordings."""
    idx = {c: [i for i, r in enumerate(recs) if r['person'] == demo_person and r['exercise'] == c] for c in classes}
    if any(not v for v in idx.values()):
        return []
    out = []
    for combo in itertools.product(*(idx[c] for c in classes)):
        q = [i for i, r in enumerate(recs) if r['person'] == query_person and r['exercise'] in classes and i not in combo]
        if not q or any(not any(recs[i]['exercise'] == c for i in q) for c in classes):
            continue
        for _ in range(DRAWS):
            out.append(([(ri, int(rng.integers(len(recs[ri]['wrist'])))) for ri in combo], q))
    return out


def score(Z, recs, eps, classes, w):
    # Mean over trials of the three-way recall (averaged over exercises) with weight w on the earbud.
    res = []
    for demo, q in eps:
        Pw = np.stack([Z['wrist'][ri][j] for ri, j in demo])
        Ph = np.stack([Z['head'][ri][j] for ri, j in demo])
        Qw = np.concatenate([Z['wrist'][i] for i in q])
        Qh = np.concatenate([Z['head'][i] for i in q])
        y = np.concatenate([[classes.index(recs[i]['exercise'])] * len(Z['wrist'][i]) for i in q])
        pred = ((1 - w) * Qw @ Pw.T + w * Qh @ Ph.T).argmax(1)
        res.append(np.mean([np.mean(pred[y == c] == c) for c in range(len(classes))]))
    return float(np.mean(res))


def run(source, marks_json, run_dir, outj):
    """Score both pairs with the 15 encoders of a run (5 folds x 3 seeds), using each fold's fitted weights."""
    setup('standard')
    source = Path(source)
    marks = load_marks(marks_json)
    data = {pair: [dict(r, person=p) for p, names in people.items() for r in windows_of(source, marks, p, names)]
            for pair, people in PAIRS.items()}
    for pair, recs in data.items():
        print(pair, {p: sum(r['person'] == p for r in recs) for p in PAIRS[pair]}, 'recordings', flush=True)
    rows = []
    for f in range(5):
        _, fit, base_all, _, lam, _ = fit_fold(run_dir, f)
        rules = rules_from(fit)
        for seed in (0, 1, 2):
            enc = {d: M.Trained.load(f'{run_dir}/model_f{f}_main_{d}_s{seed}.pt') for d in ('wrist', 'head')}
            mom = moments(load(run_dir, f, 'main', seed), base_all)
            for pair, recs in data.items():
                people, classes = list(PAIRS[pair]), sorted({r['exercise'] for r in recs})
                # Embed every recording once, raw and whitened with MM-Fit's statistics.
                Z = {'raw': {d: [unit(enc[d].embed(r[d])) for r in recs] for d in ('wrist', 'head')}}
                Z['white'] = {d: [transform({d: z}, {d: mom[d]}, {d: lam[d]})[d] for z in Z['raw'][d]] for d in ('wrist', 'head')}
                for q_person in people:
                    for d_person in people:
                        eps = episodes(recs, d_person, q_person, classes, np.random.default_rng(1300 + 10 * f + seed))
                        if eps:
                            rows.append({'pair': pair, 'fold': f, 'seed': seed, 'query': q_person, 'demo': d_person,
                                         'same_person': q_person == d_person, 'episodes': len(eps),
                                         **{name: score(Z[emb], recs, eps, classes, w) for name, (emb, w) in rules.items()}})
        print(f'fold {f} done', flush=True)
    save_json(outj, {'rows': rows})
    # Summary: each rule's mean recall, and per query person how much the shift-fitted fusion beats the watch.
    for pair in PAIRS:
        for same in (True, False):
            R = [r for r in rows if r['pair'] == pair and r['same_person'] == same]
            print(pair, 'same person' if same else 'other person',
                  {k: round(np.mean([r[k] for r in R]) * 100, 1) for k in rules_from(fit)})
            for q in PAIRS[pair]:
                g = np.array([r['white_F2x'] - r['watch'] for r in R if r['query'] == q]) * 100
                print(f'   query {q}: gain over the watch {g.mean():+.1f} ({np.sum(g > 0)}/{len(g)} encoders)')
