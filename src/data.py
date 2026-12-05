"""Raw recordings to 5 s windows at 20 Hz: 6 channels per device, specific force in g and rotation rate in rad/s.
Arrays named 'wrist' hold the watch and arrays named 'head' the earbud, as in MM-Fit."""

import csv
import io
import json
import os
import re
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

FS, WIN, HOP, G = 20, 100, 20, 9.80665   # sample rate (Hz), window and MM-Fit hop (samples), gravity (m/s^2)
MMFIT_EXERCISES = ['squats', 'lunges', 'situps', 'pushups', 'jumping_jacks',
                   'bicep_curls', 'tricep_extensions', 'dumbbell_rows', 'dumbbell_shoulder_press', 'lateral_shoulder_raises']
MMFIT_URL = 'https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip'


class HTTPFile(io.RawIOBase):
    # A remote file that zipfile can seek in, so single members of the 1.7 GB MM-Fit archive download on their own.
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method='HEAD')).headers['Content-Length'])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        end = min(self.pos + len(b), self.size)
        if end <= self.pos:
            return 0
        data = urllib.request.urlopen(urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{end - 1}'})).read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_mmfit(out):
    # Download only the labels and the left watch and left earbud streams of the 21 workouts (about 700 MB).
    z = zipfile.ZipFile(io.BufferedReader(HTTPFile(MMFIT_URL), buffer_size=1 << 23))
    for wi in range(21):
        w = f'w{wi:02d}'
        os.makedirs(os.path.join(out, w), exist_ok=True)
        for k in ('labels.csv', 'sw_l_acc.npy', 'sw_l_gyr.npy', 'eb_l_acc.npy', 'eb_l_gyr.npy'):
            dst = os.path.join(out, w, f'{w}_{k}')
            if not os.path.exists(dst):
                with open(dst, 'wb') as f:
                    f.write(z.read(f'mm-fit/{w}/{w}_{k}'))
        print(w, 'downloaded', flush=True)


def _load(src, w, k):
    # One MM-Fit stream (frame, time in ms, x, y, z), sorted by time.
    d = np.load(os.path.join(src, w, f'{w}_{k}.npy'))
    return d[np.argsort(d[:, 1], kind='stable')]


def _collapse(d):
    # The eSense earbud sends samples in bursts with equal timestamps. Average each burst into one sample.
    ts, inv = np.unique(d[:, 1], return_inverse=True)
    out = np.zeros((len(ts), d.shape[1]))
    np.add.at(out, inv, d)
    out = out / np.bincount(inv)[:, None]
    out[:, 1] = ts
    return out


def _bin(d, t0, n):
    # Average the samples in each 50 ms step from t0, and note which steps received any.
    edges = t0 + np.arange(n + 1) * (1000.0 / FS)
    idx = np.searchsorted(edges, d[:, 1], side='right') - 1
    m = (idx >= 0) & (idx < n)
    out = np.full((n, 3), np.nan)
    s, c = np.zeros((n, 3)), np.zeros(n)
    np.add.at(s, idx[m], d[m, 2:5])
    np.add.at(c, idx[m], 1)
    ok = c > 0
    out[ok] = s[ok] / c[ok, None]
    return out, ok


def _fill(x, ok, max_gap=4):
    # Interpolate over empty steps and flag gaps longer than max_gap steps (windows touching them are not used).
    x, bad = x.copy(), ~ok
    if bad.all():
        return x, bad
    i, good = np.arange(len(x)), np.where(ok)[0]
    for c in range(x.shape[1]):
        x[bad, c] = np.interp(i[bad], good, x[good, c])
    still, run = np.zeros(len(x), bool), 0
    for j in range(len(x)):
        run = run + 1 if bad[j] else 0
        if run > max_gap:
            still[j - run + 1:j + 1] = True
    return x, still


def mmfit_windows(src, out):
    """Save five-second MM-Fit windows to an NPZ path or to the default file in an output directory."""
    output_path = Path(out)
    if output_path.suffix != '.npz':
        output_path /= 'mmfit_w100_h20.npz'
    Xw, Xh, Y, WID, SID, OFF, HOK = [], [], [], [], [], [], []
    nset = 0
    for wi in range(21):
        w = f'w{wi:02d}'
        with open(os.path.join(src, w, f'{w}_labels.csv')) as f:
            labels = [(int(r[0]), int(r[1]), r[3]) for r in csv.reader(f) if r]
        swa, swg = _load(src, w, 'sw_l_acc'), _load(src, w, 'sw_l_gyr')
        eba, ebg = _collapse(_load(src, w, 'eb_l_acc')), _collapse(_load(src, w, 'eb_l_gyr'))
        for s, e, ex in [s for s in labels if s[2] in MMFIT_EXERCISES]:
            # The set's start and end in each stream's own clock. It lasts as long as the shortest stream.
            streams, n = {}, None
            for name, d in (('swa', swa), ('swg', swg), ('eba', eba), ('ebg', ebg)):
                t0, t1 = (np.interp(fr, d[:, 0], d[:, 1]) for fr in (s, e))
                streams[name] = (d, t0)
                n = int((t1 - t0) // (1000.0 / FS)) if n is None else min(n, int((t1 - t0) // (1000.0 / FS)))
            if n < WIN:
                continue
            # 20 Hz, specific force in g.
            res = {name: _fill(*_bin(d, t0, n)) for name, (d, t0) in streams.items()}
            wrist = np.concatenate([res['swa'][0] / G, res['swg'][0]], 1)
            head = np.concatenate([res['eba'][0] / G, res['ebg'][0]], 1)
            wbad, hbad = res['swa'][1] | res['swg'][1], res['eba'][1] | res['ebg'][1]
            # Keep windows with a complete watch signal. Mark those whose earbud signal is complete too.
            for o in range(0, n - WIN + 1, HOP):
                sl = slice(o, o + WIN)
                if wbad[sl].any() or np.isnan(wrist[sl]).any():
                    continue
                Xw.append(wrist[sl])
                Xh.append(np.nan_to_num(head[sl]))
                HOK.append(not (hbad[sl].mean() > 0.1 or np.isnan(head[sl]).any()))
                Y.append(MMFIT_EXERCISES.index(ex))
                WID.append(wi)
                SID.append(nset)
                OFF.append(o)
            nset += 1
        print(w, 'sets so far', nset, 'windows so far', len(Y), flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, Xw=np.array(Xw, np.float32), Xh=np.array(Xh, np.float32), y=np.array(Y),
                        workout=np.array(WID), set_id=np.array(SID), offset=np.array(OFF), head_ok=np.array(HOK), classes=np.array(MMFIT_EXERCISES))


def _rows(z, name):
    return list(csv.DictReader(io.TextIOWrapper(z.open(name), encoding='utf-8')))


def recording_day(z):
    return list(csv.DictReader(io.TextIOWrapper(z.open('Metadata.csv'), encoding='utf-8-sig')))[0]['recording time'][:10]


def _resample(t, X, n):
    # Average the samples in each 50 ms step from t = 0 and interpolate over empty steps.
    idx = np.floor(t * FS).astype(int)
    m = (idx >= 0) & (idx < n)
    s, c = np.zeros((n, X.shape[1])), np.zeros(n)
    np.add.at(s, idx[m], X[m])
    np.add.at(c, idx[m], 1)
    out = s / np.maximum(c, 1)[:, None]
    bad = c == 0
    if bad.any():
        i = np.arange(n)
        for k in range(X.shape[1]):
            out[bad, k] = np.interp(i[bad], i[~bad], out[~bad, k])
    return out


def headphone_motion(rows):
    # The AirPods export gravity (m/s^2) and user acceleration (g) separately. Specific force is minus their sum in g.
    def columns(prefix):
        return np.array([[float(row[prefix + axis]) for axis in 'XYZ'] for row in rows]).reshape(-1, 3)

    times = np.array([float(row['seconds_elapsed']) for row in rows])
    return times, np.concatenate([-(columns('gravity') / G + columns('acceleration')), columns('rotationRate')], axis=1)


def sensor_logger(path):
    """One Sensor Logger export -> 20 Hz watch and earbud arrays, which earbud was worn, and the recording date."""
    with zipfile.ZipFile(path) as z:
        A, W, H, meta = (_rows(z, n) for n in ('WatchAccelerometerUncalibrated.csv', 'WristMotion.csv', 'Headphone.csv', 'Metadata.csv'))
    # The watch's raw accelerometer gives specific force after a sign flip. Its rotation rate comes from WristMotion.
    ta = np.array([float(r['seconds_elapsed']) for r in A])
    xa = -np.array([[float(r[k]) for k in 'xyz'] for r in A])
    tw = np.array([float(r['seconds_elapsed']) for r in W])
    xg = np.array([[float(r[f'rotationRate{k}']) for k in 'XYZ'] for r in W])
    th, xh = headphone_motion(H)
    # Every stream is cut to the time all three cover.
    n = int(min(ta[-1], tw[-1], th[-1]) * FS)
    wrist = np.concatenate([_resample(ta, xa, n), _resample(tw, xg, n)], 1)
    return wrist.astype(np.float32), _resample(th, xh, n).astype(np.float32), H[0]['devicelocation'], meta[0]['recording time'][:10]


# Spellings that mean the same exercise for everyone (MM-Fit's names are kept where they apply).
ALIASES = {
    'baysien_curl': 'bayesian_curl', 'bodyweight_lunges': 'lunges', 'body_weight_lunges': 'lunges', 'bodyweight_pushups': 'pushups',
    'bodyweight_push_ups': 'pushups', 'body_weight_pushups': 'pushups', 'body_weight_push_ups': 'pushups', 'bodyweight_squats': 'squats',
    'body_weight_squats': 'squats', 'cable_lateral_raise': 'lat_raise_cable', 'chest_support_row': 'chest_supported_row', 'lunge': 'lunges',
    'lateral_raise_cable': 'lat_raise_cable', 'lateral_raise_machine': 'lat_raise_machine', 'machine_incline_press': 'incline_machine_press',
    'machine_lateral_raise': 'lat_raise_machine', 'machine_shoulder_press': 'shoulder_press_machine', 'pushup': 'pushups', 'push_up': 'pushups',
    'push_ups': 'pushups', 'rdl': 'romanian_deadlift', 'situp': 'situps', 'sit_up': 'situps', 'sit_ups': 'situps', 'trad_curl': 'traditional_curl',
    'tricep_cable_pushdown': 'triceps_cable_pushdown', 'tricep_extension': 'tricep_extensions', 'triceps_extension': 'tricep_extensions',
    'triceps_extensions': 'tricep_extensions',
}


def exercise_label(path):
    # The exercise in a file name sensor_log_<exercise>[_set_<n>].zip: strip the prefix, a copy counter, an export
    # timestamp and the set number, then lower snake case and the shared aliases.
    stem = re.sub(r'\s*\(\d+\)$', '', Path(path).stem)
    stem = re.sub(r'^sensor[-_\s]+log[-_\s]+', '', stem, flags=re.IGNORECASE)
    stem = re.sub(r'(?:^|[-_\s]+)\d{4}-\d{2}-\d{2}[_T]\d{2}[-:]\d{2}[-:]\d{2}$', '', stem)
    stem = re.sub(r'[-_\s]+set[-_\s]*\d+(?:[-_\s]+\d{1,2}[-_\s]+\d{1,2})?$', '', stem, flags=re.IGNORECASE).strip(' _-')
    label = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', unicodedata.normalize('NFKC', stem))
    label = re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')
    return ALIASES.get(label, label)


def load_marks(path):
    # Where the sets are: per recording of A and of E, a fixed 10-60 s crop, a motion detector's
    # proposal and the spans an AI model marked from plots of the repetitions (ai_spans, with a confidence ai_status).
    with open(path) as fh:
        return json.load(fh)


def markers(archive):
    # The start and end markers that A, B and C tapped while recording, if the export holds exactly a start then an end.
    if 'Annotation.csv' not in archive.namelist():
        return None
    m = [(r['text'].strip().lower(), float(r['seconds_elapsed'])) for r in _rows(archive, 'Annotation.csv')
         if r.get('text', '').strip().lower() in ('start', 'end')]
    return (m[0][1], m[1][1]) if [t for t, _ in m] == ['start', 'end'] else None


def windows(span, origin_s, end_s):
    # Start samples of back-to-back 5 s windows that fit inside the span and inside the time every stream has data.
    a = max(np.ceil(span[0] * FS), np.ceil(origin_s * FS))
    b = min(np.floor(span[1] * FS + 1e-8), np.floor(end_s * FS))
    return list(range(int(a), int(b) - WIN + 1, WIN))
