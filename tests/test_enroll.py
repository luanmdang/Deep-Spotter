import numpy as np

import enroll as E


def test_whitening_gives_unit_vectors_even_when_the_spread_is_flat():
    out = E.transform({'wrist': np.eye(2, dtype=np.float32)}, {'wrist': (np.zeros(2), np.zeros((2, 2)))}, {'wrist': 0.1})['wrist']
    assert np.isfinite(out).all()
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0)


def test_relabeling_moves_references_toward_the_windows_they_receive():
    refs = {'wrist': np.eye(2), 'head': np.eye(2)}
    windows = {d: E.unit(np.array([[0.8, 0.6]] * 5)) for d in refs}
    moved = E.refine(refs, windows, w=0.5, tau=10, n0=1)
    assert moved['wrist'][0] @ windows['wrist'][0] > refs['wrist'][0] @ windows['wrist'][0]
    # Exercises left off the session's list stay where they were.
    fixed = E.refine(refs, windows, w=0.5, tau=10, n0=1, active=np.array([False, True]))
    np.testing.assert_array_equal(fixed['wrist'][0], refs['wrist'][0])


def _rehearsals(rng, n=6):
    # Made-up trials with 2 known and 2 new exercises: the earbud's scores point at the right exercise, the watch's are noise.
    steps = []
    for _ in range(n):
        y = np.repeat(np.arange(4), 10)
        sh = np.eye(4)[y] * 0.5 + rng.normal(0, 0.1, (40, 4))
        steps.append({'Sw': rng.normal(0, 0.1, (40, 4)), 'Sh': sh, 'yq': y, 'nb': 2})
    return E.stack(steps)


def test_the_fitted_weight_and_scales_favour_the_informative_device():
    A = _rehearsals(np.random.default_rng(0))
    assert E.lin_grid(A, E.WG, [0.0])['w'] >= 0.5
    m = E.fit_calibrated(A)
    assert m['kh'] > m['kw']
    assert E.aux_hm(E.scores(m, A['np']), A) > 0.9


def test_fixed_weight_scores_mix_the_two_devices():
    v = {'Sw': np.array([[1.0, 0.0]]), 'Sh': np.array([[0.0, 1.0]]), 'newm': np.array([0.0, 1.0])}
    np.testing.assert_allclose(E.scores({'type': 'lin', 'w': 0.25, 'b0': 0.1}, v), [[0.75, 0.35]])


def test_the_estimated_exercise_list_finds_the_exercises_present():
    # Windows come from exercises 0 and 2 only. Scores are noisy log-likelihoods.
    rng = np.random.default_rng(0)
    y = np.repeat([0, 2], 20)
    S = 4.0 * np.eye(4)[y] + rng.normal(0, 0.5, (40, 4))
    np.testing.assert_array_equal(E.estimated_list(S), [True, False, True, False])
