import numpy as np

import data


def test_windows_fit_inside_the_set_and_the_recording():
    # 20 samples a second and 5 s windows: a set from 3 s to 15 s holds two whole windows.
    assert data.windows((3.0, 15.0), 0.0, 60.0) == [60, 160]
    # The recording's own start and end cut the set: with data from 2 s to 11.9 s only one window fits.
    assert data.windows((0.0, 30.0), 2.0, 11.9) == [40]
    assert data.windows((0.0, 4.0), 0.0, 60.0) == []


def test_exercise_names_from_file_names():
    assert data.exercise_label('sensor_log_cable_row_set_2.zip') == 'cable_row'
    assert data.exercise_label('Bench Press set 1-2026-12-01_06-29-23.zip') == 'bench_press'
    assert data.exercise_label('sensor_log_push_ups.zip') == 'pushups'
    assert data.exercise_label('sensor_log_tricep_extension_set_1 (2).zip') == 'tricep_extensions'


def test_resampling_averages_each_bin_and_fills_empty_ones():
    # Two samples land in the first 50 ms bin and two in the fifth. The three empty bins in between are interpolated.
    t = np.array([0.0, 0.01, 0.2, 0.21])
    x = np.array([[1.0], [3.0], [5.0], [7.0]])
    np.testing.assert_allclose(data._resample(t, x, 5)[:, 0], [2, 3, 4, 5, 6])
