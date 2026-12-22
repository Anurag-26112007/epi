"""Tests for the EEG side: windowing, features, labels, decision logic, metrics."""
import numpy as np

import config
import eeg


def test_window_starts_empty_for_short_signal():
    assert eeg.window_starts(config.WIN - 1).size == 0
    assert eeg.window_starts(0).size == 0


def test_window_starts_exactly_one_window():
    assert eeg.window_starts(config.WIN).tolist() == [0]


def test_window_starts_step():
    starts = eeg.window_starts(config.WIN + 3 * config.STRIDE)
    assert starts.tolist() == [0, config.STRIDE, 2 * config.STRIDE, 3 * config.STRIDE]


def test_features_on_short_signal_returns_empty_not_crash():
    """This used to raise 'need at least one array to concatenate'."""
    X, t = eeg.features_from_signal(np.zeros((18, 400), np.float32))
    assert X.shape == (0, eeg.N_FEATURES)
    assert t.size == 0


def test_features_shape_and_times():
    n = config.WIN + 5 * config.STRIDE
    X, t = eeg.features_from_signal(np.random.default_rng(0).standard_normal((18, n)).astype(np.float32))
    assert X.shape == (6, eeg.N_FEATURES)
    assert np.allclose(t, (np.arange(6) * config.STRIDE + config.WIN / 2) / config.FS)


def test_features_are_finite():
    X, _ = eeg.features_from_signal(np.zeros((18, config.WIN * 2), np.float32))
    assert np.isfinite(X).all()


def test_label_windows_centre_mode():
    centres = np.array([8.0, 9.5, 10.0, 10.5])
    y = eeg.label_windows(centres, [(10, 30)], drop_ambiguous=False)
    assert y.tolist() == [0, 0, 1, 1]


def test_label_windows_drops_straddling_windows():
    """A window straddling the onset is half pre-ictal; it must not be called seizure."""
    centres = np.array([8.0, 9.0, 9.5, 10.0, 10.5, 11.5])
    y = eeg.label_windows(centres, [(10, 30)], drop_ambiguous=True)
    assert y[0] == 0            # clearly before
    assert y[2] == -1           # 9.5s: spans 8.5-10.5, straddles onset
    assert y[3] == -1           # 10.0s: spans 9.0-11.0, straddles onset
    assert y[5] == 1            # clearly inside


def test_raise_alarms_needs_k_consecutive():
    prob = np.array([0.9, 0.1, 0.9, 0.9, 0.1, 0.9, 0.9, 0.9])
    t = np.arange(len(prob), dtype=float)
    assert eeg.raise_alarms(prob, t, thr=0.7, k=3, cooldown=0) == [7.0]
    assert eeg.raise_alarms(prob, t, thr=0.7, k=2, cooldown=0) == [3.0, 6.0]


def test_raise_alarms_cooldown_suppresses_repeats():
    prob = np.full(10, 0.9)
    t = np.arange(10, dtype=float)
    assert eeg.raise_alarms(prob, t, thr=0.7, k=3, cooldown=60) == [2.0]
    assert len(eeg.raise_alarms(prob, t, thr=0.7, k=3, cooldown=3)) == 3


def test_event_metrics_counts_every_alarm_exactly_once():
    """detected + false_alarms must equal the number of alarms raised."""
    prob = np.array([0.0, 0.9, 0.9, 0.9, 0.1, 0.1])
    t = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    m = eeg.event_metrics(prob, t, np.zeros(6, int), [[(10.0, 30.0)]], thr=0.7, k=3)
    assert m["alarms"] == 1
    assert m["detected"] + m["false_alarms"] == m["alarms"]


def test_event_metrics_alarm_long_before_onset_is_a_false_alarm():
    """The old 60 s guard band silently swallowed this alarm."""
    prob = np.array([0.0, 0.9, 0.9, 0.9, 0.1, 0.1])
    t = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    m = eeg.event_metrics(prob, t, np.zeros(6, int), [[(10.0, 30.0)]], thr=0.7, k=3)
    assert m["detected"] == 0
    assert m["false_alarms"] == 1


def test_event_metrics_detects_alarm_inside_seizure():
    prob = np.array([0.9, 0.9, 0.9, 0.0, 0.0, 0.0])
    t = np.array([9, 10, 11, 12, 13, 14], dtype=float)
    m = eeg.event_metrics(prob, t, np.zeros(6, int), [[(10.0, 30.0)]], thr=0.7, k=3)
    assert m["detected"] == 1
    assert m["false_alarms"] == 0
    assert m["sensitivity"] == 1.0
    assert m["mean_delay_s"] == 1.0


def test_event_metrics_handles_no_seizures():
    prob = np.zeros(10)
    m = eeg.event_metrics(prob, np.arange(10.0), np.zeros(10, int), [[]], thr=0.7, k=3)
    assert m["seizures"] == 0
    assert np.isnan(m["sensitivity"])
    assert m["false_alarms"] == 0


def test_parse_summary_real_format(chb_summary):
    out = eeg.parse_summary(chb_summary)
    assert out["chb01_03.edf"] == [(2996, 3036)]
    assert out["chb01_04.edf"] == [(1467, 1494), (1732, 1772)]
    assert out["chb01_05.edf"] == []


def test_roc_auc_perfect_and_chance():
    y = np.array([0, 0, 1, 1])
    assert eeg.roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert eeg.roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert abs(eeg.roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-9


def test_roc_auc_ignores_ambiguous_label():
    y = np.array([0, -1, 1, 1])
    assert eeg.roc_auc(y, np.array([0.1, 0.99, 0.8, 0.9])) == 1.0
