"""Tests for the camera side: the shaking score and the detector's state handling."""
import numpy as np

import camera_mode
import config


def test_still_scene_scores_zero(shake_track):
    ts, X = shake_track(0.001, 0.0)
    score, freq = camera_mode.shake_score(ts, X)
    assert score == 0.0
    assert freq == 0.0


def test_generalised_shaking_scores_high(shake_track):
    ts, X = shake_track(5.0, 0.03)
    score, freq = camera_mode.shake_score(ts, X)
    assert score > 0.5
    assert 4.0 < freq < 6.0


def test_single_limb_is_not_a_seizure(shake_track):
    """Waving one hand must not score: min_joints is the guard."""
    ts, X = shake_track(5.0, 0.05)
    X[:, 1:, :] = 0.5
    score, _ = camera_mode.shake_score(ts, X)
    assert score == 0.0


def test_two_joints_still_below_min(shake_track):
    ts, X = shake_track(5.0, 0.05)
    X[:, 2:, :] = 0.5
    assert camera_mode.shake_score(ts, X)[0] == 0.0


def test_out_of_band_movement_scores_zero(shake_track):
    for freq in (1.0, 9.0, 12.0):
        ts, X = shake_track(freq, 0.03)
        assert camera_mode.shake_score(ts, X)[0] == 0.0, f"{freq} Hz should be out of band"


def test_score_is_continuous_not_a_cliff(shake_track):
    """The old hard gate jumped 0.000 -> 0.431 between 1.0% and 1.2% of frame height."""
    scores = [camera_mode.shake_score(*shake_track(5.0, amp))[0]
              for amp in np.arange(0.010, 0.030, 0.002)]
    jumps = np.diff(scores)
    assert scores[0] < 0.15                      # small movement stays low
    assert scores[-1] > 0.7                      # large movement saturates high
    assert max(jumps) < 0.35, f"score jumps by {max(jumps):.2f} between adjacent steps"
    assert all(b >= a - 1e-9 for a, b in zip(scores, scores[1:], strict=False))   # monotonic in amplitude


def test_score_monotonic_in_amplitude(shake_track):
    low = camera_mode.shake_score(*shake_track(5.0, 0.012))[0]
    high = camera_mode.shake_score(*shake_track(5.0, 0.030))[0]
    assert high > low


def test_short_window_returns_zero(shake_track):
    ts, X = shake_track(5.0, 0.03)
    assert camera_mode.shake_score(ts[:5], X[:5]) == (0.0, 0.0)


def test_mismatched_lengths_do_not_crash(shake_track):
    ts, X = shake_track(5.0, 0.03)
    assert camera_mode.shake_score(ts, X[:-1]) == (0.0, 0.0)


def test_stale_score_expires(monkeypatch):
    """Tracking lost -> the score must drop to 0, not freeze at its last value."""
    det = camera_mode.ShakeDetector.__new__(camera_mode.ShakeDetector)
    det.ts, det.buf = __import__("collections").deque(), __import__("collections").deque()
    det.prev, det.pose, det.mp = None, object(), None
    det.amp_floor, det.amp_ref = config.CAM_AMP_FLOOR, config.CAM_AMP_REF
    det.backend, det.last, det._last_eval = "fake", (0.85, 5.0), 0.0
    det.last_seen = 100.0

    monkeypatch.setattr(camera_mode.time, "monotonic", lambda: 100.0 + config.CAM_STALE_AFTER_S + 1.0)
    det._reset_window()
    assert det.last == (0.0, 0.0)
    assert len(det.ts) == 0
