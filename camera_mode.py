"""EPILEX camera mode: body tracking -> "rhythmic shaking" score between 0 and 1.

Backend 1: MediaPipe Pose (elbows, wrists, knees, ankles).
Backend 2: whole-frame motion energy, used automatically if MediaPipe is absent.

Everything runs locally; frames are never stored or uploaded.

Three deliberate changes from the first version, each fixing a measured problem:

* `time.monotonic()` instead of `time.time()`. An NTP correction or a daylight
  saving change used to corrupt the 4-second window.
* The amplitude gate is a smooth ramp, not a step. The old `if amp < amp_min:
  return 0` made the score jump from exactly 0.000 to 0.43 as movement crossed
  1.1% of the frame, which left the threshold slider with almost nothing to do.
* The score expires. If tracking is lost, the old code kept returning the last
  score forever, so a person walking out of frame left a frozen 1.000 that the
  dashboard kept comparing against the threshold.
"""
from __future__ import annotations

import collections
import contextlib
import time

import numpy as np

import config

RESAMPLE_HZ = config.RESAMPLE_HZ
WINDOW_S = config.CAM_WINDOW_S
BAND = config.CAM_BAND_HZ
JOINTS = [13, 14, 15, 16, 25, 26, 27, 28]   # elbows, wrists, knees, ankles (MediaPipe indices)


def _series_score(t, x, amp_floor, amp_ref):
    """Score one 1-D trajectory: strong, periodic movement inside BAND -> near 1.

    Returns (score 0-1, dominant frequency Hz).
    """
    amp = float(np.std(x))
    if amp <= amp_floor:
        return 0.0, 0.0
    # Smooth gate: 0 at the noise floor, 1 at amp_ref. No discontinuity.
    strength = float(np.clip((amp - amp_floor) / max(amp_ref - amp_floor, 1e-9), 0.0, 1.0))

    x = (x - x.mean()) * np.hanning(len(x))
    p = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / RESAMPLE_HZ)
    total = p[(f >= 0.5) & (f <= 10)].sum() + 1e-12
    inband = (f >= BAND[0]) & (f <= BAND[1])
    if not inband.any():
        return 0.0, 0.0
    pk = int(np.argmax(np.where(inband, p, 0)))
    ratio = p[pk] / total                  # how peaky (rhythmic) the spectrum is
    rhythm = float(np.clip((ratio - 0.15) / 0.35, 0.0, 1.0))
    return strength * rhythm, float(f[pk])


def shake_score(
    ts,
    X,
    amp_floor: float = config.CAM_AMP_FLOOR,
    amp_ref: float = config.CAM_AMP_REF,
    min_joints: int = config.CAM_MIN_JOINTS,
):
    """ts: (T,) seconds, increasing. X: (T, J, 2) normalised coordinates, or (T, 1) for the motion fallback.

    Returns (score 0-1, dominant_freq_hz). Requires at least `min_joints` joints
    to be moving: waving one hand is not a generalised seizure.
    """
    ts = np.asarray(ts, float)
    if ts.size < 10 or ts[-1] - ts[0] < 2.5:
        return 0.0, 0.0
    grid = np.arange(ts[0], ts[-1], 1.0 / RESAMPLE_HZ)
    if grid.size < 16:
        return 0.0, 0.0

    X = np.asarray(X, float)
    if X.ndim == 2:
        X = X[:, :, None]
    if X.shape[0] != ts.size:
        return 0.0, 0.0

    joint_scores, freqs = [], []
    for j in range(X.shape[1]):
        best, bf = 0.0, 0.0
        for c in range(X.shape[2]):
            s, fr = _series_score(grid, np.interp(grid, ts, X[:, j, c]), amp_floor, amp_ref)
            if s > best:
                best, bf = s, fr
        joint_scores.append(best)
        freqs.append(bf)

    order = np.argsort(joint_scores)[::-1]
    need = min(min_joints, X.shape[1])
    k = order[need - 1]                    # the `need`-th best joint must itself qualify
    return float(joint_scores[k]), float(freqs[k])


class ShakeDetector:
    """Stateful wrapper: feed frames in, read a score out."""

    def __init__(self, amp_floor: float = config.CAM_AMP_FLOOR, amp_ref: float = config.CAM_AMP_REF):
        self.ts = collections.deque()
        self.buf = collections.deque()
        self.prev = None
        self.pose = None
        self.mp = None
        self.amp_floor = amp_floor
        self.amp_ref = amp_ref
        self.last = (0.0, 0.0)
        self.last_seen = 0.0
        self._last_eval = 0.0
        try:
            import mediapipe as mp

            self.pose = mp.solutions.pose.Pose(
                model_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5
            )
            self.mp = mp
            self.backend = "MediaPipe Pose"
        except Exception:
            self.backend = "motion-energy fallback"

    # ---------------------------------------------------------------- internals
    def _push(self, t: float, v) -> None:
        self.ts.append(t)
        self.buf.append(v)
        while self.ts and t - self.ts[0] > WINDOW_S:
            self.ts.popleft()
            self.buf.popleft()

    def _reset_window(self) -> None:
        self.ts.clear()
        self.buf.clear()
        self.prev = None
        self.last = (0.0, 0.0)

    # ---------------------------------------------------------------- public API
    def process(self, frame_bgr):
        """Returns (annotated BGR frame, info dict with score, freq, tracked)."""
        import cv2

        now = time.monotonic()
        out, tracked = frame_bgr, False

        if self.pose is not None:
            res = self.pose.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                self._push(now, np.array([[lm[j].x, lm[j].y] for j in JOINTS], dtype=float))
                tracked = True
                self.last_seen = now
                out = frame_bgr.copy()
                self.mp.solutions.drawing_utils.draw_landmarks(
                    out, res.pose_landmarks, self.mp.solutions.pose.POSE_CONNECTIONS
                )
        else:
            small = cv2.resize(frame_bgr, (80, 60))
            g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32) / 255.0
            if self.prev is not None:
                self._push(now, np.array([[float(np.abs(g - self.prev).mean())]]))
                tracked = True
                self.last_seen = now
            self.prev = g

        # Score expires: no landmarks for CAM_STALE_AFTER_S means "no body", not
        # "the last thing we saw is still true".
        if tracked and (now - self.last_seen) <= config.CAM_STALE_AFTER_S:
            if now - self._last_eval > 0.5 and len(self.ts) > 10:
                self._last_eval = now
                X = np.stack(list(self.buf))
                self.last = shake_score(
                    list(self.ts),
                    X,
                    amp_floor=self.amp_floor,
                    amp_ref=self.amp_ref,
                    min_joints=config.CAM_MIN_JOINTS if self.pose else 1,
                )
        elif now - self.last_seen > config.CAM_STALE_AFTER_S:
            self._reset_window()

        return out, {"score": self.last[0], "freq": self.last[1], "tracked": tracked}

    def close(self) -> None:
        if self.pose is not None:
            with contextlib.suppress(Exception):
                self.pose.close()
        self.pose = None
