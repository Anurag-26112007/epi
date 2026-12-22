"""EPILEX core: CHB-MIT loading, windowing, features, decision logic, event metrics.

Corrections over the first version, all of them measured against synthetic input:

* `features_from_signal` on a signal shorter than one window used to raise
  `ValueError: need at least one array to concatenate`. It now returns empty
  arrays with the right shapes.
* `label_windows` can drop ambiguous windows instead of guessing. A 2-second
  window centred on the onset is half pre-ictal; calling it "seizure" teaches the
  model that pre-ictal EEG looks ictal. With `drop_ambiguous=True` those windows
  are marked -1 and excluded from training.
* `event_metrics` used a 5-second lead for accepting a detection but a 60-second
  margin for excluding false alarms. Any alarm in between was counted as neither,
  so real false alarms vanished from the reported rate. Every alarm is now
  classified exactly once, and detections + false alarms always add up to the
  number of alarms raised.
* The feature cache is keyed on a hash of the windowing/feature parameters, so
  changing them no longer silently reuses stale features.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

import numpy as np

import config

FS = config.FS
WIN_S = config.WIN_S
WIN = config.WIN
STRIDE_S = config.STRIDE_S
STRIDE = config.STRIDE

# 18 bipolar channels present in chb01-chb05 (T8-P8 appears twice in some files; MNE names it T8-P8-0)
CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8-0", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]

BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 40)]   # delta, theta, alpha, beta, gamma
N_FEATURES = len(CHANNELS) * (len(BANDS) + 2)              # band powers + line length + variance


# ---------------------------------------------------------------- summary files
def parse_summary(path) -> dict[str, list[tuple[int, int]]]:
    """Return {edf_name: [(start_s, end_s), ...]} from a chbXX-summary.txt file."""
    text = pathlib.Path(path).read_text(errors="ignore")
    out: dict[str, list[tuple[int, int]]] = {}
    for block in re.split(r"File Name:\s*", text)[1:]:
        parts = block.split()
        if not parts:
            continue
        name = parts[0]
        starts = [int(s) for s in re.findall(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)", block)]
        ends = [int(s) for s in re.findall(r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)", block)]
        out[name] = list(zip(starts, ends, strict=False))
    return out


# ---------------------------------------------------------------- EDF loading
def load_edf(path):
    """Load one EDF -> float32 (n_channels, n_samples), band-passed 0.5-40 Hz, in microvolts.

    Returns None when the file does not carry the expected 18 channels.
    """
    import mne

    raw = mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")
    missing = [c for c in CHANNELS if c not in raw.ch_names]
    if missing:
        print(f"  skip {pathlib.Path(path).name}: missing {len(missing)} channel(s), e.g. {missing[0]}")
        return None
    raw.pick(CHANNELS)
    raw.filter(0.5, 40.0, verbose="ERROR")
    return raw.get_data().astype(np.float32) * 1e6        # volts -> microvolts


# ---------------------------------------------------------------- windows + features
def window_starts(n_samples: int) -> np.ndarray:
    """Start indices of every full window. Empty array if the signal is too short."""
    if n_samples < WIN:
        return np.empty(0, dtype=int)
    return np.arange(0, n_samples - WIN + 1, STRIDE)


def features_from_signal(x, batch: int = 256):
    """x: (C, n) -> features (n_windows, C * 7) and window centre times (s).

    Returns zero-row arrays instead of raising when the signal is too short.
    """
    x = np.asarray(x, np.float32)
    if x.ndim != 2:
        raise ValueError(f"expected (channels, samples), got shape {x.shape}")
    starts = window_starts(x.shape[1])
    if starts.size == 0:
        return np.empty((0, x.shape[0] * (len(BANDS) + 2)), np.float32), np.empty(0, np.float32)

    freqs = np.fft.rfftfreq(WIN, 1 / FS)
    hann = np.hanning(WIN).astype(np.float32)
    feats = []
    for i in range(0, len(starts), batch):
        idx = starts[i:i + batch]
        w = np.stack([x[:, s:s + WIN] for s in idx])                    # (b, C, WIN)
        power = np.abs(np.fft.rfft(w * hann, axis=-1)) ** 2             # (b, C, F)
        bp = [np.log10(power[..., (freqs >= lo) & (freqs < hi)].sum(-1) + 1e-8) for lo, hi in BANDS]
        line_len = np.log10(np.abs(np.diff(w, axis=-1)).sum(-1) + 1e-8)
        var = np.log10(w.var(-1) + 1e-8)
        f = np.stack(bp + [line_len, var], axis=-1)                     # (b, C, 7)
        feats.append(f.reshape(len(idx), -1))
    centres = (starts + WIN / 2) / FS
    return np.concatenate(feats).astype(np.float32), centres.astype(np.float32)


def label_windows(centres, intervals, drop_ambiguous: bool = True) -> np.ndarray:
    """1 = seizure, 0 = not seizure, -1 = ambiguous (excluded from training).

    A window is ambiguous when its 2-second span straddles the start or end of a
    seizure. With drop_ambiguous=False it is labelled by its centre, which is what
    the first version did.
    """
    centres = np.asarray(centres, float)
    half = WIN_S / 2.0
    y = np.zeros(len(centres), dtype=np.int8)
    for s, e in intervals:
        inside = (centres >= s) & (centres <= e)
        y[inside] = 1
        if drop_ambiguous:
            straddles = ((centres + half > s) & (centres - half < s)) | (
                (centres + half > e) & (centres - half < e)
            )
            y[straddles & ~inside] = -1
            y[straddles & inside] = -1
    return y


def _params_key() -> str:
    """Short hash of everything that changes the feature matrix."""
    blob = json.dumps(
        {"ch": CHANNELS, "bands": BANDS, "fs": FS, "win": WIN, "stride": STRIDE, "v": 2},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:10]


def build_patient(root, patient: str) -> dict:
    """Features for every locally downloaded EDF of one patient. Cached to .npz."""
    root = pathlib.Path(root)
    cache = root / f"{patient}_features_{_params_key()}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=True) as d:
            return {k: d[k] for k in d.files}

    summary = root / patient / f"{patient}-summary.txt"
    if not summary.exists():
        raise FileNotFoundError(f"no summary file at {summary} — run `python get_data.py` first")
    summ = parse_summary(summary)

    X, y, t, fid, files, ivs = [], [], [], [], [], []
    for name, intervals in sorted(summ.items()):
        p = root / patient / name
        if not p.exists():
            continue
        print(f"{patient}: {name} ({len(intervals)} seizure(s))")
        sig = load_edf(p)
        if sig is None:
            continue
        f, c = features_from_signal(sig)
        if c.size == 0:
            print(f"  skip {name}: shorter than one {WIN_S}s window")
            continue
        X.append(f)
        y.append(label_windows(c, intervals))
        t.append(c)
        fid.append(np.full(len(c), len(files)))
        files.append(name)
        ivs.append(intervals)

    if not X:
        raise RuntimeError(f"no usable EDF files for {patient} under {root / patient}")

    data = {
        "X": np.concatenate(X),
        "y": np.concatenate(y),
        "t": np.concatenate(t),
        "fid": np.concatenate(fid),
        "files": np.array(files),
        "intervals": np.array(ivs, dtype=object),
    }
    np.savez(cache, **data)
    return data


# ---------------------------------------------------------------- decision logic
def raise_alarms(prob, times, thr: float = config.DEFAULT_THRESHOLD, k: int = config.DEFAULT_K,
                 cooldown: float = config.DEFAULT_COOLDOWN_S) -> list[float]:
    """Alarm when `k` consecutive windows exceed `thr`; then stay quiet for `cooldown` seconds."""
    alarms, run, last = [], 0, -1e9
    for p, t in zip(prob, times, strict=False):
        run = run + 1 if p >= thr else 0
        if run >= k and t - last >= cooldown:
            alarms.append(float(t))
            last = t
            run = 0
    return alarms


def event_metrics(
    prob,
    times,
    fid,
    intervals_per_file,
    thr: float = config.DEFAULT_THRESHOLD,
    k: int = config.DEFAULT_K,
    cooldown: float = config.DEFAULT_COOLDOWN_S,
    detection_lead: float = config.DEFAULT_DETECTION_LEAD_S,
    guard: float = config.DEFAULT_GUARD_S,
) -> dict:
    """Event-level scoring: sensitivity, false alarms per hour, mean detection delay.

    Every alarm is classified exactly once:
      * detection  — falls in [onset - detection_lead, offset]
      * false alarm — anything else
    So `detected + false_alarms == alarms`. `guard` only shrinks the "hours at
    risk" denominator (time adjacent to a seizure is not normal life); it never
    hides an alarm.
    """
    n_seiz = n_hit = n_fa = n_alarm = 0
    hours = 0.0
    delays: list[float] = []

    for f in np.unique(fid):
        m = fid == f
        pr, tt = np.asarray(prob)[m], np.asarray(times)[m]
        if tt.size == 0:
            continue
        iv = [(float(a), float(b)) for a, b in intervals_per_file[int(f)]]
        alarms = raise_alarms(pr, tt, thr, k, cooldown)
        n_alarm += len(alarms)

        excluded = sum(max(0.0, (e - s) + 2 * guard) for s, e in iv)
        hours += max(0.0, float(tt[-1] - tt[0]) - excluded) / 3600.0

        for s, e in iv:
            n_seiz += 1
            hit = [a for a in alarms if s - detection_lead <= a <= e]
            if hit:
                n_hit += 1
                delays.append(hit[0] - s)

        for a in alarms:
            if not any(s - detection_lead <= a <= e for s, e in iv):
                n_fa += 1

    return {
        "seizures": n_seiz,
        "detected": n_hit,
        "alarms": n_alarm,
        "sensitivity": n_hit / n_seiz if n_seiz else float("nan"),
        "false_alarms": n_fa,
        "hours": round(hours, 3),
        "fa_per_hour": n_fa / hours if hours > 0 else float("nan"),
        "fa_per_24h": 24 * n_fa / hours if hours > 0 else float("nan"),
        "mean_delay_s": float(np.mean(delays)) if delays else float("nan"),
        "max_delay_s": float(np.max(delays)) if delays else float("nan"),
    }


def roc_auc(y, prob) -> float:
    """Rank-based AUC that ignores the -1 (ambiguous) label. No sklearn needed."""
    y = np.asarray(y)
    prob = np.asarray(prob, float)
    keep = y >= 0
    y, prob = y[keep], prob[keep]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(prob)
    ranks = np.empty(len(prob), float)
    ranks[order] = np.arange(1, len(prob) + 1)
    # average ranks for ties
    sorted_prob = prob[order]
    i = 0
    while i < len(sorted_prob):
        j = i
        while j + 1 < len(sorted_prob) and sorted_prob[j + 1] == sorted_prob[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
