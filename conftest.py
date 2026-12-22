"""Shared fixtures. Keeps tests away from real alert channels and real log files."""
import os
import pathlib
import sys

os.environ.setdefault("EPILEX_LOG", "0")          # never write events during tests
os.environ.setdefault("EPILEX_LLM_NOTE", "0")     # never call a local model
os.environ.setdefault("NTFY_TOPIC", "")
os.environ.setdefault("APPRISE_URLS", "")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def chb_summary(tmp_path):
    """A summary file in the real CHB-MIT layout."""
    text = """File Name: chb01_03.edf
File Start Time: 12:52:12
File End Time: 13:52:12
Number of Seizures in File: 1
Seizure Start Time: 2996 seconds
Seizure End Time: 3036 seconds

File Name: chb01_04.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 1467 seconds
Seizure 1 End Time: 1494 seconds
Seizure 2 Start Time: 1732 seconds
Seizure 2 End Time: 1772 seconds

File Name: chb01_05.edf
Number of Seizures in File: 0
"""
    p = tmp_path / "chb01-summary.txt"
    p.write_text(text)
    return p


@pytest.fixture
def shake_track():
    """Synthetic 4 s joint trajectories at 20 Hz, in normalised coordinates."""
    ts = np.arange(0, 4.0, 1 / 20)

    def build(freq, amp, n_joints=8, noise=0.001, seed=0):
        rng = np.random.default_rng(seed)
        X = np.zeros((len(ts), n_joints, 2))
        for j in range(n_joints):
            phase = rng.uniform(0, 2 * np.pi)
            X[:, j, 0] = 0.5 + amp * np.sin(2 * np.pi * freq * ts + phase) + noise * rng.standard_normal(len(ts))
            X[:, j, 1] = 0.5 + amp * 0.6 * np.cos(2 * np.pi * freq * ts + phase) + noise * rng.standard_normal(len(ts))
        return ts, X

    return build
