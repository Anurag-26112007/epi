"""EPILEX configuration.

Every tunable lives here or in an environment variable, so nothing is hard-coded
in the middle of a loop. Copy `.env.example` to `.env` (or set the variables in
your shell) and never commit the result.

Secrets are read from the environment only. Nothing in this file holds a token.
"""
from __future__ import annotations

import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent

# ------------------------------------------------------------------ paths
# Everything the program writes goes under DATA_DIR, which is git-ignored.
# This keeps seizure history (health data) out of the repository by default.
DATA_DIR = pathlib.Path(os.getenv("EPILEX_DATA_DIR", ROOT / "data"))
EEG_DIR = pathlib.Path(os.getenv("EPILEX_EEG_DIR", DATA_DIR / "chbmit"))
MODEL_DIR = pathlib.Path(os.getenv("EPILEX_MODEL_DIR", ROOT / "models"))
EVENT_LOG = pathlib.Path(os.getenv("EPILEX_EVENT_LOG", DATA_DIR / "events.jsonl"))
# Set EPILEX_LOG=0 to keep no seizure history on disk at all.
LOG_ENABLED = os.getenv("EPILEX_LOG", "1") != "0"

# ------------------------------------------------------------------ decision logic
# Defaults; train_baseline.py writes the chosen operating point to
# models/decision.json, which overrides these at runtime.
DEFAULT_THRESHOLD = 0.70     # window probability that counts as "positive"
DEFAULT_K = 3                # consecutive positives needed to raise an alarm
DEFAULT_COOLDOWN_S = 60.0    # silence after an alarm, in seconds
DEFAULT_DETECTION_LEAD_S = 5.0   # an alarm this long *before* onset still counts as a hit
DEFAULT_GUARD_S = 30.0       # guard band excluded from the "hours at risk" denominator

# ------------------------------------------------------------------ EEG features
FS = 256
WIN_S = 2
WIN = WIN_S * FS
STRIDE_S = 1
STRIDE = STRIDE_S * FS

# ------------------------------------------------------------------ camera
RESAMPLE_HZ = 20.0
CAM_WINDOW_S = 4.0
CAM_BAND_HZ = (2.0, 7.0)     # convulsive shaking is roughly 2-7 Hz
CAM_MIN_JOINTS = 3           # fewer joints moving than this is not a generalised seizure
CAM_AMP_FLOOR = 0.006        # std below this is treated as noise (smooth ramp, not a step)
CAM_AMP_REF = 0.020          # std at or above this is full strength
CAM_STALE_AFTER_S = 1.5      # tracking lost this long -> score is reported as 0

# ------------------------------------------------------------------ delivery
# ntfy: the topic is a password. Use a long random string, or self-host.
#   python -c "import secrets; print(secrets.token_urlsafe(24))"
NTFY_SERVER = os.getenv("NTFY_SERVER", "https://ntfy.sh").rstrip("/")
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "")
APPRISE_URLS = os.getenv("APPRISE_URLS", "")
ALERT_TIMEOUT_S = 10
ALERT_RETRIES = 2

# Optional local LLM that may add one friendly sentence AFTER the vetted
# first-aid text. It never replaces or rewrites the instructions. Off by default.
LLM_ENABLED = os.getenv("EPILEX_LLM_NOTE", "0") == "1"
LLM_URL = os.getenv("EPILEX_LLM_URL", "http://localhost:11434/api/generate")
LLM_MODEL = os.getenv("EPILEX_LLM", "qwen2.5:1.5b")
LLM_TIMEOUT_S = 4.0


def ensure_dirs() -> None:
    """Create the writable directories. Safe to call repeatedly."""
    for d in (DATA_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_decision() -> dict:
    """Operating point from models/decision.json, falling back to the defaults."""
    import json

    cfg = {
        "thr": DEFAULT_THRESHOLD,
        "k": DEFAULT_K,
        "cooldown": DEFAULT_COOLDOWN_S,
        "detection_lead": DEFAULT_DETECTION_LEAD_S,
        "guard": DEFAULT_GUARD_S,
    }
    path = MODEL_DIR / "decision.json"
    if path.exists():
        try:
            with path.open(encoding="utf-8") as fh:
                cfg.update(json.load(fh))
        except (OSError, ValueError):
            pass
    return cfg
