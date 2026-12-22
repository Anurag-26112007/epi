"""Check that everything EPILEX needs is installed and reachable.

Run:  python check_setup.py

The first version checked for torch, fastapi, uvicorn and matplotlib. Nothing in
EPILEX imports any of them, so it reported missing packages you did not need and
installed ~2 GB you never used. This version checks only what the code imports.
"""
from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
import urllib.request

import config

# module name -> (what it is for, required?)
REQUIRED = {
    "numpy": ("arrays and FFT", True),
    "scipy": ("pulled in by mne", True),
    "pandas": ("event log table", True),
    "sklearn": ("random-forest baseline", True),
    "mne": ("reading EDF files", True),
    "joblib": ("saving the model", True),
    "requests": ("ntfy push", True),
    "streamlit": ("the dashboard", True),
    "cv2": ("webcam (Mode B only)", False),
    "mediapipe": ("body tracking (Mode B only)", False),
    "apprise": ("Telegram / mail / SMS (optional)", False),
}
FAILS = 0


def line(ok: bool, label: str, detail: str = "") -> None:
    global FAILS
    mark = "OK     " if ok else "MISSING"
    if not ok:
        FAILS += 1
    print(f"{mark} {label:<28} {detail}")


def main() -> int:
    print(f"Python {sys.version.split()[0]}   (EPILEX needs 3.10 - 3.12)")
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        print("  ! your Python version is outside the tested range")

    print("\nPackages")
    for mod, (purpose, required) in REQUIRED.items():
        try:
            m = importlib.import_module(mod)
            line(True, mod, f"{getattr(m, '__version__', '')}  — {purpose}")
        except Exception as exc:
            if required:
                line(False, mod, f"{purpose} — {type(exc).__name__}")
            else:
                print(f"SKIP    {mod:<28} optional, not installed ({purpose})")

    print("\nData")
    edfs = sorted(config.EEG_DIR.rglob("*.edf"))
    summaries = sorted(config.EEG_DIR.rglob("*summary.txt"))
    print(f"        EDF files      : {len(edfs)}   (want 10+)")
    print(f"        summary files  : {len(summaries)}   (want 2+)")
    if not edfs:
        print("        -> run: python get_data.py")

    print("\nModel")
    for name in ("rf_baseline.joblib", "decision.json"):
        p = config.MODEL_DIR / name
        print(f"        {name:<20}: {'present' if p.exists() else 'missing'}")
    if not (config.MODEL_DIR / "rf_baseline.joblib").exists():
        print("        -> run: python train_baseline.py --root "
              f"{config.EEG_DIR} --train chb01 --test chb02")

    print("\nAlert channels")
    if config.NTFY_TOPIC:
        long_enough = len(config.NTFY_TOPIC) >= 16
        line(long_enough, "NTFY_TOPIC", "set" + ("" if long_enough else "  ! use 16+ random characters"))
        try:
            req = urllib.request.Request(config.NTFY_SERVER, headers={"User-Agent": "EPILEX/2.0"})
            urllib.request.urlopen(req, timeout=10)
            line(True, "reach ntfy server", config.NTFY_SERVER)
        except Exception as exc:
            line(False, "reach ntfy server", f"{config.NTFY_SERVER} — {type(exc).__name__}")
    else:
        print("SKIP    NTFY_TOPIC                   not set — push notifications are off")
    print(f"        APPRISE_URLS            {'set' if config.APPRISE_URLS else 'not set (Telegram/mail/SMS off)'}")
    print(f"        local LLM extra note    {'on' if config.LLM_ENABLED else 'off (EPILEX_LLM_NOTE=0)'}")
    print(f"        event log               {'on -> ' + str(config.EVENT_LOG) if config.LOG_ENABLED else 'off'}")

    if shutil.which("ollama"):
        try:
            out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=15).stdout
            print("        ollama models           " + out.strip().splitlines()[-1] if out.strip() else "")
        except Exception:
            pass

    print("\nPrivacy")
    if not (config.ROOT / ".git").exists():
        print("SKIP    data/ is git-ignored         not a git checkout")
    else:
        ignored = subprocess.run(["git", "check-ignore", "-q", str(config.DATA_DIR)],
                                 capture_output=True, text=True, cwd=config.ROOT).returncode == 0
        line(ignored, "data/ is git-ignored",
             "" if ignored else "! health data could be committed — see .gitignore")

    print("\nWebcam")
    try:
        import cv2

        cap = cv2.VideoCapture(0)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        line(bool(ok), "camera 0", "works" if ok else "not available")
    except Exception as exc:
        print(f"SKIP    camera 0                     {type(exc).__name__}")

    print(f"\n{'All required checks passed.' if FAILS == 0 else f'{FAILS} required check(s) failed.'}")
    return 0 if FAILS == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
