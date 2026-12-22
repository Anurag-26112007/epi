"""Replay a real EEG file as a live stream: model -> decision logic -> alerts.

Usage:
    python replay_demo.py --edf data/chbmit/chb02/chb02_16.edf --speed 10 --start 2900
    python replay_demo.py --edf ... --dry-run      # print only, send nothing

--speed 10 means 10x real time. --start skips ahead so the seizure shows up
quickly. --dry-run is the safe way to demo: it never touches the siren or the
push notification.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib

import config
from alerts import LANGUAGES, caregiver_note, send_alert
from eeg import features_from_signal, load_edf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edf", required=True)
    ap.add_argument("--speed", type=float, default=10.0)
    ap.add_argument("--start", type=float, default=0.0, help="start offset in seconds")
    ap.add_argument("--lang", default="en", choices=list(LANGUAGES))
    ap.add_argument("--dry-run", action="store_true", help="print alerts, send nothing")
    ap.add_argument("--model", default=str(config.MODEL_DIR / "rf_baseline.joblib"))
    a = ap.parse_args()

    model_path = Path(a.model)
    if not model_path.exists():
        raise SystemExit(
            f"No model at {model_path}. Train one first:\n"
            "  python train_baseline.py --root data/chbmit --train chb01 --test chb02"
        )
    clf = joblib.load(model_path)
    cfg = config.load_decision()
    thr, k, cooldown = float(cfg["thr"]), int(cfg["k"]), float(cfg["cooldown"])

    sig = load_edf(a.edf)
    if sig is None:
        raise SystemExit(
            "This file does not contain the 18 expected channels, so it cannot be scored. "
            "Pick another file."
        )

    run, last_alarm, t = 0, -1e9, a.start
    total_s = sig.shape[1] / config.FS
    print(f"Streaming {a.edf} at {a.speed}x from t={a.start}s of {total_s:.0f}s "
          f"(thr={thr}, k={k}, dry_run={a.dry_run})")

    while (t + config.WIN_S) <= total_s:
        chunk = sig[:, int(t * config.FS): int(t * config.FS) + config.WIN]
        feats, _ = features_from_signal(chunk)          # exactly one window
        if len(feats) == 0:
            break
        p = float(clf.predict_proba(feats)[0, 1])
        run = run + 1 if p >= thr else 0
        flag = "SEIZURE?" if p >= thr else "normal  "
        print(f"t={t:7.0f}s  p={p:.2f}  {flag}  run={run}")

        if run >= k and t - last_alarm >= cooldown:
            when = time.strftime("%H:%M:%S")
            note = caregiver_note(p, when, a.lang)
            print(f"\n*** ALERT ***\n{note}\n")
            if a.dry_run:
                print("delivery: suppressed (--dry-run)\n")
            else:
                print("delivery:", json.dumps(send_alert(note, confidence=p, source="eeg-replay")), "\n")
            last_alarm, run = t, 0

        t += config.STRIDE_S
        time.sleep(config.STRIDE_S / max(a.speed, 0.1))

    print("Replay finished.")


if __name__ == "__main__":
    main()
