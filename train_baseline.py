"""Train + evaluate the baseline seizure detector (band-power features + random forest).

Usage (cross-patient, which is the honest way to test a seizure detector):
    python train_baseline.py --root data/chbmit --train chb01 --test chb02

What it prints and saves:
  * window-level sensitivity / specificity / ROC-AUC on patients never seen in training
  * an event-level table (alarm = k consecutive windows >= threshold) with
    sensitivity, false alarms per 24 h and detection delay
  * models/rf_baseline.joblib and models/decision.json
  * models/eval_table.csv so the numbers can go straight into a report

Read the false-alarm column before you believe the sensitivity column. A window
sensitivity of 0.9 with 12 false alarms per hour is not a usable alarm.
"""
from __future__ import annotations

import argparse
import csv
import json

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import config
from eeg import build_patient, event_metrics, roc_auc


def _balanced(ytr: np.ndarray, neg_ratio: int, seed: int = 0):
    """Keep every positive window and a random sample of negatives (training only)."""
    rng = np.random.default_rng(seed)
    pos = np.where(ytr == 1)[0]
    neg = np.where(ytr == 0)[0]
    if len(pos) == 0:
        raise SystemExit(
            "No seizure windows in the training patients.\n"
            "Check that the summary file lists seizures and that you downloaded the "
            "seizure files: python get_data.py"
        )
    if len(neg) > neg_ratio * len(pos):
        neg = rng.choice(neg, size=neg_ratio * len(pos), replace=False)
    return np.concatenate([pos, neg])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(config.EEG_DIR))
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--neg_ratio", type=int, default=20, help="seizure-free windows kept per seizure window (training only)")
    ap.add_argument("--trees", type=int, default=300)
    a = ap.parse_args()

    tr = [build_patient(a.root, p) for p in a.train]
    te = [build_patient(a.root, p) for p in a.test]

    Xtr = np.concatenate([d["X"] for d in tr])
    ytr = np.concatenate([d["y"] for d in tr])
    keep = ytr >= 0                                   # drop ambiguous windows
    Xtr, ytr = Xtr[keep], ytr[keep]
    idx = _balanced(ytr, a.neg_ratio)
    print(f"train windows: {(ytr == 1).sum()} seizure + {(ytr == 0).sum()} normal "
          f"(using {(ytr[idx] == 1).sum()} + {(ytr[idx] == 0).sum()})")

    clf = RandomForestClassifier(
        n_estimators=a.trees, class_weight="balanced_subsample",
        n_jobs=-1, random_state=0, min_samples_leaf=2,
    )
    clf.fit(Xtr[idx], ytr[idx])

    print(f"\n=== TEST (patients never seen in training): {a.test} ===")
    rows = []
    for d, name in zip(te, a.test, strict=False):
        prob = clf.predict_proba(d["X"])[:, 1]
        y = d["y"]
        usable = y >= 0
        pred = (prob >= 0.5) & usable
        yy = y[usable]
        sens = (pred[usable] & (yy == 1)).sum() / max((yy == 1).sum(), 1)
        spec = ((~pred[usable]) & (yy == 0)).sum() / max((yy == 0).sum(), 1)
        auc = roc_auc(y, prob)
        print(f"{name}: window sensitivity {sens:.2f}  specificity {spec:.3f}  ROC-AUC {auc:.3f}")
        for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
            for k in (2, 3, 5):
                m = event_metrics(prob, d["t"], d["fid"], list(d["intervals"]), thr=thr, k=k)
                rows.append({"patient": name, "thr": thr, "k": k, **m})

    print("\nEvent-level results (alarm = k consecutive windows >= threshold):")
    print(f"{'patient':8} {'thr':>4} {'k':>2} {'sens':>6} {'FA/24h':>8} {'delay_s':>8}  detected")
    for r in rows:
        print(f"{r['patient']:8} {r['thr']:>4} {r['k']:>2} {r['sensitivity']:>6.2f} "
              f"{r['fa_per_24h']:>8.1f} {r['mean_delay_s']:>8.1f}  {r['detected']}/{r['seizures']}")

    out = config.MODEL_DIR
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out / "rf_baseline.joblib")
    with (out / "eval_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Pick the operating point that detects the most seizures, breaking ties on
    # the fewest false alarms. Do not just hard-code 0.7/3.
    best = sorted(rows, key=lambda r: (-r["detected"], r["false_alarms"]))[0]
    decision = {
        "thr": best["thr"],
        "k": best["k"],
        "cooldown": config.DEFAULT_COOLDOWN_S,
        "detection_lead": config.DEFAULT_DETECTION_LEAD_S,
        "guard": config.DEFAULT_GUARD_S,
        "_chosen_from": f"{best['detected']}/{best['seizures']} seizures, "
                        f"{best['fa_per_24h']:.1f} FA/24h on {a.test}",
    }
    with (out / "decision.json").open("w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)
    print(f"\nsaved {out / 'rf_baseline.joblib'}")
    print(f"chosen operating point: thr={best['thr']} k={best['k']} ({decision['_chosen_from']})")
    print("Note: this point is tuned on the test patients. For a number you can quote, "
          "hold out a third patient and tune on the second only.")


if __name__ == "__main__":
    main()
