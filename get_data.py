"""Download a small slice of CHB-MIT: each patient's summary file, every seizure
file, and a few seizure-free files.

Run:  python get_data.py
Safe to re-run; it skips files you already have. Roughly 200-400 MB for two patients.

The data is public and de-identified (PhysioNet, ODC-BY 1.0). Keep it out of git:
it is large and it is not yours to redistribute as part of your repository.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import config

BASE = "https://physionet.org/files/chbmit/1.0.0/"
USER_AGENT = "EPILEX/2.0 (research prototype; https://github.com/Anurag-26112007/epilex)"


def get(url: str, dest: pathlib.Path, retries: int = 3) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print("have ", dest.name)
        return True

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            tmp.replace(dest)
            print("ok   ", dest.name)
            return True
        except (urllib.error.URLError, OSError) as exc:
            print(f"retry {dest.name}: {exc}")
            time.sleep(2 ** attempt)          # 1s, 2s, 4s
    tmp.unlink(missing_ok=True)               # never leave a half file behind
    print("FAILED", url)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(config.EEG_DIR))
    ap.add_argument("--patients", nargs="+", default=["chb01", "chb02"],
                    help="add chb03 chb05 if your connection is fast")
    ap.add_argument("--non-seizure", type=int, default=3, help="seizure-free files to keep per patient")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    for p in a.patients:
        summary = out / p / f"{p}-summary.txt"
        if not get(BASE + f"{p}/{p}-summary.txt", summary):
            continue

        blocks = re.split(r"File Name:\s*", summary.read_text(errors="ignore"))[1:]
        seiz, non = [], []
        for b in blocks:
            parts = b.split()
            if not parts:
                continue
            name = parts[0]
            m = re.search(r"Number of Seizures in File:\s*(\d+)", b)
            (seiz if (m and int(m.group(1)) > 0) else non).append(name)

        print(f"\n{p}: {len(seiz)} seizure file(s), {len(non)} seizure-free file(s) available")
        for f in seiz + non[: a.non_seizure]:
            get(BASE + f"{p}/" + urllib.parse.quote(f), out / p / f)

    n_edf = len(list(out.rglob("*.edf")))
    print(f"\ndone — {n_edf} EDF file(s) under {out}")
    if n_edf:
        print("next:  python train_baseline.py --root "
              f"{out} --train {a.patients[0]} --test {a.patients[-1]}")


if __name__ == "__main__":
    main()
