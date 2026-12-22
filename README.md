# EPILEX

**A Signal Detected, A Life Protected.**

An assistive research prototype that looks for signs of a seizure from two sources — a webcam
tracking rhythmic shaking, and public EEG recordings — then raises a caregiver alert through a
siren, a phone push notification (ntfy), and Telegram / email / SMS (Apprise).

> ## ⚠️ This is not a medical device
>
> EPILEX cannot diagnose a seizure. It misses seizures, and it raises false alarms. It must never
> be the only thing looking after someone. Do not use it to decide whether to call for help, and do
> not leave a person at risk of injury alone with it running. In an emergency in India, call **112**.

---

## What it actually does

| | Mode A — EEG replay | Mode B — Webcam |
|---|---|---|
| **Input** | Real CHB-MIT EEG files (18 bipolar channels) | Live webcam |
| **Method** | Band-power + line-length features → random forest | MediaPipe Pose → joint trajectories → 2–7 Hz band power |
| **Output** | Seizure probability per 2 s window | "Rhythmic shaking" score per 4 s window |
| **Decision** | `k` consecutive windows over a threshold | same |
| **Alert** | siren + ntfy + Apprise, logged | same |

Both modes feed the same confirm-then-alert engine, so the decision logic and the delivery path are
tested once and behave identically.

## Quickstart

```bash
git clone https://github.com/Anurag-26112007/epilex.git
cd epilex
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python check_setup.py        # what is installed, what is missing, is the camera working
streamlit run app.py         # the dashboard
```

Mode B works immediately — no dataset needed. Mode A needs data and a trained model:

```bash
python get_data.py                                                        # ~200-400 MB from PhysioNet
python train_baseline.py --root data/chbmit --train chb01 --test chb02    # cross-patient
```

## Results

Fill this in with **your** numbers from `models/eval_table.csv`. Do not copy anyone else's.

Cross-patient evaluation (trained on chb01, tested on chb02) — the only honest split, because
windows from the same patient leak between train and test:

| thr | k | Sensitivity | False alarms / 24 h | Mean delay |
|----:|---:|------------:|--------------------:|-----------:|
| 0.7 | 3 | _?_ | _?_ | _?_ |

Read the false-alarm column before the sensitivity column. A detector that finds every seizure but
fires twelve times a night is worse than useless — a caregiver will switch it off within a week.

## Configuration

Copy `.env.example` to `.env`. Nothing secret belongs in the repository.

| Variable | What it does |
|---|---|
| `NTFY_TOPIC` | Push topic. **Treat it as a password** — anyone who knows it can read your alerts and publish fake ones. Generate one with `python -c "import secrets; print('epilex-'+secrets.token_urlsafe(24))"`. |
| `NTFY_SERVER` | Default `https://ntfy.sh`. Point it at your own ntfy server for real use. |
| `APPRISE_URLS` | Telegram / mail / SMS. Separate URLs with `\|`, not a comma. |
| `EPILEX_LOG` | `0` keeps no seizure history on disk at all. |
| `EPILEX_LLM_NOTE` | `1` lets a local Ollama model add **one** friendly sentence after the first-aid text. It can never rewrite the instructions. Off by default. |

The operating point lives in `models/decision.json` (`thr`, `k`, `cooldown`) and can be overridden
from the dashboard sidebar.

## Privacy

- **Video never leaves the machine.** Frames are processed in memory and are never written to disk,
  never uploaded.
- **EEG data is public and de-identified** (PhysioNet CHB-MIT, ODC-BY 1.0). It is git-ignored because
  it is large and it is not yours to redistribute inside your repository.
- **The event log is health data.** It is written to `data/events.jsonl`, which is git-ignored. Under
  India's DPDP Act 2023, a record of when someone had a seizure is sensitive personal data: get
  consent from the person or their guardian before you run this on anyone, and delete the log when
  you are done.
- **The ntfy topic is the only thing protecting the push channel.** On the public `ntfy.sh` relay, a
  short or guessable topic means a stranger can read the alerts. Use a long random topic, or
  self-host.

## Project layout

```
config.py            every tunable and path, plus the log switch
eeg.py               CHB-MIT loading, windowing, features, labels, decision logic, metrics
camera_mode.py       body tracking -> rhythmic shaking score
alerts.py            first-aid text, siren, ntfy, Apprise, event log
app.py               Streamlit dashboard (both modes)
train_baseline.py    train + cross-patient evaluation, writes models/ and eval_table.csv
replay_demo.py       stream one EEG file from the terminal (--dry-run to send nothing)
get_data.py          download a slice of CHB-MIT
check_setup.py       environment check
shake.js             the shaking score in JavaScript (used by docs/index.html)
tests/               pytest suite for the logic above
docs/index.html      the project website + in-browser demo (GitHub Pages ready)
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q        # 41 tests, no dataset, no camera, no network needed
ruff check .
```

The suite covers the things that are easy to get wrong and expensive to get wrong: label leakage at
seizure boundaries, false-alarm counting, the score going stale when tracking is lost, non-ASCII
push headers, and whether a caregiver note still contains "do not restrain".

## Known limitations

Stated plainly, because a project like this is judged by what it admits.

1. **Window-level accuracy is not detection accuracy.** A 2 s window is scored in isolation. Real
   seizure detection needs event-level numbers: did the alarm fire, how long after onset, how many
   false alarms per night.
2. **The webcam detector was only tested on acted movement.** Convulsive movements in a real seizure
   look different from someone deliberately shaking. Nobody has validated it on patients.
3. **Two patients is not a study.** CHB-MIT has 23 patients. Train on more and report a held-out
   third patient before quoting any number.
4. **The shaking score is a heuristic, not a probability.** It saturates: any large, periodic 2–7 Hz
   movement scores the same. Do not present it to a caregiver as "72% confident".
5. **There is no wake-up path.** If the phone is on silent, the alert is silent. ntfy priority
   `urgent` helps on Android; iOS is unreliable.
6. **No consent, retention or access model.** Fine for a prototype, not for a patient's home.

## Roadmap

- [ ] Move from window classification to a temporal model (CNN-LSTM) on raw EEG
- [ ] Report per-patient event-level results across all 23 CHB-MIT patients
- [ ] Validate the camera mode on consented, acted-out seizure-like movements, with a control group
- [ ] Self-hosted ntfy + per-caregiver auth, so alerts are not on a public relay
- [ ] On-device only: no server, no relay, local network delivery

## Credits and licence

EEG data: [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/), Shoeb & Guttag,
PhysioNet (ODC-BY 1.0). Body tracking: [MediaPipe](https://developers.google.com/mediapipe).
Push: [ntfy](https://ntfy.sh). Multi-channel delivery: [Apprise](https://github.com/caronc/apprise).

Code: MIT — see [LICENSE](LICENSE).
