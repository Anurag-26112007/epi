# EPILEX — code review

**Repository:** `Anurag-26112007/epilex` · reviewed at commit `6214892` ("Added Dev Container Folder")
**Scope:** all 693 lines of Python, `shake.js`, the CI workflow, the devcontainer
**Date:** 22 December 2026

---

## The short version

The idea is good and the structure is better than most student projects — two sensing modes
feeding one decision engine is the right architecture, and you evaluated cross-patient, which
almost nobody does. The webcam score also has a working JavaScript port that matches the Python
to five decimal places.

What holds it back is not the science. It is four things:

1. **A safety-critical message can be silently weakened.** `caregiver_note()` lets a small local
   model rewrite the first-aid text and only checks that the answer is longer than 30 characters.
   I got it to return *"A seizure was detected. The person is fine. Nothing else is needed right
   now"* — with "do not restrain" and "nothing in the mouth" gone — and the code sent it.
2. **The reported false-alarm rate is not true.** A 60-second exclusion margin hides real false
   alarms from the count while the acceptance window is only 5 seconds. Alarms in the 55-second
   gap are counted as neither a detection nor a false alarm.
3. **The webcam detector can freeze at full confidence.** When tracking is lost the score keeps
   returning its last value — I measured a frozen `1.000` — so the dashboard keeps comparing a
   stale "definitely shaking" against the threshold.
4. **Nothing about the repository is set up for a stranger to run it.** No README, no
   `requirements.txt`, no `.gitignore`, no licence, and a committed `events.jsonl`.

Everything is fixable, and I have delivered a fixed version of every file alongside this review.

### Scorecard

| Area | Verdict |
|---|---|
| Architecture | **Good.** Two modes, one alert engine, clear module split. |
| EEG methodology | **Mixed.** Right idea (cross-patient, event-level), wrong details (label leakage, FA accounting). |
| Camera algorithm | **Working, but the score saturates** — the threshold slider barely does anything. |
| Alerting | **The weak point.** Blocking, unvalidated, non-ASCII-hostile, no retries. |
| Repo hygiene | **Absent.** No README / requirements / licence / gitignore; `.pyc` files committed. |
| Testing | **None.** 693 lines, zero tests, and CI that cannot pass. |
| Privacy | **Good instinct, incomplete.** Frames not stored — but seizure history is committed. |

---

## What is genuinely good (keep doing this)

Worth saying plainly, because these are the parts most people get wrong:

- **Cross-patient evaluation.** `train_baseline.py` trains on `chb01` and tests on `chb02`. Most
  EEG projects split windows randomly and report 99% accuracy that means nothing.
- **Event-level metrics exist at all.** `event_metrics()` scores per seizure with false alarms
  per hour and detection delay. That is the right unit of measurement, and it is the thing
  reviewers look for.
- **Negative balancing on training data only** (`train_baseline.py:26-29`), leaving the test set at
  its natural imbalance. Correct, and frequently botched.
- **`min_joints=3`.** I verified that waving one hand scores `0.000` while all eight joints at 5 Hz
  score high. That single guard removes the most obvious false-positive source.
- **Graceful degradation.** MediaPipe absent → motion-energy fallback. No trained model → a clear
  message instead of a traceback.
- **Frames are never written to disk.** The comment says so and the code agrees.
- **No secrets in the repo.** `NTFY_TOPIC` and `APPRISE_URLS` come from the environment, as they
  should.
- **`shake.js` is correct.** I ran it against the Python on identical input: worst difference
  `0.00000` across eight cases. It is also orphaned — nothing references it — which was a waste of
  good work until now. It now powers the website demo.

---

## How I verified this review

Nothing below is a guess. Every finding marked **verified** was reproduced by running your code:

| Claim | How it was checked |
|---|---|
| LLM can drop safety instructions | Ran `caregiver_note()` against a stub HTTP server returning a bad reply |
| Alert delayed up to 20 s | Stub server that sleeps 3 s before answering |
| Frozen score when tracking is lost | Drove `ShakeDetector` state directly with synthetic landmarks |
| Score jumps 0 → 0.43 | Amplitude sweep 0.004 → 0.030 through `shake_score()` |
| False alarm vanishes from the count | `event_metrics()` with an alarm 7 s before onset |
| Short signal crashes | `features_from_signal()` with a 400-sample array |
| `"ok 500"` on server error | `_ntfy()` against a handler returning HTTP 500 |
| Hindi title breaks ntfy | `requests.post()` with a non-ASCII `Title` header |
| `shake.js` matches Python | 8 synthetic cases, both implementations, side by side |

---

## Blockers — fix before anyone else runs this

### B1. A language model can silently remove the first-aid instructions
`alerts.py:61-78`

```python
r = requests.post("http://localhost:11434/api/generate", timeout=20, json={...})
text = r.json().get("response", "").strip()
return text if len(text) > 30 else base      # <-- the only check
```

**Symptom (verified).** Point the model at a reply that drops the safety lines and the code
accepts it:

```
A seizure was detected. The person is fine. Nothing else is needed right now, so relax and wait.
'do NOT restrain' present in sent text? -> False
```

**Why it matters.** This text goes to a caregiver during a seizure. "Nothing else is needed" is
worse than sending nothing, because it actively discourages the correct action. A 1.5B model asked
to "rewrite at most 3 sentences" will compress, and the sentence it drops is the one that matters.

**Fix (in the delivered `alerts.py`).** The template is now the alert. Full stop. A local model may
*append* one friendly sentence after it, behind `EPILEX_LLM_NOTE=1` (off by default), with a 4-second
timeout, and it can never edit or replace the instructions. Tests assert that all three languages
still contain "do not restrain / पकड़ें नहीं / pakadein nahin", "mouth", "side" and "112".

### B2. The alert can be delayed by up to 20 seconds
`app.py:34-38` → `alerts.py:70-76`

`fire_alert()` calls `caregiver_note()` — which does a network round trip to Ollama — and only then
calls `send_alert()`. With a model that is loading, the siren and the push both wait.

**Verified:** 3.0 s with a 3-second model, so 20 s is the ceiling.

**Fix.** The template is built locally with no I/O. Delivery starts immediately. The optional LLM
sentence is added afterwards and never gates the alert.

### B3. "Send real alerts" defaults to ON
`app.py:29`

```python
fire = st.checkbox("Send real alerts (siren, push, email)", value=True)
```

**Symptom.** Clone the repo, run the dashboard, press "Start replay" — and a siren plus real push
notifications go to whoever is subscribed, because a public CHB-MIT seizure file is replayed by
default.

**Fix.** Defaults to `False`, with a tooltip explaining why. Test alerts respect the same switch.

### B4. Seizure history and build junk are committed to a public repo
`.gitignore` absent · `events.jsonl` and three `__pycache__/*.pyc` tracked

**Symptom.** `events.jsonl` is the default log path in `alerts.py:10`. Right now it holds test
alerts. The first time you demo it on a real person, the next `git add .` publishes a timestamped
record of that person's seizure to GitHub.

**Why it matters.** Under India's DPDP Act 2023 that is sensitive personal health data. It is also
irreversible once pushed — it lives in the git history.

**Fix.** `.gitignore` covers `data/`, `*.edf`, `*.joblib`, `events.jsonl`, `.env` and `__pycache__`.
The log now defaults to `data/events.jsonl`, and `EPILEX_LOG=0` turns logging off entirely. You
still need to remove the tracked files and the `.pyc` files — commands at the end.

---

## High severity

### H1. The false-alarm rate understates the false alarms
`eeg.py:117-140` — verified

```python
hit = [a for a in al if s - 5 <= a <= e + 5]                    # 5-second lead
n_fa += sum(not any(s - margin <= a <= e + margin ...))          # 60-second margin
```

An alarm is accepted as a detection within 5 seconds before onset, but excluded from the
false-alarm count within 60 seconds of a seizure. Anything in between is **counted as neither**:

```
alarm at t=3 s, seizure starts t=10 s
-> {'seizures': 1, 'detected': 0, 'false_alarms': 0, 'fa_per_24h': nan}
```

One alarm fired, and the report says nothing happened. `fa_per_24h` also becomes `nan` because the
guard band can consume the whole recording.

**Fix.** Every alarm is classified exactly once — detection or false alarm — and the invariant
`detected + false_alarms == alarms` is asserted in the tests. The guard band now only shrinks the
"hours at risk" denominator; it never hides an alarm.

### H2. Windows straddling a seizure onset are labelled "seizure"
`eeg.py:71-76`

A 2-second window centred exactly on onset spans 1 second before it and 1 second after. Labelling
it `1` teaches the model that pre-ictal EEG looks ictal — which is exactly the signal you would
want it *not* to confuse.

**Fix.** `label_windows(..., drop_ambiguous=True)` returns `-1` for windows straddling a boundary;
`train_baseline.py` filters them out. On synthetic data that removed 8 of 151 seizure windows on
the training patient — a small, honest loss.

### H3. The camera score is a step function, so the threshold slider is decorative
`camera_mode.py:19-21` — verified

```python
if amp < amp_min: return 0.0, 0.0        # hard gate at std 0.008
```

Amplitude sweep, eight joints at 5 Hz:

| movement (std, % of frame) | 0.4 | 0.6 | 0.8 | 0.9 | 1.0 | **1.2** | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|---|---|---|---|
| score | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | **0.431** | 0.537 | 0.714 | 1.000 |

And for fixed amplitude 0.02, the score is **0.708–0.715 across 2–6 Hz**. So any threshold between
0.2 and 0.95 behaves identically for a given movement size. A caregiver moving the slider sees no
change, which erodes trust in the whole readout.

**Fix.** Smooth ramp: `(std - floor) / (ref - floor)`. The sweep is now monotonic with no jumps
bigger than 0.35 between adjacent steps, and there is a test asserting continuity.

### H4. The webcam loop cannot be stopped
`app.py:142-163`

```python
if on:
    while True:
        ok, frame = cap.read()
        ...
```

Streamlit cannot process a widget event while the script is executing, so the toggle that started
the loop can never turn it off. The only exit is killing the tab. The Mode A replay loop
(`app.py:98-111`) has the same problem: the sidebar is dead until the file finishes.

**Fix.** Both modes run inside `st.fragment(run_every=…)` and advance one step per tick. Stop
buttons work, the sidebar stays live, and the camera is released properly.

### H5. The "on-screen alarm" is silent on anything but Windows
`alerts.py:13-21`

```python
except Exception as e:
    print("\a", end="")            # a terminal bell
    return f"fallback bell ({e.__class__.__name__})"
```

Verified on Linux: `fallback bell (ModuleNotFoundError)`. Streamlit shows nothing, so in a
Codespace or on a Mac the siren is a no-op. On Windows the three beeps also **block for 3 seconds**
before the push is attempted.

**Fix.** Channels run in parallel threads. A cross-platform player chain (`winsound` → `afplay` →
`paplay`/`aplay`/`ffplay`) plus `siren_wav_bytes()`, a generated WAV the dashboard plays in the
browser — so the siren works on any OS, including a Codespace.

### H6. A failed push is reported as a success
`alerts.py:28-30` — verified

```python
r = requests.post(...)
return f"ok {r.status_code}"        # a 500 becomes "ok 500"
```

No `raise_for_status`, no retry. A seizure alert that fails silently is the worst failure mode this
system has.

**Fix.** Status codes are checked, transient failures are retried twice with backoff, and the
returned status says what actually happened.

### H7. A non-ASCII title crashes the push before it is sent
`alerts.py:24-30` — verified

```
UnicodeEncodeError: 'latin-1' codec can't encode characters in position 0-3
```

HTTP headers are latin-1. The moment you localise the title to "दौरा — EPILEX", ntfy delivery
breaks. The body is UTF-8 and fine; only the header is the problem.

**Fix.** A constant ASCII `Title` header; the body carries the full text in any script, and a test
asserts the header stays ASCII while the body round-trips Devanagari.

### H8. The score freezes at full confidence when the person leaves the frame
`camera_mode.py:104-109` — verified

`self.last` is only recomputed when `len(self.ts) > 10`, and samples are only pushed when a body is
detected. If the person walks away, nothing pops the deque, so `self.last` keeps returning the last
value forever:

```
score while shaking                        = 1.000
body leaves frame: _push() never called again
deque keeps 80 stale samples, self.last stays 1.000
```

`app.py:159` then prints "no body found" while comparing that frozen `1.000` to the threshold —
and can keep firing alerts at an empty room.

**Fix.** `last_seen` is tracked; after `CAM_STALE_AFTER_S` (1.5 s) the window is cleared and the
score drops to 0. `time.time()` also became `time.monotonic()`, so an NTP correction can no longer
corrupt a 4-second window.

---

## Medium severity

| # | Where | Problem | Fix |
|---|---|---|---|
| M1 | `eeg.py:52-68` | `features_from_signal()` on a signal shorter than one window raises `ValueError: need at least one array to concatenate` (verified) | Return correctly-shaped empty arrays |
| M2 | `eeg.py:79-103` | Feature cache key is only the patient name — change `WIN_S`/`BANDS` and stale features are silently reused | Cache name includes a hash of the feature parameters |
| M3 | `eeg.py:99` | `np.concatenate([])` if no EDF is usable → cryptic `ValueError` | Explicit `RuntimeError` naming the missing data |
| M4 | `train_baseline.py:27-34` | No guard for zero seizure windows → sklearn "needs at least 2 classes" | `SystemExit` telling the user to run `get_data.py` |
| M5 | `replay_demo.py:26-29` | `load_edf()` returns `None` for a file with missing channels, then `sig.shape` raises `AttributeError` | Check for `None` with a useful message |
| M6 | `check_setup.py:6-7` | Checks `torch`, `fastapi`, `uvicorn`, `matplotlib` — **nothing imports any of them** — and misses what is used. Costs ~2 GB of installs and reports false failures | Check exactly the modules the code imports |
| M7 | `.github/workflows/pylint.yml` | Pylint with zero configuration, on 3.8/3.9/3.10 while the code targets 3.10–3.12. It emits hundreds of `invalid-name`/`too-many-locals` warnings for `X`, `y`, `k`, `tr` — so the badge is either red or ignored. Zero signal either way | `ruff check` + `pytest` on 3.10/3.11/3.12 |
| M8 | `app.py:78-84` | `prep()` loads and filters the **whole** EDF (up to ~85 MB, 23×921600 float32) on every file switch | Cached per file; documented memory cost |
| M9 | `get_data.py:12-23` | No `User-Agent`, no timeout; a failed download leaves a `.part` file behind | UA header, 60 s timeout, exponential backoff, `.part` cleanup |
| M10 | `app.py:19`, `replay_demo.py:23`, `train_baseline.py:57` | `json.load(open(...))` never closes the handle | `with … open()` |
| M11 | `get_data.py:26`, `check_setup.py:4` | Module-level scripts with no `if __name__ == "__main__"` — importing them runs them | Guard + `main()` |
| M12 | `.devcontainer/devcontainer.json:22` | `--server.enableCORS false --server.enableXsrfProtection false` on a forwarded port that Codespaces makes public | Drop both flags |
| M13 | `alerts.py:39` | `APPRISE_URLS.split(",")` breaks any URL containing a comma (`?to=a,b`) | Split on `\|` |

---

## Low severity and nits

- `shake.js` is **orphaned** — nothing in the repo references it (verified with grep). Good code,
  no user. It now backs the website demo, which is the only place it can run.
- `app.py:94` — `banner, m1, m2, m3 = st.empty(), None, None, None` is immediately overwritten.
- `app.py:106` — a fresh `st.line_chart` is built every window, which is the bottleneck at high
  replay speeds.
- The Hindi template is romanised only (`alerts.py:66`). Many caregivers read Devanagari more
  comfortably; the fixed version offers `en`, `hi` (Devanagari) and `hi-Latn`.
- `models/` is not created by `train_baseline.py` until the very end, so an early failure leaves
  `app.py` reporting "no trained model" rather than what actually went wrong.
- `pylint.yml` uses `actions/setup-python@v3`; v5 is current.
- The `.devcontainer` installs `streamlit` separately because `requirements.txt` does not exist —
  a guard that silently skips means you would never notice.

---

## What is in the fixed version

Every file below is a drop-in replacement. The module layout is unchanged, so the diff is
reviewable file by file.

| File | Status | What changed |
|---|---|---|
| `config.py` | **new** | Every tunable and path in one place; `load_decision()`; the log switch |
| `alerts.py` | rewritten | Template-first, parallel delivery with retries, honest status, ASCII headers, cross-platform siren + browser WAV, `hi` and `hi-Latn` |
| `camera_mode.py` | rewritten | Smooth amplitude ramp, score expiry, `monotonic()`, `close()` |
| `eeg.py` | rewritten | Empty-shape returns, ambiguous-window labelling, auditable alarm accounting, parameter-hashed cache, `roc_auc()` |
| `app.py` | rewritten | Alerts off by default, fragment-driven loops, working Stop, in-browser siren, download-log button |
| `train_baseline.py` | rewritten | Ambiguous windows dropped, ROC-AUC, guards, `eval_table.csv`, operating point chosen from results instead of hard-coded |
| `replay_demo.py` | rewritten | `--dry-run`, `None` guard, `--model`, all languages |
| `get_data.py` | rewritten | `main()`, UA header, timeout, backoff, cleanup |
| `check_setup.py` | rewritten | Checks only real dependencies; verifies the camera, ntfy reachability and that `data/` is ignored |
| `tests/` | **new** | 41 tests covering every finding above; no dataset, camera or network needed |
| `requirements.txt` | **new** | Pinned, with `streamlit>=1.37` for fragments and a comment on the mediapipe/numpy ABI |
| `requirements-dev.txt` | **new** | pytest, ruff |
| `pyproject.toml` | **new** | pytest + ruff configuration |
| `.gitignore` | **new** | Health data, models, secrets, caches |
| `.env.example` | **new** | Every variable, documented, with a random-topic generator |
| `README.md` | **new** | What it is, what it is not, quickstart, an empty results table for you to fill, privacy, limitations, roadmap |
| `LICENSE` | **new** | MIT, plus an explicit "not a medical device" notice |
| `.github/workflows/ci.yml` | **new** | ruff + pytest on 3.10/3.11/3.12, and a job that installs the real requirements and imports every module |
| `docs/index.html` | **new** | The website: bilingual landing page with a live in-browser detector |

### How I checked the fixed code

```
41 tests passed          (pytest -q)
ruff: All checks passed  (ruff check .)
end-to-end pipeline: 2 synthetic patients -> 5922 + 2524 windows,
                     6-8 ambiguous windows dropped, invariant
                     detected + false_alarms == alarms held on every row
browser port:        worst difference vs Python 0.00000 over 8 cases
demo runtime:        score 1.000, confirmed at k=3, alert fired
```

The synthetic end-to-end run is a wiring test, not a result — the fake EEG is trivially separable
and scores AUC 1.000. Do not quote it.

---

## Do this next, in order

```bash
# 1. take the fixed files, then clean the repository history of junk
git rm -r --cached __pycache__ events.jsonl
git add .gitignore
git commit -m "Stop tracking bytecode and seizure event logs"

# 2. if events.jsonl ever held real data, purge it from history as well
pip install git-filter-repo
git filter-repo --path events.jsonl --invert-paths

# 3. verify the fixed code
pip install -r requirements-dev.txt
pytest -q && ruff check .

# 4. then the real work: numbers you can defend
python get_data.py --patients chb01 chb02 chb03
python train_baseline.py --root data/chbmit --train chb01 chb02 --test chb03
#    put that table into README.md under "Results"
```

Then, in priority order:

1. **Fill in the Results table with your own numbers.** A README with a real cross-patient table
   and an honest false-alarm rate is worth more than any amount of code.
2. **Add a third patient and hold it out.** Tune on chb01+chb02, report on chb03. That is the
   smallest defensible evaluation.
3. **Validate the camera mode against a control.** Record consented, acted-out shaking *and* a
   control activity (walking, brushing hair, dancing). Report how often the control trips it. This
   is the number that decides whether camera mode is a real idea or a demo.
4. **Replace the score with a probability** if you want to show a percentage: fit a calibrator on
   held-out data, or simply keep showing the raw score as you do now.
5. **Self-host ntfy** before this goes anywhere near a real person. A public relay with a topic as
   the only secret is not a privacy story.

## What I did not change

- **The science.** I did not touch the feature set, the model family or the decision rule. Those
  are your design choices and the fixes above do not depend on changing them.
- **Nothing was pushed to your repository.** All of this is delivered as files for you to review and
  commit. I have not opened a branch, a PR or an issue.
- **I could not run it on real CHB-MIT data or a real camera** — no dataset and no webcam here. The
  EEG pipeline was exercised with synthetic signals through the real code path, and the browser
  demo was exercised in a headless Chromium with a real pose-tracking load attempt. Please run
  `check_setup.py` and one real replay before you trust it.
