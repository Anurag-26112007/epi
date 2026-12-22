"""EPILEX dashboard.   Run:  streamlit run app.py

Mode A: replay a real CHB-MIT EEG file as a live stream (random-forest baseline).
Mode B: webcam shaking detector (MediaPipe Pose).
Both feed the same confirm -> alert engine (alerts.py).

Layout of this file:
  1. page setup + disclaimer
  2. sidebar (mode, language, operating point, the alert switch)
  3. Mode A replay        (a Streamlit fragment, so the UI stays responsive)
  4. Mode B webcam        (one frame per fragment tick, so Stop actually stops)
  5. event log

Two things changed from the first version that matter for safety:

* "Send real alerts" now defaults to OFF. It used to default to ON, so opening
  the dashboard and pressing "Start replay" fired a real siren and real push
  notifications at whoever was subscribed.
* The loops no longer block the script. Previously the webcam `while True:` loop
  could only be stopped by killing the browser tab, and the sidebar was dead
  until the replay finished.
"""
from __future__ import annotations

import contextlib
import json
import time

import joblib
import pandas as pd
import streamlit as st

import config
from alerts import caregiver_note, send_alert, siren_wav_bytes
from eeg import features_from_signal, load_edf, parse_summary

st.set_page_config(page_title="EPILEX", page_icon="🧠", layout="wide")

cfg = config.load_decision()
LANG_LABEL = {"en": "English", "hi": "हिन्दी", "hi-Latn": "Hinglish"}


# ------------------------------------------------------------------ disclaimer
def disclaimer() -> None:
    st.warning(
        "**Research prototype — not a medical device.** EPILEX cannot diagnose a seizure and must "
        "never be the only thing looking after someone. It misses seizures and it raises false "
        "alarms. Always keep a responsible adult present and call emergency services (112 in India) "
        "in an emergency.",
        icon="⚠️",
    )


def state(key, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


# ------------------------------------------------------------------ alerting
def fire_alert(confidence: float, source: str) -> None:
    """Build the note, then deliver. Delivery is off unless the sidebar switch is on."""
    note = caregiver_note(confidence, time.strftime("%H:%M:%S"), st.session_state.get("lang", "en"))
    if st.session_state.get("fire", False):
        status = send_alert(note, confidence=confidence, source=source)
    else:
        status = {"alerts": "off — this was a dry run, nothing was sent"}
    st.session_state["last_alert"] = {"note": note, "status": status, "time": time.strftime("%H:%M:%S")}


def render_alert() -> None:
    last = st.session_state.get("last_alert")
    if not last:
        return
    st.error(f"**SEIZURE ALERT at {last['time']}**\n\n{last['note']}")
    with st.expander("Delivery status", expanded=False):
        st.json(last["status"])


# ------------------------------------------------------------------ sidebar
st.title("EPILEX")
st.caption("A Signal Detected, A Life Protected")
disclaimer()

with st.sidebar:
    st.header("Setup")
    mode = st.radio("Input mode", ["Mode A: EEG replay", "Mode B: Webcam"])
    st.session_state["lang"] = st.selectbox(
        "Caregiver note language", list(LANG_LABEL), format_func=lambda x: LANG_LABEL[x]
    )
    k = st.slider("Confirm: consecutive positives (k)", 1, 8, int(cfg["k"]))
    cooldown = st.slider("Cooldown after alert (s)", 5, 180, int(cfg["cooldown"]))

    st.divider()
    st.session_state["fire"] = st.toggle(
        "Send real alerts (siren + push)", value=False,
        help="Off by default so a demo cannot wake anyone up. Turn it on only when you mean it.",
    )
    if st.button("Send test alert", use_container_width=True):
        note = caregiver_note(0.0, time.strftime("%H:%M:%S"), st.session_state["lang"])
        status = send_alert(note, source="test", block=True) if st.session_state["fire"] else {"alerts": "off"}
        st.session_state["last_alert"] = {"note": note, "status": status, "time": time.strftime("%H:%M:%S")}
        st.rerun()

    st.divider()
    st.caption(
        "Nothing is uploaded. Video stays in memory and is never written to disk. "
        "The event log is local, under `data/`."
    )

render_alert()
st.divider()


# ================================================================== Mode A
if mode.startswith("Mode A"):
    st.subheader("Mode A: EEG replay (public CHB-MIT data)")

    edfs = sorted(config.EEG_DIR.rglob("*.edf"))
    if not edfs:
        st.warning("No EDF files found. Run `python get_data.py` first.")
        st.stop()
    if not (config.MODEL_DIR / "rf_baseline.joblib").exists():
        st.warning(
            "No trained model yet. Run:\n\n"
            "`python train_baseline.py --root data/chbmit --train chb01 --test chb02`"
        )
        st.stop()

    c1, c2, c3 = st.columns([3, 1, 1])
    edf = c1.selectbox("EEG file", [str(p) for p in edfs])
    path = edfs[[str(p) for p in edfs].index(edf)]

    intervals = []
    with contextlib.suppress(OSError):
        intervals = parse_summary(path.parent / f"{path.parent.name}-summary.txt").get(path.name, [])
    default_start = max(0, intervals[0][0] - 30) if intervals else 0
    start = c2.number_input("Start at (s)", 0, 100_000, int(default_start), step=10)
    speed = c3.slider("Windows per second", 1, 30, 8)

    if intervals:
        st.info(f"Doctor-marked seizure in this file: {intervals[0][0]}s – {intervals[0][1]}s "
                f"(start is set 30 s before it).")
    else:
        st.info("No seizure in this file — good for showing that the system stays quiet.")

    @st.cache_resource
    def get_clf(mtime: float):
        return joblib.load(config.MODEL_DIR / "rf_baseline.joblib")

    @st.cache_data(show_spinner="Reading and filtering EEG …")
    def prep(file: str, start_s: int):
        sig = load_edf(file)
        if sig is None:
            return None
        return features_from_signal(sig[:, int(start_s * config.FS):])

    col_a, col_b = st.columns([1, 1])
    if col_a.button("▶ Start replay", type="primary", use_container_width=True):
        data = prep(edf, start)
        if data is None or len(data[0]) == 0:
            st.error("This file is missing the expected channels, or is too short. Pick another file.")
            st.stop()
        X, times = data
        probs = get_clf((config.MODEL_DIR / "rf_baseline.joblib").stat().st_mtime).predict_proba(X)[:, 1]
        st.session_state.update(
            replay={"probs": probs, "times": times, "i": 0, "run": 0, "last": -1e9, "hist": []},
            last_alert=None,
        )
        st.rerun()
    if col_b.button("⏹ Stop / reset", use_container_width=True):
        st.session_state.pop("replay", None)
        st.rerun()

    replay = st.session_state.get("replay")
    if not replay:
        st.caption("Press Start to stream the file. Nothing is sent unless the alert switch is on.")
    else:
        @st.fragment(run_every=1.0 / max(speed, 1))
        def replay_step():
            r = st.session_state["replay"]
            probs, times, i = r["probs"], r["times"], r["i"]
            thr = float(cfg["thr"])

            for _ in range(max(1, speed // 8)):          # a few windows per tick
                if i >= len(probs):
                    break
                p, t = float(probs[i]), float(times[i])
                r["run"] = r["run"] + 1 if p >= thr else 0
                r["hist"].append(p)
                if r["run"] >= k and t - r["last"] >= cooldown:
                    fire_alert(p, "eeg-dashboard")
                    r["last"], r["run"] = t, 0
                i += 1
            r["i"] = i

            m1, m2, m3 = st.columns(3)
            m1.metric("Time in recording", f"{float(times[min(i, len(times) - 1)]):.0f} s")
            m2.metric("Seizure confidence", f"{float(probs[min(i, len(probs) - 1)]):.0%}")
            m3.metric("Consecutive positives", f"{r['run']} / {k}")

            if i > 0 and float(probs[i - 1]) >= thr:
                st.error("Possible seizure activity …")
            else:
                st.success("Normal")

            st.line_chart(pd.DataFrame({"confidence": r["hist"][-120:], "threshold": thr}), height=220)
            st.progress(min(1.0, i / len(probs)), text=f"{i}/{len(probs)} windows")
            render_alert()
            if i >= len(probs):
                st.info("Replay finished.")

        replay_step()


# ================================================================== Mode B
else:
    st.subheader("Mode B: Webcam shaking detector")
    st.caption(
        "Video is processed on this laptop and never stored. It detects sustained rhythmic shaking of "
        "several joints — tested on acted movement only, so treat it as a demo, not a measurement."
    )

    c1, c2 = st.columns(2)
    cam_idx = c1.number_input("Camera index", 0, 5, 0)
    cam_thr = c2.slider("Shaking score threshold", 0.10, 0.90, 0.45, 0.05)

    @st.cache_resource(show_spinner=False)
    def get_camera(index: int):
        import cv2

        from camera_mode import ShakeDetector

        cap = cv2.VideoCapture(index)
        return (cap if cap.isOpened() else None), ShakeDetector()

    col_a, col_b = st.columns([1, 1])
    if col_a.button("▶ Start camera", type="primary", use_container_width=True):
        st.session_state.update(cam_on=True, cam_run=0, cam_last=-1e9, cam_hist=[], last_alert=None)
        st.rerun()
    if col_b.button("⏹ Stop camera", use_container_width=True):
        st.session_state["cam_on"] = False
        get_camera.clear()          # releases the VideoCapture
        st.rerun()

    left, right = st.columns([2, 1])
    frame_ph = left.empty()
    score_ph, freq_ph, run_ph, backend_ph = (right.empty() for _ in range(4))
    chart_ph = right.empty()

    if not st.session_state.get("cam_on"):
        st.caption("Press Start camera. Nothing is sent unless the alert switch is on.")
    else:
        import cv2

        cap, det = get_camera(int(cam_idx))
        if cap is None:
            st.error("Could not open the camera. Close other apps using it, or try another index.")
            st.session_state["cam_on"] = False
            st.stop()
        backend_ph.caption(f"Tracking backend: {det.backend}")

        @st.fragment(run_every="0.12s")
        def cam_step():
            ok, frame = cap.read()
            if not ok:
                st.error("Camera stopped returning frames.")
                st.session_state["cam_on"] = False
                return
            out, info = det.process(cv2.flip(frame, 1))
            frame_ph.image(out, channels="BGR", use_container_width=True)

            now = time.monotonic()
            run = st.session_state["cam_run"]
            run = run + 1 if info["score"] >= cam_thr else 0
            st.session_state["cam_run"] = run
            st.session_state["cam_hist"].append(info["score"])

            if run >= k and now - st.session_state["cam_last"] >= cooldown:
                fire_alert(info["score"], "camera-dashboard")
                st.session_state["cam_last"], st.session_state["cam_run"] = now, 0

            score_ph.metric("Shaking score", f"{info['score']:.2f}" if info["tracked"] else "no body found")
            freq_ph.metric("Dominant frequency", f"{info['freq']:.1f} Hz" if info["tracked"] else "—")
            run_ph.metric("Consecutive positives", f"{run} / {k}")
            chart_ph.line_chart(
                pd.DataFrame({"score": st.session_state["cam_hist"][-60:], "threshold": cam_thr}), height=160
            )
            render_alert()

        cam_step()


# ================================================================== event log
st.divider()
head_a, head_b = st.columns([3, 1])
head_a.subheader("Event log")
if head_b.button("Play siren", use_container_width=True):
    st.audio(siren_wav_bytes(), format="audio/wav", autoplay=True)

if not config.LOG_ENABLED:
    st.caption("Event logging is off (EPILEX_LOG=0).")
elif config.EVENT_LOG.exists():
    rows = []
    for line in config.EVENT_LOG.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    if rows:
        st.dataframe(pd.DataFrame(rows).iloc[::-1], use_container_width=True, height=260)
        st.download_button(
            "Download log (CSV)",
            pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
            file_name="epilex_events.csv",
            mime="text/csv",
        )
    else:
        st.caption("No alerts yet.")
else:
    st.caption("No alerts yet.")
