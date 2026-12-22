"""EPILEX alert engine: siren + ntfy push + (optional) Telegram/mail/SMS via Apprise.

Design rules this file follows, and why:

1. The first-aid text is a vetted template. It is produced instantly and with no
   network call. An optional local LLM may add ONE extra sentence *after* it, but
   it can never replace or rewrite the instructions. (A small model asked to
   "rewrite" first aid will sometimes drop "do not restrain" — that is not a risk
   worth taking on an alert path.)
2. Channels are fired concurrently in worker threads with a per-channel timeout,
   so three seconds of siren beeps cannot delay the push notification.
3. A push that fails is retried, and the returned status says what actually
   happened. "ok 500" is not a success.
4. Event history is health data. It is written under data/ (git-ignored) and can
   be switched off entirely with EPILEX_LOG=0.

Configure with environment variables (see .env.example). Never commit secrets.

    NTFY_TOPIC="epilex-<24 random chars>"
    NTFY_SERVER="https://ntfy.sh"          # or your self-hosted server
    APPRISE_URLS="tgram://BOT_TOKEN/CHAT_ID"
"""
from __future__ import annotations

import io
import json
import math
import platform
import shutil
import struct
import subprocess
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor, wait

import requests

import config

_ASCII_TITLE = "EPILEX SEIZURE ALERT"   # HTTP headers must be ASCII; the body carries any script


# --------------------------------------------------------------------- first aid
# Kept short, calm and unchanged from public first-aid guidance for convulsive
# seizures. Reviewed wording; do not let a language model rewrite these lines.
TEMPLATES = {
    "en": (
        "Possible seizure detected at {when} (model confidence {conf}).\n"
        "1. Stay calm and stay with the person.\n"
        "2. Move hard or sharp objects away. Put something soft under the head.\n"
        "3. Do NOT restrain them and do NOT put anything in their mouth.\n"
        "4. Time it. When the shaking stops, turn them onto their side.\n"
        "5. Call emergency help (112 in India) if it lasts over 5 minutes, "
        "repeats, or breathing is difficult."
    ),
    "hi": (
        "{when} पर दौरा पड़ने की संभावना पाई गई (मॉडल विश्वास {conf})।\n"
        "1. शांत रहें और व्यक्ति के पास रहें।\n"
        "2. कठोर या नुकीली वस्तुएँ हटाएँ। सिर के नीचे कुछ मुलायम रखें।\n"
        "3. उन्हें पकड़ें नहीं और मुँह में कुछ न डालें।\n"
        "4. समय देखें। झटके रुकने पर उन्हें करवट दिलाएँ।\n"
        "5. अगर दौरा 5 मिनट से ज़्यादा चले, दोबारा हो, या साँस लेने में दिक्कत हो, "
        "तो तुरंत मदद बुलाएँ (भारत में 112)।"
    ),
    # Romanised Hindi, for caregivers who read Latin script more easily.
    "hi-Latn": (
        "{when} par daura padne ki sambhavna paayi gayi (model vishwas {conf}).\n"
        "1. Shaant rahein aur vyakti ke paas rahein.\n"
        "2. Kathor ya nukili vastuen hataayein. Sir ke neeche kuch mulayam rakhein.\n"
        "3. Unhein pakadein nahin aur munh mein kuch na daalein.\n"
        "4. Samay dekhein. Jhatke rukne par unhein karvat dilaayein.\n"
        "5. Agar daura 5 minute se zyada chale, dobara ho, ya saans lene mein dikkat ho, "
        "to turant madad bulaayein (Bharat mein 112)."
    ),
}

LANGUAGES = tuple(TEMPLATES)


def caregiver_note(confidence: float, when: str, lang: str = "en") -> str:
    """The vetted first-aid message. Instant, offline, deterministic."""
    tpl = TEMPLATES.get(lang, TEMPLATES["en"])
    conf = "n/a" if confidence is None else f"{confidence:.0%}"
    return tpl.format(when=when, conf=conf)


def soft_note(base: str, lang: str = "en") -> str:
    """Optionally append one friendly sentence from a local LLM.

    Never edits `base`. Returns `base` unchanged on any failure, so the alert is
    never blocked or weakened by a missing model. Disabled unless
    EPILEX_LLM_NOTE=1.
    """
    if not config.LLM_ENABLED:
        return base
    ask = (
        "Write ONE short, warm, calming sentence for a caregiver who has just been "
        "told someone may be having a seizure. Do not give medical advice. "
        "Do not repeat the instructions. Reply in "
        + ("Hindi." if lang.startswith("hi") else "English.")
    )
    try:
        r = requests.post(
            config.LLM_URL,
            timeout=config.LLM_TIMEOUT_S,
            json={"model": config.LLM_MODEL, "stream": False, "prompt": ask},
        )
        extra = str(r.json().get("response", "")).strip().splitlines()
        extra = extra[0].strip() if extra else ""
        if 10 < len(extra) <= 200:
            return f"{base}\n\n{extra}"
    except Exception:
        pass
    return base


# --------------------------------------------------------------------- siren
def siren_wav_bytes(cycles: int = 3) -> bytes:
    """A two-tone alarm as WAV bytes.

    Lets the dashboard play a real siren in the browser on any OS, instead of
    relying on winsound (Windows only) or a terminal bell that Streamlit never
    shows. Pure stdlib, no audio files to ship.
    """
    rate, tone_a, tone_b, seg = 22050, 1200, 800, 0.35
    frames = bytearray()
    for _ in range(cycles):
        for freq in (tone_a, tone_b):
            n = int(rate * seg)
            for i in range(n):
                # short fade in/out so the tone does not click
                env = min(1.0, i / 200.0, (n - i) / 200.0)
                val = int(32000 * env * math.sin(2 * math.pi * freq * i / rate))
                frames += struct.pack("<h", val)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return buf.getvalue()


def _alarm() -> str:
    """Best-effort audible alarm on the machine running EPILEX. Non-fatal."""
    system = platform.system()
    try:
        if system == "Windows":
            import winsound  # type: ignore[import-not-found]

            for _ in range(3):
                winsound.Beep(1200, 400)
                winsound.Beep(800, 400)
            return "ok (winsound)"

        wav = siren_wav_bytes()
        tmp = config.DATA_DIR / "_siren.wav"
        config.ensure_dirs()
        tmp.write_bytes(wav)

        if system == "Darwin" and shutil.which("afplay"):
            subprocess.run(["afplay", str(tmp)], timeout=10, check=False)
            return "ok (afplay)"

        for player in (["paplay"], ["aplay", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]):
            if shutil.which(player[0]):
                subprocess.run([*player, str(tmp)], timeout=10, check=False)
                return f"ok ({player[0]})"

        return "no audio player found; the dashboard siren still plays in the browser"
    except Exception as exc:  # never let the siren break an alert
        return f"failed ({type(exc).__name__})"


# --------------------------------------------------------------------- channels
def _ntfy(title: str, msg: str) -> str:
    if not config.NTFY_TOPIC:
        return "skipped (NTFY_TOPIC not set)"
    url = f"{config.NTFY_SERVER}/{config.NTFY_TOPIC}"
    headers = {
        # ASCII only: a non-ASCII header raises UnicodeEncodeError before the
        # request is even sent. The body below is UTF-8 and keeps any script.
        "Title": _ASCII_TITLE,
        "Priority": "urgent",
        "Tags": "rotating_light",
    }
    last = "failed"
    for attempt in range(config.ALERT_RETRIES + 1):
        try:
            r = requests.post(
                url,
                data=msg.encode("utf-8"),
                headers=headers,
                timeout=config.ALERT_TIMEOUT_S,
            )
            if r.status_code < 300:
                return f"ok {r.status_code}"
            last = f"http {r.status_code}"
        except requests.RequestException as exc:
            last = f"error ({type(exc).__name__})"
        if attempt < config.ALERT_RETRIES:
            time.sleep(1.5 * (attempt + 1))
    return last


def _apprise(title: str, msg: str) -> str:
    urls = [u.strip() for u in config.APPRISE_URLS.split("|") if u.strip()]
    if not urls:
        return "skipped (APPRISE_URLS not set)"
    try:
        import apprise
    except ImportError:
        return "skipped (apprise not installed)"
    ap = apprise.Apprise()
    for u in urls:
        ap.add(u)
    return "ok" if ap.notify(title=_ASCII_TITLE, body=msg) else "failed"


def _record(msg: str, source: str, confidence, status: dict) -> None:
    if not config.LOG_ENABLED:
        return
    rec = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "confidence": None if confidence is None else round(float(confidence), 3),
        "message": msg,
        "delivery": status,
    }
    try:
        config.ensure_dirs()
        with open(config.EVENT_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass  # a full disk must not swallow the alert


def send_alert(
    msg: str,
    title: str = _ASCII_TITLE,
    source: str = "eeg",
    confidence: float | None = None,
    block: bool = False,
) -> dict:
    """Fire every channel in parallel. Returns per-channel status.

    `block=False` (default) waits at most ALERT_TIMEOUT_S for all channels, so a
    hung siren cannot hold up the push. `block=True` waits for all of them.
    """
    channels = {"alarm": _alarm, "push": lambda: _ntfy(title, msg), "apprise": lambda: _apprise(title, msg)}
    status: dict[str, str] = {}
    pool = ThreadPoolExecutor(max_workers=len(channels), thread_name_prefix="epilex-alert")
    try:
        futures = {name: pool.submit(fn) for name, fn in channels.items()}
        done, pending = wait(futures.values(), timeout=None if block else config.ALERT_TIMEOUT_S)
        for name, fut in futures.items():
            if fut in done:
                try:
                    status[name] = fut.result()
                except Exception as exc:
                    status[name] = f"error ({type(exc).__name__})"
            else:
                status[name] = "timeout (still running)"
    finally:
        pool.shutdown(wait=False)
    _record(msg, source, confidence, status)
    return status


def _fire_and_forget(fn, *args) -> threading.Thread:
    t = threading.Thread(target=fn, args=args, daemon=True)
    t.start()
    return t


if __name__ == "__main__":
    # `python alerts.py` sends a test alert so you can check your channels.
    note = caregiver_note(0.0, time.strftime("%H:%M:%S"), "en")
    print("Test alert (ignore this):\n")
    print(note)
    print("\ndelivery:", json.dumps(send_alert(note, source="test", block=True), indent=2))
