"""Tests for the alert engine: wording, channels, and failure behaviour."""
import io
import wave

import alerts
import config


def test_every_language_keeps_the_safety_instructions():
    """A caregiver note is worthless if it drops 'do not restrain'."""
    required = {
        "en": ["not restrain", "mouth", "side", "112"],
        "hi": ["पकड़ें नहीं", "मुँह", "करवट", "112"],
        "hi-Latn": ["pakadein nahin", "munh", "karvat", "112"],
    }
    for lang, needles in required.items():
        note = alerts.caregiver_note(0.91, "12:00:00", lang).lower()
        for needle in needles:
            assert needle.lower() in note, f"{lang} note lost {needle!r}"


def test_note_never_calls_the_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("caregiver_note must not touch the network")

    monkeypatch.setattr(alerts.requests, "post", boom)
    alerts.caregiver_note(0.5, "12:00:00", "en")


def test_note_formats_confidence_and_time():
    note = alerts.caregiver_note(0.87, "09:41:00", "en")
    assert "09:41:00" in note
    assert "87%" in note


def test_note_handles_missing_confidence():
    assert "n/a" in alerts.caregiver_note(None, "09:41:00", "en")


def test_unknown_language_falls_back_to_english():
    assert alerts.caregiver_note(0.5, "t", "klingon") == alerts.caregiver_note(0.5, "t", "en")


def test_soft_note_is_off_by_default_and_returns_base(monkeypatch):
    monkeypatch.setattr(config, "LLM_ENABLED", False)
    assert alerts.soft_note("base text", "en") == "base text"


def test_soft_note_never_replaces_the_base(monkeypatch):
    """Even a chatty model only appends; it cannot remove the instructions."""
    monkeypatch.setattr(config, "LLM_ENABLED", True)

    class R:
        def json(self):
            return {"response": "You are doing fine. Help is on the way."}

    monkeypatch.setattr(alerts.requests, "post", lambda *a, **k: R())
    out = alerts.soft_note("do NOT restrain them", "en")
    assert out.startswith("do NOT restrain them")
    assert "Help is on the way" in out


def test_soft_note_survives_a_dead_model(monkeypatch):
    monkeypatch.setattr(config, "LLM_ENABLED", True)

    def dead(*a, **k):
        raise ConnectionError("nothing listening")

    monkeypatch.setattr(alerts.requests, "post", dead)
    assert alerts.soft_note("base", "en") == "base"


def test_ntfy_skips_without_a_topic(monkeypatch):
    monkeypatch.setattr(config, "NTFY_TOPIC", "")
    assert alerts._ntfy("t", "m").startswith("skipped")


def test_ntfy_reports_http_error_honestly(monkeypatch):
    """It used to return 'ok 500'."""
    monkeypatch.setattr(config, "NTFY_TOPIC", "x" * 24)
    monkeypatch.setattr(config, "ALERT_RETRIES", 0)

    class R:
        status_code = 500

    monkeypatch.setattr(alerts.requests, "post", lambda *a, **k: R())
    out = alerts._ntfy("t", "m")
    assert not out.startswith("ok")
    assert "500" in out


def test_ntfy_keeps_non_ascii_in_the_body(monkeypatch):
    """A non-ASCII header raises UnicodeEncodeError before the request is sent."""
    monkeypatch.setattr(config, "NTFY_TOPIC", "x" * 24)
    seen = {}

    class R:
        status_code = 200

    def capture(url, data=None, headers=None, timeout=None):
        seen["headers"] = headers
        seen["body"] = data
        return R()

    monkeypatch.setattr(alerts.requests, "post", capture)
    alerts._ntfy("दौरा", "दौरा पड़ा है")
    assert all(v.isascii() for v in seen["headers"].values())
    assert seen["body"].decode("utf-8") == "दौरा पड़ा है"


def test_siren_is_a_valid_wav():
    data = alerts.siren_wav_bytes(cycles=1)
    with wave.open(io.BytesIO(data), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getframerate() == 22050
        assert w.getnframes() > 1000


def test_send_alert_returns_a_status_for_every_channel(monkeypatch):
    monkeypatch.setattr(alerts, "_alarm", lambda: "ok (test)")
    monkeypatch.setattr(alerts, "_ntfy", lambda t, m: "skipped")
    monkeypatch.setattr(alerts, "_apprise", lambda t, m: "skipped")
    status = alerts.send_alert("msg", source="test", block=True)
    assert set(status) == {"alarm", "push", "apprise"}


def test_one_failing_channel_does_not_stop_the_others(monkeypatch):
    monkeypatch.setattr(alerts, "_alarm", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(alerts, "_ntfy", lambda t, m: "ok 200")
    monkeypatch.setattr(alerts, "_apprise", lambda t, m: "skipped")
    status = alerts.send_alert("msg", source="test", block=True)
    assert status["push"] == "ok 200"
    assert "error" in status["alarm"]
