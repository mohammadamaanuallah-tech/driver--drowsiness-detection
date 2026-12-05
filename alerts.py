"""
alerts.py — Non-blocking bilingual (English / Tamil) offline voice alerts.

Uses pyttsx3 inside a dedicated background worker thread so speaking never
freezes the webcam loop. Supports:
- Per-alert cooldown (default 5.0s) so warnings never repeat every frame.
- Live language switching ('en' <-> 'ta') via the V key.
- Automatic fallback to English if a Windows Tamil TTS voice is not installed.
- Automatic generation of assets/alert_beep.wav as a fallback sound.
"""

from __future__ import annotations

import math
import os
import queue
import struct
import sys
import threading
import time
import wave
from typing import Dict, Optional, Tuple

import config

try:
    import winsound
except ImportError:  # Non-Windows fallback
    winsound = None


def ensure_alert_sound(wav_path: str = config.ALERT_SOUND_PATH) -> str:
    """Create a clean two-tone warning WAV file in assets/ if it does not exist."""
    if os.path.exists(wav_path) and os.path.getsize(wav_path) > 0:
        return wav_path

    os.makedirs(os.path.dirname(wav_path), exist_ok=True)
    sample_rate = 22050
    duration_sec = 0.35
    total_samples = int(sample_rate * duration_sec)

    with wave.open(wav_path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)

        frames = bytearray()
        for i in range(total_samples):
            t = i / sample_rate
            freq = 880.0 if t < 0.17 else 1174.66
            envelope = min(1.0, t / 0.02) * min(1.0, (duration_sec - t) / 0.04)
            sample = int(14000 * envelope * math.sin(2.0 * math.pi * freq * t))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))

    return wav_path


def _find_voice_ids(engine) -> Tuple[Optional[str], Optional[str]]:
    """Inspect installed SAPI5 voices and return (english_voice_id, tamil_voice_id)."""
    en_id: Optional[str] = None
    ta_id: Optional[str] = None

    try:
        voices = engine.getProperty("voices") or []
    except Exception:
        return None, None

    for voice in voices:
        vid = str(getattr(voice, "id", "") or "")
        vname = str(getattr(voice, "name", "") or "")
        vlangs = " ".join(str(x) for x in (getattr(voice, "languages", []) or []))
        blob = f"{vid} {vname} {vlangs}".lower()

        if ta_id is None and (
            "tamil" in blob or "ta-in" in blob or "ta_in" in blob or "valluvar" in blob
        ):
            ta_id = vid

        if en_id is None and (
            "english" in blob or "en-us" in blob or "en_us" in blob or "en-gb" in blob or "en-in" in blob
        ):
            en_id = vid

    if en_id is None and voices:
        en_id = str(getattr(voices[0], "id", "") or "") or None

    return en_id, ta_id


class VoiceAlertManager:
    """Thread-safe, cooldown-gated offline speech manager."""

    def __init__(self, default_lang: str = config.DEFAULT_VOICE_LANG) -> None:
        self._lock = threading.Lock()
        self._language = default_lang if default_lang in ("en", "ta") else "en"
        self._cooldown_sec = config.VOICE_COOLDOWN_SEC
        self._last_alert_time: Dict[str, float] = {}
        self._queue: queue.Queue[Optional[Tuple[str, str]]] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()

        self.tts_available = False
        self.tamil_voice_available = False
        self._wav_path = ensure_alert_sound()

        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="VoiceAlertWorker")
        self._worker.start()
        # Wait briefly so initial voice availability is known before first frame
        self._ready_event.wait(timeout=2.0)

    @property
    def language(self) -> str:
        """Return currently selected language code ('en' or 'ta')."""
        with self._lock:
            return self._language

    @property
    def display_language(self) -> str:
        """Human-friendly language badge for the dashboard."""
        lang = self.language
        if lang == "ta":
            return "TA" if self.tamil_voice_available else "TA->EN"
        return "EN"

    def toggle_language(self) -> str:
        """Switch between English ('en') and Tamil ('ta') and return new code."""
        with self._lock:
            self._language = "ta" if self._language == "en" else "en"
            new_lang = self._language
        # Clear cooldowns on manual switch so testing the new language responds right away
        self._last_alert_time.clear()
        return new_lang

    def trigger_alert(self, alert_key: str, force: bool = False) -> bool:
        """Queue an alert ('DROWSY', 'IMPROPER_POSTURE', 'YAWN') if cooldown elapsed."""
        if alert_key not in config.VOICE_MESSAGES["en"]:
            return False

        now = time.monotonic()
        with self._lock:
            last_time = self._last_alert_time.get(alert_key, -1e9)
            if not force and (now - last_time) < self._cooldown_sec:
                return False
            self._last_alert_time[alert_key] = now
            lang = self._language

        # Replace any stale queued item so the newest urgent alert wins
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait((alert_key, lang))
            return True
        except queue.Full:
            return False

    def _play_fallback_beep(self) -> None:
        """Play assets/alert_beep.wav asynchronously if pyttsx3 is unavailable."""
        if winsound is not None and os.path.exists(self._wav_path):
            try:
                winsound.PlaySound(self._wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            except Exception:
                pass

    def _worker_loop(self) -> None:
        """Run pyttsx3 strictly inside its own thread with COM initialized on Windows."""
        com_initialized = False
        if sys.platform.startswith("win"):
            try:
                import pythoncom

                pythoncom.CoInitialize()
                com_initialized = True
            except Exception:
                pass

        engine = None
        en_voice_id: Optional[str] = None
        ta_voice_id: Optional[str] = None

        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", config.VOICE_RATE)
            engine.setProperty("volume", config.VOICE_VOLUME)
            en_voice_id, ta_voice_id = _find_voice_ids(engine)
            self.tts_available = True
            self.tamil_voice_available = ta_voice_id is not None
            print(
                f"[INFO] Voice alerts ready (pyttsx3) | Default: {self._language.upper()} | "
                f"Tamil voice: {'Yes' if self.tamil_voice_available else 'No (EN fallback)'}"
            )
        except Exception as exc:
            print(f"[WARN] pyttsx3 unavailable ({exc}); using WAV beep fallback.")
            self.tts_available = False
            self.tamil_voice_available = False
        finally:
            self._ready_event.set()

        try:
            while not self._stop_event.is_set():
                try:
                    item = self._queue.get(timeout=0.25)
                except queue.Empty:
                    continue

                if item is None:
                    break

                alert_key, requested_lang = item
                use_tamil = requested_lang == "ta" and ta_voice_id is not None
                effective_lang = "ta" if use_tamil else "en"
                text = config.VOICE_MESSAGES[effective_lang].get(alert_key, "")

                if engine is not None and text:
                    try:
                        target_voice = ta_voice_id if use_tamil else en_voice_id
                        if target_voice:
                            engine.setProperty("voice", target_voice)

                        # Use synchronous SAPI5 Speak(..., 0) inside this dedicated worker
                        # thread to avoid pyttsx3's Windows runAndWait() event-loop drops,
                        # while keeping the main webcam thread 100% non-blocking.
                        driver = getattr(getattr(engine, "proxy", None), "_driver", None)
                        sapi_tts = getattr(driver, "_tts", None)
                        if sapi_tts is not None:
                            sapi_tts.Speak(str(text), 0)
                        else:
                            engine.say(text)
                            engine.runAndWait()
                    except Exception as exc:
                        print(f"[WARN] TTS speak failed ({exc}); playing beep fallback.")
                        self._play_fallback_beep()
                else:
                    self._play_fallback_beep()
        finally:
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass
            if com_initialized:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def close(self) -> None:
        """Stop the background worker cleanly."""
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def __enter__(self) -> "VoiceAlertManager":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def _run_selftest() -> None:
    """Verify cooldown logic, language toggle, and non-blocking worker lifecycle."""
    with VoiceAlertManager() as alerts:
        assert os.path.exists(config.ALERT_SOUND_PATH), "alert_beep.wav not created"
        assert alerts.language == "en"
        assert alerts.toggle_language() == "ta"
        assert alerts.toggle_language() == "en"

        first = alerts.trigger_alert("DROWSY")
        second_blocked = alerts.trigger_alert("DROWSY")
        assert first is True
        assert second_blocked is False, "Cooldown should suppress immediate repeat"
        time.sleep(0.3)

    print("Step 4 self-test passed! (Non-blocking worker, cooldown, EN/TA toggle, WAV fallback)")


def _run_interactive_test() -> None:
    """Let the student hear all English and Tamil/fallback alerts live."""
    print("Initializing VoiceAlertManager...")
    with VoiceAlertManager() as alerts:
        print(f"TTS available: {alerts.tts_available} | Tamil voice installed: {alerts.tamil_voice_available}")
        print("Testing English alerts (non-blocking)...")
        for key in ("DROWSY", "IMPROPER_POSTURE", "YAWN"):
            print(f" -> Speaking [{alerts.display_language}] {key}: {config.VOICE_MESSAGES['en'][key]}")
            alerts.trigger_alert(key, force=True)
            time.sleep(3.5)

        alerts.toggle_language()
        print(f"\nSwitched language to {alerts.display_language} (falling back to English if Tamil TTS pack is missing):")
        alerts.trigger_alert("DROWSY", force=True)
        time.sleep(3.5)
    print("Step 4 live audio test complete.")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _run_selftest()
    else:
        _run_interactive_test()
