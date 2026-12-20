"""R5 voice / buzzer alert helper for the ASTRA desktop app.

Uses edge-tts neural voices (en-IN-NeerjaNeural, te-IN-ShrutiNeural, hi-IN-SwaraNeural)
with local .cache/tts MP3 caching and QtMultimedia playback for clear, natural
English, Telugu, and Hindi speech. Falls back to QtTextToSpeech and Windows SAPI
when offline and uncached.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Dict, Optional

from PySide6.QtCore import QObject, QUrl, Signal
from .r5_state import R5State

_NEURAL_VOICES: Dict[str, str] = {
    "en": "en-IN-NeerjaNeural",
    "te": "te-IN-ShrutiNeural",
    "hi": "hi-IN-SwaraNeural",
}


class VoiceService(QObject):
    _play_file_signal = Signal(str)

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.enabled = True
        try:
            self.enabled = str(R5State.get("voice_enabled", "true")).lower() in {"1", "true", "yes", "on"}
        except Exception:
            self.enabled = True
        self._tts = None
        self._tts_failed = False
        self._player = None
        self._audio_out = None
        self._lock = threading.Lock()
        self._cache_dir = Path(__file__).resolve().parents[3] / ".cache" / "tts"
        self._suppress = (
            os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
            or os.environ.get("ASTRA_DISABLE_VOICE", "").lower() in {"1", "true", "yes", "on"}
        )
        self._play_file_signal.connect(self._play_mp3_on_main_thread)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        try:
            R5State.set("voice_enabled", "true" if self.enabled else "false")
        except Exception:
            pass

    def toggle(self) -> bool:
        self.set_enabled(not self.enabled)
        return self.enabled

    def _chime(self) -> None:
        if not self.enabled or self._suppress:
            return
        try:
            if sys.platform.startswith("win"):
                import winsound

                winsound.Beep(660, 90)
            else:
                from PySide6.QtWidgets import QApplication

                QApplication.beep()
        except Exception:
            pass

    def _play_mp3_on_main_thread(self, path_str: str) -> None:
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

            if self._player is None:
                self._audio_out = QAudioOutput(self)
                self._audio_out.setVolume(0.95)
                self._player = QMediaPlayer(self)
                self._player.setAudioOutput(self._audio_out)
            self._player.stop()
            self._player.setSource(QUrl.fromLocalFile(path_str))
            self._player.play()
        except Exception:
            pass

    def _neural_voice_for_locale(self, locale_name: str) -> str:
        lang = str(locale_name or "en-IN").split("-")[0].split("_")[0].lower()
        return _NEURAL_VOICES.get(lang, _NEURAL_VOICES["en"])

    def _synthesize_and_play_edge_tts(self, text: str, locale_name: str) -> bool:
        try:
            import edge_tts

            voice_name = self._neural_voice_for_locale(locale_name)
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha256(f"{voice_name}|{text}".encode("utf-8")).hexdigest()[:20]
            mp3_path = self._cache_dir / f"{key}.mp3"

            if not mp3_path.exists() or mp3_path.stat().st_size == 0:
                async def _gen() -> None:
                    comm = edge_tts.Communicate(text, voice_name, rate="-5%")
                    await comm.save(str(mp3_path))

                asyncio.run(_gen())

            if mp3_path.exists() and mp3_path.stat().st_size > 0:
                self._play_file_signal.emit(str(mp3_path))
                return True
        except Exception:
            pass
        return False

    def _qt_tts(self, text: str, locale_name: str) -> bool:
        try:
            from PySide6.QtTextToSpeech import QTextToSpeech

            if self._tts is None and not self._tts_failed:
                self._tts = QTextToSpeech(self)
                if not self._tts.availableVoices():
                    self._tts_failed = True
                    return False
            if self._tts is None:
                return False
            for voice in self._tts.availableVoices():
                try:
                    if voice.locale().name().replace("_", "-").lower() == locale_name.lower():
                        self._tts.setVoice(voice)
                        break
                except Exception:
                    continue
            self._tts.say(text)
            return True
        except Exception:
            return False

    def _sapi_speak(self, text: str) -> None:
        """Detached Windows SAPI fallback (uses any installed voice)."""
        if not sys.platform.startswith("win"):
            return
        try:
            safe = str(text).replace("'", "''")
            script = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Speak('{safe}')"
            )
            encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
            creationflags = 0
            if hasattr(subprocess, "CREATE_NO_WINDOW"):
                creationflags = subprocess.CREATE_NO_WINDOW
            subprocess.Popen(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        except Exception:
            pass

    def speak(self, text: str, locale_name: str = "en-IN") -> None:
        if not self.enabled or not text or self._suppress:
            return
        self._chime()

        def _worker() -> None:
            with self._lock:
                if self._synthesize_and_play_edge_tts(text, locale_name):
                    return
                if self._qt_tts(text, locale_name):
                    return
                if sys.platform.startswith("win"):
                    self._sapi_speak(text)

        threading.Thread(target=_worker, name="astra-tts", daemon=True).start()

    def stop(self) -> None:
        try:
            if self._player is not None:
                self._player.stop()
            if self._tts is not None:
                self._tts.stop()
        except Exception:
            pass
