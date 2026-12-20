"""R5 voice / buzzer alert helper for the ASTRA desktop app.

Tries QtTextToSpeech first (native te-IN / hi-IN when the host has those
voices), then Windows SAPI via a detached PowerShell process, and always emits
a subtle fallback chime on Windows.  The UI remains responsive because speech
is detached.
"""
from __future__ import annotations

import base64
import os
import subprocess
import sys
import threading
from typing import Optional

from PySide6.QtCore import QObject
from .r5_state import R5State


class VoiceService(QObject):
    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.enabled = True
        try:
            self.enabled = str(R5State.get("voice_enabled", "true")).lower() in {"1", "true", "yes", "on"}
        except Exception:
            self.enabled = True
        self._tts = None
        self._tts_failed = False
        self._lock = threading.Lock()
        self._suppress = (
            os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
            or os.environ.get("ASTRA_DISABLE_VOICE", "").lower() in {"1", "true", "yes", "on"}
        )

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

    def _qt_tts(self, text: str, locale_name: str) -> bool:
        try:
            from PySide6.QtCore import QLocale
            from PySide6.QtTextToSpeech import QTextToSpeech

            if self._tts is None and not self._tts_failed:
                self._tts = QTextToSpeech(self)
                if not self._tts.availableVoices():
                    self._tts_failed = True
                    return False
            if self._tts is None:
                return False
            locale = QLocale(locale_name.replace("-", "_"))
            # Prefer a native locale voice; otherwise leave the default voice.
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
        # Qt native voice if available; otherwise Windows SAPI fallback is
        # launched detached so the GUI never blocks on a voice call.
        if self._qt_tts(text, locale_name):
            return
        if sys.platform.startswith("win"):
            threading.Thread(target=self._sapi_speak, args=(text,), daemon=True).start()

    def stop(self) -> None:
        try:
            if self._tts is not None:
                self._tts.stop()
        except Exception:
            pass
