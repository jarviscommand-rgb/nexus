"""
Background audio recorder + transcriber using OpenAI Whisper API.
Uses sounddevice for macOS arm64 compatibility.
"""

import io
import os
import threading
import tempfile
import wave

import numpy as np
import sounddevice as sd
import openai


class TranscriptionEngine:
    def __init__(self):
        self._recording = False
        self._thread: threading.Thread | None = None
        self._frames: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._sample_rate = 16000
        self._channels = 1

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start_recording(self):
        if self._recording:
            return
        self._frames = []
        self._recording = True
        self._thread = threading.Thread(target=self._record_worker, daemon=True)
        self._thread.start()

    def _record_worker(self):
        try:
            with sd.InputStream(
                samplerate=self._sample_rate,
                channels=self._channels,
                dtype="int16",
            ) as stream:
                while self._recording:
                    data, _ = stream.read(self._sample_rate)  # 1 second chunks
                    with self._lock:
                        self._frames.append(data.copy())
        except Exception:
            self._recording = False

    def stop_recording(self) -> str:
        if not self._recording:
            return ""
        self._recording = False
        if self._thread:
            self._thread.join(timeout=3)
            self._thread = None

        with self._lock:
            if not self._frames:
                return ""
            audio_data = np.concatenate(self._frames, axis=0)
            self._frames = []

        # Write to temp WAV file
        try:
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp_path = tmp.name
            with wave.open(tmp, "wb") as wf:
                wf.setnchannels(self._channels)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(self._sample_rate)
                wf.writeframes(audio_data.tobytes())

            # Transcribe with Whisper API
            client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            with open(tmp_path, "rb") as audio_file:
                result = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                )
            return result.text
        except Exception:
            return ""
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
