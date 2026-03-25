"""
Audio transcription engine with two modes:

1. Legacy mode: Record full session → transcribe on stop (for classroom mode)
2. Chunked mode: Real-time 8-second windows with 2s overlap (for meeting mode)

Uses OpenAI Whisper API (whisper-1) via OPENAI_API_KEY.
Uses sounddevice for macOS arm64 compatibility.
"""

import io
import os
import queue
import tempfile
import threading
import time
import wave
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
import openai


class Utterance:
    """A single transcribed utterance with speaker attribution."""
    __slots__ = ('id', 'session_id', 'speaker_name', 'speaker_id',
                 'text', 'started_at', 'ended_at')

    def __init__(self, text: str, started_at: float, ended_at: float,
                 speaker_name: str = "Unknown", speaker_id: Optional[int] = None,
                 session_id: Optional[int] = None, id: Optional[int] = None):
        self.id = id
        self.session_id = session_id
        self.speaker_name = speaker_name
        self.speaker_id = speaker_id
        self.text = text
        self.started_at = started_at
        self.ended_at = ended_at

    def to_dict(self):
        return {
            "id": self.id,
            "session_id": self.session_id,
            "speaker_name": self.speaker_name,
            "speaker_id": self.speaker_id,
            "text": self.text,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
        }


class TranscriptionEngine:
    def __init__(self):
        self._recording = False
        self._thread: Optional[threading.Thread] = None
        self._frames: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._sample_rate = 16000
        self._channels = 1

        # ── Chunked mode state ──────────────────────────────────────
        self._chunked_mode = False
        self._chunk_thread: Optional[threading.Thread] = None
        self._transcribe_thread: Optional[threading.Thread] = None
        self._chunk_queue: queue.Queue = queue.Queue()
        self._utterances: list[Utterance] = []
        self._utterance_lock = threading.Lock()

        # Callback: called with (utterance: Utterance) when a new chunk is transcribed
        self._on_utterance: Optional[Callable] = None

        # Speaker getter: called to get current speaker info
        self._get_speaker: Optional[Callable] = None

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_chunked(self) -> bool:
        return self._chunked_mode

    # ═══════════════════════════════════════════════════════════════════
    #  LEGACY MODE (full recording → transcribe on stop)
    # ═══════════════════════════════════════════════════════════════════

    def start_recording(self):
        """Start legacy full-session recording."""
        if self._recording:
            return
        self._frames = []
        self._recording = True
        self._chunked_mode = False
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
        """Stop legacy recording and transcribe the full audio."""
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

        return self._transcribe_audio(audio_data)

    # ═══════════════════════════════════════════════════════════════════
    #  CHUNKED MODE (real-time 8s windows, 2s overlap)
    # ═══════════════════════════════════════════════════════════════════

    def start_chunked(
        self,
        on_utterance: Optional[Callable] = None,
        get_speaker: Optional[Callable] = None,
    ):
        """
        Start chunked real-time transcription.
        on_utterance: callback(Utterance) when a chunk is transcribed
        get_speaker: callable() -> dict with 'person_id' and 'name', or None
        """
        if self._recording:
            return
        self._recording = True
        self._chunked_mode = True
        self._on_utterance = on_utterance
        self._get_speaker = get_speaker
        self._utterances = []
        self._chunk_queue = queue.Queue()

        # Recording thread: captures audio, packages chunks
        self._chunk_thread = threading.Thread(
            target=self._chunked_record_worker, daemon=True
        )
        self._chunk_thread.start()

        # Transcription thread: processes chunks from queue
        self._transcribe_thread = threading.Thread(
            target=self._chunked_transcribe_worker, daemon=True
        )
        self._transcribe_thread.start()

    def _chunked_record_worker(self):
        """Record audio and produce overlapping 8-second chunks."""
        CHUNK_SECONDS = 8
        OVERLAP_SECONDS = 2
        chunk_samples = self._sample_rate * CHUNK_SECONDS
        overlap_samples = self._sample_rate * OVERLAP_SECONDS
        step_samples = chunk_samples - overlap_samples  # 6 seconds

        ring_buffer = np.zeros((chunk_samples, 1), dtype="int16")
        write_pos = 0
        samples_since_last_chunk = 0
        recording_start = time.time()

        try:
            with sd.InputStream(
                samplerate=self._sample_rate,
                channels=self._channels,
                dtype="int16",
            ) as stream:
                while self._recording:
                    # Read 0.5 seconds at a time
                    read_size = self._sample_rate // 2
                    data, _ = stream.read(read_size)
                    data = data.copy()

                    # Write into ring buffer
                    n = len(data)
                    end = write_pos + n
                    if end <= chunk_samples:
                        ring_buffer[write_pos:end] = data
                    else:
                        # Wrap around
                        first = chunk_samples - write_pos
                        ring_buffer[write_pos:] = data[:first]
                        ring_buffer[:n - first] = data[first:]
                    write_pos = end % chunk_samples
                    samples_since_last_chunk += n

                    # Every step_samples (6s), produce a chunk
                    if samples_since_last_chunk >= step_samples:
                        samples_since_last_chunk = 0
                        # Extract the full chunk (8 seconds ending now)
                        chunk_end = write_pos
                        chunk_start = (write_pos - chunk_samples) % chunk_samples

                        if chunk_start < chunk_end:
                            chunk_data = ring_buffer[chunk_start:chunk_end].copy()
                        else:
                            chunk_data = np.concatenate([
                                ring_buffer[chunk_start:],
                                ring_buffer[:chunk_end]
                            ]).copy()

                        chunk_time = time.time()
                        self._chunk_queue.put((chunk_data, chunk_time))

        except Exception as e:
            print(f"[TranscriptionEngine] Recording error: {e}")
            self._recording = False

    def _chunked_transcribe_worker(self):
        """Process audio chunks from queue and transcribe them."""
        while self._recording or not self._chunk_queue.empty():
            try:
                chunk_data, chunk_time = self._chunk_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            # Check for silence (skip if RMS is very low)
            rms = np.sqrt(np.mean(chunk_data.astype(float) ** 2))
            if rms < 100:
                continue  # Silence, skip transcription

            # Transcribe
            text = self._transcribe_audio(chunk_data)
            if not text or len(text.strip()) < 2:
                continue

            # Get speaker info
            speaker_name = "Unknown"
            speaker_id = None
            if self._get_speaker:
                try:
                    speaker = self._get_speaker()
                    if speaker:
                        speaker_name = speaker.get("name", "Unknown")
                        speaker_id = speaker.get("person_id")
                except Exception:
                    pass

            # Create utterance
            utterance = Utterance(
                text=text.strip(),
                started_at=chunk_time - 8.0,
                ended_at=chunk_time,
                speaker_name=speaker_name,
                speaker_id=speaker_id,
            )

            with self._utterance_lock:
                self._utterances.append(utterance)

            # Callback
            if self._on_utterance:
                try:
                    self._on_utterance(utterance)
                except Exception as e:
                    print(f"[TranscriptionEngine] Utterance callback error: {e}")

    def stop_chunked(self) -> list[Utterance]:
        """Stop chunked transcription. Returns all utterances."""
        self._recording = False
        if self._chunk_thread:
            self._chunk_thread.join(timeout=5)
            self._chunk_thread = None
        if self._transcribe_thread:
            self._transcribe_thread.join(timeout=10)
            self._transcribe_thread = None

        with self._utterance_lock:
            utterances = list(self._utterances)
        return utterances

    def get_recent_utterances(self, n: int = 10) -> list[dict]:
        """Get the last N utterances as dicts."""
        with self._utterance_lock:
            return [u.to_dict() for u in self._utterances[-n:]]

    def get_all_utterances(self) -> list[dict]:
        """Get all utterances as dicts."""
        with self._utterance_lock:
            return [u.to_dict() for u in self._utterances]

    def get_full_transcript(self) -> str:
        """Get the full transcript as a formatted string."""
        with self._utterance_lock:
            lines = []
            for u in self._utterances:
                t = time.strftime("%H:%M:%S", time.localtime(u.started_at))
                lines.append(f"[{t}] {u.speaker_name}: {u.text}")
            return "\n".join(lines)

    # ═══════════════════════════════════════════════════════════════════
    #  SHARED: Whisper API transcription
    # ═══════════════════════════════════════════════════════════════════

    def _transcribe_audio(self, audio_data: np.ndarray) -> str:
        """Transcribe audio numpy array via OpenAI Whisper API."""
        try:
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp_path = tmp.name
            with wave.open(tmp, "wb") as wf:
                wf.setnchannels(self._channels)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(self._sample_rate)
                wf.writeframes(audio_data.tobytes())

            client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            with open(tmp_path, "rb") as audio_file:
                result = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                )
            return result.text
        except Exception as e:
            print(f"[TranscriptionEngine] Whisper API error: {e}")
            return ""
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
