"""Capture what the speakers play (WASAPI loopback) and cut it into speech segments.

Every segment is a mono float32 numpy array at 16 kHz, ready for Whisper.
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque

import numpy as np
import pyaudiowpatch as pyaudio

TARGET_RATE = 16_000
FRAME_MS = 30
FRAME_LEN = TARGET_RATE * FRAME_MS // 1000  # 480 samples


def _to_mono_16k(data: bytes, channels: int, rate: int) -> np.ndarray:
    pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    if rate == TARGET_RATE or pcm.size == 0:
        return pcm
    if rate % TARGET_RATE == 0:
        # 48 kHz / 32 kHz: average blocks (cheap low-pass + decimate)
        factor = rate // TARGET_RATE
        usable = pcm.size - pcm.size % factor
        return pcm[:usable].reshape(-1, factor).mean(axis=1)
    n_out = int(pcm.size * TARGET_RATE / rate)
    x_old = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, pcm).astype(np.float32)


class Segmenter:
    """Energy-based voice activity detection with an adaptive noise floor."""

    def __init__(self, silence_ms: int = 500, max_segment_s: float = 8.0,
                 soft_cut_s: float = 4.0, soft_silence_ms: int = 210,
                 min_speech_ms: int = 300, preroll_ms: int = 300):
        self.silence_frames = silence_ms // FRAME_MS
        self.max_frames = int(max_segment_s * 1000 / FRAME_MS)
        # People in meetings rarely stop for long: after soft_cut_s, a short breath
        # between clauses is enough to close the line, so text keeps coming.
        self.soft_frames = int(soft_cut_s * 1000 / FRAME_MS)
        self.soft_silence_frames = soft_silence_ms // FRAME_MS
        self.min_speech_frames = min_speech_ms // FRAME_MS
        self.preroll = deque(maxlen=preroll_ms // FRAME_MS)
        self.noise_floor = 0.003
        self.frames: list[np.ndarray] = []
        self.speech_frames = 0
        self.silent_run = 0
        self.utterance = 0  # id of the line being spoken; one id per segment
        self.buffer = np.zeros(0, dtype=np.float32)

    def current(self) -> tuple[int, np.ndarray] | None:
        """The line being spoken so far, for live (partial) captions."""
        if not self.frames or self.speech_frames < self.min_speech_frames:
            return None
        return self.utterance, np.concatenate(self.frames)

    def feed(self, samples: np.ndarray) -> list[tuple[int, np.ndarray]]:
        out: list[tuple[int, np.ndarray]] = []
        self.buffer = np.concatenate([self.buffer, samples])
        while self.buffer.size >= FRAME_LEN:
            frame, self.buffer = self.buffer[:FRAME_LEN], self.buffer[FRAME_LEN:]
            seg = self._frame(frame)
            if seg is not None:
                out.append(seg)
        return out

    def _frame(self, frame: np.ndarray) -> tuple[int, np.ndarray] | None:
        rms = float(np.sqrt(np.mean(frame * frame)))
        threshold = max(0.006, self.noise_floor * 3.0)
        voiced = rms > threshold

        if not self.frames:
            if voiced:
                self.utterance += 1
                self.frames = list(self.preroll) + [frame]
                self.speech_frames, self.silent_run = 1, 0
            else:
                # Track the background level only while nobody is talking.
                self.noise_floor = 0.95 * self.noise_floor + 0.05 * rms
                self.preroll.append(frame)
            return None

        self.frames.append(frame)
        if voiced:
            self.speech_frames += 1
            self.silent_run = 0
        else:
            self.silent_run += 1

        length = len(self.frames)
        if (self.silent_run >= self.silence_frames or length >= self.max_frames
                or (length >= self.soft_frames and self.silent_run >= self.soft_silence_frames)):
            return self._flush()
        return None

    def _flush(self) -> tuple[int, np.ndarray] | None:
        frames, speech = self.frames, self.speech_frames
        self.frames, self.speech_frames, self.silent_run = [], 0, 0
        self.preroll.clear()
        if speech < self.min_speech_frames:
            return None
        return self.utterance, np.concatenate(frames)

    def force_flush(self) -> tuple[int, np.ndarray] | None:
        return self._flush() if self.frames else None


_PA_LOCK = threading.Lock()

OTHERS = "others"  # what the speakers/headphones play
ME = "me"  # the default microphone


class AudioCapture:
    """Reads one audio source and pushes finished lines to `segments`.

    Each item is (speaker, key, audio); `key` names the line ("others:12") so its
    live caption and its final text end up in the same bubble.
    source "loopback": the default speaker output (other participants).
    source "mic": the default microphone (you).
    While someone is still talking, `on_partial(speaker, key, audio)` gets the line so
    far about every `partial_every_s` seconds.
    """

    def __init__(self, segments: "queue.Queue[tuple[str, str, np.ndarray]]", source: str,
                 paused: threading.Event, on_error=None, on_partial=None,
                 partial_every_s: float = 0.7, **segmenter_kwargs):
        self.segments = segments
        self.source = source
        self.speaker = ME if source == "mic" else OTHERS
        self.segmenter = Segmenter(**segmenter_kwargs)
        self.paused = paused
        self.on_error = on_error or (lambda message: None)
        self.on_partial = on_partial
        self.partial_every_s = partial_every_s
        self._last_partial = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._raw: "queue.Queue[bytes]" = queue.Queue()
        self.device_name = ""

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _find_loopback(self, pa: pyaudio.PyAudio) -> dict:
        wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        speakers = pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if speakers.get("isLoopbackDevice"):
            return speakers
        for loopback in pa.get_loopback_device_info_generator():
            if speakers["name"] in loopback["name"]:
                return loopback
        raise RuntimeError("Không tìm thấy thiết bị loopback cho loa mặc định.")

    def _find_mic(self, pa: pyaudio.PyAudio) -> dict:
        wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        if wasapi["defaultInputDevice"] < 0:
            raise RuntimeError("Không tìm thấy micro mặc định.")
        return pa.get_device_info_by_index(wasapi["defaultInputDevice"])

    def _run(self) -> None:
        label = "micro" if self.source == "mic" else "âm thanh hệ thống"
        failing = False
        while not self._stop.is_set():
            try:
                self._capture(on_open=lambda: failing and self.on_error(None))
            except Exception as e:
                # Wireless headsets drop out and default devices change during a call:
                # keep trying instead of going silent for the rest of the meeting.
                failing = True
                self.on_error(f"Không thu được {label}: {e}. Đang thử lại…")
                self._stop.wait(3.0)

    def _key(self, utterance: int) -> str:
        return f"{self.speaker}:{utterance}"

    def _put(self, seg: tuple[int, np.ndarray]) -> None:
        utterance, audio = seg
        self.segments.put((self.speaker, self._key(utterance), audio))

    def _maybe_partial(self) -> None:
        if self.on_partial is None:
            return
        now = time.monotonic()
        if now - self._last_partial < self.partial_every_s:
            return
        current = self.segmenter.current()
        if current is not None:
            self._last_partial = now
            self.on_partial(self.speaker, self._key(current[0]), current[1])

    def _capture(self, on_open) -> None:
        # PortAudio crashes (access violation) when two threads initialise or terminate it
        # at the same time, so the loopback and mic threads take turns.
        with _PA_LOCK:
            pa = pyaudio.PyAudio()
        try:
            device = self._find_mic(pa) if self.source == "mic" else self._find_loopback(pa)
            self.device_name = device["name"]
            channels = int(device["maxInputChannels"])
            rate = int(device["defaultSampleRate"])

            def callback(in_data, frame_count, time_info, status):
                self._raw.put(in_data)
                return (in_data, pyaudio.paContinue)

            with _PA_LOCK:
                stream = pa.open(format=pyaudio.paInt16, channels=channels, rate=rate,
                                 frames_per_buffer=rate // 20, input=True,
                                 input_device_index=device["index"], stream_callback=callback)
            on_open()
            try:
                while not self._stop.is_set():
                    try:
                        data = self._raw.get(timeout=0.25)
                    except queue.Empty:
                        if not stream.is_active():
                            raise RuntimeError(f"thiết bị '{self.device_name}' đã ngắt")
                        # Loopback delivers nothing while the speakers are silent:
                        # close the current sentence instead of waiting forever.
                        seg = self.segmenter.force_flush()
                        if seg is not None:
                            self._put(seg)
                        continue
                    if self.paused.is_set():
                        continue
                    for seg in self.segmenter.feed(_to_mono_16k(data, channels, rate)):
                        self._put(seg)
                    self._maybe_partial()
            finally:
                with _PA_LOCK:
                    try:
                        stream.stop_stream()
                    finally:
                        stream.close()
        finally:
            with _PA_LOCK:
                pa.terminate()
