"""G1 hardware helpers — DDS init, mic/speaker control, ALSA mic receiver."""

import asyncio
import json
import logging
import subprocess
import sys
import threading
import time

import numpy as np
from scipy.signal import resample as scipy_resample

from core.config import (
    SDK_PATH, DDS_INTERFACE,
    G1_SAMPLE_RATE, OUTPUT_RATE,
    SPEAKER_CHUNK_BYTES, SPEAKER_CHUNK_SECS, SPEAKER_VOLUME, SPEAKER_GAIN,
    API_SET_MODE,
)

# Ensure the Unitree SDK is importable
if SDK_PATH not in sys.path:
    sys.path.insert(0, SDK_PATH)

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.rpc.client import Client
from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient

logger = logging.getLogger("g1.hardware")


# ─── DDS / voice client ─────────────────────────────────────────────────────

def init_dds(interface=None):
    """Initialize DDS transport (once per process)."""
    iface = interface or DDS_INTERFACE
    logger.info("Initializing DDS on %s...", iface)
    ChannelFactoryInitialize(0, iface)
    time.sleep(0.5)
    logger.info("DDS initialized")


def init_voice_client():
    # type: () -> Client
    """Create the voice RPC client for mic mode control."""
    voice = Client("voice", False)
    voice.SetTimeout(5.0)
    voice._SetApiVerson("1.0.0.0")
    for api_id in range(1001, 1020):
        voice._RegistApi(api_id, 0)
    return voice


def set_mic_mode(voice, mode):
    # type: (Client, int) -> int
    """Set voice mode. 1=mic active, 2=off. Returns API code (0=success)."""
    code, _ = voice._Call(API_SET_MODE, json.dumps({"mode": mode}))
    return code


def init_speaker():
    # type: () -> AudioClient
    """Create and initialize the AudioClient for speaker playback."""
    client = AudioClient()
    client.SetTimeout(10.0)
    client.Init()
    ret = client.SetVolume(SPEAKER_VOLUME)
    if ret == 0:
        logger.info("Speaker volume set to %d%%", SPEAKER_VOLUME)
    else:
        logger.warning("Could not set speaker volume (code %d)", ret)
    return client


# ─── G1 speaker playback ────────────────────────────────────────────────────

class G1SpeakerPlayer:
    """Plays float32 audio through the G1 head speaker with wall-clock pacing."""

    def __init__(self, audio_client, app_name="g1voice"):
        # type: (AudioClient, str) -> None
        self._client = audio_client
        self._app_name = app_name
        self._stream_id = str(int(time.time() * 1000))
        self._next_send = time.monotonic()

    def play(self, audio, source_rate=OUTPUT_RATE):
        # type: (np.ndarray, int) -> None
        """Convert float32 audio to PCM16 at G1_SAMPLE_RATE and play."""
        if source_rate != G1_SAMPLE_RATE:
            num_samples = int(len(audio) * G1_SAMPLE_RATE / source_rate)
            audio = scipy_resample(audio, num_samples).astype(np.float32)

        # tanh clamps amplitude while SPEAKER_GAIN amplifies the signal.
        limited = np.tanh(audio * SPEAKER_GAIN)
        pcm = (limited * 32767).astype(np.int16).tobytes()

        now = time.monotonic()
        if self._next_send < now - 0.5:
            self._next_send = now

        offset = 0
        while offset < len(pcm):
            end = min(offset + SPEAKER_CHUNK_BYTES, len(pcm))
            chunk = pcm[offset:end]

            now = time.monotonic()
            if self._next_send > now:
                time.sleep(self._next_send - now)
            self._next_send = max(time.monotonic(), self._next_send + SPEAKER_CHUNK_SECS)

            try:
                self._client.PlayStream(self._app_name, self._stream_id, chunk)
            except Exception as e:
                logger.debug("Speaker error: %s", e)

            offset = end

    def stop(self):
        """Stop any active playback."""
        try:
            self._client.PlayStop(self._app_name)
        except Exception:
            pass


# ─── Half-duplex speaker gate ───────────────────────────────────────────────

class SpeakerGate:
    """Shared flag tracking whether the speaker is (recently) playing audio."""

    def __init__(self, tail_seconds=0.25):
        self._tail = float(tail_seconds)
        self._last_active = 0.0
        self._lock = threading.Lock()

    def mark_active(self):
        with self._lock:
            self._last_active = time.monotonic()

    def is_muted(self):
        with self._lock:
            return time.monotonic() < self._last_active + self._tail


# ─── ALSA mic receiver (USB lavalier via arecord) ───────────────────────────

def mic_alsa_thread(mic_queue, loop, shutdown_event, device, rate=G1_SAMPLE_RATE):
    # type: (asyncio.Queue, asyncio.AbstractEventLoop, threading.Event, str, int) -> None
    """Capture mic via `arecord` and push PCM16 chunks into the async queue."""
    logger.info("Mic ALSA thread starting (device=%s, rate=%d)", device, rate)
    chunk_bytes = int(rate * 0.05) * 2  # 50 ms, 16-bit mono
    proc = None
    try:
        proc = subprocess.Popen(
            ["arecord", "-D", device, "-f", "S16_LE", "-r", str(rate),
             "-c", "1", "-t", "raw", "-q"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        logger.info("arecord started (pid=%d)", proc.pid)

        while not shutdown_event.is_set():
            data = proc.stdout.read(chunk_bytes)
            if not data:
                err = (proc.stderr.read() or b"").decode("utf-8", "replace")
                logger.error("arecord ended unexpectedly: %s", err.strip())
                break

            def _safe_put(d):
                try:
                    mic_queue.put_nowait(d)
                except asyncio.QueueFull:
                    pass

            loop.call_soon_threadsafe(_safe_put, data)
    except FileNotFoundError:
        logger.error("`arecord` not found — install alsa-utils "
                      "(sudo apt install alsa-utils)")
    except Exception as e:
        logger.error("Mic ALSA thread error: %s", e, exc_info=True)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        logger.info("Mic ALSA thread stopped")
