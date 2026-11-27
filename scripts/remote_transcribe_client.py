#!/usr/bin/env python3
"""
Remote microphone client — run on Windows, send mic audio to Linux server.

Uses energy-based VAD to detect when the speaker finishes a phrase,
then sends the complete utterance for transcription.

Usage (Windows):
  pip install numpy sounddevice
  python remote_transcribe_client.py --host 192.168.1.100 --port 8765

  python remote_transcribe_client.py --host 192.168.31.92 --port 8765 --json
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time
from collections import deque
from queue import Empty, Full, Queue

import numpy as np

# 不需要项目内部 import，单独拷贝到 Windows 直接运行即可


class RemoteTranscribeClient:
    """TCP client that sends float32 audio chunks to a remote transcription server."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8765,
        connect_timeout: float | None = 10,
        read_timeout: float | None = 120.0,
        read_poll_seconds: float = 0.5,
    ):
        self._host = host
        self._port = port
        self._sock: socket.socket | None = None
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._read_poll_seconds = read_poll_seconds

    def connect(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.settimeout(self._connect_timeout)
        self._sock.connect((self._host, self._port))
        self._sock.settimeout(self._socket_read_timeout())

    def close(self) -> None:
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def send_audio(self, audio: np.ndarray) -> str:
        """Send float32 audio array, receive transcription text."""
        if self._sock is None:
            raise RuntimeError("Not connected. Call connect() first.")
        return self._send_audio(audio)

    def send_audio_details(self, audio: np.ndarray) -> dict:
        """Send float32 audio array, receive full JSON response details."""
        if self._sock is None:
            raise RuntimeError("Not connected. Call connect() first.")
        return self._send_audio_details(audio)

    def _send_audio(self, audio: np.ndarray) -> str:
        """Internal: send audio over socket, parse response."""
        return self._send_audio_details(audio).get("text", "")

    def _send_audio_details(self, audio: np.ndarray) -> dict:
        """Internal: send audio over socket, parse complete JSON response."""
        arr = np.asarray(audio, dtype=np.float32).ravel()
        payload = arr.tobytes()
        header = struct.pack(">I", len(payload))
        try:
            self._sock.sendall(header + payload)
        except OSError as e:
            raise RuntimeError(f"Connection lost: {e}")

        deadline = (
            None
            if self._read_timeout is None
            else time.monotonic() + max(float(self._read_timeout), 0.0)
        )
        buf = b""
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Timed out waiting for server response after {self._read_timeout:g}s"
                )
            try:
                chunk = self._sock.recv(4096)
            except socket.timeout:
                continue
            if not chunk:
                break
            buf += chunk
            if b"\n" in buf:
                break
            try:
                json.loads(buf.decode().strip())
                break
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
        if not buf:
            raise RuntimeError("Server returned empty response")
        response = json.loads(buf.decode().strip())
        if "error" in response:
            raise RuntimeError(f"Server error: {response['error']}")
        if "text" not in response:
            response["text"] = response.get("final_text", "")
        return response

    def _socket_read_timeout(self) -> float | None:
        if self._read_poll_seconds <= 0:
            raise ValueError("read_poll_seconds must be positive")
        if self._read_timeout is None:
            return self._read_poll_seconds
        return min(self._read_poll_seconds, max(float(self._read_timeout), 0.001))


# ── VAD-based continuous recording ─────────────────────────────

def _rms(audio: np.ndarray) -> float:
    """Root-mean-square energy of audio chunk."""
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))


def drop_queued_audio_blocks(audio_queue: Queue[np.ndarray]) -> int:
    """Drop audio captured while the client was waiting for the server."""
    dropped = 0
    while True:
        try:
            audio_queue.get_nowait()
        except Empty:
            return dropped
        dropped += 1


class VadUtteranceSegmenter:
    """Stateful energy VAD that emits bounded utterance arrays.

    It keeps only a short pre-speech ring buffer while idle. This avoids sending
    minutes of silence when a muted USB microphone is turned on later.
    """

    def __init__(
        self,
        samplerate: int = 16000,
        block_size: int = 1024,
        energy_threshold: float = 0.005,
        silence_seconds: float | None = 1.2,
        min_utterance_seconds: float = 0.3,
        max_utterance_seconds: float = 30.0,
        pre_speech_seconds: float = 0.25,
    ):
        self.samplerate = samplerate
        self.block_size = block_size
        self.energy_threshold = energy_threshold
        self.silence_samples = (
            None if silence_seconds is None else int(silence_seconds * samplerate)
        )
        self.min_samples = int(min_utterance_seconds * samplerate)
        self.max_samples = int(max_utterance_seconds * samplerate)
        self.pre_speech_samples = int(pre_speech_seconds * samplerate)
        self.status = "listening"
        self._pre_speech: deque[float] = deque(maxlen=max(self.pre_speech_samples, 0))
        self._buffer: list[float] = []
        self._silent_samples = 0
        self._is_speaking = False

    @property
    def buffered_seconds(self) -> float:
        if self._is_speaking:
            return len(self._buffer) / self.samplerate
        return len(self._pre_speech) / self.samplerate

    def process_block(self, block: np.ndarray) -> np.ndarray | None:
        samples = np.asarray(block, dtype=np.float32).ravel()
        if samples.size == 0:
            return None

        energy = _rms(samples)
        speaking_now = energy > self.energy_threshold

        if not self._is_speaking:
            self._pre_speech.extend(samples.tolist())
            if not speaking_now:
                self.status = "listening"
                return None
            self._is_speaking = True
            self.status = "speaking"
            self._buffer = list(self._pre_speech)
            self._pre_speech.clear()
            self._silent_samples = 0
            return None

        self._buffer.extend(samples.tolist())
        if speaking_now:
            self._silent_samples = 0
        else:
            self._silent_samples += samples.size

        timeout = (
            self.silence_samples is not None
            and self._silent_samples >= self.silence_samples
        )
        too_long = len(self._buffer) >= self.max_samples
        if not (timeout or too_long):
            return None

        audio = np.asarray(self._buffer, dtype=np.float32)
        self._buffer.clear()
        self._pre_speech.clear()
        self._silent_samples = 0
        self._is_speaking = False
        self.status = "listening"
        if len(audio) < self.min_samples:
            return None
        return audio


    def finalize(self) -> np.ndarray | None:
        """Finish the current utterance on an explicit PTT stop request.

        If speech has not started, return ``None``. If speech is in progress,
        return the buffered audio immediately instead of waiting for the
        normal trailing-silence threshold.
        """
        if not self._is_speaking:
            return None
        audio = np.asarray(self._buffer, dtype=np.float32)
        self._buffer.clear()
        self._pre_speech.clear()
        self._silent_samples = 0
        self._is_speaking = False
        self.status = "listening"
        if len(audio) < self.min_samples:
            return None
        return audio

def run_vad_loop(
    client: RemoteTranscribeClient,
    samplerate: int = 16000,
    energy_threshold: float = 0.005,
    silence_seconds: float = 1.2,
    min_utterance_seconds: float = 0.3,
    max_utterance_seconds: float = 30.0,
    pre_speech_seconds: float = 0.25,
    input_device: int | str | None = None,
    output_json: bool = False,
) -> None:
    """
    连续录音 → VAD 检测说话 → 等你说完（静音 N 秒）→ 一次发送整句。

    energy_threshold: RMS 高于此值视为"在说话"
    silence_seconds: 连续静音多久认为一句话结束
    min_utterance_seconds: 太短的段丢弃（噪音误检）
    max_utterance_seconds: 最长录音后强制转录（避免无限缓冲）
    """
    import sounddevice as sd

    block_size = 1024  # 64ms @ 16kHz
    audio_queue: Queue[np.ndarray] = Queue(maxsize=100)
    segmenter = VadUtteranceSegmenter(
        samplerate=samplerate,
        block_size=block_size,
        energy_threshold=energy_threshold,
        silence_seconds=silence_seconds,
        min_utterance_seconds=min_utterance_seconds,
        max_utterance_seconds=max_utterance_seconds,
        pre_speech_seconds=pre_speech_seconds,
    )

    print(f"VAD ready. energy_threshold={energy_threshold}, silence={silence_seconds}s")
    if input_device is not None:
        print(f"Using input device: {input_device}")
    print("Start speaking... (Ctrl+C to stop)")

    def _transcribe(audio: np.ndarray) -> str:
        segmenter.status = "transcribing"
        if output_json:
            details = client.send_audio_details(audio)
            text = json.dumps(details, ensure_ascii=False)
        else:
            text = client.send_audio(audio)
        segmenter.status = "listening"
        return text

    def callback(indata, _frames, _time_info, _status):
        if _status:
            print(f"\n[audio status] {_status}", file=sys.stderr, flush=True)
        block = np.asarray(indata[:, 0], dtype=np.float32).copy()
        try:
            audio_queue.put_nowait(block)
        except Full:
            try:
                audio_queue.get_nowait()
            except Empty:
                pass
            audio_queue.put_nowait(block)

    try:
        with sd.InputStream(
            samplerate=samplerate,
            channels=1,
            dtype="float32",
            blocksize=block_size,
            device=input_device,
            callback=callback,
        ):
            while True:
                try:
                    block = audio_queue.get(timeout=0.05)
                except Empty:
                    continue

                audio = segmenter.process_block(block)
                if audio is not None:
                    text = _transcribe(audio)
                    drop_queued_audio_blocks(audio_queue)
                    if text:
                        print(f"\r{text}", flush=True)

                # 每秒打印状态
                if int(time.time() * 2) % 20 == 0:
                    buffered_seconds = segmenter.buffered_seconds
                    bar_len = min(int(buffered_seconds), 30)
                    bar = "#" * bar_len + "-" * (30 - bar_len)
                    print(
                        f"\r[{bar}] {segmenter.status}  {buffered_seconds:.1f}s",
                        end="",
                        flush=True,
                    )

    except KeyboardInterrupt:
        print("\nStopped.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remote microphone client — VAD-based streaming to transcription server."
    )
    parser.add_argument("--host", default="localhost", help="Server hostname/IP")
    parser.add_argument("--port", type=int, default=8765, help="Server port")
    parser.add_argument("--silence-seconds", type=float, default=1.2,
                        help="Seconds of silence before ending a phrase")
    parser.add_argument("--energy-threshold", type=float, default=0.005,
                        help="RMS energy threshold for speech detection (lower = more sensitive)")
    parser.add_argument("--max-utterance-seconds", type=float, default=30.0,
                        help="Maximum utterance length before forced transcription")
    parser.add_argument("--pre-speech-seconds", type=float, default=0.25,
                        help="Short audio retained before speech starts; prevents sending long idle silence")
    parser.add_argument("--input-device", default=None,
                        help="sounddevice input device index or name, e.g. 2 or 'USB Microphone'")
    parser.add_argument("--list-devices", action="store_true",
                        help="List available sounddevice input devices and exit")
    parser.add_argument("--read-timeout", type=float, default=120.0,
                        help="Maximum seconds to wait for each server response; 0 disables the total timeout")
    parser.add_argument("--json", action="store_true",
                        help="Print full server JSON response instead of only text")
    return parser.parse_args()


def list_input_devices() -> None:
    import sounddevice as sd

    devices = sd.query_devices()
    print("Available input devices:")
    for index, device in enumerate(devices):
        max_input_channels = int(device.get("max_input_channels", 0))
        if max_input_channels <= 0:
            continue
        print(f"{index}: {device.get('name')} (inputs={max_input_channels})")


def _parse_input_device(value: str | None) -> int | str | None:
    if value is None or value == "":
        return None
    stripped = value.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def main() -> None:
    args = parse_args()
    if args.list_devices:
        list_input_devices()
        return

    print(f"Connecting to {args.host}:{args.port}...")
    read_timeout = None if args.read_timeout == 0 else args.read_timeout
    client = RemoteTranscribeClient(
        host=args.host,
        port=args.port,
        read_timeout=read_timeout,
    )
    try:
        client.connect()
    except OSError as e:
        print(f"Failed to connect: {e}")
        print("Make sure the server is running on the Linux machine.")
        sys.exit(1)
    print("Connected.")

    try:
        run_vad_loop(
            client,
            samplerate=16000,
            energy_threshold=args.energy_threshold,
            silence_seconds=args.silence_seconds,
            max_utterance_seconds=args.max_utterance_seconds,
            pre_speech_seconds=args.pre_speech_seconds,
            input_device=_parse_input_device(args.input_device),
            output_json=args.json,
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
