"""Tests for remote microphone transcription (Linux server + Windows client)."""

import io
import json
import argparse
import struct
import sys
import socket
import types
from queue import Queue
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# ── Test 1: audio chunk serialization round-trip ──────────────────────


def test_encode_decode_audio_chunk_roundtrip():
    """float32 array → raw bytes → float32 array, no data loss."""
    original = np.random.randn(8000).astype(np.float32)  # 0.5s @ 16kHz
    packed = original.tobytes()
    restored = np.frombuffer(packed, dtype=np.float32)
    assert len(restored) == len(original)
    assert np.allclose(original, restored, atol=1e-7)


# ── Test 2: server message format ────────────────────────────────────


def test_server_response_format():
    """Server must return JSON with 'text' field and optional 'error'."""
    # success format
    ok_msg = json.dumps({"text": "你好世界"})
    parsed = json.loads(ok_msg)
    assert "text" in parsed
    assert isinstance(parsed["text"], str)

    # error format
    err_msg = json.dumps({"error": "no audio received"})
    parsed_err = json.loads(err_msg)
    assert "error" in parsed_err


# ── Test 3: transcriber accepts raw bytes and returns text ───────────


def test_transcriber_accepts_raw_bytes():
    """Server-side transcriber should accept raw float32 bytes."""
    from scripts.transcribe_lora import LoraWhisperTranscriber

    fake_model = MagicMock()
    fake_processor = MagicMock()
    # simulate generate returning token ids
    fake_model.generate.return_value = [[50258, 100, 200, 50257]]
    fake_processor.tokenizer.batch_decode.return_value = ["测试转录"]

    # simulate feature_extractor
    fake_features = MagicMock()
    fake_features.input_features = MagicMock()
    fake_features.input_features.to.return_value = MagicMock()
    fake_processor.feature_extractor.return_value = fake_features

    transcriber = LoraWhisperTranscriber(
        model=fake_model,
        processor=fake_processor,
        device="cpu",
        language="Chinese",
        task="transcribe",
    )

    # simulate receiving raw float32 bytes from client
    audio = np.random.randn(16000).astype(np.float32)  # 1s audio
    raw_bytes = audio.tobytes()

    # decode bytes and transcribe
    arr = np.frombuffer(raw_bytes, dtype=np.float32)
    text = transcriber.transcribe_array(arr)

    assert isinstance(text, str)
    assert len(text) > 0


# ── Test 4: server message header + payload protocol ─────────────────


def test_server_message_protocol():
    """Each message: 4-byte big-endian length prefix + float32 audio bytes."""
    audio = np.random.randn(8000).astype(np.float32)
    payload = audio.tobytes()
    header = struct.pack(">I", len(payload))
    message = header + payload

    # decode
    decoded_len = struct.unpack(">I", message[:4])[0]
    assert decoded_len == len(payload)
    decoded_audio = np.frombuffer(message[4:], dtype=np.float32)
    assert len(decoded_audio) == len(audio)
    assert np.allclose(audio, decoded_audio, atol=1e-7)


# ── Test 5: client sends audio and receives transcription ─────────────


# ── Test 6: full server round-trip (start server, send audio, get text) ──


def test_server_round_trip(tmp_path):
    """Start server in thread, connect client, send audio, receive transcription."""
    import threading
    import socket
    from scripts.remote_transcribe_server import run_server
    from scripts.remote_transcribe_client import RemoteTranscribeClient
    from scripts.transcribe_lora import LoraWhisperTranscriber
    from unittest.mock import MagicMock

    # Create fake transcriber that returns a predictable text
    fake_model = MagicMock()
    fake_model.generate.return_value = [[50258, 100, 200, 50257]]
    fake_processor = MagicMock()
    fake_processor.feature_extractor.return_value.input_features = MagicMock()
    fake_processor.feature_extractor.return_value.input_features.to.return_value = MagicMock()
    fake_processor.tokenizer.batch_decode.return_value = ["远程转录测试"]
    fake_processor.get_decoder_prompt_ids.return_value = []

    transcriber = LoraWhisperTranscriber(
        model=fake_model, processor=fake_processor,
        device="cpu", language="Chinese", task="transcribe",
    )

    # Start server in background thread
    server_thread = threading.Thread(
        target=run_server,
        args=(transcriber, "127.0.0.1", 18765),
        daemon=True,
    )
    server_thread.start()
    import time; time.sleep(0.3)

    try:
        client = RemoteTranscribeClient(host="127.0.0.1", port=18765)
        client.connect()
        audio = np.random.randn(16000).astype(np.float32)
        result = client.send_audio(audio)
        assert result == "远程转录测试"
    finally:
        client.close()


def test_remote_server_loads_sensevoice_backend_from_cli_args():
    from scripts.remote_transcribe_server import load_remote_transcriber
    from industrial_asr.asr_backend.sensevoice_backend import SenseVoiceBackend

    class Args:
        backend = "sensevoice"
        model = "outputs/models/funasr/sensevoice-industrial-finetune"
        checkpoint = "model.pt.best"
        device = "cuda:0"
        language = None
        no_itn = False
        batch_size = 1
        ncpu = 2
        base_model = "unused"
        adapter = "unused"
        task = "transcribe"

    transcriber = load_remote_transcriber(Args())

    assert isinstance(transcriber, SenseVoiceBackend)
    assert transcriber._model_id == "outputs/models/funasr/sensevoice-industrial-finetune"
    assert transcriber._checkpoint == "model.pt.best"
    assert transcriber._device == "cuda:0"
    assert transcriber._language == "auto"


def test_remote_server_cli_rejects_parameter_alias(monkeypatch):
    from scripts.remote_transcribe_server import parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        ["remote_transcribe_server.py", "--backend", "parameter"],
    )

    with pytest.raises(SystemExit):
        parse_args()


def test_remote_server_default_whisper_adapter_uses_funasr_lora(monkeypatch):
    from scripts.remote_transcribe_server import parse_args

    monkeypatch.setattr(sys, "argv", ["remote_transcribe_server.py"])

    args = parse_args()

    assert args.base_model == "models/openai/whisper-medium"
    assert args.adapter == "outputs/models/whisper-medium-funasr-lora"


def test_remote_server_transcribes_generic_array_backend():
    from scripts.remote_transcribe_server import transcribe_audio_array
    from industrial_asr.asr_backend.base import ASRResult

    class ArrayBackend:
        def transcribe_array(self, audio):
            assert audio.dtype == np.float32
            return ASRResult(text="范围。", has_punctuation=True, backend_name="sensevoice")

    text = transcribe_audio_array(ArrayBackend(), np.zeros(16000, dtype=np.float32))

    assert text == "范围。"


def test_remote_server_dict_backend_uses_prediction_when_text_is_empty():
    from scripts.remote_transcribe_server import transcribe_audio_array_with_details

    class DictBackend:
        def transcribe_array(self, audio):
            return {"text": "", "prediction": "范围。"}

    details = transcribe_audio_array_with_details(
        DictBackend(),
        np.zeros(16000, dtype=np.float32),
    )

    assert details["text"] == "范围。"
    assert details["prediction"] == "范围。"


def test_remote_server_pipeline_response_includes_stage_details(tmp_path):
    from scripts.remote_transcribe_server import (
        PipelineAudioTranscriber,
        transcribe_audio_array_with_details,
    )
    from industrial_asr.pipeline.four_stage import PipelineResult

    class FakePipeline:
        def run(self, audio_path):
            assert Path(audio_path).exists()
            return PipelineResult(
                audio_path=str(audio_path),
                asr_text="范位",
                asr_backend="stub",
                punc_text="范位。",
                rule_text="范围。",
                final_text="范围。",
                triggered_rules=[{"pattern": "typo:范位->范围"}],
                degradation_chain=[],
            )

    transcriber = PipelineAudioTranscriber(FakePipeline(), temp_dir=tmp_path)

    details = transcribe_audio_array_with_details(
        transcriber,
        np.zeros(16000, dtype=np.float32),
    )

    assert details["text"] == "范围。"
    assert details["asr_text"] == "范位"
    assert details["punc_text"] == "范位。"
    assert details["rule_text"] == "范围。"
    assert details["final_text"] == "范围。"
    assert details["triggered_rules"] == [{"pattern": "typo:范位->范围"}]


def test_remote_server_pipeline_config_keeps_yaml_backend_when_backend_not_explicit(tmp_path):
    import scripts.remote_transcribe_server as mod

    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        "asr_backend: sensevoice\n"
        "sensevoice:\n"
        "  model: configured-sensevoice\n"
        "  device: cpu\n",
        encoding="utf-8",
    )

    captured = {}

    def fake_build_pipeline(config):
        captured.update(config)
        return MagicMock()

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(mod, "build_pipeline", fake_build_pipeline)
    try:
        mod.load_remote_transcriber(
            argparse.Namespace(
                pipeline_config=str(config_path),
                backend=None,
                model=None,
                checkpoint=None,
                base_model=None,
                adapter=None,
                device="cuda",
                language=None,
                task="transcribe",
                no_itn=False,
                batch_size=1,
                ncpu=2,
                temp_dir=str(tmp_path),
            )
        )
    finally:
        monkeypatch.undo()

    assert captured["asr_backend"] == "sensevoice"
    assert captured["sensevoice"]["model"] == "configured-sensevoice"
    assert captured["sensevoice"]["device"] == "cuda"


def test_remote_server_pipeline_config_applies_whisper_lora_overrides(tmp_path):
    import scripts.remote_transcribe_server as mod

    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        "asr_backend: sensevoice\n"
        "whisper:\n"
        "  model_path: old-whisper\n"
        "  device: cpu\n"
        "sensevoice:\n"
        "  model: configured-sensevoice\n",
        encoding="utf-8",
    )

    captured = {}

    def fake_build_pipeline(config):
        captured.update(config)
        return MagicMock()

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(mod, "build_pipeline", fake_build_pipeline)
    try:
        mod.load_remote_transcriber(
            argparse.Namespace(
                pipeline_config=str(config_path),
                backend="whisper",
                model=None,
                checkpoint=None,
                base_model="models/openai/whisper-medium",
                adapter="outputs/models/whisper-medium-funasr-lora",
                device="cuda:0",
                language="Chinese",
                task="transcribe",
                no_itn=False,
                batch_size=1,
                ncpu=2,
                temp_dir=str(tmp_path),
            )
        )
    finally:
        monkeypatch.undo()

    assert captured["asr_backend"] == "whisper"
    assert captured["whisper"]["model_path"] == "models/openai/whisper-medium"
    assert captured["whisper"]["adapter_path"] == "outputs/models/whisper-medium-funasr-lora"
    assert captured["whisper"]["device"] == "cuda:0"


def test_pipeline_audio_transcriber_creates_missing_temp_dir(tmp_path):
    from scripts.remote_transcribe_server import PipelineAudioTranscriber
    from industrial_asr.pipeline.four_stage import PipelineResult

    class FakePipeline:
        def run(self, audio_path):
            return PipelineResult(
                audio_path=audio_path,
                asr_text="范围",
                asr_backend="stub",
                final_text="范围",
            )

    temp_dir = tmp_path / "missing" / "remote"
    transcriber = PipelineAudioTranscriber(FakePipeline(), temp_dir=temp_dir)

    details = transcriber.transcribe_array_with_details(np.zeros(16000, dtype=np.float32))

    assert details["text"] == "范围"
    assert temp_dir.exists()


def test_handle_client_returns_json_error_when_transcription_fails():
    from scripts.remote_transcribe_server import handle_client

    class FailingTranscriber:
        def transcribe_array(self, audio):
            raise RuntimeError("backend exploded")

    class FakeConn:
        def __init__(self):
            self.sent = b""
            payload = np.zeros(8, dtype=np.float32).tobytes()
            self._chunks = [
                struct.pack(">I", len(payload)),
                payload,
                struct.pack(">I", 0),
            ]

        def recv(self, nbytes):
            if not self._chunks:
                return b""
            chunk = self._chunks.pop(0)
            if len(chunk) <= nbytes:
                return chunk
            self._chunks.insert(0, chunk[nbytes:])
            return chunk[:nbytes]

        def sendall(self, data):
            self.sent += data

        def close(self):
            pass

    conn = FakeConn()

    handle_client(conn, ("127.0.0.1", 1), FailingTranscriber())

    response = json.loads(conn.sent.decode().strip())
    assert "error" in response
    assert "backend exploded" in response["error"]


def test_client_can_return_full_json_details_from_server():
    from scripts.remote_transcribe_client import RemoteTranscribeClient

    mock_sock = MagicMock()
    mock_sock.recv.side_effect = [
        json.dumps(
            {
                "text": "范围。",
                "asr_text": "范位",
                "final_text": "范围。",
            },
            ensure_ascii=False,
        ).encode(),
    ]

    client = RemoteTranscribeClient(host="localhost", port=8765)
    client._sock = mock_sock

    details = client.send_audio_details(np.zeros(16000, dtype=np.float32))

    assert details == {
        "text": "范围。",
        "asr_text": "范位",
        "final_text": "范围。",
    }


def test_vad_segmenter_does_not_send_unbounded_idle_silence():
    from scripts.remote_transcribe_client import VadUtteranceSegmenter

    segmenter = VadUtteranceSegmenter(
        samplerate=10,
        block_size=2,
        energy_threshold=0.5,
        silence_seconds=0.2,
        min_utterance_seconds=0.1,
        max_utterance_seconds=10.0,
        pre_speech_seconds=0.2,
    )

    for _ in range(50):
        assert segmenter.process_block(np.zeros(2, dtype=np.float32)) is None

    assert segmenter.process_block(np.ones(2, dtype=np.float32)) is None
    audio = segmenter.process_block(np.zeros(2, dtype=np.float32))

    assert audio is not None
    assert len(audio) <= 6
    assert np.count_nonzero(audio) == 2


def test_vad_loop_passes_selected_input_device_to_sounddevice(monkeypatch):
    import scripts.remote_transcribe_client as mod

    captured = {}

    class FakeInputStream:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def __enter__(self):
            raise KeyboardInterrupt

        def __exit__(self, exc_type, exc, tb):
            return False

    fake_sounddevice = types.ModuleType("sounddevice")
    fake_sounddevice.InputStream = FakeInputStream
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)

    mod.run_vad_loop(
        MagicMock(),
        samplerate=16000,
        input_device="USB Microphone",
    )

    assert captured["device"] == "USB Microphone"


def test_drop_queued_audio_blocks_clears_backlog_after_transcription():
    from scripts.remote_transcribe_client import drop_queued_audio_blocks

    audio_queue = Queue()
    audio_queue.put(np.zeros(1024, dtype=np.float32))
    audio_queue.put(np.ones(1024, dtype=np.float32))

    assert drop_queued_audio_blocks(audio_queue) == 2
    assert audio_queue.empty()


def test_client_read_timeout_raises_runtime_error_instead_of_waiting_forever(monkeypatch):
    from scripts.remote_transcribe_client import RemoteTranscribeClient

    class TimeoutSocket:
        def sendall(self, _data):
            pass

        def recv(self, _nbytes):
            raise socket.timeout

    client = RemoteTranscribeClient(
        host="localhost",
        port=8765,
        read_timeout=0.01,
        read_poll_seconds=0.001,
    )
    client._sock = TimeoutSocket()

    with pytest.raises(RuntimeError, match="Timed out waiting for server response"):
        client.send_audio(np.zeros(160, dtype=np.float32))


@patch("socket.socket")
def test_client_uses_connect_timeout_and_short_read_poll_timeout(mock_socket_class):
    from scripts.remote_transcribe_client import RemoteTranscribeClient

    mock_sock = MagicMock()
    mock_socket_class.return_value = mock_sock

    client = RemoteTranscribeClient(host="localhost", port=8765, connect_timeout=10)
    client.connect()

    assert mock_sock.settimeout.call_args_list[0].args == (10,)
    assert mock_sock.settimeout.call_args_list[-1].args == (0.5,)


@patch("socket.socket")
def test_client_sends_audio_receives_text(mock_socket_class):
    """Client: connect → send audio → receive JSON response."""
    mock_sock = MagicMock()
    mock_socket_class.return_value = mock_sock

    # Mock server response
    mock_sock.recv.side_effect = [
        json.dumps({"text": "测试结果"}).encode(),
        b"",  # connection closed
    ]

    from scripts.remote_transcribe_client import RemoteTranscribeClient

    client = RemoteTranscribeClient(host="localhost", port=8765)
    client._sock = mock_sock  # inject mock socket

    audio = np.random.randn(16000).astype(np.float32)
    result = client._send_audio(audio)

    assert result == "测试结果"
    # verify binary data was sent (header + payload)
    assert mock_sock.sendall.called
