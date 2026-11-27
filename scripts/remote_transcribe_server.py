#!/usr/bin/env python3
"""
Remote transcription server — runs on Linux, receives audio chunks via TCP,
transcribes with a selected ASR backend, and returns JSON text responses.

Usage (Linux server):
  python scripts/remote_transcribe_server.py \
    --backend whisper \
    --base-model models/openai/whisper-medium \
    --adapter outputs/models/whisper-medium-funasr-lora \
    --port 8765

  python scripts/remote_transcribe_server.py \
    --backend sensevoice \
    --model outputs/models/funasr/sensevoice-industrial-finetune \
    --checkpoint model.pt.best \
    --device cuda:0 \
    --port 8765

PYTHONNOUSERSITE=1 python scripts/remote_transcribe_server.py \
  --pipeline-config configs/four_stage_pipeline.yaml \
  --model outputs/models/funasr/sensevoice-industrial-finetune \
  --checkpoint model.pt.best \
  --device cuda:0 \
  --port 8765
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from industrial_asr.asr_backend.base import ASRResult
from industrial_asr.asr_backend.paraformer_backend import ParaformerBackend
from industrial_asr.asr_backend.sensevoice_backend import SenseVoiceBackend
from industrial_asr.pipeline.four_stage import FourStagePipeline, PipelineResult
from scripts.transcribe_four_stage import build_pipeline
from scripts.transcribe_lora import load_lora_transcriber


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    """Receive exactly nbytes from socket."""
    buf = b""
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError("Client disconnected")
        buf += chunk
    return buf


def handle_client(
    conn: socket.socket,
    addr: tuple,
    transcriber: Any,
) -> None:
    """Handle a single client connection: receive audio → transcribe → send text."""
    print(f"[connect] {addr}")
    try:
        while True:
            # Read 4-byte length header
            header = _recv_exact(conn, 4)
            payload_len = struct.unpack(">I", header)[0]
            if payload_len == 0 or payload_len > 10 * 1024 * 1024:  # max 10MB
                break

            # Read audio payload
            payload = _recv_exact(conn, payload_len)
            audio = np.frombuffer(payload, dtype=np.float32)

            try:
                response_payload = transcribe_audio_array_with_details(transcriber, audio)
            except Exception as e:
                response_payload = {"error": f"{type(e).__name__}: {e}"}
            response = json.dumps(response_payload, ensure_ascii=False) + "\n"
            conn.sendall(response.encode())
    except (ConnectionError, struct.error, OSError):
        pass
    finally:
        print(f"[disconnect] {addr}")
        conn.close()


def run_server(
    transcriber: Any,
    host: str,
    port: int,
) -> None:
    """Start TCP server, accept clients, transcribe audio in threads."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(5)
    print(f"[server] Listening on {host}:{port}")

    try:
        while True:
            conn, addr = server.accept()
            t = threading.Thread(
                target=handle_client,
                args=(conn, addr, transcriber),
                daemon=True,
            )
            t.start()
    except KeyboardInterrupt:
        print("\n[server] Shutting down.")
    finally:
        server.close()


def transcribe_audio_array(transcriber: Any, audio: np.ndarray) -> str:
    """Return transcription text from a transcriber that accepts 16 kHz float32 arrays."""
    details = transcribe_audio_array_with_details(transcriber, audio)
    return str(details.get("text") or "")


def transcribe_audio_array_with_details(transcriber: Any, audio: np.ndarray) -> dict[str, Any]:
    """Return transcription details from any supported transcriber."""
    if hasattr(transcriber, "transcribe_array_with_details"):
        details = transcriber.transcribe_array_with_details(audio)
        if isinstance(details, dict):
            text = str(details.get("text") or details.get("prediction") or "")
            response = dict(details)
            response["text"] = text
            return response

    if not hasattr(transcriber, "transcribe_array"):
        raise TypeError(
            f"{type(transcriber).__name__} does not provide transcribe_array()"
        )

    result = transcriber.transcribe_array(audio)
    if isinstance(result, ASRResult):
        return {
            "text": result.text,
            "asr_text": result.text,
            "final_text": result.text,
            "backend": result.backend_name,
            "has_punctuation": result.has_punctuation,
            "language": result.language,
            "inference_ms": result.inference_ms,
        }
    if isinstance(result, dict):
        text = str(result.get("text") or result.get("prediction") or "")
        response = dict(result)
        response["text"] = text
        return response
    return {"text": str(result)}


class PipelineAudioTranscriber:
    """Adapter that runs file-based FourStagePipeline on remote float32 audio."""

    def __init__(
        self,
        pipeline: FourStagePipeline,
        temp_dir: str | Path | None = None,
        sample_rate: int = 16000,
    ):
        self.pipeline = pipeline
        self.temp_dir = Path(temp_dir) if temp_dir else None
        self.sample_rate = sample_rate

    def transcribe_array(self, audio: np.ndarray) -> str:
        return self.transcribe_array_with_details(audio)["text"]

    def transcribe_array_with_details(self, audio: np.ndarray) -> dict[str, Any]:
        if self.temp_dir:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            dir=str(self.temp_dir) if self.temp_dir else None,
            delete=False,
        ) as file:
            temp_path = Path(file.name)
        try:
            _write_float32_wav(audio, temp_path, sample_rate=self.sample_rate)
            result = self.pipeline.run(str(temp_path))
            return _pipeline_result_to_response(result)
        finally:
            try:
                temp_path.unlink()
            except OSError:
                pass


def _write_float32_wav(audio: np.ndarray, path: Path, sample_rate: int = 16000) -> None:
    samples = np.asarray(audio, dtype=np.float32).ravel()
    if samples.size == 0:
        samples = np.zeros(1, dtype=np.float32)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


def _pipeline_result_to_response(result: PipelineResult) -> dict[str, Any]:
    return {
        "text": result.final_text,
        "asr_text": result.asr_text,
        "punc_text": result.punc_text,
        "rule_text": result.rule_text,
        "final_text": result.final_text,
        "asr_backend": result.asr_backend,
        "triggered_rules": result.triggered_rules,
        "degradation_chain": result.degradation_chain,
        "evidence": result.evidence,
        "validator": result.validator,
    }


def load_remote_transcriber(args: argparse.Namespace) -> Any:
    if getattr(args, "pipeline_config", None):
        with open(args.pipeline_config, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        config = _apply_cli_backend_overrides(config, args)
        return PipelineAudioTranscriber(
            build_pipeline(config),
            temp_dir=getattr(args, "temp_dir", None),
        )

    backend = (args.backend or "whisper").lower()

    if backend == "whisper":
        return load_lora_transcriber(
            base_model=args.base_model,
            adapter=args.adapter,
            device=args.device,
            language=args.language or "Chinese",
            task=args.task,
        )

    if backend == "sensevoice":
        return SenseVoiceBackend(
            model=args.model or "iic/SenseVoiceSmall",
            checkpoint=args.checkpoint,
            device=args.device,
            use_itn=not args.no_itn,
            language=args.language or "auto",
            batch_size=args.batch_size,
            ncpu=args.ncpu,
        )

    if backend == "paraformer":
        return ParaformerBackend(
            model=args.model or "paraformer-large",
            checkpoint=args.checkpoint,
            device=args.device,
            batch_size=args.batch_size,
            ncpu=args.ncpu,
        )

    raise ValueError(f"Unknown backend: {args.backend}")


def _apply_cli_backend_overrides(
    config: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    updated = dict(config)
    backend = (args.backend or updated.get("asr_backend") or "").lower()
    if not backend:
        raise ValueError("pipeline config missing asr_backend")
    if args.backend:
        updated["asr_backend"] = backend
    section = dict(updated.get(backend, {}))

    if backend == "whisper":
        if args.base_model:
            section["model_path"] = args.base_model
        if args.adapter:
            section["adapter_path"] = args.adapter
        if args.device:
            section["device"] = args.device
        section["language"] = args.language or section.get("language", "Chinese")
        section["task"] = args.task or section.get("task", "transcribe")
    elif backend in {"sensevoice", "paraformer"}:
        if args.model:
            section["model"] = args.model
        if args.checkpoint:
            section["checkpoint"] = args.checkpoint
        if args.device:
            section["device"] = args.device
        if backend == "sensevoice":
            section["language"] = args.language or section.get("language", "auto")
            section["use_itn"] = not args.no_itn
        section["batch_size"] = args.batch_size
        section["ncpu"] = args.ncpu

    updated[backend] = section
    return updated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remote transcription server — TCP audio → selected ASR backend → text."
    )
    parser.add_argument(
        "--backend",
        default=None,
        choices=("whisper", "sensevoice", "paraformer"),
    )
    parser.add_argument(
        "--pipeline-config",
        help="Optional four-stage pipeline YAML. When set, server returns full pipeline details.",
    )
    parser.add_argument(
        "--model",
        help="FunASR model id or local model directory for sensevoice/paraformer.",
    )
    parser.add_argument(
        "--checkpoint",
        help="Optional FunASR checkpoint. Relative paths are resolved under --model when --model is a directory.",
    )
    parser.add_argument("--base-model", default="models/openai/whisper-medium")
    parser.add_argument("--adapter", default="outputs/models/whisper-medium-funasr-lora")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--language",
        default=None,
        help="Whisper default: Chinese; SenseVoice default: auto.",
    )
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--no-itn", action="store_true", help="Disable SenseVoice ITN.")
    parser.add_argument("--batch-size", type=int, default=1, help="FunASR inference batch size.")
    parser.add_argument("--ncpu", type=int, default=4, help="FunASR CPU worker threads.")
    parser.add_argument("--temp-dir", help="Temporary WAV directory for full-pipeline remote mode.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address")
    parser.add_argument("--port", type=int, default=8765, help="Listen port")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    label = args.backend or ("pipeline" if args.pipeline_config else "whisper")
    print(f"Loading {label} model...")
    transcriber = load_remote_transcriber(args)
    print("Model loaded.")
    run_server(transcriber, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
