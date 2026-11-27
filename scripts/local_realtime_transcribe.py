#!/usr/bin/env python3
"""
本地实时语音转写 - 本机麦克风采集 -> VAD 断句 -> 本地 ASR 后端 -> 打印。

纯本地运行，不走网络。适合项目已迁移到单机 Windows 的场景。复用
remote_transcribe_client 的 VAD 断句与 remote_transcribe_server 的后端无关转写。

Usage:
  # Whisper LoRA
  python scripts/local_realtime_transcribe.py --backend whisper --device cuda

  # SenseVoice
  python scripts/local_realtime_transcribe.py --backend sensevoice \\
    --model outputs/models/funasr/sensevoice-industrial-finetune \\
    --checkpoint model.pt.best --device cuda:0

  # 四阶段 pipeline (ASR + 标点 + 规则 + LLM)
  python scripts/local_realtime_transcribe.py --pipeline-config configs/four_stage_pipeline.yaml \\
    --backend sensevoice --device cuda:0 --json

  # 列出麦克风
  python scripts/local_realtime_transcribe.py --list-devices
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# VAD 断句逻辑（轻量，无项目内部依赖，可独立拷贝运行）
from scripts.remote_transcribe_client import (  # noqa: E402
    VadUtteranceSegmenter,
    drop_queued_audio_blocks,
    list_input_devices,
    _parse_input_device,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="本地实时语音转写 - 麦克风 VAD 断句 -> 本地 ASR 后端。"
    )
    parser.add_argument(
        "--config",
        default="configs/asr_backends.yaml",
        help="后端配置 YAML；单后端模式下其 asr_backend 作为 --backend 的默认值。",
    )
    parser.add_argument(
        "--backend",
        default=None,
        choices=("whisper", "sensevoice", "paraformer"),
        help="ASR 后端；不指定时用 --config 里的 asr_backend。",
    )
    parser.add_argument(
        "--pipeline-config",
        default=None,
        help="四阶段 pipeline YAML；指定后启用完整后处理（ASR+标点+规则+LLM）。",
    )
    # Whisper LoRA
    parser.add_argument("--base-model", default="models/openai/whisper-medium")
    parser.add_argument("--adapter", default="outputs/models/whisper-medium-industrial-lora")
    # SenseVoice / Paraformer
    parser.add_argument("--model", default=None, help="FunASR 模型 id 或本地目录。")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="FunASR checkpoint；相对路径基于 --model 解析。",
    )
    # 通用
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--language",
        default=None,
        help="Whisper 默认 Chinese；SenseVoice 默认 auto。",
    )
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--no-itn", action="store_true", help="关闭 SenseVoice ITN。")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--ncpu", type=int, default=4)
    parser.add_argument(
        "--json",
        dest="output_json",
        action="store_true",
        help="打印完整 JSON 响应（含 ASR/标点/规则/final_text 等）。",
    )
    # VAD
    parser.add_argument("--silence-seconds", type=float, default=1.2, help="静音多久断句。")
    parser.add_argument(
        "--energy-threshold",
        type=float,
        default=0.005,
        help="RMS 能量阈值，越低越敏感。",
    )
    parser.add_argument(
        "--max-utterance-seconds",
        type=float,
        default=30.0,
        help="最长录音后强制转写。",
    )
    parser.add_argument(
        "--pre-speech-seconds",
        type=float,
        default=0.25,
        help="说话前保留的预缓冲，避免吞首字。",
    )
    parser.add_argument(
        "--input-device",
        default=None,
        help="sounddevice 输入设备索引或名称，如 2 或 'USB Microphone'。",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="列出可用麦克风后退出。",
    )
    return parser.parse_args(argv)


def load_config_with_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """加载 --config YAML 并应用 CLI 后端覆盖。"""
    from scripts.remote_transcribe_server import _apply_cli_backend_overrides

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    return _apply_cli_backend_overrides(config, args)


def build_local_transcriber(args: argparse.Namespace) -> Any:
    """根据 --pipeline-config / --backend 实例化本地转写器。"""
    from scripts.remote_transcribe_server import (
        PipelineAudioTranscriber,
        _apply_cli_backend_overrides,
        load_remote_transcriber,
    )

    if args.pipeline_config:
        from scripts.transcribe_four_stage import build_pipeline

        with open(args.pipeline_config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        config = _apply_cli_backend_overrides(config, args)
        return PipelineAudioTranscriber(build_pipeline(config))

    return load_remote_transcriber(args)


def run_local_vad_loop(
    transcriber: Any,
    samplerate: int = 16000,
    energy_threshold: float = 0.005,
    silence_seconds: float = 1.2,
    min_utterance_seconds: float = 0.3,
    max_utterance_seconds: float = 30.0,
    pre_speech_seconds: float = 0.25,
    input_device: int | str | None = None,
    output_json: bool = False,
) -> None:
    """连续录音 -> VAD 检测说话 -> 静音断句 -> 本地转写 -> 打印。"""
    import sounddevice as sd
    from scripts.remote_transcribe_server import transcribe_audio_array_with_details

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
        details = transcribe_audio_array_with_details(transcriber, audio)
        segmenter.status = "listening"
        if output_json:
            return json.dumps(details, ensure_ascii=False)
        return str(details.get("text") or "")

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

                # 状态条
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


def main() -> None:
    args = parse_args()

    if args.list_devices:
        list_input_devices()
        return

    # 单后端模式：--config 的 asr_backend 作为 --backend 的 fallback
    if args.backend is None and not args.pipeline_config:
        config_path = Path(args.config)
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            if cfg.get("asr_backend"):
                args.backend = str(cfg["asr_backend"]).lower()

    label = args.backend or ("pipeline" if args.pipeline_config else "whisper")
    print(f"Loading {label} model...")
    transcriber = build_local_transcriber(args)
    print("Model loaded.")

    run_local_vad_loop(
        transcriber,
        samplerate=16000,
        energy_threshold=args.energy_threshold,
        silence_seconds=args.silence_seconds,
        max_utterance_seconds=args.max_utterance_seconds,
        pre_speech_seconds=args.pre_speech_seconds,
        input_device=_parse_input_device(args.input_device),
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
