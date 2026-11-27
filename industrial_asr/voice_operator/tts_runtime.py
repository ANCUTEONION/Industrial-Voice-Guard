"""Offline hybrid TTS helpers for the IVSO desktop package.

Fixed safety phrases are optionally played from WAV files with Windows
``winsound``. Dynamic values (speed, alarm code, state details, result code)
continue to use the existing Windows SAPI/pyttsx3 path.
"""

from __future__ import annotations

import os
import re
import wave
from pathlib import Path
from typing import Final

import numpy as np

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]

# These texts are also the source text used by scripts/generate_tts_cache.py.
# Keep them short and stable: they are the safety fallback phrases that should
# be available even when SAPI initialization or the network is unavailable.
FIXED_TTS_TEXT: Final[dict[str, str]] = {
    "repeat_unclear.wav": "\u6ca1\u6709\u542c\u6e05\uff0c\u8bf7\u518d\u8bf4\u4e00\u904d\u3002",
    "reject_negation.wav": "\u68c0\u6d4b\u5230\u5426\u5b9a\u8868\u8ff0\uff0c\u672a\u6267\u884c\u4efb\u4f55\u64cd\u4f5c\u3002\u5982\u9700\u64cd\u4f5c\u8bf7\u91cd\u65b0\u660e\u786e\u4e0b\u8fbe\u6307\u4ee4\u3002",
    "unknown_command.wav": "\u6ca1\u6709\u542c\u6e05\u5177\u4f53\u8981\u505a\u4ec0\u4e48\uff0c\u8bf7\u91cd\u65b0\u4e0b\u8fbe\u6307\u4ee4\u3002",
    "confirm_speed.wav": "\u76ee\u6807\u8f6c\u901f\u5df2\u8fbe\u5230\u9ad8\u98ce\u9669\u9608\u503c\uff0c\u9700\u8981\u660e\u786e\u786e\u8ba4\u3002\u786e\u8ba4\u8bf7\u8bf4\u786e\u8ba4\uff0c\u53d6\u6d88\u8bf7\u8bf4\u53d6\u6d88\u3002",
    "confirm_direction.wav": "\u6362\u5411\u64cd\u4f5c\u9700\u8981\u660e\u786e\u786e\u8ba4\u3002\u786e\u8ba4\u8bf7\u8bf4\u786e\u8ba4\uff0c\u53d6\u6d88\u8bf7\u8bf4\u53d6\u6d88\u3002",
    "cancel_done.wav": "\u5df2\u53d6\u6d88\uff0c\u672a\u505a\u4efb\u4f55\u8c03\u6574\u3002",
    "bridge_offline.wav": "\u5f53\u524d\u65e0\u6cd5\u8fde\u63a5\u63a7\u5236\u8bbe\u5907\uff0c\u672a\u6267\u884c\u4efb\u4f55\u64cd\u4f5c\u3002",
    "state_untrusted.wav": "\u5f53\u524d\u65e0\u6cd5\u786e\u8ba4\u8bbe\u5907\u72b6\u6001\uff0c\u672a\u6267\u884c\u64cd\u4f5c\u3002",
    "estop_blocked.wav": "\u6025\u505c\u5df2\u89e6\u53d1\uff0c\u65e0\u6cd5\u6267\u884c\u64cd\u4f5c\uff0c\u8bf7\u5148\u5904\u7406\u5b89\u5168\u72b6\u6001\u3002",
    "door_open_blocked.wav": "\u5b89\u5168\u95e8\u6216\u5149\u5e55\u72b6\u6001\u4e0d\u6ee1\u8db3\uff0c\u65e0\u6cd5\u6267\u884c\u64cd\u4f5c\u3002",
    "result_unknown.wav": "\u6307\u4ee4\u6267\u884c\u7ed3\u679c\u672a\u77e5\uff0c\u8bf7\u6838\u5bf9\u8bbe\u5907\u5b9e\u9645\u72b6\u6001\uff0c\u4e0d\u8981\u81ea\u52a8\u91cd\u8bd5\u3002",
}


def fixed_cache_filename(text: str) -> str | None:
    """Map only genuinely fixed safety text to a bundled WAV."""
    value = re.sub(r"\s+", "", str(text or ""))
    if not value:
        return None
    normalized_fixed = {re.sub(r"\s+", "", fixed_text): filename for filename, fixed_text in FIXED_TTS_TEXT.items()}
    if value in normalized_fixed:
        return normalized_fixed[value]
    if "\u5426\u5b9a\u8868\u8ff0" in value and not re.search(r"\d|%", value):
        return "reject_negation.wav"
    if "\u6ca1\u6709\u542c\u6e05\uff0c\u8bf7\u518d\u8bf4\u4e00\u904d" in value:
        return "repeat_unclear.wav"
    if "\u6ca1\u6709\u542c\u6e05\u5177\u4f53\u8981\u505a\u4ec0\u4e48" in value and not re.search(r"\d|%", value):
        return "unknown_command.wav"
    if "\u786e\u8ba4\u8bf7\u8bf4" in value and ("\u8f6c\u901f" in value or "\u901f\u5ea6" in value) and not re.search(r"\d|%", value):
        return "confirm_speed.wav"
    if "\u786e\u8ba4\u8bf7\u8bf4" in value and ("\u6362\u5411" in value or "\u65b9\u5411" in value) and not re.search(r"\d|%", value):
        return "confirm_direction.wav"
    if ("\u5df2\u53d6\u6d88" in value or "\u64cd\u4f5c\u5458\u53d6\u6d88" in value) and not re.search(r"\d|%", value):
        return "cancel_done.wav"
    if (value.startswith("\u65e0\u6cd5\u6267\u884c") or value.startswith("\u65e0\u6cd5\u542f\u52a8") or "\u6025\u505c\u5df2\u89e6\u53d1" in value) and "\u6025\u505c" in value:
        return "estop_blocked.wav"
    if (value.startswith("\u65e0\u6cd5\u6267\u884c") or value.startswith("\u65e0\u6cd5\u542f\u52a8")) and ("\u5b89\u5168\u95e8" in value or "\u5149\u5e55" in value):
        return "door_open_blocked.wav"
    if ("\u7ed3\u679c\u672a\u77e5" in value or "\u6267\u884c\u7ed3\u679c\u672a\u77e5" in value) and "\u8bf7\u6838\u5bf9" in value:
        return "result_unknown.wav"
    return None

def resolve_cache_dir(config_path: str | os.PathLike[str] | None = None,
                      configured_dir: str | os.PathLike[str] | None = None) -> Path:
    """Resolve cache paths for source and one-folder frozen layouts.

    Source config lives under ``<root>/industrial_asr/voice_operator`` while
    the frozen package keeps its external config under ``<package>/config``.
    The latter must resolve relative resources beside the executable package,
    not beside the distribution directory.
    """
    value = Path(configured_dir or "tts_cache")
    if value.is_absolute():
        return value.resolve()
    if config_path:
        config_file = Path(config_path).resolve()
        config_dir = config_file.parent
        if config_dir.name.lower() == "config":
            root = config_dir.parent
        elif (config_dir.name.lower() == "voice_operator"
              and config_dir.parent.name.lower() == "industrial_asr"):
            root = config_dir.parent.parent
        else:
            # External configs conventionally own their relative resources.
            root = config_dir
        return (root / value).resolve()
    return (PROJECT_ROOT / value).resolve()


def cache_path_for_text(text: str, cache_dir: Path | None) -> Path | None:
    if cache_dir is None:
        return None
    filename = fixed_cache_filename(text)
    if filename is None:
        return None
    return cache_dir / filename


def is_valid_wav(path: Path | None) -> bool:
    """Verify that a cache file really exists and contains playable PCM data."""
    if path is None or not path.is_file() or path.stat().st_size < 128:
        return False
    try:
        with wave.open(str(path), "rb") as handle:
            return handle.getnchannels() > 0 and handle.getframerate() > 0 and handle.getnframes() > 0
    except (OSError, EOFError, wave.Error):
        return False


def play_wav(path: Path | None, output_device=None) -> bool:
    """Play one cached WAV synchronously, optionally on a named device.

    The default path intentionally remains ``winsound`` for fixed safety
    phrases.  When an output device is configured, use the already-deployed
    ``sounddevice`` package so the same WAV can be routed to a headset,
    speaker, or other Windows endpoint without changing the TTS engine.
    """
    if os.name != "nt" or not is_valid_wav(path):
        return False
    try:
        if output_device not in (None, "", "default"):
            with wave.open(str(path), "rb") as handle:
                channels = handle.getnchannels()
                sample_width = handle.getsampwidth()
                samplerate = handle.getframerate()
                frames = handle.readframes(handle.getnframes())
            if sample_width == 1:
                audio = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
                audio = (audio - 128.0) / 128.0
            elif sample_width == 2:
                audio = np.frombuffer(frames, dtype=np.int16)
            elif sample_width == 4:
                audio = np.frombuffer(frames, dtype=np.int32)
            else:
                raise ValueError("unsupported WAV sample width: %d" % sample_width)
            if channels > 1:
                audio = audio.reshape(-1, channels)
            import sounddevice as sd
            sd.play(audio, samplerate=samplerate, device=output_device, blocking=True)
            return True
        import winsound
        winsound.PlaySound(str(path), winsound.SND_FILENAME)
        return True
    except Exception:
        return False
