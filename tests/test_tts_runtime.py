from pathlib import Path

from industrial_asr.voice_operator.tts_runtime import (
    FIXED_TTS_TEXT,
    cache_path_for_text,
    fixed_cache_filename,
    is_valid_wav,
    resolve_cache_dir,
)


def test_fixed_phrase_routing():
    assert fixed_cache_filename("\u6ca1\u6709\u542c\u6e05\uff0c\u8bf7\u518d\u8bf4\u4e00\u904d\u3002") == "repeat_unclear.wav"
    assert fixed_cache_filename("\u68c0\u6d4b\u5230\u5426\u5b9a\u8868\u8ff0\uff0c\u672a\u6267\u884c\u4efb\u4f55\u64cd\u4f5c\u3002") == "reject_negation.wav"
    assert fixed_cache_filename("\u76ee\u6807\u8f6c\u901f\u5df2\u8fbe\u5230\u9ad8\u98ce\u9669\u9608\u503c\uff0c\u9700\u8981\u660e\u786e\u786e\u8ba4\u3002\u786e\u8ba4\u8bf7\u8bf4\u786e\u8ba4") == "confirm_speed.wav"
    assert fixed_cache_filename("\u65e0\u6cd5\u6267\u884c\uff1aSpeedSetpoint = 150 \u8d85\u51fa\u5141\u8bb8\u4e0a\u9650 100\u3002") is None


def test_cache_dir_is_project_relative():
    config = Path("industrial_asr/voice_operator/config.yaml").resolve()
    assert resolve_cache_dir(config).name == "tts_cache"
    assert cache_path_for_text("\u68c0\u6d4b\u5230\u5426\u5b9a\u8868\u8ff0", resolve_cache_dir(config)) is not None


def test_checked_fixed_wavs_exist():
    cache_dir = Path("tts_cache")
    assert set(FIXED_TTS_TEXT) == {p.name for p in cache_dir.glob("*.wav")}
    assert all(is_valid_wav(cache_dir / name) for name in FIXED_TTS_TEXT)


def test_cache_dir_supports_frozen_external_config(tmp_path):
    package = tmp_path / "IVSO_Qt_v1"
    config = package / "config" / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("tts: {}", encoding="utf-8")
    assert resolve_cache_dir(config) == package / "tts_cache"


def test_absolute_cache_dir_is_preserved(tmp_path):
    config = tmp_path / "config" / "config.yaml"
    absolute = tmp_path / "custom-cache"
    assert resolve_cache_dir(config, absolute) == absolute.resolve()


def test_play_wav_routes_to_configured_output_device(monkeypatch, tmp_path):
    import types
    import wave

    wav = tmp_path / "route.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x00" * 800)

    calls = []
    monkeypatch.setattr("industrial_asr.voice_operator.tts_runtime.os.name", "nt")
    monkeypatch.setitem(
        __import__("sys").modules,
        "sounddevice",
        types.SimpleNamespace(
            __name__="sounddevice",
            play=lambda audio, samplerate, device, blocking: calls.append(
                (audio.shape, samplerate, device, blocking)))
    )
    from industrial_asr.voice_operator.tts_runtime import play_wav

    assert play_wav(wav, output_device="USB headset") is True
    assert calls == [((800,), 8000, "USB headset", True)]


def test_dynamic_status_and_confirmation_use_sapi():
    status = "\u8bbe\u5907\u6b63\u5728\u8fd0\u884c\uff0c\u5b9e\u9645\u8f6c\u901f 60%\uff0c\u901f\u5ea6\u8bbe\u5b9a\u503c 60%\uff0c\u6025\u505c\u5df2\u6fc0\u6d3b\u3002"
    confirmation = "\u5373\u5c06\u628a\u8f6c\u901f\u8c03\u6574\u5230 85%\uff0c\u8be5\u6570\u503c\u5df2\u8fbe\u5230\u9ad8\u98ce\u9669\u9608\u503c 80%\uff0c\u8bf7\u786e\u8ba4\u3002"
    assert fixed_cache_filename(status) is None
    assert fixed_cache_filename(confirmation) is None
    assert fixed_cache_filename("\u76ee\u6807\u8f6c\u901f\u5df2\u8fbe\u5230\u9ad8\u98ce\u9669\u9608\u503c\uff0c\u9700\u8981\u660e\u786e\u786e\u8ba4\u3002\u786e\u8ba4\u8bf7\u8bf4\u786e\u8ba4") == "confirm_speed.wav"
