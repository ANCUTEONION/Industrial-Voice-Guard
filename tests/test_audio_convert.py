import subprocess
import sys
import types
import wave

from industrial_asr.audio.convert import probe_audio_seconds


def test_probe_audio_seconds_falls_back_to_wave_when_ffprobe_missing(tmp_path, monkeypatch):
    wav = tmp_path / "sample.wav"
    with wave.open(str(wav), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(b"\x00\x00" * 32000)

    def missing_ffprobe(*args, **kwargs):
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr(subprocess, "run", missing_ffprobe)

    assert probe_audio_seconds(wav) == 2.0


def test_probe_audio_seconds_falls_back_to_soundfile_for_non_wave_audio(tmp_path, monkeypatch):
    audio = tmp_path / "sample.mp3"
    audio.write_bytes(b"not-a-real-mp3")

    def missing_ffprobe(*args, **kwargs):
        raise FileNotFoundError("ffprobe")

    def unsupported_wave(*args, **kwargs):
        raise wave.Error("file does not start with RIFF id")

    monkeypatch.setattr(subprocess, "run", missing_ffprobe)
    monkeypatch.setattr(wave, "open", unsupported_wave)
    fake_soundfile = types.ModuleType("soundfile")
    fake_soundfile.info = lambda _path: types.SimpleNamespace(duration=3.25)
    monkeypatch.setitem(sys.modules, "soundfile", fake_soundfile)

    assert probe_audio_seconds(audio) == 3.25


def test_probe_audio_seconds_falls_back_to_audioread_when_soundfile_fails(tmp_path, monkeypatch):
    audio = tmp_path / "sample.mp3"
    audio.write_bytes(b"not-a-real-mp3")

    class FakeAudio:
        duration = 4.5

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def missing_ffprobe(*args, **kwargs):
        raise FileNotFoundError("ffprobe")

    def unsupported_wave(*args, **kwargs):
        raise wave.Error("file does not start with RIFF id")

    def unsupported_soundfile(*args, **kwargs):
        raise RuntimeError("unsupported mp3")

    monkeypatch.setattr(subprocess, "run", missing_ffprobe)
    monkeypatch.setattr(wave, "open", unsupported_wave)
    fake_soundfile = types.ModuleType("soundfile")
    fake_soundfile.info = unsupported_soundfile
    monkeypatch.setitem(sys.modules, "soundfile", fake_soundfile)
    fake_audioread = types.ModuleType("audioread")
    fake_audioread.audio_open = lambda _path: FakeAudio()
    monkeypatch.setitem(sys.modules, "audioread", fake_audioread)

    assert probe_audio_seconds(audio) == 4.5
