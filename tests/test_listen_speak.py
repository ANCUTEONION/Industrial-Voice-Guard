"""P2 listen/speak 测试(mock ASR/TTS,不涉硬件)。"""

from __future__ import annotations

import sys
import threading
import time
import types
from pathlib import Path

from industrial_asr.asr_backend.base import ASRResult
from industrial_asr.voice_operator import voice_loop


def test_listen_with_mock_asr(monkeypatch):
    """listen 用 mock ASR:回车触发 + _record_utterance + transcribe_array -> (text, conf)。"""
    fake_result = ASRResult(text="启动电机", has_punctuation=False, logprob_mean=0.85)

    class FakeASR:
        def transcribe_array(self, _audio):
            return fake_result

    monkeypatch.setattr(voice_loop, "_ASR", FakeASR())
    monkeypatch.setattr(voice_loop, "_record_utterance", lambda **kw: "fake_audio")
    monkeypatch.setattr("builtins.input", lambda *a, **kw: "")

    text, conf = voice_loop.listen()
    assert text == "启动电机"
    assert conf == 0.85


def test_listen_no_asr_fallback(monkeypatch):
    """_ASR=None 时 listen 回退键盘输入(置信度 1.0)。"""
    monkeypatch.setattr(voice_loop, "_ASR", None)
    monkeypatch.setattr("builtins.input", lambda *a, **kw: "启动")

    text, conf = voice_loop.listen()
    assert text == "启动"
    assert conf == 1.0


def test_record_utterance_times_out_without_speech(monkeypatch):
    """静音麦克风不能让 PTT 永久阻塞。"""
    class FakeInputStream:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    moments = iter([100.0, 111.0])
    monkeypatch.setattr(voice_loop.time, "monotonic", lambda: next(moments))
    # __name__ 必须有：当进程里已加载 PySide6（例如同批运行 Qt 相关测试）时，
    # shiboken 的 feature_imported 钩子会在 import sounddevice 时读取被替换
    # 模块的 __name__，缺失会抛 AttributeError。
    monkeypatch.setitem(
        sys.modules, "sounddevice",
        types.SimpleNamespace(__name__="sounddevice", InputStream=FakeInputStream),
    )

    audio = voice_loop._record_utterance(speech_start_timeout_seconds=10.0)

    assert audio is None


def test_audio_device_config_resolves_numeric_indices_and_name_hints(monkeypatch):
    devices = [
        {"name": "Built-in mic", "max_input_channels": 2, "max_output_channels": 0},
        {"name": "USB headset", "max_input_channels": 1, "max_output_channels": 2},
    ]
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        types.SimpleNamespace(__name__="sounddevice", query_devices=lambda: devices),
    )

    assert voice_loop._resolve_input_device({"input_device": "1"}) == 1
    assert voice_loop._resolve_input_device({"input_device_name": "built-in"}) == 0
    assert voice_loop._resolve_output_device({"output_device": "1"}) == 1
    assert voice_loop._resolve_output_device({"output_device_name": "USB"}) == 1


def test_speak_with_tts(monkeypatch):
    """speak 用 _TTS:调用 say + runAndWait。"""
    calls = []

    class FakeTTS:
        def say(self, t):
            calls.append(("say", t))

        def runAndWait(self):
            calls.append(("runAndWait",))

    monkeypatch.setattr(voice_loop, "_TTS", FakeTTS())
    voice_loop.speak("已启动")
    assert ("say", "已启动") in calls
    assert ("runAndWait",) in calls


def test_speak_fallback_print(monkeypatch, capsys):
    """_TTS=None 时 speak 回退 print。"""
    monkeypatch.setattr(voice_loop, "_TTS", None)
    voice_loop.speak("测试回退")
    captured = capsys.readouterr()
    assert "测试回退" in captured.out


def test_init_tts_sets_chinese_voice(monkeypatch):
    """init_tts 优先选择中文语音,不依赖测试机的 SAPI 权限。"""
    class FakeVoice:
        id = "HKEY_LOCAL_MACHINE\\Voices\\zh-CN"
        name = "Chinese Huihui"
        languages = ["zh-CN"]

    class FakeEngine:
        def __init__(self):
            self.voice = ""

        def getProperty(self, name):
            return [FakeVoice()] if name == "voices" else self.voice

        def setProperty(self, name, value):
            if name == "voice":
                self.voice = value

    engine = FakeEngine()
    monkeypatch.setattr("pyttsx3.init", lambda: engine)
    assert voice_loop.init_tts() is True
    assert voice_loop._TTS is engine
    assert "zh-CN" in engine.voice


def test_init_tts_failure_falls_back(monkeypatch, capsys):
    monkeypatch.setattr("pyttsx3.init", lambda: (_ for _ in ()).throw(OSError("denied")))
    assert voice_loop.init_tts() is False
    assert voice_loop._TTS is None
    assert "文字反馈" in capsys.readouterr().out


def test_speak_runtime_failure_falls_back(monkeypatch, capsys):
    class BrokenTTS:
        def say(self, _text):
            raise RuntimeError("SAPI unavailable")

    monkeypatch.setattr(voice_loop, "_TTS", BrokenTTS())
    voice_loop.speak("安全提示")
    output = capsys.readouterr().out
    assert "播报失败" in output
    assert "安全提示" in output
    assert voice_loop._TTS is None


def test_dynamic_tts_wav_pipeline(monkeypatch, tmp_path):
    """动态文本必须经过合成、WAV 校验和显式播放。"""
    import wave

    calls = []

    class FakeEngine:
        def save_to_file(self, text, filename):
            calls.append(("save", text))
            with wave.open(filename, "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(8000)
                handle.writeframes(b"\x01\x00" * 800)

        def runAndWait(self):
            calls.append(("wait",))

        def say(self, text):
            calls.append(("say", text))

        def stop(self):
            calls.append(("stop",))

    monkeypatch.setattr(voice_loop, "_TTS_DYNAMIC_DIR", tmp_path)
    monkeypatch.setattr(voice_loop, "play_wav", lambda path: calls.append(("play", path.name)) or True)
    assert voice_loop._speak_dynamic_with_wav(FakeEngine(), "当前转速为百分之六十") is True
    assert calls[0][0] == "save"
    assert ("wait",) in calls
    assert any(item[0] == "play" for item in calls)


def test_dynamic_tts_invalid_wav_returns_failure(monkeypatch, tmp_path):
    class BrokenEngine:
        def save_to_file(self, _text, filename):
            Path(filename).write_bytes(b"not-a-wave")

        def runAndWait(self):
            return None

    monkeypatch.setattr(voice_loop, "_TTS_DYNAMIC_DIR", tmp_path)
    assert voice_loop._speak_dynamic_with_wav(BrokenEngine(), "动态反馈") is False


def test_background_tts_never_blocks_request_thread(monkeypatch, tmp_path):
    """即使 SAPI 播放卡住，Gradio 工作线程也只能入队并立即返回。"""
    import wave

    playing = threading.Event()
    release = threading.Event()

    class BlockingEngine:
        def save_to_file(self, _text, filename):
            with wave.open(filename, "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(8000)
                handle.writeframes(b"\x00\x00" * 800)

        def runAndWait(self):
            playing.set()
            release.wait(timeout=2.0)

        def stop(self):
            pass

    monkeypatch.setattr(voice_loop, "_create_tts_engine", BlockingEngine)
    assert voice_loop.init_tts(background=True) is True
    monkeypatch.setattr(voice_loop, "_TTS_DYNAMIC_DIR", tmp_path)
    monkeypatch.setattr(voice_loop, "_play_wav", lambda _path: True)
    # 容错链重构后 L1 子进程无条件先跑(开发机会真实合成成功,永远
    # 轮不到 L2);mock 掉 L1 直接验证 L2 进程内路径的 BlockingEngine。
    monkeypatch.setattr(voice_loop, "_speak_dynamic_isolated",
                        lambda _text: False)

    started_at = time.perf_counter()
    voice_loop.speak("当前转速为百分之六十")
    elapsed = time.perf_counter() - started_at

    assert elapsed < 0.1
    assert playing.wait(timeout=1.0)
    release.set()
    voice_loop.shutdown_tts(timeout=1.0)


def test_inproc_synth_hang_marks_engine_poisoned(monkeypatch, tmp_path):
    """runAndWait() 挂死必须限时返回并抛中毒异常,不能卡死 worker。"""
    import wave

    class HungEngine:
        def save_to_file(self, _text, filename):
            with wave.open(filename, "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(8000)
                handle.writeframes(b"\x00\x00" * 800)

        def runAndWait(self):
            time.sleep(30.0)  # 永不返回

        def stop(self):
            pass

    monkeypatch.setattr(voice_loop, "_TTS_DYNAMIC_DIR", tmp_path)
    started_at = time.perf_counter()
    try:
        voice_loop._speak_dynamic_with_wav(HungEngine(), "卡死测试", timeout_s=1.0)
        raised = False
    except voice_loop._InprocTtsPoisoned:
        raised = True
    elapsed = time.perf_counter() - started_at
    assert raised is True
    assert elapsed < 5.0
