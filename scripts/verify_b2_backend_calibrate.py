# -*- coding: utf-8 -*-
"""B2 backend 校准(临时): OnnxSenseVoiceBackend vs FunASR SenseVoiceBackend。

两组音频:
  A. tts_cache 11 条(TTS 干净音, 44.1k wav)
  B. sample_programs_test 全量 60 条(真人声, 含英文混读, mp3)

判定: 文本逐字一致; 句级置信度差远小于 0.75 阈值余量(funasr 侧自身
dither 抖动 ±3e-4, greedy/forced-align 差异在校准观察)。
"""
import glob
import json
import math
import sys
import time

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, ".")

from industrial_asr.asr_backend.onnx_backend import OnnxSenseVoiceBackend  # noqa: E402


def _resample_to_16k(data: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return data
    g = math.gcd(16000, int(sr))
    return resample_poly(data.astype(np.float64), 16000 // g, int(sr) // g).astype(
        np.float32)


def load_wav(w):
    from scipy.io import wavfile

    sr, data = wavfile.read(w)
    if data.ndim > 1:
        data = data[:, 0]
    data = data.astype(np.float32) / 32768.0
    return _resample_to_16k(data, sr)


def load_mp3(p):
    """扩展名 .mp3 的样本部分实为 MP4/AAC(人声样本3), 统一走 ffmpeg 解码。"""
    import subprocess
    import sys as _sys

    import imageio_ffmpeg

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, "-v", "error", "-i", p, "-f", "f32le", "-ac", "1",
           "-ar", "16000", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    if not raw:
        raise RuntimeError("ffmpeg decode failed: %s" % p)
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


def collect_cases():
    cases = []
    for w in sorted(glob.glob("tts_cache/*.wav")):
        cases.append(("tts:" + w.split("/")[-1], w, "wav"))
    with open("outputs/sample_programs_test/manifest.jsonl", "r",
              encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            # 部分音频不在本机, 只收存在的
            try:
                import os

                if not os.path.isfile(rec["audio"]):
                    continue
            except OSError:
                continue
            cases.append(("test:" + rec["audio"].split("\\")[-1],
                          rec["audio"], "mp3", rec.get("text", "")))
    return cases


def run_funasr(cases):
    from industrial_asr.asr_backend.sensevoice_backend import SenseVoiceBackend

    be = SenseVoiceBackend(
        model="outputs/models/funasr/sensevoice-industrial-finetune-slim",
        checkpoint="model.pt", device="cuda:0", use_itn=True, language="zh",
        ctc_confidence=True)
    be.warmup()
    out = {}
    for name, path, kind, *_ in cases:
        audio = load_wav(path) if kind == "wav" else load_mp3(path)
        r = be.transcribe_array(audio)
        out[name] = (r.text.strip(), float(r.logprob_mean))
    return out


def run_onnx(cases):
    be = OnnxSenseVoiceBackend(
        model="outputs/models/b2_onnx/model.onnx",
        device="cpu", use_itn=True, language="zh", ctc_confidence=True,
        num_threads=4)
    be.warmup()
    out = {}
    hot = {"tts": [0.0, 0], "test": [0.0, 0]}
    for i, (name, path, kind, *_) in enumerate(cases):
        group = name.split(":")[0]
        audio = load_wav(path) if kind == "wav" else load_mp3(path)
        t0 = time.time()
        r = be.transcribe_array(audio)
        dt = time.time() - t0
        if i > 0:
            hot[group][0] += dt
            hot[group][1] += 1
        out[name] = (r.text.strip(), float(r.logprob_mean))
    for g, (tot, n) in hot.items():
        if n:
            print("[onnx] %s avg_hot=%.0fms" % (g, tot * 1000 / n))
    return out


cases = collect_cases()
print("cases: %d (tts=%d test=%d)"
      % (len(cases), sum(1 for c in cases if c[0].startswith("tts:")),
         sum(1 for c in cases if c[0].startswith("test:"))))

print("== funasr (GPU, dither=1) ==")
ref = run_funasr(cases)
print("== onnx (CPU, deterministic) ==")
hyp = run_onnx(cases)

for group in ("tts", "test"):
    keys = [k for k in ref if k.startswith(group + ":")]
    same = 0
    diffs = []
    worst = []
    for k in keys:
        at, ac = ref[k]
        bt, bc = hyp[k]
        ok = at == bt
        same += ok
        d = abs(ac - bc)
        diffs.append(d)
        worst.append((d, k, ac, bc, at, bt))
    worst.sort(reverse=True)
    print("")
    print("[%s] text identical: %d/%d" % (group, same, len(keys)))
    print("[%s] conf |diff|: max=%.4f mean=%.4f"
          % (group, max(diffs), sum(diffs) / len(diffs)))
    print("[%s] worst 3:" % group)
    for d, k, ac, bc, at, bt in worst[:3]:
        print("  %-28s f=%.4f o=%.4f  ref=%r hyp=%r" % (k, ac, bc, at[:20], bt[:20]))

print("")
print("text sample (test group, first 5):")
for k in [k for k in ref if k.startswith("test:")][:5]:
    print("  ref=%r" % ref[k][0])
    print("  hyp=%r" % hyp[k][0])

# 存 onnx 参考结果, 供包内验收(dist_b2)逐位对照
ref_path = ".pytest_tmp/b2_onnx_ref.json"
with open(ref_path, "w", encoding="utf-8") as f:
    json.dump({"wav": {k: {"text": v[0], "conf": v[1]} for k, v in hyp.items()}},
              f, ensure_ascii=False, indent=1)
print("onnx reference saved: %s (%d entries)" % (ref_path, len(hyp)))
