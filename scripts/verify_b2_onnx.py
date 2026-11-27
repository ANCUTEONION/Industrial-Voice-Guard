# -*- coding: utf-8 -*-
"""B2 验证(临时): sherpa-onnx(FP32 ONNX, CPU) vs FunASR 原链路(GPU)。

同一批 wav 双引擎推理, 对比文本与耗时。
tts_cache 为 22050Hz, 双侧统一重采样到 16k(FunASR 内部本来也会重采样;
sherpa 侧用 resample_poly 手动对齐, 贴合生产 16k 直传链路)。
"""
import glob
import json
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

WAVS = sorted(glob.glob("tts_cache/*.wav"))
assert WAVS, "no wav"


def load_wav(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data[:, 0]
    if sr != 16000:
        # 22050 = 2*3^2*5^2*7^2; 16k=2^7*5^3 -> 公倍数比 441:320
        data = resample_poly(data.astype(np.float64), 320, 441).astype(np.int16)
        sr = 16000
    return sr, data


def run_funasr():
    from industrial_asr.asr_backend.sensevoice_backend import SenseVoiceBackend

    be = SenseVoiceBackend(
        model="outputs/models/funasr/sensevoice-industrial-finetune-slim",
        checkpoint="model.pt", device="cuda:0", use_itn=True, language="zh",
        ctc_confidence=True)
    be.warmup()
    out = {}
    for w in WAVS:
        sr, data = load_wav(w)
        audio = data.astype(np.float32) / 32768.0
        r = be.transcribe_array(audio)
        out[w] = (r.text.strip(), round(float(r.logprob_mean), 4))
    return out


def run_sherpa():
    import sherpa_onnx as so

    rec = so.OfflineRecognizer.from_sense_voice(
        model="outputs/models/b2_onnx/model.onnx",
        tokens="outputs/models/b2_onnx/tokens.txt",
        use_itn=True, num_threads=4, debug=False, provider="cpu")
    out = {}
    t_first = t_hot = 0.0
    for i, w in enumerate(WAVS):
        sr, data = load_wav(w)
        stream = rec.create_stream()
        stream.accept_waveform(sr, data)
        t0 = time.time()
        rec.decode_stream(stream)
        dt = time.time() - t0
        if i == 0:
            t_first = dt
        else:
            t_hot += dt
        text = stream.result.text.strip()
        out[w] = (text, None)
    print("[sherpa] first=%.0fms avg_hot=%.0fms"
          % (t_first * 1000, t_hot * 1000 / max(1, len(WAVS) - 1)))
    return out


print("== funasr (GPU) ==")
t0 = time.time()
ref = run_funasr()
print("load+infer all: %.1fs" % (time.time() - t0))
print("== sherpa-onnx (CPU) ==")
t0 = time.time()
hyp = run_sherpa()
print("load+infer all: %.1fs" % (time.time() - t0))

same = 0
print("")
print("%-28s %-6s %-40s %-40s" % ("wav", "same?", "funasr", "sherpa-onnx"))
for w in WAVS:
    a, b = ref[w][0], hyp[w][0]
    ok = a == b
    same += ok
    print("%-28s %-6s %-40r %-40r" % (w.split("/")[-1], "YES" if ok else "NO",
                                      a, b))
print("")
print("identical: %d/%d" % (same, len(WAVS)))
print("funasr confs:", json.dumps({w.split("/")[-1]: ref[w][1] for w in WAVS},
                                  ensure_ascii=False))
