# -*- coding: utf-8 -*-
"""前端对齐测试(临时): numpy 版 vs funasr WavFrontend(dither=0)。

同一波形分别过两条前端, 输出应逐位接近(max_diff < 1e-3 即认为对齐,
浮点求和顺序差异在此量级内)。
"""
import sys

import numpy as np

sys.path.insert(0, ".")

from industrial_asr.asr_backend.onnx_frontend import OnnxFrontend  # noqa: E402

CMVN = "outputs/models/funasr/base_models/SenseVoiceSmall/am.mvn"

# --- funasr 侧(dither=0) ---
import torch  # noqa: E402
from funasr.frontends.wav_frontend import WavFrontend  # noqa: E402

fe_ref = WavFrontend(cmvn_file=CMVN, lfr_m=7, lfr_n=6, dither=0.0)
fe_new = OnnxFrontend(cmvn_file=CMVN, lfr_m=7, lfr_n=6)

rng = np.random.default_rng(42)
cases = [
    ("random-1s", rng.normal(0, 0.05, 16000).astype(np.float32)),
    ("random-4s", rng.normal(0, 0.05, 64000).astype(np.float32)),
    ("sine-2s", (np.sin(2 * np.pi * 440 * np.arange(32000) / 16000)
                 * 0.3).astype(np.float32)),
    ("short-0.5s", rng.normal(0, 0.02, 8000).astype(np.float32)),
    ("tiny-0.03s", rng.normal(0, 0.02, 480).astype(np.float32)),
]

ok_all = True
for name, wave in cases:
    t = torch.from_numpy(np.ascontiguousarray(wave))[None, :]
    L = torch.tensor([wave.size])
    ref, _ = fe_ref(t, L)
    ref = ref[0].numpy()
    new = fe_new(wave)
    if ref.shape != new.shape:
        print("%-12s SHAPE MISMATCH ref=%s new=%s" % (name, ref.shape, new.shape))
        ok_all = False
        continue
    diff = float(np.abs(ref - new).max()) if ref.size else 0.0
    status = "OK" if diff < 1e-3 else "FAIL"
    if status == "FAIL":
        ok_all = False
    print("%-12s shape=%-16s max_diff=%.3e  %s" % (name, ref.shape, diff, status))

# 真实音频
from scipy.io import wavfile  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

sr, data = wavfile.read("tts_cache/bridge_offline.wav")
data = resample_poly(data.astype(np.float64), 320, 441).astype(np.int16)
wave = data.astype(np.float32) / 32768.0
t = torch.from_numpy(wave)[None, :]
ref, _ = fe_ref(t, torch.tensor([wave.size]))
ref = ref[0].numpy()
new = fe_new(wave)
diff = float(np.abs(ref - new).max())
print("%-12s shape=%-16s max_diff=%.3e  %s"
      % ("real-wav", ref.shape, diff, "OK" if diff < 1e-3 else "FAIL"))
ok_all = ok_all and diff < 1e-3

print("ALL:", "PASS" if ok_all else "FAIL")
