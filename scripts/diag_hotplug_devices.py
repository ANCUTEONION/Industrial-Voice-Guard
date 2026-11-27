"""诊断 PortAudio 设备热插拔感知与 16kHz 可开性。

用法(插入/拔出 USB 麦前后各枚举一次,同一进程内对比):
    python -X utf8 scripts/diag_hotplug_devices.py

背景: sounddevice/PortAudio 在 Windows 上对 MME 后端的设备枚举可能是
进程启动时的快照,热插拔后 query_devices() 不一定出现新设备;WASAPI
条目则可能拒绝 16kHz 开流。本脚本在同一进程内先后两次全量枚举并逐条
试开 16kHz 流,用于区分「底层没枚举到」与「枚举到但开不了流」。
"""

import sys

import sounddevice as sd

try:  # Windows 控制台中文输出兜底
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def dump(tag: str) -> None:
    print("===== %s =====" % tag)
    entries = list(sd.query_devices())
    for i, d in enumerate(entries):
        if int(d.get("max_input_channels", 0) or 0) > 0:
            api = sd.query_hostapis(d["hostapi"])["name"]
            try:
                stream = sd.InputStream(device=i, samplerate=16000,
                                        channels=1, dtype="float32")
                stream.start()
                stream.stop()
                stream.close()
                ok = "16kHz OK"
            except Exception as exc:
                ok = "16kHz FAIL (%s)" % type(exc).__name__
            print("  [in ] %2d  %-22s %-40s %s" % (i, api, d["name"][:40], ok))
    print()


dump("枚举 #1: 当前可见的全部输入设备(含各后端重复条目)")
input(">>> 现在插入 USB 麦克风,等 Windows 提示接入成功后按回车...")
dump("枚举 #2: 插入后(同一进程内重新枚举)")
print("对比两次输出:")
print("  - 若 #2 没有 USB 麦的任何条目  -> PortAudio 进程内不感知热插拔,需重启程序")
print("  - 若 #2 有条目但 16kHz FAIL    -> 该设备条目会被下拉过滤(试开失败)")
print("  - 若 #2 有条目且 16kHz OK      -> 枚举/试开都正常,问题在 UI 层")
