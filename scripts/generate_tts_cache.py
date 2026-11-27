"""Generate and verify the offline fixed TTS cache.

Usage:
    python scripts/generate_tts_cache.py --output tts_cache --force

A fresh child process is used for every phrase. Windows SAPI5 can occasionally
leave a pyttsx3 event loop blocked after save_to_file(); a per-phrase timeout
prevents one bad phrase from making the entire cache generation hang.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import pyttsx3

from industrial_asr.voice_operator.tts_runtime import FIXED_TTS_TEXT, is_valid_wav


def choose_chinese_voice(engine) -> str | None:
    selected = None
    for voice in engine.getProperty("voices"):
        voice_id = str(getattr(voice, "id", ""))
        voice_name = str(getattr(voice, "name", ""))
        languages = " ".join(str(item) for item in getattr(voice, "languages", ()) or ())
        if any(token in (voice_id + voice_name + languages).lower()
               for token in ("zh", "chinese", "huihui")):
            selected = voice_id
            engine.setProperty("voice", voice.id)
            break
    return selected


def generate_one(path: Path, text: str) -> int:
    try:
        engine = pyttsx3.init()
        voice_id = choose_chinese_voice(engine)
        print("[TTS-CACHE] child voice=%s" % (voice_id or "default"), flush=True)
        engine.save_to_file(text, str(path))
        engine.runAndWait()
        try:
            engine.stop()
        except Exception:
            pass
    except Exception as exc:
        print("[TTS-CACHE] child generation failed: %s" % exc, flush=True)
        return 2
    if not is_valid_wav(path):
        print("[TTS-CACHE] child invalid or missing WAV: %s" % path, flush=True)
        return 1
    print("[TTS-CACHE] child ok: %s (%d bytes)" % (path, path.stat().st_size), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("tts_cache"))
    parser.add_argument("--force", action="store_true", help="overwrite existing WAV files")
    parser.add_argument("--timeout", type=float, default=20.0,
                        help="per-phrase SAPI timeout in seconds")
    parser.add_argument("--only", choices=tuple(FIXED_TTS_TEXT), default=None,
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    if args.only:
        path = output / args.only
        if path.exists():
            path.unlink()
        return generate_one(path, FIXED_TTS_TEXT[args.only])

    failures: list[str] = []
    for filename in FIXED_TTS_TEXT:
        path = output / filename
        if path.exists() and not args.force:
            if is_valid_wav(path):
                print("[TTS-CACHE] skip existing: %s" % path)
                continue
            path.unlink()
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--output", str(output), "--only", filename,
        ]
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=max(args.timeout, 1.0),
            )
            if completed.stdout:
                print(completed.stdout.rstrip())
            if completed.stderr:
                print(completed.stderr.rstrip())
            ok = completed.returncode == 0 and is_valid_wav(path)
        except subprocess.TimeoutExpired:
            print("[TTS-CACHE] timeout after %.1fs: %s" % (args.timeout, filename))
            ok = False
        if not ok:
            failures.append(filename)
        else:
            print("[TTS-CACHE] verified: %s (%d bytes)" % (path, path.stat().st_size))

    if failures:
        print("[TTS-CACHE] FAILED: %s" % ", ".join(failures), file=sys.stderr)
        return 1
    print("[TTS-CACHE] all %d fixed phrases verified" % len(FIXED_TTS_TEXT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
