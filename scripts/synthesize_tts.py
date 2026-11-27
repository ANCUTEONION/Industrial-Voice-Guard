"""Synthesize one phrase in an isolated Windows SAPI process.

collect_homophones.py relies on the extra options:
--list-voices  print one ``VOICE<TAB>name<TAB>languages`` line per voice;
--voice-name   select a voice by name substring (e.g. Huihui / Kangkang);
--rate         speech rate in SAPI words-per-minute-ish units.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pyttsx3


def _voice_fields(voice) -> tuple[str, str]:
    voice_name = str(getattr(voice, "name", ""))
    languages = " ".join(
        str(item) for item in getattr(voice, "languages", ()) or ()
    )
    return voice_name, languages


def choose_chinese_voice(engine, name_substring: str | None = None) -> str | None:
    """Select a SAPI voice: explicit name substring first, any Chinese voice next."""
    if name_substring:
        needle = name_substring.strip().lower()
        for voice in engine.getProperty("voices"):
            voice_name, languages = _voice_fields(voice)
            voice_id = str(getattr(voice, "id", ""))
            if needle in (voice_name + voice_id + languages).lower():
                engine.setProperty("voice", voice.id)
                return voice_id
        return None
    for voice in engine.getProperty("voices"):
        voice_name, languages = _voice_fields(voice)
        voice_id = str(getattr(voice, "id", ""))
        if any(token in (voice_id + voice_name + languages).lower()
               for token in ("zh", "chinese", "huihui")):
            engine.setProperty("voice", voice.id)
            return voice_id
    return None


def list_voices(engine) -> list[tuple[str, str]]:
    return [_voice_fields(v) for v in engine.getProperty("voices")]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--voice-name", default=None,
                        help="voice name substring to select (e.g. Huihui)")
    parser.add_argument("--rate", type=int, default=180,
                        help="speech rate; lower is slower")
    parser.add_argument("--list-voices", action="store_true")
    args = parser.parse_args()

    engine = pyttsx3.init()
    try:
        if args.list_voices:
            for name, languages in list_voices(engine):
                print("VOICE\t%s\t%s" % (name, languages))
            return 0

        if not args.text or args.output is None:
            parser.error("--text and --output are required unless --list-voices")

        try:
            engine.setProperty("volume", 1.0)
            engine.setProperty("rate", args.rate)
        except Exception:
            pass
        if choose_chinese_voice(engine, args.voice_name) is None and args.voice_name:
            print("[TTS] voice not found: %s (fall back to default)" % args.voice_name)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        engine.save_to_file(args.text, str(args.output))
        engine.runAndWait()
    finally:
        try:
            engine.stop()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
