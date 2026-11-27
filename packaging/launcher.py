#!/usr/bin/env python3
# Copyright 2026 Industrial-Voice-Guard Contributors
# Licensed under the Apache License, Version 2.0 (the "License");

"""PyInstaller dual-mode entry point for Industrial-Voice-Guard.

Modes:
  - Default (no flag): launches the PySide6 Industrial Voice Safety Console.
  - --mock-plc: launches the built-in Mock PLC OPC UA Server with interactive CLI.
"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import sys
import traceback


_diagnostic_run = any(arg in {"--smoke-test", "--screenshot"} for arg in sys.argv[1:])
_trace_path = Path(sys.executable).resolve().parent / "startup-smoke.log"
_error_path = Path(sys.executable).resolve().parent / "startup-error.log"


def _trace(message: str) -> None:
    if not _diagnostic_run:
        return
    with _trace_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now().isoformat(timespec='milliseconds')} {message}\n")


def main() -> int:
    if (
        "--mock-plc" in sys.argv[1:]
        or Path(sys.executable).stem.lower() == "mockplcserver"
    ):
        sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a != "--mock-plc"]
        from scripts.run_mock_plc import main as mock_plc_main

        mock_plc_main()
        return 0

    if _diagnostic_run:
        _trace_path.unlink(missing_ok=True)
        os.environ["IVSO_STARTUP_TRACE"] = str(_trace_path)
    _trace("launcher entered")
    try:
        from industrial_asr.voice_operator.qt_ui import main as qt_main

        _trace("qt_ui imported")
        exit_code = qt_main()
    except BaseException:
        error_text = traceback.format_exc()
        _trace(f"unhandled exception:\n{error_text}")
        _error_path.write_text(error_text, encoding="utf-8")
        return 1
    _trace(f"main returned: {exit_code}")
    return int(exit_code or 0)


if __name__ == "__main__":
    raise SystemExit(main())
