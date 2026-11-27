#!/usr/bin/env python3
# Copyright 2026 Industrial-Voice-Guard Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Unified entry point for Industrial-Voice-Guard Voice Operator Console.

Modes:
    python scripts/run_voice_console.py --mode demo   # Self-contained offline safety walkthrough
    python scripts/run_voice_console.py --mode qt     # Launch PySide6 Desktop Safety Console
    python scripts/run_voice_console.py --mode web    # Launch Gradio Web Console
    python scripts/run_voice_console.py --mode cli    # Launch interactive CLI loop
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "industrial_asr" / "voice_operator" / "config.yaml"


def run_self_contained_demo(config_path: str) -> None:
    """Run a zero-hardware walkthrough demonstrating all 7 safety gates in seconds."""
    from industrial_asr.voice_operator.mock_plc_server import InMemoryOpcUaClient, PlcStateMachine
    from industrial_asr.voice_operator.voice_loop import VoiceOperator, load_lexicon

    load_lexicon(config_path)
    plc = PlcStateMachine()
    client = InMemoryOpcUaClient(plc)
    client.connect()
    client.acquire_control()
    operator = VoiceOperator(client, log_path=None, threshold=0.75)

    scenarios = [
        ("1. Status QA (zero writes)", "现在设备在运行吗？转速多少？", 0.96, None),
        ("2. Safe Start", "启动电机", 0.95, None),
        ("3. Safe Speed Adjustment (60%)", "把转速调到60%", 0.94, None),
        ("4. High-Risk Speed (85% -> Gate 6 Confirm)", "把转速调到85%", 0.95, None),
        ("5. Operator Confirmation -> Execute", "确认", 0.98, None),
        ("6. Negation Guard (Gate 2 -> Zero Writes)", "不要停止电机", 0.95, None),
        ("7. Out-of-Range Guard (Gate 4 -> Zero Writes)", "把转速调到150%", 0.96, None),
        ("8. Low-Confidence Guard (Gate 1 -> Repeat)", "把转速调到50%", 0.42, None),
        ("9. E-Stop Interlock Injection -> Reject", "启动电机", 0.97, lambda: plc.inject_estop(True)),
    ]

    print("=" * 72)
    print("Industrial-Voice-Guard — 7-Gate Safety Decision Walkthrough (In-Memory PLC)")
    print("=" * 72)
    for title, utterance, conf, hook in scenarios:
        if hook is not None:
            hook()
        client.reset_write_log()
        decision = operator.handle(utterance, conf)
        print(f"\n[{title}]")
        print(f"  Utterance : '{utterance}' (conf={conf:.2f})")
        print(f"  Decision  : {decision.action} | Command={decision.command} | Writes={client.command_write_count}")
        print(f"  Reason    : {decision.reason}")
        print(f"  Feedback  : {decision.speech}")

    client.disconnect()
    print("\n" + "=" * 72)
    print("Walkthrough finished cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Industrial-Voice-Guard Console Launcher")
    parser.add_argument(
        "--mode",
        choices=["demo", "qt", "web", "cli"],
        default="demo",
        help="Execution mode (default: demo)",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to voice_operator config.yaml")
    parser.add_argument("--asr", choices=["keyboard", "local", "remote"], default="keyboard")
    args = parser.parse_args()

    if args.mode == "demo":
        run_self_contained_demo(args.config)
    elif args.mode == "qt":
        from industrial_asr.voice_operator import qt_ui

        sys.argv = ["qt_ui.py", "--config", args.config]
        qt_ui.main()
    elif args.mode == "web":
        from industrial_asr.voice_operator import web_ui

        sys.argv = ["web_ui.py", "--config", args.config]
        web_ui.main()
    elif args.mode == "cli":
        from industrial_asr.voice_operator import voice_loop

        sys.argv = ["voice_loop.py", "--config", args.config, "--asr", args.asr]
        voice_loop.main()


if __name__ == "__main__":
    main()
